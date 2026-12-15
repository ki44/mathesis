import pytest

from agent_tools.storage.db_tools import _apply_edits, propose_course_update
from agent_tools.storage.schemas import Edit
from tests.conftest import insert_files, insert_folders
from utils.messages import find_history_slice_end, to_display_messages

# ---------------------------------------------------------------------------
# Edits / tool
# ---------------------------------------------------------------------------


def test_apply_edits():
    assert _apply_edits("a b c", [Edit(old_str="b", new_str="X")]) == "a X c"
    assert _apply_edits("old", [Edit(old_str="", new_str="new")]) == "new"


@pytest.mark.parametrize("old_str", ["zzz", "a"], ids=["missing", "ambiguous"])
def test_apply_edits_rejects_non_unique_match(old_str):
    with pytest.raises(ValueError):
        _apply_edits("a a", [Edit(old_str=old_str, new_str="x")])


async def test_propose_course_update_rejects_invalid_filename(client):
    result = await propose_course_update(filename="../x.md", edits=[Edit(old_str="", new_str="x")], description="d")
    assert result.startswith("Error")
    assert (await client.get("/api/courses")).json() == []


# ---------------------------------------------------------------------------
# Messages helpers
# ---------------------------------------------------------------------------

HISTORY = [
    {"role": "system", "content": "sys"},
    {"role": "user", "content": "q"},
    {"role": "assistant", "content": "", "tool_calls": [{"id": "1", "function": {"name": "read_course"}}]},
    {"role": "tool", "tool_call_id": "1", "content": "{}"},
    {"role": "assistant", "content": "a"},
]


def test_to_display_messages():
    assert to_display_messages(HISTORY) == [
        {"role": "user", "content": "q"},
        {"role": "tool_call", "content": "read_course"},
        {"role": "assistant", "content": "a"},
    ]


def test_find_history_slice_end_keeps_tool_results():
    assert find_history_slice_end(HISTORY, 1) == 4  # tool_call message + its result
    assert find_history_slice_end(HISTORY, 99) == len(HISTORY)


# ---------------------------------------------------------------------------
# API
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["", "/a.md", "a//b.md", "../a.md", "a/./b.md", "a\\b.md", "a/ /b.md"])
async def test_create_course_rejects_invalid_names(client, name):
    assert (await client.post("/api/courses", json={"filename": name})).status_code == 422


async def test_course_crud_rename_copy(client):
    r = await client.post("/api/courses", json={"filename": "a/x.md", "content": "v1"})
    assert r.status_code == 201
    assert (await client.post("/api/courses", json={"filename": "a/x.md"})).status_code == 409

    assert (await client.patch("/api/courses/a/x.md", json={"content": "v2"})).json()["content"] == "v2"
    assert (await client.patch("/api/courses/nope.md", json={"content": "v"})).status_code == 404

    copy = await client.post("/api/file-ops/copy", json={"filename": "a/x.md"})
    assert copy.json()["filename"] == "a/x copy.md"
    renamed = await client.post("/api/file-ops/rename", json={"old_filename": "a/x.md", "new_filename": "b.md"})
    assert renamed.json()["content"] == "v2"
    assert (await client.get("/api/courses/a/x.md")).status_code == 404

    assert (await client.delete("/api/courses/b.md")).status_code == 204
    assert (await client.delete("/api/courses/b.md")).status_code == 404


async def test_proposal_is_cleared_when_applied(client):
    await insert_files(("p.md", "old"))
    await propose_course_update(filename="p.md", edits=[Edit(old_str="old", new_str="new")], description="d")
    proposal = (await client.get("/api/proposals/p.md")).json()
    assert proposal["proposed_content"] == "new"

    await client.post("/api/courses/p.md", json={"content": "new"})
    assert (await client.get("/api/proposals/p.md")).status_code == 404


async def test_folder_ops_do_not_treat_underscore_as_wildcard(client):
    await insert_folders("a_b", "aXb")
    await insert_files(("a_b/one.md", "1"), ("aXb/two.md", "2"))

    assert (await client.delete("/api/folders/a_b")).status_code == 204
    files = [f["filename"] for f in (await client.get("/api/courses")).json()]
    assert files == ["aXb/two.md"]

    await insert_folders("c_d", "cXd")
    await insert_files(("c_d/f.md", "1"), ("cXd/g.md", "2"))
    renamed = await client.post("/api/folder-ops/rename", json={"old_path": "c_d", "new_path": "e"})
    assert [f["filename"] for f in renamed.json()] == ["e/f.md"]
    assert "cXd/g.md" in [f["filename"] for f in (await client.get("/api/courses")).json()]


async def test_rename_folder_into_itself_is_rejected(client):
    await insert_folders("a")
    r = await client.post("/api/folder-ops/rename", json={"old_path": "a", "new_path": "a/b"})
    assert r.status_code == 422
