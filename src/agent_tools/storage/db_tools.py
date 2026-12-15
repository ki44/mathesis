from agent_tools.tools_utils import tool

from .db import get_db
from .schemas import Edit, ProposeCourseUpdateParams, ReadCourseParams, validate_path


@tool(
    description="List all course file names currently stored in the database.",
)
async def list_course_files() -> list[str]:
    async with get_db() as db:
        cursor = await db.execute("SELECT filename FROM course_files ORDER BY filename")
        rows = await cursor.fetchall()
        return [row["filename"] for row in rows]


@tool(
    description="Read the current content of a course file, without any proposal you may have made.",
    parameters=ReadCourseParams,
)
async def read_course(filename: str) -> str:
    async with get_db() as db:
        cursor = await db.execute("SELECT content FROM course_files WHERE filename = ?", (filename,))
        row = await cursor.fetchone()
        if row is None:
            return ""
        return row["content"]


def _apply_edits(content: str, edits: list[Edit]) -> str:
    for edit in edits:
        if edit.old_str == "":
            content = edit.new_str
        else:
            count = content.count(edit.old_str)
            if count == 0:
                raise ValueError(f"old_str not found in '{content[:60]}...'")
            if count > 1:
                raise ValueError(f"old_str appears {count} times — must be unique. Add more context.")
            content = content.replace(edit.old_str, edit.new_str, 1)
    return content


@tool(
    description=(
        "Propose targeted edits to a course file as a list of search-and-replace operations. "
        "Each edit specifies old_str (exact text to find, must be unique in the file) and new_str (replacement). "
        "Use old_str='' to replace the entire file (required for new files). "
        "Always call read_course first to get the current content before proposing edits. "
        "The user will review the diff and choose which changes to accept."
    ),
    parameters=ProposeCourseUpdateParams,
)
async def propose_course_update(filename: str, edits: list[Edit], description: str) -> str:
    try:
        validate_path(filename)
    except ValueError as e:
        return f"Error: {e}"
    async with get_db() as db:
        # Ensure the course file entry exists (with empty content if new)
        await db.execute(
            """
            INSERT INTO course_files (filename, content)
            VALUES (?, '')
            ON CONFLICT(filename) DO NOTHING
            """,
            (filename,),
        )
        cursor = await db.execute("SELECT content FROM course_files WHERE filename = ?", (filename,))
        row = await cursor.fetchone()
        current_content = row["content"] if row else ""

        try:
            proposed_content = _apply_edits(current_content, edits)
        except ValueError as e:
            return f"Error applying edits: {e}"

        # Upsert the proposal
        await db.execute(
            """
            INSERT INTO proposals (filename, proposed_content, description)
            VALUES (?, ?, ?)
            ON CONFLICT(filename) DO UPDATE SET
                proposed_content = excluded.proposed_content,
                description      = excluded.description,
                created_at       = datetime('now')
            """,
            (filename, proposed_content, description),
        )
        await db.commit()
    return f"Proposal stored for '{filename}'. The user will review the diff."


if __name__ == "__main__":
    import asyncio

    asyncio.run(list_course_files())
    print(read_course.schema)
