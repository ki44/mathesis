import json
from types import SimpleNamespace
from unittest.mock import patch

import pytest

import agent as agent_module
from agent import Agent
from agent_tools.tools_utils import tool


@tool(description="Always fails.")
async def boom() -> str:
    raise RuntimeError("kaboom")


def _tool_call(name: str, arguments: str = "{}", call_id: str = "c1"):
    return SimpleNamespace(id=call_id, function=SimpleNamespace(name=name, arguments=arguments))


def _message(content=None, tool_calls=None):
    return SimpleNamespace(
        tool_calls=tool_calls,
        model_dump=lambda exclude_none=True: {
            "role": "assistant",
            "content": content,
            **({"tool_calls": [{"id": t.id} for t in tool_calls]} if tool_calls else {}),
        },
    )


@pytest.mark.parametrize(
    "tool_call",
    [_tool_call("missing"), _tool_call("boom"), _tool_call("boom", "{not json")],
    ids=["unknown tool", "tool raises", "invalid json"],
)
async def test_run_tool_call_reports_errors_to_llm(tool_call):
    result = await Agent(tools=[boom])._run_tool_call(tool_call)
    assert result["role"] == "tool"
    assert result["tool_call_id"] == "c1"
    assert json.loads(result["content"]).startswith("Error:")


def test_initialization_refreshes_system_prompt():
    history = [{"role": "system", "content": "old"}, {"role": "user", "content": "hi"}]
    result = Agent(system_prompt="new")._initialization(history, "again")
    assert result[0] == {"role": "system", "content": "new"}
    assert result[-1] == {"role": "user", "content": "again"}


async def test_stream_answers_after_tool_error_and_disables_tools_on_last_iteration():
    agent = Agent(tools=[boom])
    agent.config.max_iterations = 1
    messages = [_message(tool_calls=[_tool_call("boom")]), _message(content="final")]
    calls = []

    async def fake_acompletion(**kwargs):
        calls.append(kwargs["tool_choice"])

        async def chunks():
            yield SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=None))])

        return chunks()

    history: list = []
    with (
        patch.object(agent_module, "acompletion", fake_acompletion),
        patch.object(
            agent_module.litellm,
            "stream_chunk_builder",
            lambda *a, **k: SimpleNamespace(choices=[SimpleNamespace(message=messages.pop(0))]),
        ),
    ):
        events = [e async for e in agent.stream("hello", history)]

    assert calls == ["auto", "none"]
    assert events[-1].startswith("event: done")
    assert [m["role"] for m in history] == ["user", "assistant", "tool", "assistant"]
    assert history[-1]["content"] == "final"
