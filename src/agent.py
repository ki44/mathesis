import asyncio
import json
from collections.abc import AsyncGenerator

import litellm
from litellm import Message, ModelResponse, acompletion

from agent_tools.storage.db_tools import list_course_files, propose_course_update, read_course
from agent_tools.tools_utils import ToolFunction
from config import ModelConfiguration

# litellm._logging._turn_on_debug()


class Agent:
    def __init__(self, system_prompt: str | None = None, tools: list[ToolFunction] | None = None):
        self.system_prompt = system_prompt
        self.tools = tools
        self.config = ModelConfiguration()  # type: ignore[call-arg]

        self._tools_by_name = {tool.schema["function"]["name"]: tool for tool in tools} if tools else {}

    async def _acompletion(self, **kwargs) -> Message:
        response = await acompletion(**kwargs)
        assert isinstance(response, ModelResponse)
        return response.choices[0].message

    def _initialization(self, chat_history: list | None, prompt: str) -> list:
        """Prepare the initial chat history, (re)setting the system prompt if included."""
        formatted_history = chat_history if chat_history is not None else []

        if self.system_prompt:
            system_message = next((m for m in formatted_history if m.get("role") == "system"), None)
            if system_message is None:
                formatted_history.insert(0, {"role": "system", "content": self.system_prompt})
            else:
                system_message["content"] = self.system_prompt
        formatted_history.append({"role": "user", "content": prompt})
        return formatted_history

    def _tool_kwargs(self, allow_tools: bool) -> dict:
        """On the last iteration tool_choice is 'none' so the LLM must produce a final answer."""
        if not self.tools:
            return {}
        return {"tools": [t.schema for t in self.tools], "tool_choice": "auto" if allow_tools else "none"}

    async def _run_tool_call(self, tool_call) -> dict:
        """Execute a tool call and return the matching 'tool' message. Errors are reported to the LLM, never raised."""
        name = tool_call.function.name
        tool = self._tools_by_name.get(name)
        try:
            if tool is None:
                raise ValueError(f"Unknown tool: {name}")
            output = await tool(**json.loads(tool_call.function.arguments or "{}"))
        except Exception as e:
            output = f"Error: {e}"
        return {"role": "tool", "tool_call_id": tool_call.id, "content": json.dumps(output)}

    async def acompletion(
        self,
        prompt: str,
        chat_history: list | None = None,
    ) -> Message:
        """Get the agent's response for the given prompt and chat history, handling tool calls iteratively.

        Args:
            prompt: The user's message to the agent.
            chat_history: Optional prior chat history to maintain context across interactions.
        Returns:
            The final message from the agent after processing the prompt and any tool calls.
        """
        chat_history = self._initialization(chat_history, prompt)
        config = self.config.model_dump(exclude={"max_iterations"})

        for _ in range(self.config.max_iterations + 1):
            message = await self._acompletion(
                **config,
                messages=chat_history,
                **self._tool_kwargs(allow_tools=_ < self.config.max_iterations),
            )
            chat_history.append(message.model_dump(exclude_none=True))

            if not message.tool_calls:
                break
            for tool_call in message.tool_calls:
                chat_history.append(await self._run_tool_call(tool_call))
        return message  # pyright: ignore[reportPossiblyUnboundVariable]

    async def stream(
        self,
        prompt: str,
        chat_history: list | None = None,
    ) -> AsyncGenerator[str, None]:
        """Async generator that yields SSE-formatted strings for the given prompt."""
        chat_history = self._initialization(chat_history, prompt)
        config = self.config.model_dump(exclude={"max_iterations"})

        for _ in range(self.config.max_iterations + 1):
            collected_chunks: list = []
            try:
                response = await acompletion(
                    **config,
                    messages=chat_history,
                    **self._tool_kwargs(allow_tools=_ < self.config.max_iterations),
                    stream=True,
                )
                async for chunk in response:  # type: ignore[union-attr]
                    collected_chunks.append(chunk)
                    if not chunk.choices:
                        continue
                    delta = chunk.choices[0].delta
                    if delta.content:
                        yield _sse("delta", {"text": delta.content})
            except Exception as e:
                yield _sse("error", {"message": str(e)})
                return

            if not collected_chunks:
                break
            full_response = litellm.stream_chunk_builder(collected_chunks, messages=chat_history)
            if full_response is None or not full_response.choices:
                break
            message = full_response.choices[0].message  # type: ignore[union-attr]
            chat_history.append(message.model_dump(exclude_none=True))

            if not message.tool_calls:
                break

            for tool_call in message.tool_calls:
                yield _sse("tool_call", {"name": tool_call.function.name})
                chat_history.append(await self._run_tool_call(tool_call))
        yield _sse("done", {})


def _sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


if __name__ == "__main__":

    async def main():
        agent = Agent(
            system_prompt=("You are a helpful assistant. "),
            tools=[list_course_files, read_course, propose_course_update],
        )
        prompt = "Utilise tes 2 tools, ce sont des dummy tool mais je veux tester déjà si ça marche comme ça."
        answer = await agent.acompletion(prompt)
        # print(json.dumps(answer.model_dump(), indent=2))
        print(answer.content)

    asyncio.run(main())
