import json
from typing import Any

from nanobot_remake.agent.tools.math import AddTool, CompareTool
from nanobot_remake.agent.tools.registry import ToolRegistry
from nanobot_remake.providers.litellm_provider import LiteLLMProvider


class AgentLoop:
    def __init__(self, provider: LiteLLMProvider, model: str):
        self.provider = provider
        self.model = model
        self.tools = ToolRegistry()
        self._register_tools()

    def _register_tools(self) -> None:
        self.tools.register(AddTool())
        self.tools.register(CompareTool())

    async def chat(self, userInput: str) -> str:
        messages = [{"role": "user", "content": userInput}]
        return await self._run_agent_loop(messages)

    async def _run_agent_loop(self, messages: list[dict[str, Any]]) -> str:
        while True:
            response = await self.provider.chat(
                messages=messages,
                tools=self.tools.get_definitions(),
                model=self.model,
            )

            if not response.tool_calls:
                return response.content or ""

            messages.append(self._build_assistant_tool_call_message(response))
            for toolCall in response.tool_calls:
                toolResult = await self.tools.execute(toolCall.name, toolCall.arguments)
                messages.append(
                    self._build_tool_result_message(
                        toolCallId=toolCall.id,
                        toolName=toolCall.name,
                        toolResult=toolResult,
                    )
                )

    def _build_assistant_tool_call_message(self, response: Any) -> dict[str, Any]:
        return {
            "role": "assistant",
            "content": response.content,
            "tool_calls": [
                {
                    "id": toolCall.id,
                    "type": "function",
                    "function": {
                        "name": toolCall.name,
                        "arguments": json.dumps(toolCall.arguments, ensure_ascii=False),
                    },
                }
                for toolCall in response.tool_calls
            ],
        }

    def _build_tool_result_message(
        self,
        toolCallId: str,
        toolName: str,
        toolResult: str,
    ) -> dict[str, Any]:
        return {
            "role": "tool",
            "tool_call_id": toolCallId,
            "name": toolName,
            "content": toolResult,
        }
