from nanobot_remake.providers import LiteLLMProvider
from nanobot_remake.agent.tools.registry import ToolRegistry
from nanobot_remake.agent.tools.filesystem import (
    ReadFileTool,
    WriteFileTool,
    EditFileTool,
    ListDirTool,
)
from nanobot_remake.agent.tools.web import WebFetchTool, WebSearchTool

from nanobot_remake.agent.tools.math import CompareTool
from nanobot_remake.utils import log
from loguru import logger

from typing import TYPE_CHECKING, Any, Awaitable, Callable
from pathlib import Path
from loguru import logger

import json
from datetime import datetime

from nanobot_remake.agent.context import ContextBuilder


session = {
    "message": [],
    "updateAt": datetime.now(),
}


workspace = '/Users/admin/ai/ref/nanobot/nanobot-remake/workspace'

class AgentLoop:
    """
    The agent loop is the core processing engine.

    It:
    1. Calls the LLM
    2. Executes tool calls
    3. Sends responses back
    """
    _TOOL_RESULT_MAX_CHARS = 500


    def __init__(
        self,
        provider: LiteLLMProvider,
        tools: ToolRegistry,
        model: str,
        reasoning_effort: str = "medium",
        restrict_to_workspace: bool = False,
        web_proxy: str | None = None,
    ):

        self.provider = provider
        self.max_iterations = 100
        self.model = model
        self.tools = ToolRegistry()
        self.workspace = Path("./")
        self.reasoning_effort = reasoning_effort
        self.restrict_to_workspace = restrict_to_workspace
        self.web_proxy = web_proxy

        self._history = []

        self.context = ContextBuilder(Path(workspace))
        self._register_default_tools()

    def _strip_think(self, content: str | None) -> str | None:
        """从content中移除<think>标签内容，返回思考内容"""
        if not content:
            return None
        # 移除<think>...</think>标签
        import re

        # 提取think内容
        match = re.search(r"<think>(.*?)</think>", content, re.DOTALL)
        if match:
            return match.group(1).strip()
        return None

    def _tool_hint(self, tool_calls: list) -> str:
        """生成工具使用的提示信息"""
        if not tool_calls:
            return "No tools"
        tools = []
        for tc in tool_calls:
            if hasattr(tc, "function"):
                tools.append(tc.function.name)
        return ", ".join(tools)

    def _register_default_tools(self) -> None:
        """Register the default set of tools."""
        log("Register default tools")
        # self.tools.register(AddTool())
        self.tools.register(CompareTool())
        # 注册文件操作工具
        allowed_dir = self.workspace if self.restrict_to_workspace else None
        for cls in (ReadFileTool, WriteFileTool, EditFileTool, ListDirTool):
            self.tools.register(cls(workspace=self.workspace, allowed_dir=allowed_dir))

        self.tools.register(WebSearchTool(proxy=self.web_proxy))
        self.tools.register(WebFetchTool(proxy=self.web_proxy))

    async def _run_agent_loop(
        self,
        initial_messages: list[dict],
        on_progress: Callable[..., Awaitable[None]] | None = None,
    ) -> tuple[str | None, list[str], list[dict]]:
        """Run the agent iteration loop. Returns (final_content, tools_used, messages)."""
        messages = initial_messages
        iteration = 0
        final_content = None
        tools_used: list[str] = []

        while iteration < self.max_iterations:
            iteration += 1
            # 发送消息
            response = await self.provider.chat(
                messages=messages,
                tools=self.tools.get_definitions(),
                model=self.model,
                reasoning_effort=self.reasoning_effort,
            )
            # 如果是消息调用
            if response.has_tool_calls:
                # 如果有回调函数
                if on_progress:
                    thought = self._strip_think(response.content)
                    if thought:
                        # 展示思考过程
                        await on_progress(thought)
                    # 展示使用了什么工具
                    await on_progress(
                        self._tool_hint(response.tool_calls), tool_hint=True
                    )

                tool_call_dicts = [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.name,
                            "arguments": json.dumps(tc.arguments, ensure_ascii=False),
                        },
                    }
                    for tc in response.tool_calls
                ]
                messages = self.add_assistant_message(
                    messages,
                    response.content,
                    tool_call_dicts,
                    reasoning_content=response.reasoning_content,
                    thinking_blocks=response.thinking_blocks,
                )

                for tool_call in response.tool_calls:
                    tools_used.append(tool_call.name)
                    args_str = json.dumps(tool_call.arguments, ensure_ascii=False)
                    logger.info("Tool call: {}({})", tool_call.name, args_str[:200])
                    # 执行工具调用
                    result = await self.tools.execute(
                        tool_call.name, tool_call.arguments
                    )
                    messages = self.add_tool_result(
                        messages, tool_call.id, tool_call.name, result
                    )
            else:
                clean = response.content
                # Don't persist error responses to session history — they can
                # poison the context and cause permanent 400 loops (#1303).
                if response.finish_reason == "error":
                    logger.error("LLM returned error: {}", (clean or "")[:200])
                    final_content = (
                        clean or "Sorry, I encountered an error calling the AI model."
                    )
                    break
                messages = self.add_assistant_message(
                    messages,
                    clean,
                    reasoning_content=response.reasoning_content,
                    thinking_blocks=response.thinking_blocks,
                )
                final_content = clean
                break

        if final_content is None and iteration >= self.max_iterations:
            logger.warning("Max iterations ({}) reached", self.max_iterations)
            final_content = (
                f"I reached the maximum number of tool call iterations ({self.max_iterations}) "
                "without completing the task. You can try breaking the task into smaller steps."
            )

        return final_content, tools_used, messages

    def add_assistant_message(
        self,
        messages: list[dict[str, Any]],
        content: str | None,
        tool_calls: list[dict[str, Any]] | None = None,
        reasoning_content: str | None = None,
        thinking_blocks: list[dict] | None = None,
    ) -> list[dict[str, Any]]:
        """Add an assistant message to the message list."""
        msg: dict[str, Any] = {"role": "assistant", "content": content}
        if tool_calls:
            msg["tool_calls"] = tool_calls
        if reasoning_content is not None:
            msg["reasoning_content"] = reasoning_content
        if thinking_blocks:
            msg["thinking_blocks"] = thinking_blocks
        messages.append(msg)
        return messages

    def add_tool_result(
        self,
        messages: list[dict[str, Any]],
        tool_call_id: str,
        tool_name: str,
        result: str,
    ) -> list[dict[str, Any]]:
        """Add a tool result to the message list."""
        messages.append(
            {
                "role": "tool",
                "tool_call_id": tool_call_id,
                "name": tool_name,
                "content": result,
            }
        )
        return messages
    


    async def chat(self, message: str,on_progress: Callable[..., Awaitable[None]] | None = None,) -> str:
        # 1. 构建消息
        initial_messages = self.context.build_messages(
            history=self._history,
            current_message=message,
        )
        print(initial_messages)
        # 2. 跑 agent loop
        final_content, tools_used, all_msgs = await self._run_agent_loop(initial_messages,on_progress)
        # 3. 简单保存历史（仅 user + assistant）
        self._history.append({"role": "user", "content": message})
        self._history.append({"role": "assistant", "content": final_content})

        print(self._history)
        # 4. 防止历史过长
        if len(self._history) > 100:
            self._history = self._history[-100:]
        return final_content