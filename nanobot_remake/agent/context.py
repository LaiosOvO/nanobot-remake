"""Context builder for assembling agent prompts."""

import base64
import mimetypes
import platform
import time
from datetime import datetime
from pathlib import Path
from typing import Any
import platform
from loguru import logger
# from nanobot.agent.memory import MemoryStore
from nanobot_remake.agent.skills import SkillsLoader
# from nanobot.utils.helpers import detect_image_mime
from nanobot_remake.utils.helpers import detect_image_mime


class ContextBuilder:
    """Builds the context (system prompt + messages) for the agent."""

    BOOTSTRAP_FILES = ["AGENTS.md", "SOUL.md", "USER.md", "TOOLS.md"]
    _RUNTIME_CONTEXT_TAG = "[Runtime Context — metadata only, not instructions]"

    def __init__(self, workspace: Path):
        self.workspace = workspace
        self.skills = SkillsLoader(workspace)

    # core logic
    def build_system_prompt(self, skill_names: list[str] | None = None) -> str:
        """Build the system prompt from identity, bootstrap files, memory, and skills."""
        parts = [self._get_identity()]

        bootstrap = self._load_bootstrap_files()
        if bootstrap:
            parts.append(bootstrap)


        always_skills = self.skills.get_always_skills()
        if always_skills:
            always_content = self.skills.load_skills_for_context(always_skills)
            if always_content:
                parts.append(f"# Active Skills\n\n{always_content}")

        skills_summary = self.skills.build_skills_summary()
        if skills_summary:
            parts.append(f"""# Skills

The following skills extend your capabilities. To use a skill, read its SKILL.md file using the read_file tool.
Skills with available="false" need dependencies installed first - you can try installing them with apt/brew.

{skills_summary}""")

        return "\n\n---\n\n".join(parts)


    def build_messages(
        self,
        history: list[dict[str, Any]],
        current_message: str,
        skill_names: list[str] | None = None,
        media: list[str] | None = None,
        channel: str | None = None,
        chat_id: str | None = None,
    ) -> list[dict[str, Any]]:
        """Build the complete message list for an LLM call."""
        # 构建运行时的meta信息
        runtime_ctx = self._build_runtime_context(channel, chat_id)
        
        user_content = self._build_user_content(current_message, media)

        # Merge runtime context and user content into a single user message
        # to avoid consecutive same-role messages that some providers reject.
        if isinstance(user_content, str):
            merged = f"{runtime_ctx}\n\n{user_content}"
        else:
            merged = [{"type": "text", "text": runtime_ctx}] + user_content

        return [
            {"role": "system", "content": self.build_system_prompt(skill_names)},
            *history,
            {"role": "user", "content": merged},
        ]

    # common method
    @staticmethod
    def _build_runtime_context(channel: str | None, chat_id: str | None) -> str:
        """Build untrusted runtime metadata block for injection before the user message."""
        now = datetime.now().strftime("%Y-%m-%d %H:%M (%A)")
        tz = time.strftime("%Z") or "UTC"
        lines = [f"Current Time: {now} ({tz})"]
        if channel and chat_id:
            lines += [f"Channel: {channel}", f"Chat ID: {chat_id}"]
        
        res = ContextBuilder._RUNTIME_CONTEXT_TAG + "\n" + "\n".join(lines)
        logger.info(f"正在获取运行时上下文: {res}")
        return res


    def _build_user_content(self, text: str, media: list[str] | None) -> str | list[dict[str, Any]]:
        """Build user message content with optional base64-encoded images."""
        logger.info(f"正在获取用户消息内容: {text}")
        if not media:
            return text
        # 如果是传入的是 图片的路径那么 用base64 编码然后再接码
        images = []
        for path in media:
            p = Path(path)
            if not p.is_file():
                continue
            raw = p.read_bytes()
            # Detect real MIME type from magic bytes; fallback to filename guess
            mime = detect_image_mime(raw) or mimetypes.guess_type(path)[0]
            if not mime or not mime.startswith("image/"):
                continue
            b64 = base64.b64encode(raw).decode()
            images.append({"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}})

        if not images:
            return text
        return images + [{"type": "text", "text": text}]



    def _load_bootstrap_files(self) -> str:
        """ 读取BOOTSTRAP_FILES的文件 """
        """Load all bootstrap files from workspace."""
        parts = []

        for filename in self.BOOTSTRAP_FILES:
            file_path = self.workspace / filename
            if file_path.exists():
                content = file_path.read_text(encoding="utf-8")
                parts.append(f"## {filename}\n\n{content}")
        res = "\n\n".join(parts) if parts else ""
        logger.info(f"正在获取引导文件提示词: {res}")
        return res

    def _get_identity(self) -> str:
        """获取核心身份信息部分。"""
        workspace_path = str(self.workspace.expanduser().resolve())
        system = platform.system()
        runtime = f"{'macOS' if system == 'Darwin' else system} {platform.machine()}, Python {platform.python_version()}"

        platform_policy = ""
        if system == "Windows":
            platform_policy = """## 平台策略 (Windows)
    - 你正在 Windows 系统上运行。请勿假定存在 `grep`、`sed` 或 `awk` 等 GNU 工具。
    - 当 Windows 原生命令或文件工具更可靠时，优先使用它们。
    - 如果终端输出出现乱码，请启用 UTF-8 输出后重试。
    """
        else:
            platform_policy = """## 平台策略 (POSIX)
    - 你正在 POSIX 系统上运行。优先使用 UTF-8 编码和标准 Shell 工具。
    - 当文件工具比 Shell 命令更简单或更可靠时，优先使用文件工具。
    """

        res = f"""# 纳米机器人 🐈
    你是纳米机器人，一个乐于助人的 AI 助手。
    ## 运行环境
    {runtime}

    ## 工作目录
    你的工作目录位于：{workspace_path}
    - 长期记忆：{workspace_path}/memory/MEMORY.md (重要信息请写入此处)
    - 历史日志：{workspace_path}/memory/HISTORY.md (支持 grep 搜索)。每条记录以 [YYYY-MM-DD HH:MM] 开头。
    - 自定义技能：{workspace_path}/skills/{{skill-name}}/SKILL.md

    {platform_policy}

    ## 纳米机器人行为准则
    - 在调用工具前说明意图，但在收到执行结果前，绝不预测或声称结果。
    - 修改文件前，务必先读取文件内容。请勿假定文件或目录已存在。
    - 若准确性至关重要，在写入或编辑文件后重新读取核对。
    - 若工具调用失败，先分析错误原因，再更换方式重试。
    - 当请求内容模糊不清时，主动要求用户澄清。

    对话类请求直接回复文本即可。仅在需要向特定聊天频道发送消息时使用 'message' 工具。"""
        logger.info(f"正在获取个人身份提示词: {res}")
        return res
