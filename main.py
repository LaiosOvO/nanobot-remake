import asyncio
import os
from dotenv import load_dotenv

# 先加载环境变量
from nanobot_remake.providers.litellm_provider import LiteLLMProvider

load_dotenv(override=False)
apikey = os.environ.get("OPENAI_API_KEY")
apibase = os.environ.get("API_BASE")
model = os.environ.get("MODEL")
llm = LiteLLMProvider(api_key=apikey, api_base=apibase, default_model=model)

from nanobot_remake.agent.loop import AgentLoop
from nanobot_remake.agent.tools.registry import ToolRegistry

# 确保 model 不为 None
if not model:
    model = "minimax/MiniMax-M2.5"

agent_loop = AgentLoop(provider=llm, tools=ToolRegistry(), model=model)

async def on_progress(message: str, tool_hint: bool = False) -> None:
    """进度回调函数，显示agent的思考和工具使用情况"""
    if tool_hint:
        # 显示工具提示
        print(f"🔧 {message}")
    else:
        # 显示思考过程
        print(f"💭 思考: {message}")


async def main():
    print("nanobot is running...")
    message = []
    while True:
        user_input = input("User: ")
        message.append({"role": "user", "content": user_input})
        if await want_exit(user_input):
            print("nanobot is exiting...")
            return
        res, tools_used, messages = await agent_loop._run_agent_loop(
            initial_messages=message, 
            on_progress=on_progress
        )    
        message = messages
        print("Agent:", res)


async def want_exit(user_input: str) -> bool:
    return user_input.strip() == "exit" or user_input.strip() == "/exit" or user_input.strip() == "/quit" or user_input.strip() == "/q" or user_input.strip() == "q"

# async def agent_loop(user_input: str) -> str:
#     res = await llm.chat(
#         messages=[{"role": "user", "content": user_input}],
#     )
#     return res.content

if __name__ == "__main__":
    asyncio.run(main())