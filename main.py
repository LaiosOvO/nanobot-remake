import asyncio
import os

# 先加载环境变量
from nanobot_remake.providers.litellm_provider import LiteLLMProvider

from nanobot_remake.bus.queue import MessageBus
from nanobot_remake.bus.events import InboundMessage
from nanobot_remake.bus.events import OutboundMessage
from nanobot_remake.channels.mock import MockChannel
from dotenv import load_dotenv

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


async def agent_answer(user_input: str) -> str:
    print("nanobot is running...")
    message = []
    while True:
        user_input = input("User: ")
        if await want_exit(user_input):
            print("nanobot is exiting...")
            return
        res = await agent_loop.chat(
            user_input, 
            on_progress=on_progress
        )    
        print("Agent:", res)



async def main():
    bus = MessageBus()
    channel = MockChannel(bus)
    # 起个线程单独监听输出
    channel.start()
    while True:
        user_input = input("User: ")
        if await want_exit(user_input):
            print("nanobot is exiting...")
            channel.stop()
            return

        await channel.user_send_message( 
            sender_id="user",
            chat_id="mock",
            content=user_input)
        # print("Agent:", res)
    pass


async def want_exit(user_input: str) -> bool:
    return user_input.strip() == "exit" or user_input.strip() == "/exit" or user_input.strip() == "/quit" or user_input.strip() == "/q" or user_input.strip() == "q"


if __name__ == "__main__":
    asyncio.run(main())