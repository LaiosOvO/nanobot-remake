## 前置知识
python的基础语法 = 变量定义 循环 方法定义 条件判断

## 0. 实现了什么
1. 能获取用户的输出，并发送给模拟大模型的回答并输出


## 1. 创建项目骨架

main.py
创建一个main.py文件，用于运行nanobot的主循环。
1. 获取用户的输入
2. 模拟发送给模型获取回答然后输出
```python
import asyncio

async def main():
    print("nanobot is running...")

    while True:
        user_input = input("User: ")
        if await want_exit(user_input):
            print("nanobot is exiting...")
            return

        res = await agent_loop(user_input)    
        print("Agent:", res)


async def want_exit(user_input: str) -> bool:
    return user_input.strip() == "exit" or user_input.strip() == "/exit" or user_input.strip() == "/quit" or user_input.strip() == "/q" or user_input.strip() == "q"

async def agent_loop(user_input: str) -> str:
    return user_input


if __name__ == "__main__":
    asyncio.run(main())
```
![00-result](./00-result.png)
