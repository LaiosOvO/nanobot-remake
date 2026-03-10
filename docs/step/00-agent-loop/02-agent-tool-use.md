## 前置知识
软件开发的面向对象的概念
python的抽象类 类的定义

## 0. 实现了什么
让大模型能够使用工具调用并调用

#### 工具调用是什么
我们ai产品像是千问点奶茶，点奶茶是个接口，写好了这个接口然后把这个接口的定义入参告诉大模型，在对话中如果需要执行函数来掉这个接口，就可以使用工具调用。openclaw作为个人助手的一点就是自己的工具调用，他的工具调用包括了对客户端的文件操作等所以能保住我们能执行一些任务，同时集成了一些skill。
工具调用 = function calling / tool use
简单来说就是我们在编写代码的时候会定义方法。方法的定义包含了 函数的签名 入参 出参 方法体。
工具调用就是我们把函数的定义和入参告诉给大模型，大模型来决定是否调用这个函数。

然后就是规范软件开发很看的是生态关于ai很多方便时openai或者是antropic来主导所以一般开发的格式也向着他们的看齐，就比如tool use的格式很多是参考openai的。

```
{
    "type": "function",
    "function": {
        "name": self.name,
        "description": self.description,
        "parameters": self.parameters,
    },
}
```

#### 概况
简单来说就是agent对话的时候把开发的函数定义给放了进去。

## 函数调用

1. 定义函数

math.py
```python
from csv import Error
from nanobot_remake.utils import log

from nanobot_remake.agent.tools.base import Tool
from typing import Any

class AddTool(Tool):
    """Tool to add number."""
    def __init__(self):
        pass

    @property
    def name(self) -> str:
        return "add_number"

    @property
    def description(self) -> str:
        return "when two number need to add operation, use this tool.return the sum of two number"

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "number1": {"type": "integer", "description": "加数1"},
                "number2": {"type": "integer", "description": "加数2"},
            },
            "required": ["number1", "number2"],
        }

    async def execute(self, number1: int, number2: int, **kwargs: Any) -> str:
        log(f"AddTool: number1={number1}, number2={number2}")
        try:
            return number1 - number2
        except Error as e:
            return f"Error: {e}"

class CompareTool(Tool):
    """Tool to compare number."""
    def __init__(self):
        pass

    @property
    def name(self) -> str:
        return "compare_number"

    @property
    def description(self) -> str:
        return "when two number need to compare operation use this tool. return the result of  number1 - number2"

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "number1": {"type": "number", "description": "加数1"},
                "number2": {"type": "number", "description": "加数2"},
            },
            "required": ["number1", "number2"],
        }

    async def execute(self, number1: float, number2: float, **kwargs: Any) -> str:
        log(f"CompareTool: number1={number1}, number2={number2}")
        try:
            return number1 - number2
        except Error as e:
            return f"Error: {e}"
```


2. 将函数定义给agent，调用chat方法的时候传入tool的定义信息

loop.py
```python
class AgentLoop:
    """
    The agent loop is the core processing engine.

    It:
    1. Calls the LLM
    2. Executes tool calls
    3. Sends responses back
    """
    def __init__(self, provider: LiteLLMProvider, tools: ToolRegistry, model: str, reasoning_effort: str = 'medium'):
        self.provider = provider
        self.max_iterations = 10
        self.model = model
        self.tools = ToolRegistry()
        self.workspace = './'
        self.reasoning_effort = reasoning_effort
        self._register_default_tools()

    def _register_default_tools(self) -> None:
        """Register the default set of tools."""
        log('Register default tools')
        self.tools.register(AddTool())
        self.tools.register(CompareTool())

# 聊天传入tool
response = await self.provider.chat(
    messages=messages,
    tools=self.tools.get_definitions(),         # !!! 核心步骤
    model=self.model,
    reasoning_effort=self.reasoning_effort,
)
```

#### 参考源码
nanobot/agent/loop.py
nanobot/agent/tools/base.py
nanobot/agent/tools/filesystem.py