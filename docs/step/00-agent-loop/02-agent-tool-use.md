from nanobot_remake.agent.tools.registry import ToolRegistry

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

#### 最简单的调用的实例

```python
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

toolDefinitions = [
      {
        "type": "function",
        "function": {
          "name": "add_tool",
          "description": "计算两个数字的和",
          "parameters": {
            "type": "object",
            "properties": {
              "number1": {"type": "number"},
              "number2": {"type": "number"},
            },
            "required": ["number1", "number2"],
          },
        },
      },
      {
        "type": "function",
        "function": {
          "name": "compare_tool",
          "description": "比较两个数字大小",
          "parameters": {
            "type": "object",
            "properties": {
              "number1": {"type": "number"},
              "number2": {"type": "number"},
            },
            "required": ["number1", "number2"],
          },
        },
      },
    ]
async def main():
    print("nanobot is running...")
    
    messages = []
    while True:
        user_input = input("User: ")
        messages.append({"role": "user", "content": user_input})
        if await want_exit(user_input):
            print("nanobot is exiting...")
            return
        res = await agent_loop(user_input)    
        print("Agent:", res)

        
async def want_exit(user_input: str) -> bool:
    return user_input.strip() == "exit" or user_input.strip() == "/exit" or user_input.strip() == "/quit" or user_input.strip() == "/q" or user_input.strip() == "q"


async def agent_loop(user_input: str) -> str:
    res = await llm.chat(
        messages=[{"role": "user", "content": user_input}],
        tools=toolDefinitions
    )
    return res.content

if __name__ == "__main__":
    asyncio.run(main())
```

新建agent的tool的模块
新建base.py
```python
"""Base class for agent tools."""

from abc import ABC, abstractmethod
from typing import Any


class Tool(ABC):
    """
    Abstract base class for agent tools.

    Tools are capabilities that the agent can use to interact with
    the environment, such as reading files, executing commands, etc.
    """

    _TYPE_MAP = {
        "string": str,
        "integer": int,
        "number": (int, float),
        "boolean": bool,
        "array": list,
        "object": dict,
    }

    @property
    @abstractmethod
    def name(self) -> str:
        """Tool name used in function calls."""
        pass

    @property
    @abstractmethod
    def description(self) -> str:
        """Description of what the tool does."""
        pass

    @property
    @abstractmethod
    def parameters(self) -> dict[str, Any]:
        """JSON Schema for tool parameters."""
        pass

    @abstractmethod
    async def execute(self, **kwargs: Any) -> str:
        """
        Execute the tool with given parameters.

        Args:
            **kwargs: Tool-specific parameters.

        Returns:
            String result of the tool execution.
        """
        pass

    def cast_params(self, params: dict[str, Any]) -> dict[str, Any]:
        """Apply safe schema-driven casts before validation."""
        schema = self.parameters or {}
        if schema.get("type", "object") != "object":
            return params

        return self._cast_object(params, schema)

    def _cast_object(self, obj: Any, schema: dict[str, Any]) -> dict[str, Any]:
        """Cast an object (dict) according to schema."""
        if not isinstance(obj, dict):
            return obj

        props = schema.get("properties", {})
        result = {}

        for key, value in obj.items():
            if key in props:
                result[key] = self._cast_value(value, props[key])
            else:
                result[key] = value

        return result

    def _cast_value(self, val: Any, schema: dict[str, Any]) -> Any:
        """Cast a single value according to schema."""
        target_type = schema.get("type")

        if target_type == "boolean" and isinstance(val, bool):
            return val
        if target_type == "integer" and isinstance(val, int) and not isinstance(val, bool):
            return val
        if target_type in self._TYPE_MAP and target_type not in ("boolean", "integer", "array", "object"):
            expected = self._TYPE_MAP[target_type]
            if isinstance(val, expected):
                return val

        if target_type == "integer" and isinstance(val, str):
            try:
                return int(val)
            except ValueError:
                return val

        if target_type == "number" and isinstance(val, str):
            try:
                return float(val)
            except ValueError:
                return val

        if target_type == "string":
            return val if val is None else str(val)

        if target_type == "boolean" and isinstance(val, str):
            val_lower = val.lower()
            if val_lower in ("true", "1", "yes"):
                return True
            if val_lower in ("false", "0", "no"):
                return False
            return val

        if target_type == "array" and isinstance(val, list):
            item_schema = schema.get("items")
            return [self._cast_value(item, item_schema) for item in val] if item_schema else val

        if target_type == "object" and isinstance(val, dict):
            return self._cast_object(val, schema)

        return val

    def validate_params(self, params: dict[str, Any]) -> list[str]:
        """Validate tool parameters against JSON schema. Returns error list (empty if valid)."""
        if not isinstance(params, dict):
            return [f"parameters must be an object, got {type(params).__name__}"]
        schema = self.parameters or {}
        if schema.get("type", "object") != "object":
            raise ValueError(f"Schema must be object type, got {schema.get('type')!r}")
        return self._validate(params, {**schema, "type": "object"}, "")

    def _validate(self, val: Any, schema: dict[str, Any], path: str) -> list[str]:
        t, label = schema.get("type"), path or "parameter"
        if t == "integer" and (not isinstance(val, int) or isinstance(val, bool)):
            return [f"{label} should be integer"]
        if t == "number" and (
            not isinstance(val, self._TYPE_MAP[t]) or isinstance(val, bool)
        ):
            return [f"{label} should be number"]
        if t in self._TYPE_MAP and t not in ("integer", "number") and not isinstance(val, self._TYPE_MAP[t]):
            return [f"{label} should be {t}"]

        errors = []
        if "enum" in schema and val not in schema["enum"]:
            errors.append(f"{label} must be one of {schema['enum']}")
        if t in ("integer", "number"):
            if "minimum" in schema and val < schema["minimum"]:
                errors.append(f"{label} must be >= {schema['minimum']}")
            if "maximum" in schema and val > schema["maximum"]:
                errors.append(f"{label} must be <= {schema['maximum']}")
        if t == "string":
            if "minLength" in schema and len(val) < schema["minLength"]:
                errors.append(f"{label} must be at least {schema['minLength']} chars")
            if "maxLength" in schema and len(val) > schema["maxLength"]:
                errors.append(f"{label} must be at most {schema['maxLength']} chars")
        if t == "object":
            props = schema.get("properties", {})
            for k in schema.get("required", []):
                if k not in val:
                    errors.append(f"missing required {path + '.' + k if path else k}")
            for k, v in val.items():
                if k in props:
                    errors.extend(self._validate(v, props[k], path + "." + k if path else k))
        if t == "array" and "items" in schema:
            for i, item in enumerate(val):
                errors.extend(
                    self._validate(item, schema["items"], f"{path}[{i}]" if path else f"[{i}]")
                )
        return errors

    def to_schema(self) -> dict[str, Any]:
        """Convert tool to OpenAI function schema format."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }
```

新建registry.py

```python
from typing import Any

from nanobot_remake.agent.tools.base import Tool

from nanobot_remake.utils import log2

class ToolRegistry:
    """
    Registry for agent tools.

    Allows dynamic registration and execution of tools.
    """

    def __init__(self):
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        """Register a tool."""
        log2(f"Registering tool: {tool.description}")
        self._tools[tool.name] = tool

    def unregister(self, name: str) -> None:
        """Unregister a tool by name."""
        self._tools.pop(name, None)

    def get(self, name: str) -> Tool | None:
        """Get a tool by name."""
        return self._tools.get(name)

    def has(self, name: str) -> bool:
        """Check if a tool is registered."""
        return name in self._tools

    def get_definitions(self) -> list[dict[str, Any]]:
        """Get all tool definitions in OpenAI format."""
        return [tool.to_schema() for tool in self._tools.values()]

    async def execute(self, name: str, params: dict[str, Any]) -> str:
        """Execute a tool by name with given parameters."""
        _HINT = "\n\n[Analyze the error above and try a different approach.]"

        tool = self._tools.get(name)
        if not tool:
            return f"Error: Tool '{name}' not found. Available: {', '.join(self.tool_names)}"

        try:
            # Attempt to cast parameters to match schema types
            params = tool.cast_params(params)
            
            # Validate parameters
            errors = tool.validate_params(params)
            if errors:
                return f"Error: Invalid parameters for tool '{name}': " + "; ".join(errors) + _HINT
            result = await tool.execute(**params)
            if isinstance(result, str) and result.startswith("Error"):
                return result + _HINT
            return result
        except Exception as e:
            return f"Error executing {name}: {str(e)}" + _HINT

    @property
    def tool_names(self) -> list[str]:
        """Get list of registered tool names."""
        return list(self._tools.keys())

    def __len__(self) -> int:
        return len(self._tools)

    def __contains__(self, name: str) -> bool:
        return name in self._tools
```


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
```

#### 参考源码
nanobot/agent/loop.py
nanobot/agent/tools/base.py
nanobot/agent/tools/filesystem.py