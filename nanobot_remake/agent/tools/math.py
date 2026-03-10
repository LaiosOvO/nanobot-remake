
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


