## 前置知识
软件开发的面向对象的概念
python的抽象类 类的定义

## 0. 实现了什么
让大模型能够使用工具调用并调用

#### 工具调用是什么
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

