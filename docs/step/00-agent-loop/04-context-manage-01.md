## 前置知识
agent 
tool use

## 0. 实现了什么
上下文的管理 = 能动态的管理加载的prompt和history对话，history对话通过loop的数组来保存，

#### 上下文是什么
有了tool use之后很多开发者都能写给agent使用的工具代码，那么现在mcp就是对于tool use的统一的定义。有了统一的规范你们大家写的工具就能迁移了agent的能力就是安装包一样变成可装载的了，就是类似动态的新增一个tool use的代码用来存放用户的消息和模型的回复

#### 概况

简单还说就是
1. 加了个全局的消息记录器现在会一起传到llm的对话的数组里。每次history只记录用户的提问和模型的回答
2. 每次提问会走context的build message 进行上下文注入，注入相关的提示词人格记忆等md文件。


#### 使用context并记录history
1. loop加个history数组，然后新增chat方法，chat使用context每次用户消息过来先注入提示词一次然后给大模型调用。调用完获得结果后存入history数组。

```python

```
