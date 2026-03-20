from nanobot_remake.bus.queue import MessageBus
from nanobot_remake.bus.events import InboundMessage
from nanobot_remake.bus.events import OutboundMessage

import time
import threading

class MockChannel:
    def __init__(self, bus: MessageBus, channel_name: str = "mock"):
        self.bus = bus  # 持有总线实例
        self.channel_name = channel_name  # 渠道名称
        self.is_running = False  # 运行状态

    # 模拟：用户发送消息（外部触发 → Channel）
    async def user_send_message(self, sender_id: str, chat_id: str, content: str):
        print(f"\n[MockChannel] 收到用户消息: {content} (sender: {sender_id})")
        # 1. 封装为入站事件
        inbound_event = InboundMessage(
            channel=self.channel_name,
            sender_id=sender_id,
            chat_id=chat_id,
            content=content
        )
        # 2. 发布到消息总线
        await self.bus.publish_inbound(inbound_event)


    # 核心消费逻辑（单独抽出来，给线程调用）
    async def _consume_outbound_loop(self):
        """后台消费出站事件的循环（线程执行体）"""
        print(f"[MockChannel] 渠道 {self.channel_name} 消费线程已启动")
        while self.is_running:
            # 从总线拉取当前渠道的出站事件
            outbound_event = await self.bus.consume_outbound()
            
            if outbound_event:
                # 模拟：向用户发送回复
                print(f"[MockChannel] 向用户发送回复: {outbound_event.content} (chat_id: {outbound_event.chat_id})")
            time.sleep(0.1)
        print(f"[MockChannel] 渠道 {self.channel_name} 消费线程已停止")

    # 启动Channel：创建并启动独立线程
    def start(self):
        import asyncio
        if self.is_running:
            print(f"[MockChannel] 渠道 {self.channel_name} 已在运行中")
            return
        
        self.is_running = True
        # 创建线程，执行 _consume_outbound_loop 方法
        asyncio.create_task(self._consume_outbound_loop())

        print(f"[MockChannel] 渠道 {self.channel_name} 已启动")

    # 停止Channel：安全终止线程
    def stop(self):
        if not self.is_running:
            return
        
        self.is_running = False
        # 等待线程结束（最多等1秒，防止卡死）
        if self.thread and self.thread.is_alive():
            self.thread.join(timeout=1.0)
        print(f"[MockChannel] 渠道 {self.channel_name} 已停止")

