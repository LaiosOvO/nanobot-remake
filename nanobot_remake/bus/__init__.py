"""Chat channels module with plugin architecture."""

from nanobot_remake.channels.base import BaseChannel
from nanobot_remake.channels.manager import ChannelManager

__all__ = ["BaseChannel", "ChannelManager"]
