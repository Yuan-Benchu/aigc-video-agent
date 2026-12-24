"""连接 LibTV 会遇到的几种情况。调用的人靠它们分清：要不要请用户重连，能不能再来一次。"""


class NotConnected(Exception):
    """没有能用的授权：没连过、被收回了，或者续不上了。要人在页面上点一次「连接 LibTV」。"""


class LoginFailed(Exception):
    """这一次授权没办成。说明是给人看的，页面原样显示。"""


class ToolFailed(Exception):
    """LibTV 明确说没做成。说明里原样带着它的错误码，retryable 表示等一会儿再试有没有意义。"""

    def __init__(self, message: str, retryable: bool = False) -> None:
        super().__init__(message)
        self.retryable = retryable


class NotSent(ToolFailed):
    """还没调到工具就没成：连不上、握手没成、令牌没续上或者它不认。工具肯定没跑，放心再来。"""

    def __init__(self, message: str) -> None:
        super().__init__(message, retryable=True)


class CallUncertain(Exception):
    """发出去了，没等到回音，LibTV 可能已经在做了。

    生成类的调用绝不能自动重发：重发可能生成两次、扣两次积分。
    """
