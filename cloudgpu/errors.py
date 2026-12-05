class AdapterError(RuntimeError):
    """平台查询或响应解析失败。保留原始原因，供内部处理。"""


def safe_error_text(exc) -> str:
    """返回可安全写入 stderr 的错误文本，不回显平台原文。

    平台返回的 msg 可能包含账号、token 或其它敏感信息。对外
    展示只保留异常类型和固定提示；具体原因仍保留在异常对象里，
    供调用方内部判断。
    """
    return (
        f"{type(exc).__name__}: 查询失败，"
        "请检查网络、登录态或平台响应"
    )


class AuthRequiredError(AdapterError):
    """缺少平台凭据。"""


class AuthFailedError(AdapterError):
    """平台返回鉴权失败。"""


class OrderRejectedError(AdapterError):
    """平台明确拒绝下单，或库存已变化。"""

    def __init__(
        self, message, kind="rejected", code=None, order_id=None
    ):
        super().__init__(message)
        self.kind = kind
        self.code = code
        self.order_id = order_id


class OrderUncertainError(AdapterError):
    """下单请求可能已到达平台，但无法确认结果。"""

    def __init__(self, message, order_id=None):
        super().__init__(message)
        self.order_id = order_id


class TaskRejectedError(AdapterError):
    """平台明确拒绝任务创建或生命周期操作。"""

    def __init__(self, message, code=None):
        super().__init__(message)
        self.code = code


class TaskUncertainError(AdapterError):
    """任务创建请求可能已到达平台，但无法确认结果。"""


class TaskNotFoundError(AdapterError):
    """平台明确表示任务不存在。"""
