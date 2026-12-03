class AdapterError(RuntimeError):
    """平台查询或响应解析失败。保留原始原因，供 CLI 输出。"""


class AuthRequiredError(AdapterError):
    """缺少平台凭据。"""


class AuthFailedError(AdapterError):
    """平台返回鉴权失败。"""
