"""Phase 02 各能力共享的领域模型与异常。"""

from dataclasses import dataclass

from pydantic import BaseModel


class LLMError(Exception):
    """所有 LLM 客户端错误的基类。"""


class LLMHTTPError(LLMError):
    """服务端返回非成功 HTTP 状态。"""

    def __init__(self, status_code: int, message: str) -> None:
        super().__init__(f"LLM request failed with HTTP {status_code}: {message}")
        self.status_code = status_code
        self.message = message


class LLMResponseError(LLMError):
    """HTTP 成功，但响应结构不满足客户端契约。"""


class LLMRefusalError(LLMError):
    """模型基于安全策略明确拒绝请求。"""


class LLMIncompleteError(LLMError):
    """模型响应未完整生成。"""


@dataclass(frozen=True, slots=True)
class TokenUsage:
    """一次请求消耗的 token 数量。"""

    input_tokens: int
    output_tokens: int
    total_tokens: int


@dataclass(frozen=True, slots=True)
class TextResponse:
    """业务层使用的文本响应，不暴露供应商完整 JSON。"""

    response_id: str
    model: str
    text: str
    usage: TokenUsage


@dataclass(frozen=True, slots=True)
class StructuredResponse[T: BaseModel]:
    """经过 Pydantic 校验的结构化响应及调用元数据。"""

    response_id: str
    model: str
    data: T
    usage: TokenUsage
