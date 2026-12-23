"""任务 06：Prompt 版本、生成参数与单次调用指标。"""

import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from decimal import Decimal
from string import Formatter
from typing import Any

from ai_engineering_phase_02.models import TextResponse, TokenUsage
from ai_engineering_phase_02.task_01_text_generation import parse_text_response
from ai_engineering_phase_02.transport import ResponsesTransport

Clock = Callable[[], float]


@dataclass(frozen=True, slots=True)
class PromptTemplate:
    """带稳定名称和版本的 Prompt 模板，保证实验结果可以追溯。"""

    name: str
    version: str
    template: str

    def __post_init__(self) -> None:
        if not self.name.strip() or not self.version.strip() or not self.template.strip():
            raise ValueError("prompt name, version and template must not be empty")

    def render(self, variables: Mapping[str, object]) -> str:
        """严格渲染模板，变量缺失或多余都视为配置错误。"""

        expected = {
            field_name
            for _, field_name, _, _ in Formatter().parse(self.template)
            if field_name is not None
        }
        actual = set(variables)
        if expected != actual:
            missing = sorted(expected - actual)
            unexpected = sorted(actual - expected)
            raise ValueError(
                f"prompt variables mismatch: missing={missing}, unexpected={unexpected}"
            )
        return self.template.format_map(variables)


@dataclass(frozen=True, slots=True)
class GenerationConfig:
    """影响生成结果、延迟和成本的显式参数。"""

    temperature: float = 0.0
    max_output_tokens: int = 512
    top_p: float | None = None

    def __post_init__(self) -> None:
        if not 0 <= self.temperature <= 2:
            raise ValueError("temperature must be between 0 and 2")
        if self.max_output_tokens < 1:
            raise ValueError("max_output_tokens must be positive")
        if self.top_p is not None and not 0 < self.top_p <= 1:
            raise ValueError("top_p must be greater than 0 and at most 1")

    def as_api_fields(self) -> dict[str, int | float]:
        fields: dict[str, int | float] = {
            "temperature": self.temperature,
            "max_output_tokens": self.max_output_tokens,
        }
        if self.top_p is not None:
            fields["top_p"] = self.top_p
        return fields


@dataclass(frozen=True, slots=True)
class ModelPricing:
    """每百万 token 的输入、输出价格；币种由调用方统一约定。"""

    input_per_million: Decimal
    output_per_million: Decimal

    def __post_init__(self) -> None:
        if self.input_per_million < 0 or self.output_per_million < 0:
            raise ValueError("token prices must not be negative")

    def estimate(self, usage: TokenUsage) -> Decimal:
        """根据服务端 usage 估算成本，Decimal 避免货币计算的二进制浮点误差。"""

        million = Decimal(1_000_000)
        input_cost = Decimal(usage.input_tokens) * self.input_per_million / million
        output_cost = Decimal(usage.output_tokens) * self.output_per_million / million
        return input_cost + output_cost


@dataclass(frozen=True, slots=True)
class InvocationMetrics:
    """一次模型调用的可回归元数据。"""

    prompt_name: str
    prompt_version: str
    model: str
    latency_ms: float
    usage: TokenUsage
    estimated_cost: Decimal


@dataclass(frozen=True, slots=True)
class MeasuredTextResponse:
    """将业务响应与测量结果绑定，避免指标和请求错配。"""

    response: TextResponse
    metrics: InvocationMetrics


class MeasuredTextGenerationClient:
    """发送版本化 Prompt，并记录参数、延迟、token 与估算成本。"""

    def __init__(
        self,
        transport: ResponsesTransport,
        pricing: ModelPricing,
        *,
        clock: Clock = time.perf_counter,
    ) -> None:
        self._transport = transport
        self._pricing = pricing
        self._clock = clock

    async def generate(
        self,
        prompt: PromptTemplate,
        variables: Mapping[str, object],
        config: GenerationConfig,
    ) -> MeasuredTextResponse:
        rendered_prompt = prompt.render(variables)
        request: dict[str, Any] = {
            "model": self._transport.model,
            "input": rendered_prompt,
            **config.as_api_fields(),
        }

        # perf_counter 是单调时钟，只测量耗时，不受系统时间校准或时区变化影响。
        started_at = self._clock()
        payload = await self._transport.post_json(request)
        elapsed_ms = (self._clock() - started_at) * 1000

        response = parse_text_response(payload)
        metrics = InvocationMetrics(
            prompt_name=prompt.name,
            prompt_version=prompt.version,
            model=response.model,
            latency_ms=elapsed_ms,
            usage=response.usage,
            estimated_cost=self._pricing.estimate(response.usage),
        )
        return MeasuredTextResponse(response, metrics)
