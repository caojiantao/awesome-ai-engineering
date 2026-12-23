"""任务 09：使用真实 OpenAI-compatible 服务运行 Evaluation。"""

import argparse
import asyncio
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path

import httpx

from ai_engineering_phase_02.task_06_prompt_metrics import (
    GenerationConfig,
    MeasuredTextGenerationClient,
    MeasuredTextResponse,
    ModelPricing,
    PromptTemplate,
)
from ai_engineering_phase_02.task_07_evaluation import (
    EvaluationCase,
    EvaluationReport,
    evaluate,
    load_golden_dataset,
    write_report,
)
from ai_engineering_phase_02.transport import ResponsesTransport


@dataclass(frozen=True, slots=True)
class LiveEvaluationConfig:
    """真实服务配置；API key 只保存在内存中，不能写入评估报告。"""

    api_key: str
    base_url: str
    model: str
    input_price_per_million: Decimal
    output_price_per_million: Decimal

    @classmethod
    def from_environment(cls, environment: Mapping[str, str]) -> "LiveEvaluationConfig":
        """从显式环境映射读取配置，便于测试且避免代码绑定单一供应商。"""

        required = ("LLM_API_KEY", "LLM_BASE_URL", "LLM_MODEL")
        missing = [name for name in required if not environment.get(name, "").strip()]
        if missing:
            raise ValueError(f"missing environment variables: {', '.join(missing)}")

        input_price = _read_price(environment, "LLM_INPUT_PRICE_PER_MILLION")
        output_price = _read_price(environment, "LLM_OUTPUT_PRICE_PER_MILLION")
        return cls(
            api_key=environment["LLM_API_KEY"],
            base_url=environment["LLM_BASE_URL"],
            model=environment["LLM_MODEL"],
            input_price_per_million=input_price,
            output_price_per_million=output_price,
        )


async def run_live_evaluation(
    config: LiveEvaluationConfig,
    dataset_path: Path,
    report_path: Path,
    *,
    http_transport: httpx.AsyncBaseTransport | None = None,
) -> EvaluationReport:
    """运行真实评估并写报告；注入 transport 仅用于协议级自动化测试。"""

    dataset = load_golden_dataset(dataset_path)
    prompt = PromptTemplate(
        name="sentiment-classification",
        version="v1",
        template=(
            "判断下面文本的情感。只能输出 positive、negative 或 neutral，"
            "不要输出解释。\n文本：{text}"
        ),
    )
    generation = GenerationConfig(temperature=0, max_output_tokens=16)
    pricing = ModelPricing(
        config.input_price_per_million,
        config.output_price_per_million,
    )

    async with ResponsesTransport(
        api_key=config.api_key,
        base_url=config.base_url,
        model=config.model,
        transport=http_transport,
    ) as transport:
        client = MeasuredTextGenerationClient(transport, pricing)

        async def execute(case: EvaluationCase) -> MeasuredTextResponse:
            # case ID 与 expected 不发送给模型，避免评估答案泄漏到 Prompt。
            return await client.generate(prompt, {"text": case.input}, generation)

        report = await evaluate(dataset, execute)

    # 仅在全部请求结束后落盘，避免产生看起来完整但实际中途终止的报告。
    report_path.parent.mkdir(parents=True, exist_ok=True)
    write_report(report, report_path)
    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="运行 Phase 02 真实模型 Evaluation")
    parser.add_argument("--dataset", type=Path, required=True, help="golden dataset JSON")
    parser.add_argument("--report", type=Path, required=True, help="评估报告输出路径")
    args = parser.parse_args(argv)

    config = LiveEvaluationConfig.from_environment(os.environ)
    report = asyncio.run(run_live_evaluation(config, args.dataset, args.report))
    print(
        f"evaluation completed: accuracy={report.exact_match_rate:.2%}, "
        f"cases={report.total_cases}, report={args.report}"
    )
    return 0


def _read_price(environment: Mapping[str, str], name: str) -> Decimal:
    raw_value = environment.get(name, "")
    if not raw_value.strip():
        raise ValueError(f"missing environment variables: {name}")
    try:
        value = Decimal(raw_value)
    except InvalidOperation as exc:
        raise ValueError(f"{name} must be a decimal number") from exc
    if value < 0:
        raise ValueError(f"{name} must not be negative")
    return value


if __name__ == "__main__":
    raise SystemExit(main())
