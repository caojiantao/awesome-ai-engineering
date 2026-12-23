"""任务 08：使用 LangChain LCEL 编排已有 Structured Output 能力。"""

from collections.abc import Mapping, Sequence
from typing import Any

from langchain_core.prompt_values import PromptValue
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import Runnable, RunnableConfig, RunnableLambda
from pydantic import BaseModel

from ai_engineering_phase_02.models import StructuredResponse
from ai_engineering_phase_02.task_03_structured_output import StructuredOutputClient


class LangChainStructuredOutputChain[T: BaseModel]:
    """用 LCEL 组合 Prompt 与已手写的 Structured Output 客户端。"""

    def __init__(
        self,
        client: StructuredOutputClient,
        *,
        template: str,
        schema_name: str,
        response_model: type[T],
    ) -> None:
        if not schema_name.strip():
            raise ValueError("schema_name must not be empty")

        prompt = PromptTemplate.from_template(template)
        self._input_variables = frozenset(prompt.input_variables)
        self._client = client
        self._schema_name = schema_name
        self._response_model = response_model

        # LCEL 的 | 表示串联 Runnable：前一步输出会成为后一步输入。
        # HTTP 协议和 Pydantic 校验仍由手写客户端负责，框架只承担编排职责。
        model_step: Runnable[PromptValue, StructuredResponse[T]] = RunnableLambda(
            self._invoke_model
        )
        self._chain: Runnable[dict[str, Any], StructuredResponse[T]] = prompt | model_step

    async def ainvoke(
        self,
        variables: Mapping[str, object],
        *,
        config: RunnableConfig | None = None,
    ) -> StructuredResponse[T]:
        """异步执行单条输入，并将 tracing 配置原样交给 LangChain。"""

        self._validate_variables(variables)
        return await self._chain.ainvoke(dict(variables), config=config)

    async def abatch(
        self,
        inputs: Sequence[Mapping[str, object]],
        *,
        max_concurrency: int = 4,
    ) -> list[StructuredResponse[T]]:
        """使用 LangChain 的批处理能力，并显式限制并发，避免压垮模型服务。"""

        if max_concurrency < 1:
            raise ValueError("max_concurrency must be at least 1")
        for variables in inputs:
            self._validate_variables(variables)

        # max_concurrency 属于执行配置，不混入业务输入或模型请求 payload。
        config = RunnableConfig(max_concurrency=max_concurrency)
        return await self._chain.abatch([dict(item) for item in inputs], config=config)

    async def _invoke_model(self, prompt: PromptValue) -> StructuredResponse[T]:
        """LCEL 适配边界：把 PromptValue 转回原生客户端所需的纯文本。"""

        return await self._client.generate(
            prompt.to_string(),
            schema_name=self._schema_name,
            response_model=self._response_model,
        )

    def _validate_variables(self, variables: Mapping[str, object]) -> None:
        actual = set(variables)
        if actual != self._input_variables:
            missing = sorted(self._input_variables - actual)
            unexpected = sorted(actual - self._input_variables)
            raise ValueError(
                f"prompt variables mismatch: missing={missing}, unexpected={unexpected}"
            )
