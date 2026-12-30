"""任务 04：本地向量检索与真实生成服务的命令行入口。"""

import argparse
import json
import os
import sys
from dataclasses import asdict
from pathlib import Path

import httpx

from ai_engineering_phase_03.task_01_retrieval import ingest
from ai_engineering_phase_03.task_02_semantic import SemanticIndex, load_local_embedder
from ai_engineering_phase_03.task_03_grounded_answer import answer_question


def generate_response(
    prompt: str,
    *,
    base_url: str,
    api_key: str,
    model: str,
    http_transport: httpx.BaseTransport | None = None,
) -> str:
    """发送单次同步 Responses 请求，不依赖其他学习阶段。"""
    # 问答只需要非流式文本；保留兼容端点的 /v1 等路径前缀。
    with httpx.Client(
        base_url=base_url.rstrip("/") + "/",
        headers={"Authorization": f"Bearer {api_key}"},
        timeout=30.0,
        transport=http_transport,
    ) as client:
        response = client.post("responses", json={"model": model, "input": prompt})
        response.raise_for_status()
        payload = response.json()

    # HTTP 成功不代表有可用答案，截断和服务端拒答不能冒充 RAG 弃答。
    if not isinstance(payload, dict):
        raise ValueError("expected a Responses JSON object")
    if payload.get("status", "completed") != "completed":
        raise ValueError("response status is not completed")
    output = payload.get("output")
    if not isinstance(output, list):
        raise ValueError("expected a Responses output list")
    parts: list[str] = []
    for item in output:
        if not isinstance(item, dict) or item.get("type") != "message":
            continue
        content = item.get("content")
        if not isinstance(content, list):
            raise ValueError("expected message content list")
        for part in content:
            if not isinstance(part, dict):
                raise ValueError("expected a message content object")
            if part.get("type") == "refusal":
                raise ValueError("model refused the request")
            if part.get("type") == "output_text":
                text = part.get("text")
                if not isinstance(text, str):
                    raise ValueError("expected string output text")
                parts.append(text)
    result = "".join(parts)
    if not result.strip():
        raise ValueError("response did not contain text")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="本地检索 + 真实生成的 RAG 问答")
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--question", required=True)
    parser.add_argument("--k", type=int, default=3)
    args = parser.parse_args()
    base_url = os.getenv("LLM_BASE_URL", "").strip()
    api_key = os.getenv("LLM_API_KEY", "").strip()
    model = os.getenv("LLM_MODEL", "").strip()
    if not (base_url and api_key and model):
        parser.error("请配置 LLM_BASE_URL、LLM_API_KEY 和 LLM_MODEL")
    if not all(33 <= ord(char) <= 126 for char in api_key):
        parser.error("LLM_API_KEY 含空格或非 ASCII 字符，请重新输入密钥")
    if not args.question.strip() or args.k < 1:
        parser.error("问题不能为空，且 --k 必须大于 0")

    def generate(prompt: str) -> str:
        # 只有检索层交回候选证据时，任务 03 才会调用这里。
        print("正在请求生成模型…", file=sys.stderr, flush=True)
        return generate_response(prompt, base_url=base_url, api_key=api_key, model=model)

    try:
        chunks = ingest(args.corpus)
        print(f"加载本地模型并为 {len(chunks)} 个片段建索引…", file=sys.stderr, flush=True)
        embed, embed_query = load_local_embedder()
        index = SemanticIndex.build(chunks, embed, embed_query=embed_query)
        result = answer_question(args.question, search=index.search, generate=generate, k=args.k)
    except ModuleNotFoundError as exc:
        if exc.name != "sentence_transformers":
            raise
        parser.exit(1, "请先安装本地推理依赖：python -m pip install -e '.[local]'\n")
    except httpx.HTTPError as exc:
        parser.exit(1, f"生成请求失败：{type(exc).__name__}\n")
    except (OSError, ValueError) as exc:
        parser.exit(1, f"RAG 运行失败：{exc}\n")
    print(json.dumps(asdict(result), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
