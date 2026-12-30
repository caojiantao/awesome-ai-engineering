"""任务 05：对 RAG 回答、证据位置与弃答做可复跑的基线评测。"""

import argparse
import json
import os
import sys
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path

import httpx

from ai_engineering_phase_03.task_01_retrieval import ingest
from ai_engineering_phase_03.task_02_semantic import LOCAL_MODEL, SemanticIndex, load_local_embedder
from ai_engineering_phase_03.task_03_grounded_answer import GroundedAnswer, answer_question
from ai_engineering_phase_03.task_04_live_rag import generate_response


def evaluate_answers(dataset: Path, ask: Callable[[str], GroundedAnswer]) -> dict[str, object]:
    """用关键词和标注的证据行做确定性检查，不把它当成忠实度判分。"""
    data = json.loads(dataset.read_text(encoding="utf-8"))
    if not data["cases"]:
        raise ValueError("dataset must contain at least one case")
    rows: list[dict[str, object]] = []
    for case in data["cases"]:
        terms = case["required_terms"]
        sources = {(doc, line) for doc, line in case["required_sources"]}
        if bool(terms) != bool(sources):
            raise ValueError(f"inconsistent answer annotations: {case['id']}")
        row: dict[str, object] = {"id": case["id"], "expects_abstention": not terms}
        # 调用失败与主动弃答分开统计，不能把服务故障算作正确拒答。
        try:
            result = ask(case["question"])
        except (httpx.HTTPError, ValueError) as exc:
            row.update(status="error", error_type=type(exc).__name__)
        else:
            cited = {(chunk.document_id, chunk.line) for chunk in result.sources}
            if terms:
                missing = [term for term in terms if term not in (result.answer or "")]
                passed = result.answer is not None and not missing and sources <= cited
                row.update(missing_terms=missing, missing_sources=sorted(sources - cited))
            else:
                passed = result.answer is None and not result.sources
            row.update(status="pass" if passed else "fail", **asdict(result))
        rows.append(row)
    passed_count = sum(row["status"] == "pass" for row in rows)
    return {
        "dataset_version": data["version"],
        "total": len(rows),
        "passed": passed_count,
        "errors": sum(row["status"] == "error" for row in rows),
        "pass_rate": passed_count / len(rows),
        "cases": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="评测真实 RAG 回答与弃答")
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--k", type=int, default=3)
    args = parser.parse_args()
    base_url = os.getenv("LLM_BASE_URL", "").strip()
    api_key = os.getenv("LLM_API_KEY", "").strip()
    model = os.getenv("LLM_MODEL", "").strip()
    if not (base_url and api_key and model) or not all(33 <= ord(c) <= 126 for c in api_key):
        parser.error("请检查 LLM_BASE_URL、LLM_API_KEY 和 LLM_MODEL")
    if args.k < 1:
        parser.error("--k 必须大于 0")

    print("加载本地模型和文档索引…", file=sys.stderr, flush=True)
    embed, embed_query = load_local_embedder()
    # 整轮评测复用同一索引，只向量化一次语料，每道题单独检索和生成。
    index = SemanticIndex.build(ingest(args.corpus), embed, embed_query=embed_query)

    def generate(prompt: str) -> str:
        return generate_response(prompt, base_url=base_url, api_key=api_key, model=model)

    def ask(question: str) -> GroundedAnswer:
        print(f"评测：{question}", file=sys.stderr, flush=True)
        return answer_question(question, search=index.search, generate=generate, k=args.k)

    result = evaluate_answers(args.dataset, ask)
    result.update(model=model, embedding_model=LOCAL_MODEL, k=args.k)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
