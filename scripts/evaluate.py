"""Small, reproducible evaluation harness.

This is deliberately *not* the 170/180/74 benchmark from the reference design.
It runs the 26 retrieval cases and 28 end-to-end cases shipped in ``eval/`` and
reports real numbers for this repository, so the README never has to invent a
metric.
"""

from __future__ import annotations

import asyncio
import json
import os
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

EVAL_DIR = ROOT / ".eval-tmp"
os.environ.setdefault("DATABASE_PATH", str(EVAL_DIR / "eval.db"))
os.environ["LLM_API_KEY"] = ""
os.environ["EMBEDDING_PROVIDER"] = "local"
os.environ["MILVUS_URI"] = ""

from retrograph.config import get_settings  # noqa: E402

get_settings.cache_clear()

from retrograph.seed import seed_if_empty  # noqa: E402
from retrograph.services.chat import ChatService  # noqa: E402


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def normalize(text: str) -> str:
    return (
        str(text)
        .lower()
        .replace(",", "")
        .replace("，", "")
        .replace(" ", "")
        .replace("\n", "")
    )


def evaluate_retrieval(service: ChatService, cases: list[dict]) -> dict:
    hit1 = hit3 = hit5 = 0
    section_hit1 = 0
    reciprocal_ranks: list[float] = []
    details = []
    for case in cases:
        hits = service.retriever.search(case["query"], top_k=5)
        docs = [hit.metadata["doc_id"] for hit in hits]
        sections = [hit.metadata["section"] for hit in hits]
        relevant = set(case["relevant_docs"])
        rank = next((index + 1 for index, doc in enumerate(docs) if doc in relevant), None)
        if rank == 1:
            hit1 += 1
        if rank and rank <= 3:
            hit3 += 1
        if rank and rank <= 5:
            hit5 += 1
        reciprocal_ranks.append(1 / rank if rank else 0.0)
        if sections and sections[0] in set(case.get("relevant_sections", [])):
            section_hit1 += 1
        details.append(
            {
                "query": case["query"],
                "rank": rank,
                "top_doc": docs[0] if docs else None,
                "top_section": sections[0] if sections else None,
            }
        )
    n = max(len(cases), 1)
    return {
        "cases": len(cases),
        "hit@1": round(hit1 / n, 4),
        "hit@3": round(hit3 / n, 4),
        "hit@5": round(hit5 / n, 4),
        "mrr@5": round(sum(reciprocal_ranks) / n, 4),
        "section_hit@1": round(section_hit1 / n, 4),
        "details": details,
    }


async def evaluate_end_to_end(service: ChatService, cases: list[dict]) -> dict:
    passed = 0
    route_correct = 0
    tool_correct = 0
    keyword_passes = 0
    citation_passes = 0
    latencies: list[int] = []
    details = []
    for case in cases:
        started = time.perf_counter()
        result = await service.chat(case["query"], session_id=None, customer_id="u_1001")
        latency = int((time.perf_counter() - started) * 1000)
        latencies.append(latency)
        used_tools = {event.get("tool") for event in result.trace if event.get("tool")}
        route_ok = result.route in case["expected_routes"]
        tools_ok = set(case.get("expected_tools", [])) <= used_tools
        answer_norm = normalize(result.answer)
        missing = [word for word in case.get("must_include", []) if normalize(word) not in answer_norm]
        keywords_ok = not missing
        citation_ok = (not case.get("citation_expected")) or bool(result.citations)
        task_ok = route_ok and tools_ok and keywords_ok and citation_ok
        passed += int(task_ok)
        route_correct += int(route_ok)
        tool_correct += int(tools_ok)
        keyword_passes += int(keywords_ok)
        citation_passes += int(citation_ok)
        details.append(
            {
                "query": case["query"],
                "route": result.route,
                "route_ok": route_ok,
                "used_tools": sorted(used_tools),
                "tools_ok": tools_ok,
                "missing_keywords": missing,
                "citation_ok": citation_ok,
                "task_ok": task_ok,
                "latency_ms": latency,
                "citations": len(result.citations),
            }
        )
    n = max(len(cases), 1)
    sorted_latency = sorted(latencies)
    p95_index = min(len(sorted_latency) - 1, int(len(sorted_latency) * 0.95))
    return {
        "cases": len(cases),
        "task_success": round(passed / n, 4),
        "route_accuracy": round(route_correct / n, 4),
        "tool_accuracy": round(tool_correct / n, 4),
        "keyword_coverage": round(keyword_passes / n, 4),
        "citation_coverage": round(citation_passes / n, 4),
        "latency_p50_ms": int(statistics.median(latencies)) if latencies else 0,
        "latency_p95_ms": sorted_latency[p95_index] if sorted_latency else 0,
        "details": details,
    }


def bar(value: float) -> str:
    filled = int(round(value * 12))
    return "█" * filled + "░" * (12 - filled)


async def main() -> None:
    if EVAL_DIR.exists():
        for path in EVAL_DIR.glob("*"):
            if path.is_file():
                path.unlink()
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    seed_if_empty(force=True)
    service = ChatService()

    retrieval_cases = load_jsonl(ROOT / "eval" / "retrieval_cases.jsonl")
    e2e_cases = load_jsonl(ROOT / "eval" / "end_to_end_cases.jsonl")
    retrieval = evaluate_retrieval(service, retrieval_cases)
    e2e = await evaluate_end_to_end(service, e2e_cases)

    print("\n=== Retrieval (Hybrid dense + BM25 + RRF) ===")
    print(f"cases            : {retrieval['cases']}")
    print(f"Hit@1            : {retrieval['hit@1']:.2%}  {bar(retrieval['hit@1'])}")
    print(f"Hit@3            : {retrieval['hit@3']:.2%}  {bar(retrieval['hit@3'])}")
    print(f"Hit@5            : {retrieval['hit@5']:.2%}  {bar(retrieval['hit@5'])}")
    print(f"MRR@5            : {retrieval['mrr@5']:.2%}  {bar(retrieval['mrr@5'])}")
    print(f"Section Hit@1    : {retrieval['section_hit@1']:.2%}  {bar(retrieval['section_hit@1'])}")

    print("\n=== End-to-end (route + tools + grounded keywords + citations) ===")
    print(f"cases            : {e2e['cases']}")
    print(f"Task success     : {e2e['task_success']:.2%}  {bar(e2e['task_success'])}")
    print(f"Route accuracy   : {e2e['route_accuracy']:.2%}")
    print(f"Tool accuracy    : {e2e['tool_accuracy']:.2%}")
    print(f"Keyword coverage : {e2e['keyword_coverage']:.2%}")
    print(f"Citation cover.  : {e2e['citation_coverage']:.2%}")
    print(f"Latency p50/p95  : {e2e['latency_p50_ms']}ms / {e2e['latency_p95_ms']}ms")

    failures = [item for item in e2e["details"] if not item["task_ok"]]
    if failures:
        print("\nFailures:")
        for item in failures:
            print(
                f"- {item['query']} | route={item['route']} | missing={item['missing_keywords']} "
                f"| tools={item['used_tools']}"
            )

    report = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "mode": get_settings().mode,
        "retrieval": retrieval,
        "end_to_end": e2e,
    }
    out = ROOT / "eval" / "report.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nReport written to {out.relative_to(ROOT)}")


if __name__ == "__main__":
    asyncio.run(main())
