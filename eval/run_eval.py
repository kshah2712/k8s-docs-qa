"""Measure retrieval accuracy and refusal behaviour on labeled questions.

    python -m eval.run_eval                    # full run (needs LLM_API_KEY)
    python -m eval.run_eval --retrieval-only   # no LLM calls
    python -m eval.run_eval --questions my_questions.json

Question file: [{"question": "...", "in_scope": true, "expected_urls": ["..."]}]
"""
import argparse
import json
import time
from pathlib import Path

from app.config import Settings
from app.factory import build_answerer
from app.llm import LLMError
from app.scraper import normalize_url


def evaluate(answerer, rows: list[dict], retrieval_only: bool = False, delay: float = 0) -> dict:
    results = []
    for row in rows:
        chunks = answerer.retriever.search(row["question"])
        expected = {normalize_url(u) for u in row.get("expected_urls", [])}
        pages = [c["page_url"] for c in chunks]
        rank = next((n for n, page in enumerate(pages, 1) if page in expected), None)
        result = {"question": row["question"], "in_scope": row["in_scope"], "rank": rank,
                  "top_score": round(max(c["score"] for c in chunks), 3),
                  "expected": sorted(expected), "retrieved": pages}
        if not retrieval_only:
            for attempt in range(3):
                try:
                    reply = answerer.answer(row["question"])
                    result.update(refused=reply["refused"], reason=reply["refusal_reason"],
                                  cited=[s["url"] for s in reply["sources"]])
                    result.pop("error", None)
                    break
                except LLMError as exc:
                    result["error"] = str(exc)
                    if attempt < 2:
                        time.sleep(30)
            time.sleep(delay)
        results.append(result)
        print(".", end="", flush=True)
    print()
    return summarize(results, retrieval_only)


def summarize(results: list[dict], retrieval_only: bool) -> dict:
    inside = [r for r in results if r["in_scope"]]
    outside = [r for r in results if not r["in_scope"]]
    summary = {
        "in_scope": len(inside),
        "out_of_scope": len(outside),
        "hit@1": sum(r["rank"] == 1 for r in inside),
        "hit@k": sum(r["rank"] is not None for r in inside),
        "mrr": round(sum(1 / r["rank"] for r in inside if r["rank"]) / max(len(inside), 1), 3),
    }
    failures = [("retrieval_miss", r) for r in inside if r["rank"] is None]
    if not retrieval_only:
        summary["correctly_refused"] = sum(r.get("refused") is True for r in outside)
        summary["wrongly_refused"] = sum(r.get("refused") is True for r in inside)
        summary["errors"] = sum("error" in r for r in results)
        failures += [("answered_out_of_scope", r) for r in outside if r.get("refused") is False]
        failures += [("refused_in_scope", r) for r in inside if r.get("refused") is True]
        failures += [("error", r) for r in results if "error" in r]
    return {"summary": summary, "failures": failures, "results": results}


def report(outcome: dict, top_k: int) -> None:
    s = outcome["summary"]
    total = s["in_scope"] or 1
    print(f"\nRetrieval (in-scope, page level): hit@1 {s['hit@1']}/{s['in_scope']} ({s['hit@1'] / total:.0%}), "
          f"hit@{top_k} {s['hit@k']}/{s['in_scope']} ({s['hit@k'] / total:.0%}), MRR {s['mrr']}")
    if "correctly_refused" in s:
        print(f"Out-of-scope correctly refused: {s['correctly_refused']}/{s['out_of_scope']}")
        print(f"In-scope wrongly refused:       {s['wrongly_refused']}/{s['in_scope']}")
        print(f"LLM errors:                     {s['errors']}")
    print(f"\nFailures: {len(outcome['failures'])}")
    for kind, r in outcome["failures"]:
        print(f"- [{kind}] {r['question']} (top score {r['top_score']})")
        if kind == "retrieval_miss":
            print(f"    expected: {r['expected']}\n    got:      {r['retrieved']}")
        if kind == "error":
            print(f"    {r['error']}")

    print("\nTop similarity scores, to help tune MIN_SCORE:")
    for label, flag in (("in scope", True), ("out of scope", False)):
        scores = sorted(r["top_score"] for r in outcome["results"] if r["in_scope"] is flag)
        if scores:
            print(f"  {label:13} min {scores[0]}  median {scores[len(scores) // 2]}  max {scores[-1]}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--questions", default=str(Path(__file__).with_name("questions.json")))
    parser.add_argument("--retrieval-only", action="store_true")
    parser.add_argument("--delay", type=float, default=10, help="seconds between LLM calls (free-tier limits)")
    parser.add_argument("--out", default="eval/results.json")
    args = parser.parse_args()

    settings = Settings()
    if not args.retrieval_only and not settings.llm_api_key:
        raise SystemExit("LLM_API_KEY is not set. Set it, or use --retrieval-only.")
    rows = json.loads(Path(args.questions).read_text(encoding="utf-8"))
    outcome = evaluate(build_answerer(settings), rows, args.retrieval_only, args.delay)
    report(outcome, settings.top_k)
    Path(args.out).write_text(json.dumps(outcome, indent=2))
    print(f"\nFull results written to {args.out}")
