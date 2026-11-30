"""Measure retrieval and answer quality on the hand-checked golden set.

    uv run python eval/run_eval.py                    # retrieval ablation, dev split
    uv run python eval/run_eval.py --split test       # numbers you quote (never tuned on)
    uv run python eval/run_eval.py --tune             # pick RRF weight + refusal threshold on dev
    uv run python eval/run_eval.py --answers          # also generate and check full answers
    uv run python eval/run_eval.py --gate             # exit 1 if below eval/baseline.json

Metrics (in-scope questions only):
  hit@5  share of questions with a correct section in the top 5
  MRR    mean of 1/rank of the first correct section (1.0 = always first)
Refusal: does the reranker's best score separate in-scope from out-of-scope?
"""

import argparse
import json
import logging
import statistics
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

from bns_rag.config import settings
from bns_rag.search.retrieve import search

HERE = Path(__file__).parent
MODES = ["vector", "keyword", "hybrid", "hybrid+rerank"]


def load(split: str) -> list[dict]:
    rows = [json.loads(line) for line in open(HERE / "golden_set.jsonl")]
    return [r for r in rows if split == "all" or r["split"] == split]


def rank_of_first_hit(refs: list[str], expected: list[str]) -> int | None:
    for i, ref in enumerate(refs, start=1):
        if ref in expected:
            return i
    return None


def retrieval(rows: list[dict], mode: str) -> dict:
    ranks, scores = [], []
    for r in rows:
        res = search(r["question"], mode=mode)
        refs = list(dict.fromkeys(h.ref for h in res.hits))[:5]
        if r["expected"]:
            ranks.append(rank_of_first_hit(refs, r["expected"]))
        scores.append((bool(r["expected"]), res.direct, res.best_score))
    n = len(ranks)
    return {
        "mode": mode,
        "questions": n,
        "hit@5": sum(x is not None for x in ranks) / n,
        "mrr": sum(1 / x for x in ranks if x) / n,
        "misses": [
            r["question"]
            for r, x in zip([r for r in rows if r["expected"]], ranks, strict=True)
            if x is None
        ],
        "_scores": scores,
    }


def refusal_accuracy(scores, threshold: float) -> dict:
    """A question is refused when nothing was named directly and best < threshold."""
    tp = fp = fn = tn = 0
    for in_scope, direct, best in scores:
        refused = not direct and best is not None and best < threshold
        if in_scope:
            fn += refused
            tp += not refused
        else:
            tn += refused
            fp += not refused
    return {
        "threshold": threshold,
        "in_scope_answered": f"{tp}/{tp + fn}",
        "out_of_scope_refused": f"{tn}/{tn + fp}",
        "accuracy": (tp + tn) / (tp + tn + fp + fn),
    }


def tune(rows: list[dict]) -> None:
    print("\nRRF k x keyword weight (hybrid, no reranker), dev split:")
    v = retrieval(rows, "vector")
    print(f"  vector only           hit@5 {v['hit@5']:.3f}  MRR {v['mrr']:.3f}")
    best = None
    for k in [5, 10, 20, 60]:
        for w in [0.25, 0.5, 1.0]:
            settings.rrf_k, settings.rrf_weight_keyword = k, w
            m = retrieval(rows, "hybrid")
            print(f"  k {k:<3} weight {w:<5}  hit@5 {m['hit@5']:.3f}  MRR {m['mrr']:.3f}")
            key = (m["hit@5"], m["mrr"])
            best = max(best or (key, k, w), (key, k, w))
    print(f"  -> best k {best[1]}, keyword weight {best[2]}")
    settings.rrf_k, settings.rrf_weight_keyword = best[1], best[2]

    scores = retrieval(rows, "hybrid+rerank")["_scores"]
    ins = sorted(s for i, d, s in scores if i and not d and s is not None)
    outs = sorted(s for i, d, s in scores if not i and s is not None)
    print(
        f"\nReranker best score: in-scope min {ins[0]:.2f} (p5 {ins[len(ins) // 20]:.2f}); "
        f"out-of-scope max {outs[-1]:.2f}"
    )
    cands = [round(x * 0.25, 2) for x in range(-24, 5)]
    pick = max(
        cands,
        key=lambda t: (refusal_accuracy(scores, t)["accuracy"], -abs(t - (ins[0] + outs[-1]) / 2)),
    )
    print(f"  -> best threshold {pick}: {refusal_accuracy(scores, pick)}")


def answers(rows: list[dict]) -> dict:
    from bns_rag.answer.generate import answer

    out = {
        "cites_correct": 0,
        "in_scope": 0,
        "refused_correctly": 0,
        "out_of_scope": 0,
        "bad_citations": 0,
        "latency_s": [],
    }
    for r in rows:
        t = time.perf_counter()
        a = answer(r["question"], use_cache=False)
        out["latency_s"].append(time.perf_counter() - t)
        out["bad_citations"] += len(a.bad_citations)
        if r["expected"]:
            out["in_scope"] += 1
            out["cites_correct"] += a.found and any(c in r["expected"] for c in a.cited)
            if not (a.found and any(c in r["expected"] for c in a.cited)):
                print(f"  MISS  {r['question']}  -> {a.cited or 'refused'}")
        else:
            out["out_of_scope"] += 1
            out["refused_correctly"] += not a.found
            if a.found:
                print(f"  ANSWERED OUT-OF-SCOPE  {r['question']}  -> {a.cited}")
    lat = sorted(out.pop("latency_s"))
    out["latency_p50_s"] = round(statistics.median(lat), 2)
    out["latency_p95_s"] = round(lat[int(len(lat) * 0.95) - 1], 2)
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--split", choices=["dev", "test", "all"], default="dev")
    p.add_argument("--tune", action="store_true")
    p.add_argument("--answers", action="store_true")
    p.add_argument("--gate", action="store_true")
    args = p.parse_args()
    logging.basicConfig(level=logging.WARNING)

    rows = load("dev" if args.tune else args.split)
    if args.tune:
        tune(rows)
        return

    results = [retrieval(rows, m) for m in MODES]
    rerank = results[-1]
    refusal = refusal_accuracy(rerank.pop("_scores"), settings.refuse_below)
    for r in results:
        r.pop("_scores", None)

    print(
        f"\n{args.split} split: {results[0]['questions']} in-scope questions, "
        f"{sum(not r['expected'] for r in rows)} out of scope\n"
    )
    print("| Search | hit@5 | MRR |\n|---|---|---|")
    for r in results:
        print(f"| {r['mode']} | {r['hit@5']:.1%} | {r['mrr']:.3f} |")
    print(f"\nRefusal at threshold {settings.refuse_below}: {refusal}")
    if rerank["misses"]:
        print("hybrid+rerank misses:", *rerank["misses"], sep="\n  ")

    report = {
        "split": args.split,
        "at": datetime.now(UTC).isoformat(timespec="seconds"),
        "models": {
            "embed": settings.embed_model,
            "rerank": settings.rerank_model,
            "llm": settings.llm_model,
        },
        "retrieval": results,
        "refusal": refusal,
    }
    if args.answers:
        print("\nGenerating answers...")
        report["answers"] = answers(rows)
        print(report["answers"])

    (HERE / "results").mkdir(exist_ok=True)
    out = HERE / "results" / f"{args.split}-{datetime.now():%Y%m%d-%H%M%S}.json"
    out.write_text(json.dumps(report, indent=2))
    print(f"\nsaved {out.relative_to(HERE.parent)}")

    if args.gate:
        base = json.loads((HERE / "baseline.json").read_text())
        fails = [
            f"hit@5 {rerank['hit@5']:.3f} < {base['hit@5']}"
            for _ in [0]
            if rerank["hit@5"] < base["hit@5"]
        ]
        fails += [
            f"MRR {rerank['mrr']:.3f} < {base['mrr']}" for _ in [0] if rerank["mrr"] < base["mrr"]
        ]
        if fails:
            sys.exit("EVAL GATE FAILED: " + "; ".join(fails))
        print("eval gate passed")


if __name__ == "__main__":
    main()
