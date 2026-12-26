"""Run from app: python -m api.evals.ablation bm25 --retrieval-only"""
import argparse
import asyncio
import json
import math
import os
from pathlib import Path
from statistics import mean
from time import perf_counter
from urllib.request import Request, urlopen

from .catalog_cases import COLLECTION, DATA

MODES = ["dense", "bm25", "hybrid", "rerank", "agent"]
os.environ.setdefault("QDRANT_URL", "http://127.0.0.1:6333")
os.environ.setdefault("OMNI_BASE_URL", "http://127.0.0.1:20128/v1/")


def metrics(ids, refs):
    top = list(dict.fromkeys(ids))[:5]
    if not refs:
        return {"negative_any_hit": int(bool(top))}
    ranks = [i for i, k in enumerate(top, 1) if k in refs]
    dcg = sum(1/math.log2(i+1) for i in ranks)
    ideal = sum(1/math.log2(i+1) for i in range(1, min(5, len(refs))+1))
    return {"precision5": len(ranks)/5, "recall5": len(ranks)/len(refs),
            "mrr5": 1/ranks[0] if ranks else 0, "ndcg5": dcg/ideal,
            "hit5": int(bool(ranks))}


def bm25(q):
    # Direct Qdrant endpoint also runs without any external model credentials.
    url = os.environ["QDRANT_URL"] + "/collections/" + COLLECTION + "/points/query"
    body = {"query": {"text": q, "model": "qdrant/bm25"}, "using": "bm25",
            "limit": 5, "with_payload": ["parent_asin", "description", "average_rating"]}
    req = Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urlopen(req, timeout=30) as resp:
        docs = [x["payload"] for x in json.load(resp)["result"]["points"]]
    return {"retrived_context_ids": [d["parent_asin"] for d in docs],
            "retrived_context": [d["description"] for d in docs],
            "retrived_context_ratings": [d.get("average_rating") for d in docs]}


def evaluate(case, mode, retrieval_only):
    q = case["inputs"]["question"]
    refs = set(case["outputs"]["reference_context_ids"])
    row = {"question": q, "mode": mode, "kind": case["metadata"]["kind"]}
    start = perf_counter()
    if mode == "agent":
        from agents.graph import run_agent
        state = run_agent(q)
        ids = state.get("reranked_context_ids", [])
        counts = state.get("token_counts", [])
        cites = list(dict.fromkeys(x.id for x in state.get("references", [])))
        row.update(answer=state["answer"], citations=cites,
                   searches=state.get("searches", []),
                   candidates=state.get("retrieved_context_ids", []),
                   tokens=sum(counts) if counts and None not in counts else None)
        row["contexts"] = [c for s in row["searches"] for c in s["contexts"]]
        row["citation_recall"] = len(refs.intersection(cites))/len(refs) if refs else None
    else:
        if mode == "bm25":
            ctx = bm25(q)
        else:
            from agents.tools import retrieve_data, rerank_context
            if mode == "rerank":
                raw = retrieve_data(q, k=30)
                row["candidates"] = raw["retrived_context_ids"]
                ctx = rerank_context(q, raw, top_n=5)
            else:
                ctx = retrieve_data(q, k=5, mode=mode)
        ids = ctx["retrived_context_ids"]
        row["contexts"] = ctx["retrived_context"]
        if not retrieval_only:
            from agents.tools import process_context
            import openai
            llm = openai.OpenAI(base_url=os.environ["OMNI_BASE_URL"], api_key=os.environ["OMNI_API_KEY"])
            response = llm.chat.completions.create(
                model="cf/@cf/zai-org/glm-4.7-flash", temperature=0.5,
                messages=[{"role": "system", "content": "Answer shopping questions only from these products. "
                           "If no match, say so.\n" + process_context(ctx)},
                          {"role": "user", "content": q}])
            row.update(answer=response.choices[0].message.content,
                       tokens=response.usage.total_tokens if response.usage else None)
    row.update(seconds=perf_counter()-start, ids=ids, **metrics(ids, refs))
    return row


def summarize(rows):
    ok = [r for r in rows if "error" not in r]
    summary = {"attempted": len(rows), "completed": len(ok)}
    for field in ("precision5", "recall5", "mrr5", "ndcg5", "hit5", "negative_any_hit",
                  "citation_recall", "tokens", "faithfulness", "answer_relevancy"):
        values = [r[field] for r in ok if r.get(field) is not None and math.isfinite(r[field])]
        if values:
            summary[field] = round(mean(values), 5)
            summary[field+"_n"] = len(values)
    if ok:
        summary["p95_seconds"] = round(sorted(r["seconds"] for r in ok)[math.ceil(.95*len(ok))-1], 4)
    return summary


def main():
    p = argparse.ArgumentParser()
    p.add_argument("modes", nargs="+", choices=MODES)
    p.add_argument("--retrieval-only", action="store_true")
    p.add_argument("--judge", action="store_true")
    p.add_argument("--limit", type=int)
    p.add_argument("--out", type=Path, default=DATA.parent / "results")
    args = p.parse_args()
    if args.retrieval_only and (args.judge or "agent" in args.modes):
        p.error("Agent and judge require answer generation")
    if not args.retrieval_only or args.modes != ["bm25"]:
        from dotenv import load_dotenv
        load_dotenv()
    if args.judge:
        from .judge import score
    cases = [json.loads(s) for s in DATA.read_text(encoding="utf8").splitlines()][:args.limit]
    args.out.mkdir(exist_ok=True, parents=True)
    for mode in args.modes:
        if mode != "bm25":
            from agents import tools
        if mode == "agent":
            from agents import graph
        rows = []
        path = args.out / (mode + ("_retrieval" if args.retrieval_only else "") + ".jsonl")
        with path.open("x", encoding="utf8") as out:
            for case in cases:
                try:
                    row = evaluate(case, mode, args.retrieval_only)
                except Exception as exc:
                    row = {"question": case["inputs"]["question"], "error": type(exc).__name__}
                if args.judge and "error" not in row:
                    row.update(asyncio.run(score(row)))
                rows.append(row)
                print(json.dumps(row), file=out, flush=True)
        print(mode, summarize(rows), flush=True)


if __name__ == "__main__":
    main()
