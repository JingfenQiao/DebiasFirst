"""Convert rank_llm_data candidates-format jsonl to the hits-format JSON array
that llm-reranker's ResultsLoader expects (query str + hits[{qid,docid,score,content}]).
"""
import json
import sys

src, dst = sys.argv[1], sys.argv[2]
out = []
with open(src) as f:
    for line in f:
        d = json.loads(line)
        q = d["query"]
        qid = str(q["qid"])
        hits = [
            {
                "qid": qid,
                "docid": str(c["docid"]),
                "score": float(c["score"]),
                "content": c["doc"]["contents"],
            }
            for c in d["candidates"]
        ]
        out.append({"query": q["text"], "hits": hits})

with open(dst, "w") as f:
    json.dump(out, f, indent=2)
print(f"{dst}: {len(out)} queries, {sum(len(o['hits']) for o in out)} hits")
