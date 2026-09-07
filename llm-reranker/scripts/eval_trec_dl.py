"""Evaluate a rerank results JSON (qid -> {docid: score}) against a BEIR-style
qrel.json (qid -> {docid: rel}) with NDCG/MAP/Recall/MRR, as in eval.py."""
import argparse
import json

from beir.retrieval.evaluation import EvaluateRetrieval

parser = argparse.ArgumentParser()
parser.add_argument("--rerank_file", required=True)
parser.add_argument("--qrel_file", required=True)
parser.add_argument("--label", default="")
args = parser.parse_args()

qrels = {
    str(q): {str(d): int(r) for d, r in docs.items()}
    for q, docs in json.load(open(args.qrel_file)).items()
}
results = {
    str(q): {str(d): float(s) for d, s in docs.items()}
    for q, docs in json.load(open(args.rerank_file)).items()
}
missing = set(results) - set(qrels)
if missing:
    print(f"note: {len(missing)} reranked queries have no qrels and are ignored")

retriever = EvaluateRetrieval()
k_values = [1, 5, 10, 20, 100]
ndcg, _map, recall, precision = retriever.evaluate(qrels, results, k_values)
mrr = retriever.evaluate_custom(qrels, results, k_values, "mrr")

print(f"\n===== {args.label or args.rerank_file} ({len(results)} queries) =====")
print("NDCG:     ", ndcg)
print("MAP:      ", _map)
print("Recall:   ", recall)
print("MRR:      ", mrr)
