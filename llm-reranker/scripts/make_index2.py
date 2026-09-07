#!/usr/bin/env python3
"""Builds top-k retrieval inputs with the gold passage inserted at a chosen position
(paper Fig. 4). Example (run from llm-reranker/, paths relative to DebiasFirst/):

```
for gold_index in -1 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19; do
    python -u scripts/make_index2.py \
        --collection-path ../data/msmarco/full_collection/raw.tsv \
        --queries-path ../data/msmarco/dev_queries/raw.tsv \
        --qrel-path ../data/msmarco/qrels.msmarco-passage.dev-subset.txt \
        --output-path ../outputs/msmarco/top20_diff_golden_pos/retrieve_results_dev_top20_golden_at_${gold_index}.jsonl \
        --run-path ../data/beir/msmarco/rank.tsv \
        --num-total-documents 20 \
        --gold-index ${gold_index}
done
```
"""
import argparse
import json
import logging
import sys
from collections import defaultdict
from tqdm import tqdm
import ir_datasets

logger = logging.getLogger(__name__)

IRDS_PREFIX = "irds:"
HFG_PREFIX = "hfds:"

def read_collection(collection_path: str, text_fields=["text"]):
    doc_dict = {}
    if collection_path.startswith(IRDS_PREFIX):
        irds_name = collection_path.replace(IRDS_PREFIX, "")
        dataset = ir_datasets.load(irds_name)
        for doc in tqdm(
            dataset.docs_iter(),
            desc=f"Loading doc collection from ir_datasets: {irds_name}",
        ):
            doc_id = doc.doc_id
            texts = [getattr(doc, field) for field in text_fields]
            text = " ".join(texts)
            doc_dict[doc_id] = text
    else:
        with open(collection_path, "r") as f:
            for line in tqdm(f, desc=f"Reading doc collection from {collection_path}"):
                doc_id, doc_text = line.strip().split("\t")
                doc_dict[doc_id] = doc_text
    return doc_dict

def read_queries(queries_path: str, text_fields=["text"]):
    queries = {}
    if queries_path.startswith(IRDS_PREFIX):
        irds_name = queries_path.replace(IRDS_PREFIX, "")
        dataset = ir_datasets.load(irds_name)
        for query in tqdm(
            dataset.queries_iter(),
            desc=f"Loading queries from ir_datasets: {queries_path}",
        ):
            query_id = query.query_id
            texts = [getattr(query, field) for field in text_fields]
            text = " ".join(texts)
            queries[str(query_id)] = text
    else:
        with open(queries_path, "r") as f:
            for line in tqdm(f, desc=f"Reading queries from {queries_path}"):
                query_id, query_text = line.strip().split("\t")
                queries[str(query_id)] = query_text
    return queries

def read_qrels(qrels_path: str, rel_threshold=0):
    qid2pos = {}
    if qrels_path.startswith(IRDS_PREFIX):
        irds_name = qrels_path.replace(IRDS_PREFIX, "")
        dataset = ir_datasets.load(irds_name)
        for qrel in dataset.qrels_iter():
            if qrel.relevance > rel_threshold:
                qid, did = qrel.query_id, qrel.doc_id
                if not qid in qid2pos:
                    qid2pos[qid] = []
                qid2pos[qid].append(did)
    else:
        with open(qrels_path, "r") as f:
            for line in tqdm(f, desc=f"Reading queries from {qrels_path}"): 
                qid,_,did,_ = line.strip().split(" ")
                if not qid in qid2pos:
                    qid2pos[qid] = []
                qid2pos[qid].append(did)    
    return qid2pos

def read_dev_qrels(qrels_path: str, rel_threshold=0):
    qid2pos = {}
    if qrels_path.startswith(IRDS_PREFIX):
        irds_name = qrels_path.replace(IRDS_PREFIX, "")
        dataset = ir_datasets.load(irds_name)
        for qrel in dataset.qrels_iter():
            if qrel.relevance > rel_threshold:
                qid, did = qrel.query_id, qrel.doc_id
                qid2pos[qid] = did
    else:
        with open(qrels_path, "r") as f:
            for line in tqdm(f, desc=f"Reading queries from {qrels_path}"): 
                qid,_,did,_ = line.strip().split(" ")
                qid2pos[qid] = did    
    return qid2pos


# def read_retrieve_results(run_path: str):
#     retrieve_results = defaultdict(dict)
#     with open(run_path, "r") as f:
#         for line in tqdm(f, desc=f"Reading queries from {run_path}"): 
#             qid,_,did,_,score,_ = line.strip().split(" ")
#             retrieve_results[qid][did] = float(score)
#     return retrieve_results

def read_retrieve_results(run_path: str):
    retrieve_results = defaultdict(dict)
    with open(run_path, "r") as f:
        for line in tqdm(f, desc=f"Reading queries from {run_path}"):
            qid, did, score = line.split("\t")[0], line.split("\t")[1], line.split("\t")[2].replace("\n","")
            retrieve_results[qid][did] = float(score)
    return retrieve_results

def main(collection_path,queries_path,qrel_path,output_path, run_path,num_total_documents, gold_index):
    retrieve_results = read_retrieve_results(run_path)
    qid2pos = read_dev_qrels(qrel_path)
    queries = read_queries(queries_path)
    doc_dict = read_collection(collection_path)

    with open(output_path, "w") as fout:
        for qid, docs in retrieve_results.items():
            candidates = []
            pos_did = qid2pos[qid]
            pos_candidate = {"docid": qid2pos[qid], "score": float(9999999), "doc": {"contents": doc_dict[qid2pos[qid]]}}

            if gold_index==-1:
                for did, score in sorted(docs.items(), key=lambda item: item[1], reverse=True)[:num_total_documents]:
                    candidates.append({"docid": did, "score": float(score), "doc": {"contents": doc_dict[did]}})
                output = {
                    "query": {"text": queries[qid], "qid": qid},
                    "candidates": candidates[:num_total_documents]
                }
                fout.write(json.dumps(output) + "\n")
            else:
                for did, score in sorted(docs.items(), key=lambda item: item[1], reverse=True)[:num_total_documents]:
                    if gold_index>=0 and did == pos_did: continue
                    candidates.append({"docid": did, "score": float(score), "doc": {"contents": doc_dict[did]}})
                candidates.insert(gold_index, pos_candidate)

                scores = sorted([float(candi["score"]) for candi in candidates], reverse=True)

                for candi, score in zip(candidates, scores):
                    candi["score"] = score
            
                output = {
                    "query": {"text": queries[qid], "qid": qid},
                    "candidates": candidates[:num_total_documents]
                }
                fout.write(json.dumps(output) + "\n")

if __name__ == "__main__":
    logging.basicConfig(format="%(asctime)s - %(module)s - %(levelname)s - %(message)s", level=logging.INFO)
    parser = argparse.ArgumentParser()
    
    parser.add_argument(
        "--collection-path",
        required=True,
    )
    parser.add_argument(
        "--queries-path",
        required=True,
    )
    parser.add_argument(
        "--qrel-path",
        required=True,
    )
    parser.add_argument(
        "--output-path",
        required=True,
    )
    parser.add_argument(
        "--num-total-documents",
        help=(
            "# of total documents to use in content selection data. 1 will be gold, and the others will be "
            "taken from retrieval results. Must be at least 2."
        ),
        type=int,
        required=True,
    )
    parser.add_argument(
        "--run-path",
        required=True,
    )
    parser.add_argument(
        "--gold-index",
        type=int,
        required=True,
    )
    args = parser.parse_args()

    logger.info("running %s", " ".join(sys.argv))
    main(args.collection_path,
         args.queries_path,
         args.qrel_path,
         args.output_path, 
         args.run_path, 
         args.num_total_documents, 
         args.gold_index)
    logger.info("finished running %s", sys.argv[0])
