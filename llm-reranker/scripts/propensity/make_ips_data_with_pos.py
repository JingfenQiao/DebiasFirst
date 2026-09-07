#!/usr/bin/env python3
import argparse
import json
import logging
import sys
from copy import deepcopy
from collections import defaultdict
from tqdm import tqdm
import ir_datasets
import gzip
import os 
import random

logger = logging.getLogger(__name__)

IRDS_PREFIX = "irds:"
HFG_PREFIX = "hfds:"
RANK_LLM_FORMAT = "rankllm:"
FIRST_MODEL_FORMAT = "first:"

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
                qid2pos[str(qid)].append(did)    
    return qid2pos

def read_qid2pos(path: str):
    qid2pos = dict()
    with gzip.open(path, "rb") as f:
        for line in tqdm(f, desc=f"Reading hard negatives from {path}"):
            try:
                line = json.loads(line.decode('utf-8'))
                qid, pos_id = line["qid"], line["pos"][0]
                qid2pos[str(qid)] = str(pos_id)
            except IndexError:
                continue
    return qid2pos

def read_retrieve_results(run_path: str):
    """Read a first-stage run in the `qid \t docid \t score` TSV layout (see data/README.md)."""
    retrieve_results = defaultdict(dict)
    with open(run_path, "r") as f:
        for line in tqdm(f, desc=f"Reading run from {run_path}"):
            qid, did, score = line.strip().split("\t")[:3]
            retrieve_results[str(qid)][str(did)] = float(score)
    return retrieve_results

def main(collection_path,queries_path,qrel_path,output_dir, run_path, gold_index_range, num_total_documents, num_queries):

    qid2pos = read_qid2pos(qrel_path)
    retrieve_results = read_retrieve_results(run_path)
    queries = read_queries(queries_path)
    doc_dict = read_collection(collection_path)
    # selected_queries = random.sample(list(retrieve_results.keys()), int(num_queries))
    print("number of queries: ", len(qid2pos.keys()))
    selected_queries = random.sample(list(qid2pos.keys()), int(num_queries))

    output_path = output_dir.replace(FIRST_MODEL_FORMAT, "")

    for gold_index in range(gold_index_range):
        file_name = os.path.join(output_path, f'msmarco_passage_queries{num_queries}_passages{num_total_documents}_golden_index_{gold_index}.json')
        with open(file_name, "w") as fout:
            output = []
            for qid in selected_queries:
                docs = retrieve_results[qid]
                pos_did = qid2pos[str(qid)]
                pos_candidate = {"qid": qid, "docid": qid2pos[qid], "score": float(9999999), "content": doc_dict[qid2pos[qid]]}

                candidates = []
                for did, score in sorted(docs.items(), key=lambda item: item[1], reverse=True)[:num_total_documents]:
                    if did == pos_did:
                        continue
                    candidates.append({"qid": qid, "docid": did, "score": float(score), "content": doc_dict[did]})
                
                random.shuffle(candidates)
                candidates.insert(gold_index, pos_candidate)
                candidate_scores = sorted([doc["score"] for doc in candidates], reverse=True)
                for data, score in zip(candidates, candidate_scores):
                    data["score"] = score

                output.append({"query": queries[qid], "hits": candidates})
            json.dump(output, fout, ensure_ascii=False, indent=4)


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
        "--gold-index-range",
        type=int,
        required=True,
    )
    parser.add_argument(
        "--num-queries",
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
         args.gold_index_range,
         args.num_total_documents,
         args.num_queries      
         )
    logger.info("finished running %s", sys.argv[0])