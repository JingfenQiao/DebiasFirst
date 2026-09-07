#!/usr/bin/env python3
"""Estimate positional propensities (paper Sec. 5).

Counts retrieval-position -> rerank-position transitions over reranked shuffled
runs (produced by bash/ips/run_ips_rerank_shuffles.sh) and computes the
inverse-propensity matrix B = 1 / P used by the ips_* training losses.

NOTE: this file was RECONSTRUCTED during curation. The original copy
(first_llm/scripts/calculate_ips.py) was truncated and did not parse; the
function bodies below follow the original code, with the syntax errors fixed
and the missing CLI/main wiring restored. See CURATION_NOTES.md.
"""
import argparse
import json
import logging
import os
from collections import defaultdict

import numpy as np

logger = logging.getLogger(__name__)


## read retrieval results
def read_retrieval_results(input_path):
    retrieval_results = defaultdict(dict)
    with open(input_path, "r") as infn:
        datas = json.load(infn)
        for data in datas:
            hits = data["hits"]
            for retrieval_pos, hit in enumerate(hits, start=1):
                retrieval_results[hit['qid']][hit['docid']] = retrieval_pos
    return retrieval_results


## read rerank results
def read_rerank_results(input_path):
    rerank_results_pos = defaultdict(dict)
    with open(input_path, "r") as infn:
        data = json.load(infn)
        for qid, docs in data.items():
            sorted_docs = sorted(docs.items(), key=lambda item: item[1], reverse=True)
            for rank, (did, score) in enumerate(sorted_docs, start=1):
                rerank_results_pos[qid][did] = (rank, score)
    return rerank_results_pos


## collect (retrieval position, rerank position) transition pairs
def collect_mapping_data(retrieval_results, rerank_results):
    mapping_list = []
    mapping_dict = defaultdict(dict)
    for qid, docs in retrieval_results.items():
        if qid not in rerank_results:
            continue
        for did, retrieval_pos in docs.items():
            if did not in rerank_results[qid]:
                continue
            rerank_pos, score = rerank_results[qid][did]
            mapping_list.append((retrieval_pos, rerank_pos))
            mapping_dict[qid][did] = (retrieval_pos, rerank_pos, score)
    return mapping_list, mapping_dict


def calculate_ips(mapping_data, n_positions):
    C = np.zeros((n_positions, n_positions))
    # Add counts to C
    for original, reranked in mapping_data:
        # subtract 1 because positions are 1 indexed
        C[original - 1, reranked - 1] += 1
    print("Transition counts:\n", C)
    P = C / np.sum(C, axis=1, keepdims=True)
    with np.errstate(divide="ignore"):
        B = 1 / P
    return B


## debias a rerank score using the inverse-propensity matrix
def debias(mapping_dict, ips_score):
    debias_runs = defaultdict(dict)
    for qid, docs in mapping_dict.items():
        for did, rank_info in docs.items():
            retrieval_pos, rerank_pos, score = rank_info
            debias_score = score * ips_score[retrieval_pos - 1, rerank_pos - 1]
            debias_runs[qid][did] = debias_score
    return debias_runs


def main(args):
    all_mapping_list = []
    filenames = sorted(set(os.listdir(args.retrieval_dir)) & set(os.listdir(args.rerank_dir)))
    if not filenames:
        raise SystemExit(f"No common files between {args.retrieval_dir} and {args.rerank_dir}")
    for filename in filenames:
        retrieval_file_path = os.path.join(args.retrieval_dir, filename)
        rerank_file_path = os.path.join(args.rerank_dir, filename)

        retrieval_res = read_retrieval_results(retrieval_file_path)
        rerank_res = read_rerank_results(rerank_file_path)

        mapping_list, _ = collect_mapping_data(retrieval_res, rerank_res)
        all_mapping_list.extend(mapping_list)
        logger.info("%s: %d transition pairs", filename, len(mapping_list))

    ips_score = calculate_ips(all_mapping_list, args.n_positions)
    np.save(args.output_path, ips_score)
    print(f"IPS matrix ({args.n_positions}x{args.n_positions}) saved to {args.output_path}")


if __name__ == "__main__":
    logging.basicConfig(format="%(asctime)s - %(module)s - %(levelname)s - %(message)s", level=logging.INFO)
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--retrieval-dir",
        required=True,
        help="Directory with shuffled retrieval-result JSON files ({query, hits} format).",
    )
    parser.add_argument(
        "--rerank-dir",
        required=True,
        help="Directory with rerank-result JSON files ({qid: {docid: score}} format); filenames must match --retrieval-dir.",
    )
    parser.add_argument(
        "--n-positions",
        type=int,
        default=20,
        help="Number of list positions (top-k of the reranked lists).",
    )
    parser.add_argument(
        "--output-path",
        required=True,
        help="Where to save the inverse-propensity matrix (.npy).",
    )
    main(parser.parse_args())
