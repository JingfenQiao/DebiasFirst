import ir_measures
import json
from ir_measures import *
from collections import defaultdict
import numpy as np
from permsc import KemenyOptimalAggregator, ranks_from_preferences
import argparse
import logging
import os

def get_results_to_eval(rerank_file_path):
    with open(rerank_file_path, 'r') as outfn:
        data = json.load(outfn)
    return data

def write_trec_file(final_rerank_run, output_file_path):
    with open(output_file_path, 'w') as trec_file:
        for qid, docs in final_rerank_run.items():
            for docid, rank in docs.items():
                trec_file.write(f"{qid} Q0 {docid} {rank} 0 STANDARD\n")

def convert_to_runs(all_runs):
    final_runs = defaultdict(dict)
    item2index = defaultdict(dict)
    index2item = defaultdict(dict)
    for qid, docs in all_runs.items():
        doc = docs[0]
        item2index[qid] = {item: index for index, item in enumerate(doc)}
        index2item[qid] = {index: item for index, item in enumerate(doc)}

    for qid, docs in all_runs.items():
        output_permutations = []
        for doc in docs:
            rank_list = [item2index[qid][item] for item in doc]
            output_permutations.append(rank_list)

        output_permutations = np.array(output_permutations) 
        # ranks = ranks_from_preferences(output_permutations)  # Get ranks from preferences
        
        y_optimal = KemenyOptimalAggregator().aggregate(output_permutations)  # Aggregate preferences
        # y_optimal_ranks = ranks_from_preferences(y_optimal)
        
        values = list(reversed(range(1, len(y_optimal) + 1)))  # Reverse the values for ranking
        final_runs[qid] = {str(index2item[qid][docid]): val for docid, val in zip(y_optimal, values)}  # Assign the ranks to the docs
    return final_runs

def process_dataset(dataset, num_iterations, input_path, output_path, input_dir, output_dir, qrels_path):
    all_runs = defaultdict(list)
    for index in num_iterations:
        rerank_file_path = os.path.join(input_dir, f"{input_path}_dl20{dataset}_top100_shuffle{index}.json")
        rerank_run = get_results_to_eval(rerank_file_path)

        for qid, docs in rerank_run.items():
            all_runs[qid].append(list(map(int, docs.keys())))

    # Convert all runs into the final rerank runs format
    final_rerank_run = convert_to_runs(all_runs)
    os.makedirs(output_dir, exist_ok=True)
    output_file_path = os.path.join(output_dir, f"{output_path}_dl20{dataset}_num_iterations{len(num_iterations)}.txt")
    write_trec_file(final_rerank_run, output_file_path)

    qrels = get_results_to_eval(qrels_path)
    
    # Calculate and print the metrics
    metrics = ir_measures.calc_aggregate([nDCG@10, nDCG@5, RR], qrels, final_rerank_run)
    print("Evaluation ", dataset, metrics)
    print("\n")


if __name__ == "__main__":
    logging.basicConfig(format="%(asctime)s - %(module)s - %(levelname)s - %(message)s", level=logging.INFO)
    parser = argparse.ArgumentParser()
    
    parser.add_argument(
        "--num-iterations",
        required=True,
    )
    parser.add_argument(
        "--input-path",
        required=True,
    )
    parser.add_argument(
        "--output-path",
        required=True,
    )
    parser.add_argument(
        "--dataset",
        required=True,
    )
    parser.add_argument(
        "--input-dir",
        required=True,
        help="Directory containing the shuffled rerank result JSON files.",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        help="Directory for the aggregated TREC run output.",
    )
    parser.add_argument(
        "--qrels-path",
        required=True,
        help="Path to the qrels JSON for evaluation, e.g. data/msmarco/TREC_DL_2019/qrel.json",
    )

    args = parser.parse_args()

    num_iterations_list = list(range(int(args.num_iterations)))
    process_dataset(args.dataset, num_iterations_list, args.input_path, args.output_path, args.input_dir, args.output_dir, args.qrels_path)
