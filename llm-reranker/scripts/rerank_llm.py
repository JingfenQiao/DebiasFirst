import os
import json
import random
from argparse import ArgumentParser
from beir.datasets.data_loader import GenericDataLoader
from utils.result import Result, ResultsLoader
from utils.llm_util import evaluate_results, get_results_to_eval, save_rerank_results, rerank_beir_outputs_llm
import time


def rerank_beir_outputs(model, retrieval_output_path,rerank_output_dir, data_dir, dataset, data_type, use_logits, use_alpha, llm_top_k, window_size, step_size, batched, context_size, shuffle, logits_value, debias):

    
    try:
        # Load converted retriever results
        if retrieval_output_path.startswith("beir"):
            results_output_path = os.path.join(retrieval_output_path, dataset, 'rank_100.json')
            results_loader = ResultsLoader(results_output_path)
            results_to_rerank = results_loader.get_results(with_context=True)
        else:
            results_output_path = retrieval_output_path
            results_loader = ResultsLoader(results_output_path)
            results_to_rerank = results_loader.get_results(with_context=True)

        if shuffle:
            shuffled_results = {}
            for qid, pairs in results_to_rerank.items():
                items = list(pairs.items())
                random.shuffle(items)
                shuffled_results[qid] = dict(items)
            results_to_rerank = shuffled_results

    except Exception as e:
        print(f"Error loading results from {results_output_path}: {e}")
        return

    qrels = None
    try:
        # Load BEIR dataset (qrels used for the post-rerank evaluation below)
        data_path = os.path.join(data_dir, dataset)
        split = "dev" if dataset == "msmarco" else "test"
        corpus, queries, qrels = GenericDataLoader(data_folder=data_path).load(split=split)
    except Exception as e:
        print(f"Warning: could not load qrels for dataset {dataset}: {e}. Reranking will run; evaluation will be skipped.")

    # try:
    # Reranking
    start_time = time.time()
    print("Processing started at:", time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(start_time)))

    reranked_results = rerank_beir_outputs_llm(
        model, results_to_rerank, use_logits=use_logits, use_alpha=use_alpha, 
        top_k=llm_top_k, window_size=window_size, step_size=step_size, 
        batched=batched, context_size=context_size, logits_value=logits_value, debias=debias
    )
    converted_results = get_results_to_eval(reranked_results)
    print("converted_results ", len(converted_results))
    
    print("save rerank results")
    if retrieval_output_path.startswith("beir"):
        save_rerank_results(retrieval_output_path, dataset, converted_results, llm_top_k, use_logits, use_alpha, is_llm_result=True)
    else:
        save_rerank_results(rerank_output_dir, dataset, converted_results, llm_top_k, use_logits, use_alpha, is_llm_result=True)
    print(f"Reranked results saved successfully for dataset {dataset}")

    end_time = time.time()
    print("Processing ended at:", time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(end_time)))
    print("Total processing time:", round(end_time - start_time, 2), "seconds")

    if qrels is not None:
        print("rerank evaluation")
        ndcg, _map, recall, precision = evaluate_results(dataset, qrels, converted_results)
        print(f"\nNDCG (Normalized Discounted Cumulative Gain):\n {ndcg}")
        print(f"\nRecall:\n {recall}\n")
    else:
        print("qrels unavailable; skipping evaluation")
    # except Exception as e:
    #     print(f"Error during reranking process: {e}")

if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument('--model', default="rryisthebest/First_Model")
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--output_dir', required=True)
    parser.add_argument('--rerank_output_dir', required=True)
    parser.add_argument('--data_dir', required=True)
    parser.add_argument('--data_type', required=True)
    parser.add_argument('--use_logits', default=0, type=int)
    parser.add_argument('--use_alpha', default=0, type=int)
    parser.add_argument('--context_size', default=4096, type=int)
    parser.add_argument('--llm_top_k', default=20, type=int)
    parser.add_argument('--window_size', default=9, type=int)
    parser.add_argument('--step_size', default=9, type=int)
    parser.add_argument('--do_batched', default=0, type=int)
    parser.add_argument('--shuffle', action="store_true")
    parser.add_argument('--logits_value', default=0, type=int)
    parser.add_argument('--debias', default=0, type=int)
    args = parser.parse_args()

    assert args.data_type == "beir"

    rerank_beir_outputs(args.model, args.output_dir, args.rerank_output_dir, args.data_dir, args.dataset, args.data_type, args.use_logits, args.use_alpha, args.llm_top_k, args.window_size, args.step_size, args.do_batched, args.context_size, args.shuffle, args.logits_value, args.debias)