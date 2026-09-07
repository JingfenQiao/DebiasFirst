import csv
import os
import json
from collections import defaultdict
from argparse import ArgumentParser
from utils.result import Result, ResultsWriter
import random
import tqdm

def read_queries(rank_path):
    queries = {}
    with open(rank_path, 'r') as rank_file:
        csv_reader = csv.reader(rank_file, delimiter="\t")
        for row in csv_reader:
            qid = str(row[0])
            query = str(row[1])
            queries[qid] = query
    return queries

def read_qrels(qrel_path):
    with open(qrel_path, "r", encoding="utf-8") as file:
        qrels = json.load(file)
    return qrels


def read_corpus(corpus_path):
    corpus = {}
    with open(corpus_path, "r", encoding="utf-8") as file:
        for line in tqdm.tqdm(file):
            data = json.loads(line)
            ids = data["_id"]
            if ids not in corpus:
                corpus[ids] = {}
            corpus[ids] = {"title": data["title"], "text": data["text"]}
    return corpus


def convert_results(output_path, data_dir, dataset, data_type, top_k, shuffle, queries_path, run_path):
    random.seed(42)
    # Load datasets
    print(f"Loading {dataset} dataset")
    out_dir = os.path.join(data_dir)
    data_path = os.path.join(out_dir, "beir", f"dl{dataset}")
    print("data_path ", data_path)

    queries = read_queries(queries_path)

    corpus_path = f"{data_path}/corpus.jsonl"
    corpus = read_corpus(corpus_path)

    print("Loading rank data")
    dataset_output_path = os.path.join(output_path, dataset)
    rank_path = run_path

    # Ensure the rank file exists
    if not os.path.exists(rank_path):
        print(f"Rank file not found: {rank_path}")
        return

    results = {}
    shuffled_results = {}
    try:
        with open(rank_path, 'r') as rank_file:
            csv_reader = csv.reader(rank_file, delimiter=" ", quotechar='|')
            for row in csv_reader:
                qid = str(row[0])
                pid = str(row[2])
                score = float(row[4])
                if qid not in results:
                    results[qid] = {}
                results[qid][pid] = score

        # with open(rank_path, 'r') as rank_file:
        #     csv_reader = csv.reader(rank_file, delimiter="\t", quotechar='|')
        #     for row in csv_reader:
        #         qid = str(row[0])
        #         pid = str(row[1])
        #         score = float(row[2])
        #         if qid not in results:
        #             results[qid] = {}
        #         results[qid][pid] = score

        for qid, pid_scores in results.items():
            sorted_pid_scores = dict(sorted(pid_scores.items(), key=lambda item: item[1], reverse=True)[:top_k])
            results[qid] = sorted_pid_scores

        if shuffle:
            for qid, pairs in results.items():
                items = list(pairs.items())
                random.shuffle(items)
                
                shuffled_dict = dict(items)
                for did, score in shuffled_dict.items():
                    if qid not in shuffled_results:
                        shuffled_results[qid] = {}
                    shuffled_results[qid][did] = score
            
            for qid, doc in shuffled_results.items():
                scores = sorted([score for score in doc.values()], reverse=True)
                for did, score in zip(doc.keys(), scores):
                    shuffled_results[qid][did] = score

    except Exception as e:
        print(f"Error reading rank file {rank_path}: {e}")
        return
    
    print("Converting to LLM results")
    if shuffle:
        results_to_rerank = to_llm_results(shuffled_results, queries, corpus, top_k, shuffle)
    else:
        results_to_rerank = to_llm_results(results, queries, corpus, top_k, shuffle)

    # Ensure output directory exists
    os.makedirs(dataset_output_path, exist_ok=True)

    name_suffix = "_shuffled" if shuffle else ""
    results_output_path = os.path.join(dataset_output_path, f'first_splade_rank_{top_k}{name_suffix}.json')

    results_writer = ResultsWriter(results_to_rerank)
    results_writer.write_in_json_format(results_output_path)
    print(f"Results saved to {results_output_path}")

    rank_zephyer_results_output_path = os.path.join(dataset_output_path, f'rank_zephyer_splade_{top_k}{name_suffix}.jsonl')
    with open(rank_zephyer_results_output_path, "w") as fout:
        for doc in results_to_rerank:
            query = doc.query
            hits = doc.hits
            candicates = []
            for hit in hits:
                qid = hit["qid"]
                did = hit["docid"]
                score = float(hit["score"])
                content = hit["content"]
                candicates.append({"docid": did, "score": score, "doc": {"contents": content}})

            output = {
                "query": {"text": query, "qid": qid},
                "candidates": candicates
            }
            fout.write(json.dumps(output) + "\n")

def to_llm_results(results, queries, corpus, top_k, shuffle):
    retrieved_results_with_text = []
    for qid, docs_scores in results.items():
        query_text = queries[qid]
        for doc_id, score in docs_scores.items():
            doc_text = corpus[doc_id]
            result_with_text = {
                'qid': qid,
                'query_text': query_text,
                'doc_id': doc_id,
                'doc_text': doc_text,
                'score': score
            }
            retrieved_results_with_text.append(result_with_text)

    hits_by_query = defaultdict(list)
    for result in retrieved_results_with_text:
        content_string = ''
        if result['doc_text'].get('title'):
            content_string += result['doc_text']['title'] + ". "
        content_string += result['doc_text']['text']
        hits_by_query[result['query_text']].append({
            'qid': result['qid'],
            'docid': result['doc_id'],
            'score': result['score'],
            'content': content_string
        })

    results_to_rerank = []
    for query_text, hits in hits_by_query.items():
        if shuffle:
            sorted_hits = hits[:top_k]
        else:
            sorted_hits = sorted(hits, reverse=True, key=lambda x: x['score'])[:top_k]
        result = Result(query=query_text, hits=sorted_hits)
        results_to_rerank.append(result)
    
    return results_to_rerank

if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--output_dir', required=True)
    parser.add_argument('--data_dir', required=True)
    parser.add_argument('--data_type', required=True)
    parser.add_argument('--top_k', required=True, type=int)
    parser.add_argument('--shuffle', action="store_true")
    parser.add_argument('--queries_path', required=True, help="TSV file with 'qid<TAB>query' rows, e.g. data/msmarco/TREC_DL_2019/queries_2019/raw.tsv")
    parser.add_argument('--run_path', required=True, help="First-stage TREC run file, e.g. data/runs/run.splade.topics.dl19-passage.txt")
    args = parser.parse_args()

    assert args.data_type in ["beir"], "Invalid data_type. Must be 'beir' ."

    convert_results(args.output_dir, args.data_dir, args.dataset, args.data_type, args.top_k, args.shuffle, args.queries_path, args.run_path)

