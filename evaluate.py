"""Evaluate retrieval against reports available when each query was filed."""

import argparse
from bisect import bisect_left
from itertools import zip_longest
import json
from pathlib import Path

from threadpoolctl import threadpool_limits

from prepare_data import DATA
from search import SearchIndex, load_data, rank


def evaluate(data_path, index_path, keyword_only):
    payload, digest = load_data(data_path)
    reports = payload["reports"]
    links = payload["links"]
    timestamps = [report["created"] for report in reports]
    positions = {report["id"]: pos for pos, report in enumerate(reports)}
    index = SearchIndex(index_path, digest, semantic=not keyword_only)
    methods = ["TF-IDF"] if keyword_only else ["TF-IDF", "MiniLM"]
    hits = dict.fromkeys(methods, 0)
    recall = dict.fromkeys(methods, 0.0)
    evaluated = excluded = 0
    examples = {method: [] for method in methods}

    with threadpool_limits(limits=1, user_api="blas"):
        for pos in range(bisect_left(timestamps, index.cutoff), len(reports)):
            issue_id = reports[pos]["id"]
            if issue_id not in links:
                continue
            end = bisect_left(timestamps, timestamps[pos])
            relevant = {positions[target] for target in links[issue_id]
                        if target in positions and positions[target] < end}
            if not relevant:
                excluded += 1
                continue
            evaluated += 1
            results = {"TF-IDF": rank(index.keyword_scores(index.matrix[pos], end),
                                     positive_only=True)}
            if not keyword_only:
                results["MiniLM"] = rank(index.semantic_scores(index.embeddings[pos], end))
            matches = {}
            for method, result in results.items():
                found = len(relevant.intersection(result))
                matches[method] = bool(found)
                hits[method] += matches[method]
                recall[method] += found / len(relevant)
            if len(set(matches.values())) > 1:
                winner = next(method for method, found in matches.items() if found)
                if len(examples[winner]) >= 3:
                    continue
                examples[winner].append({
                    "query": issue_id,
                    "title": reports[pos]["title"],
                    "winner": winner,
                    "expected": [reports[i]["id"] for i in sorted(relevant)],
                    "returned": {method: [reports[i]["id"] for i in rows]
                                 for method, rows in results.items()},
                })

    if not evaluated:
        raise ValueError("No eligible linked queries in the test period.")
    return {
        "reports": len(reports),
        "test_start_utc": index.cutoff,
        "evaluated_queries": evaluated,
        "excluded_linked_queries": excluded,
        "methods": {method: {"hit_at_5": hits[method] / evaluated,
                             "recall_at_5": recall[method] / evaluated} for method in methods},
        "examples": [example for row in zip_longest(*examples.values())
                     for example in row if example is not None][:3],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA / "firefox.json")
    parser.add_argument("--index", type=Path, default=DATA / "index")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--keyword-only", action="store_true")
    args = parser.parse_args()
    result = json.dumps(evaluate(args.data, args.index, args.keyword_only), indent=2)
    if args.output:
        args.output.write_text(result + "\n", encoding="utf-8")
    print(result)
