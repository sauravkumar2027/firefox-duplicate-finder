"""Build and query keyword and semantic search artifacts."""

import argparse
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from prepare_data import DATA

MODEL = "sentence-transformers/all-MiniLM-L6-v2"
MODEL_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"


def load_data(path):
    raw = path.read_bytes()
    return json.loads(raw), hashlib.sha256(raw).hexdigest()


def report_text(report):
    return f"{report['title']}\n{report['description']}"


def load_model():
    import torch
    from sentence_transformers import SentenceTransformer

    torch.set_num_threads(min(torch.get_num_threads(), 4))
    return SentenceTransformer(MODEL, revision=MODEL_REVISION, device="cpu")


def build(data_path, output, keyword_only):
    payload, digest = load_data(data_path)
    reports = payload["reports"]
    if len(reports) < 5:
        raise ValueError("At least five reports are required.")
    cutoff = reports[len(reports) * 4 // 5]["created"]
    texts = [report_text(report) for report in reports]
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), dtype=np.float32)
    vectorizer.fit(text for report, text in zip(reports, texts) if report["created"] < cutoff)
    output.mkdir(parents=True, exist_ok=True)
    joblib.dump((digest, cutoff, vectorizer, vectorizer.transform(texts)), output / "keyword.joblib")
    print(f"Built keyword index for {len(texts):,} reports", flush=True)
    if not keyword_only:
        embeddings = load_model().encode(texts, batch_size=32, normalize_embeddings=True,
                                         show_progress_bar=True)
        np.savez(output / "semantic.npz", digest=digest, embeddings=embeddings)


class SearchIndex:
    def __init__(self, path, digest, semantic=True):
        self.digest, self.cutoff, self.vectorizer, self.matrix = joblib.load(path / "keyword.joblib")
        if self.digest != digest:
            raise ValueError("Data changed. Rebuild the search index.")
        self.inverted = self.matrix.tocsc()
        self.embeddings = None
        if semantic:
            with np.load(path / "semantic.npz") as archive:
                if archive["digest"].item() != digest:
                    raise ValueError("Data changed. Rebuild the semantic index.")
                self.embeddings = archive["embeddings"]

    def keyword_scores(self, vector, end):
        return (self.inverted @ vector.T).toarray().ravel()[:end]

    def semantic_scores(self, vector, end):
        return self.embeddings[:end] @ vector


def rank(scores, k=5, positive_only=False):
    order = np.argsort(-scores, kind="stable")[:k]
    return order[scores[order] > 0] if positive_only else order


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA / "firefox.json")
    parser.add_argument("--index", type=Path, default=DATA / "index")
    parser.add_argument("--keyword-only", action="store_true")
    args = parser.parse_args()
    build(args.data, args.index, args.keyword_only)
