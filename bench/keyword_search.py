import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "apps")]
from rag import corpus

from stackgrad.text.scores import recall_at_k, reciprocal_rank
from stackgrad.text.search import BM25, TfIdf, top

# Keyword search on the 200 SQuAD questions that apps/rag.py answers with embeddings, so the recalls compare directly


def main():
  paragraphs, questions = corpus()
  questions = [questions[i] for i in np.random.default_rng(0).choice(len(questions), 200, replace=False)]
  texts = [text for _, text in paragraphs]
  result = {"questions": len(questions), "paragraphs": len(texts)}
  for name, index in [("tfidf", TfIdf(texts)), ("bm25", BM25(texts))]:
    ranked = [(top(index.scores(q), 100), {source}) for q, _, source in questions]
    result[name] = {f"recall_at_{k}": round(float(np.mean([recall_at_k(r, s, k) for r, s in ranked])), 4) for k in (1, 3, 10)}
    result[name]["mrr"] = round(float(np.mean([reciprocal_rank(r, s) for r, s in ranked])), 4)
  (ROOT / "bench/results/keyword_search.json").write_text(json.dumps(result, indent=1))
  print(json.dumps(result, indent=1))


if __name__ == "__main__":
  main()
