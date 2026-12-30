import math
from collections import Counter

import numpy as np
import regex

# Finding the passages that answer a question. Keyword search catches exact names and codes, embeddings catch rephrasing,
# and a hybrid of the two usually beats either.


def words(text):
  return regex.findall(r"\w+", text.lower())


def chunk(text, size=200, overlap=40):
  """Pieces of at most `size` words, cut at sentence ends where possible, each repeating the last `overlap` words before it."""
  # an answer split across two chunks can't be found in either, so neighbors overlap
  assert overlap < size, "a chunk made only of overlap would never move forward"
  chunks, current = [], []
  for sentence in regex.split(r"(?<=[.!?])\s+", text.strip()):
    rest = sentence.split()
    if current and len(current) + len(rest) > size:
      chunks.append(" ".join(current))
      current = current[-overlap:] if overlap else []
    while len(current) + len(rest) > size:  # a sentence longer than a chunk has to be cut
      room = size - len(current)
      chunks.append(" ".join(current + rest[:room]))
      current, rest = (current + rest[:room])[-overlap:] if overlap else [], rest[room:]
    current += rest
  return [*chunks, " ".join(current)] if current else chunks


class TfIdf:
  """A document is a vector of its word counts, with words that appear everywhere weighted down. Scores are cosines."""
  def __init__(self, documents):
    counts = [Counter(words(d)) for d in documents]
    appears_in = Counter(w for c in counts for w in c)
    n = len(documents)
    self.idf = {w: math.log((1 + n) / (1 + df)) + 1 for w, df in appears_in.items()}
    self.vectors = [self._vector(c) for c in counts]

  def _vector(self, counts):
    v = {w: c * self.idf[w] for w, c in counts.items() if w in self.idf}
    length = math.sqrt(sum(x * x for x in v.values())) or 1.0
    return {w: x / length for w, x in v.items()}

  def scores(self, query):
    q = self._vector(Counter(words(query)))
    return np.array([sum(x * d.get(w, 0.0) for w, x in q.items()) for d in self.vectors])


class BM25:
  """TF-IDF with two fixes: a word's tenth repeat adds almost nothing, and a long document gets less credit per word."""
  def __init__(self, documents, k1=1.5, b=0.75):
    counts = [Counter(words(d)) for d in documents]
    lengths = np.array([sum(c.values()) for c in counts])
    self.n = len(documents)
    self.k1, self.penalty = k1, k1 * (1 - b + b * lengths / lengths.mean())
    # an inverted index: word -> (which documents have it, how often), so a query only touches documents that share a word
    index = {}
    for i, c in enumerate(counts):
      for w, count in c.items():
        index.setdefault(w, []).append((i, count))
    self.index = {w: np.array(hits).T for w, hits in index.items()}

  def scores(self, query):
    out = np.zeros(self.n)
    for w in words(query):
      if w in self.index:
        docs, count = self.index[w]
        idf = math.log(1 + (self.n - len(docs) + 0.5) / (len(docs) + 0.5))
        out[docs] += idf * count * (self.k1 + 1) / (count + self.penalty[docs])
    return out


def top(scores, k):
  return np.argsort(-scores, kind="stable")[:k].tolist()


def fuse(rankings, k=60):
  """Reciprocal rank fusion: merges ranked lists by position, since a BM25 score and a cosine are on different scales."""
  score = Counter()
  for ranking in rankings:
    for rank, doc in enumerate(ranking):
      score[doc] += 1 / (k + rank + 1)
  return [doc for doc, _ in score.most_common()]


def rerank(query, documents, candidates, relevance, k):
  """Second stage: score each candidate with a slow, careful model that reads query and document together."""
  # the first stage must embed documents before it knows the query. This one doesn't, but can only afford a few documents
  return sorted(candidates, key=lambda i: -relevance(query, documents[i]))[:k]


def diversify(query_vector, vectors, candidates, k, trust=0.7):
  """Maximal marginal relevance: each pick is relevant and unlike the ones before it. Five copies of a passage waste four."""
  picked, left = [], list(candidates)
  while left and len(picked) < k:
    def value(i):
      repeat = max((float(vectors[i] @ vectors[j]) for j in picked), default=0.0)
      return trust * float(vectors[i] @ query_vector) - (1 - trust) * repeat
    best = max(left, key=value)
    picked.append(best)
    left.remove(best)
  return picked
