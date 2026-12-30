from collections import Counter

import numpy as np

from ..loss import bce_with_logits
from ..optim import Adam
from ..tensor import Tensor
from .search import words


class Word2Vec:
  """Skip-gram with negative sampling: words that keep the same company get similar vectors."""
  def __init__(self, text, dim=32, window=2, negatives=5, min_count=1, seed=0):
    self.rng = np.random.default_rng(seed)
    tokens = words(text)
    counts = Counter(tokens)
    self.vocab = sorted(w for w, c in counts.items() if c >= min_count)
    self.ids = {w: i for i, w in enumerate(self.vocab)}
    self.negatives = negatives

    ids = [self.ids[t] for t in tokens if t in self.ids]
    self.pairs = np.array([(center, ids[j]) for i, center in enumerate(ids)
                           for j in range(max(0, i - window), min(len(ids), i + window + 1)) if j != i])
    # drawing wrong answers by count ** 0.75 picks rare words a bit more often than they occur
    frequency = np.array([counts[w] for w in self.vocab]) ** 0.75
    self.noise = frequency / frequency.sum()
    # a word gets one vector as the center and another as a neighbor
    self.center = Tensor(self.rng.normal(0, 0.1, (len(self.vocab), dim)), requires_grad=True)
    self.context = Tensor(np.zeros((len(self.vocab), dim)), requires_grad=True)

  def fit(self, steps=1000, batch=256, lr=0.01):
    opt = Adam([self.center, self.context], lr=lr)
    # a softmax over every word would cost the whole vocabulary per pair. Telling the real neighbor from a few random
    # words is a yes/no question, and costs 1 + negatives dot products
    labels = np.zeros((batch, 1 + self.negatives), np.float32)
    labels[:, 0] = 1
    for _ in range(steps):
      center, neighbor = self.pairs[self.rng.integers(0, len(self.pairs), batch)].T
      wrong = self.rng.choice(len(self.vocab), (batch, self.negatives), p=self.noise)
      candidates = np.concatenate([neighbor[:, None], wrong], axis=1)                        # (batch, 1 + negatives)
      scores = (self.center[center].unsqueeze(1) * self.context[candidates]).sum(axis=-1)
      loss = bce_with_logits(scores, labels)
      opt.zero_grad()
      loss.backward()
      opt.step()
    return loss.item()

  def nearest(self, word, k=5):
    """The k words whose vectors point the same way."""
    v = self.center.numpy()
    v = v / np.linalg.norm(v, axis=1, keepdims=True)
    order = np.argsort(-(v @ v[self.ids[word]]))
    return [self.vocab[i] for i in order if self.vocab[i] != word][:k]
