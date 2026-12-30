import numpy as np

from .bayes import distances


class PCA:
  """Keeps the directions the data varies along most, and drops the rest."""
  def __init__(self, k):
    self.k = k

  def fit(self, X):
    self.mean = X.mean(axis=0)
    # rows of V^T are the directions, already ordered by how much the data spreads along each
    _, S, Vt = np.linalg.svd(X - self.mean, full_matrices=False)
    self.components = Vt[:self.k]
    self.explained = (S ** 2 / (S ** 2).sum())[:self.k]  # the share of the variance each direction holds
    return self

  def transform(self, X):
    return (X - self.mean) @ self.components.T

  def inverse(self, Z):
    return Z @ self.components + self.mean


def tsne_affinities(X, perplexity=30.0):
  """How strongly each row picks each other row as its neighbor: a Gaussian per row, wide where data is sparse."""
  n = len(X)
  squared = distances(X, X) ** 2
  P = np.zeros((n, n))
  for i in range(n):
    others = np.arange(n) != i
    d = squared[i, others] - squared[i, others].min()
    low, high, precision = 0.0, np.inf, 1.0
    for _ in range(60):  # binary search the width that gives this row about `perplexity` neighbors
      p = np.exp(-d * precision)
      p /= p.sum()
      entropy = -(p * np.log(np.maximum(p, 1e-300))).sum()
      if entropy > np.log(perplexity):   # too many neighbors: narrow the Gaussian
        low, precision = precision, (precision * 2 if np.isinf(high) else (precision + high) / 2)
      else:
        high, precision = precision, (precision + low) / 2
    P[i, others] = p
  return (P + P.T) / (2 * n)             # symmetric, and all of it sums to 1


def tsne(X, dims=2, perplexity=30.0, steps=500, lr=None, seed=0):
  """Places the rows on a plane so that neighbors stay neighbors. Distances between far groups mean nothing."""
  P = tsne_affinities(X, perplexity)
  n = len(X)
  lr = lr or max(n / 12, 10.0)
  Y = np.random.default_rng(seed).normal(0, 1e-4, (n, dims))
  speed = np.zeros_like(Y)
  for step in range(steps):
    # a Student-t on the plane has heavier tails than a Gaussian, which leaves far rows room to spread out
    closeness = 1 / (1 + distances(Y, Y) ** 2)
    np.fill_diagonal(closeness, 0)
    Q = closeness / closeness.sum()
    pull = 12 if step < steps // 4 else 1  # exaggerate the attraction early, so clusters form before they settle
    force = (pull * P - Q) * closeness
    gradient = 4 * (force.sum(axis=1, keepdims=True) * Y - force @ Y)
    speed = (0.5 if step < steps // 4 else 0.8) * speed - lr * gradient
    Y = Y + speed
  return Y - Y.mean(axis=0)
