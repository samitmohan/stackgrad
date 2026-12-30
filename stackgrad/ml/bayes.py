import numpy as np

# Classifiers that need no gradient steps: they remember the rows, or describe each class with a few averages.


def distances(A, B, metric="euclidean"):
  """The distance from every row of A to every row of B, (len(A), len(B))."""
  if metric == "euclidean":
    squared = (A ** 2).sum(axis=1)[:, None] + (B ** 2).sum(axis=1) - 2 * A @ B.T  # (a - b)^2 = a^2 + b^2 - 2ab
    return np.sqrt(np.maximum(squared, 0))  # rounding can leave a tiny negative number
  if metric == "manhattan":
    return np.abs(A[:, None] - B).sum(axis=-1)
  if metric == "cosine":  # compares direction and ignores length
    lengths = np.linalg.norm(A, axis=1)[:, None] * np.linalg.norm(B, axis=1)
    return 1 - A @ B.T / np.maximum(lengths, 1e-12)
  raise ValueError(f"unknown metric {metric!r}")


class KNN:
  """Finds the k closest training rows and lets them vote. Scale the features first, or the largest one decides alone."""
  def __init__(self, k=5, metric="euclidean"):
    self.k, self.metric = k, metric

  def fit(self, X, y):
    self.X, self.y = X, y
    return self

  def predict(self, X):
    nearest = np.argsort(distances(X, self.X, self.metric), axis=1, kind="stable")[:, :self.k]
    return np.array([np.bincount(votes).argmax() for votes in self.y[nearest]])


class GaussianNB:
  """Naive Bayes: P(class | row) is proportional to P(class) * P(row | class), pretending features don't affect each other."""
  def fit(self, X, y):
    self.classes = np.unique(y)
    self.prior = np.array([(y == c).mean() for c in self.classes])
    self.mean = np.array([X[y == c].mean(axis=0) for c in self.classes])
    self.var = np.array([X[y == c].var(axis=0) for c in self.classes]) + 1e-9 * X.var(axis=0).max()  # a constant feature has none
    return self

  def predict_proba(self, X):
    # hundreds of small probabilities multiply to 0 in a float, so add their logs
    z = (X[:, None] - self.mean) ** 2 / self.var                             # (rows, classes, features)
    log_likelihood = -0.5 * (z + np.log(2 * np.pi * self.var)).sum(axis=-1)
    log_joint = np.log(self.prior) + log_likelihood
    p = np.exp(log_joint - log_joint.max(axis=1, keepdims=True))
    return p / p.sum(axis=1, keepdims=True)

  def predict(self, X):
    return self.classes[self.predict_proba(X).argmax(axis=1)]


class LDA:
  """One Gaussian per class, all with the same spread. Sharing it cancels every squared term, so the borders are straight lines."""
  def fit(self, X, y):
    self.classes = np.unique(y)
    prior = np.array([(y == c).mean() for c in self.classes])
    mean = np.array([X[y == c].mean(axis=0) for c in self.classes])
    within = X - mean[np.searchsorted(self.classes, y)]                      # each row, relative to its own class
    spread = within.T @ within / (len(X) - len(self.classes))
    self.W = np.linalg.pinv(spread) @ mean.T                                 # (features, classes)
    self.b = np.log(prior) - 0.5 * (mean @ self.W).diagonal()
    return self

  def predict(self, X):
    return self.classes[(X @ self.W + self.b).argmax(axis=1)]
