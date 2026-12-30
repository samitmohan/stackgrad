import numpy as np

from .bayes import distances

# Grouping rows that have no labels.


class KMeans:
  """Repeats two steps: send each row to its nearest center, then move each center to the mean of its rows."""
  def __init__(self, k, steps=100, seed=0):
    self.k, self.steps = k, steps
    self.rng = np.random.default_rng(seed)

  def start(self, X):
    """k-means++: pick each next center far from the ones chosen so far, so two don't start in the same clump."""
    centers = [X[self.rng.integers(len(X))]]
    while len(centers) < self.k:
      squared = distances(X, np.array(centers)).min(axis=1) ** 2
      total = squared.sum()
      p = squared / total if total > 0 else None  # every row sits on a center already
      centers.append(X[self.rng.choice(len(X), p=p)])
    return np.array(centers, dtype=float)

  def fit(self, X):
    self.centers = self.start(X)
    for _ in range(self.steps):
      labels = self.predict(X)
      moved = self.centers.copy()
      for c in range(self.k):
        if (labels == c).any():  # a center nobody chose stays where it is
          moved[c] = X[labels == c].mean(axis=0)
      if np.allclose(moved, self.centers):
        break
      self.centers = moved
    self.inertia = (distances(X, self.centers).min(axis=1) ** 2).sum()  # neither step can raise this, so it settles
    return self

  def predict(self, X):
    return distances(X, self.centers).argmin(axis=1)


def dbscan(X, radius, min_neighbors):
  """Clusters are crowded regions, of any shape. Returns a label per row, -1 for noise."""
  near = distances(X, X) <= radius                     # every row counts itself as a neighbor
  crowded = near.sum(axis=1) >= min_neighbors
  labels = np.full(len(X), -1)
  cluster = 0
  for i in range(len(X)):
    if not crowded[i] or labels[i] != -1:
      continue
    labels[i] = cluster
    to_visit = [i]
    while to_visit:                                    # spread through every crowded row we can reach
      j = to_visit.pop()
      if crowded[j]:                                   # a row on the edge joins the cluster but doesn't spread it
        reached = np.flatnonzero(near[j] & (labels == -1))
        labels[reached] = cluster
        to_visit.extend(reached)
    cluster += 1
  return labels


def agglomerative(X, k, linkage="average"):
  """Starts with every row alone and merges the two closest groups until k are left."""
  reduce = {"single": np.min, "complete": np.max, "average": np.mean}[linkage]  # the distance between two groups
  between = distances(X, X)
  groups = [[i] for i in range(len(X))]
  while len(groups) > k:
    pairs = [(a, b) for a in range(len(groups)) for b in range(a + 1, len(groups))]
    a, b = min(pairs, key=lambda pair: reduce(between[np.ix_(groups[pair[0]], groups[pair[1]])]))
    groups[a] += groups.pop(b)
  labels = np.zeros(len(X), int)
  for label, rows in enumerate(groups):
    labels[rows] = label
  return labels


class GMM:
  """K Gaussians fit by EM. Like k-means, but a row belongs to every cluster by some share, and clusters can stretch."""
  def __init__(self, k, steps=100, seed=0):
    self.k, self.steps, self.seed = k, steps, seed

  def _log_joint(self, X):
    """log(weight * Gaussian density) of every row under every cluster, (rows, k)."""
    out = []
    for weight, mean, cov in zip(self.weights, self.means, self.covs):
      L = np.linalg.cholesky(cov)
      z = np.linalg.solve(L, (X - mean).T)             # rows measured in units of the cluster's own spread
      log_det = 2 * np.log(L.diagonal()).sum()
      out.append(np.log(weight) - 0.5 * ((z ** 2).sum(axis=0) + log_det + X.shape[1] * np.log(2 * np.pi)))
    return np.stack(out, axis=1)

  def fit(self, X):
    d = X.shape[1]
    floor = 1e-6 * np.eye(d)                           # keeps a cluster from collapsing onto a single row
    self.means = KMeans(self.k, seed=self.seed).fit(X).centers
    self.covs = np.array([np.cov(X.T).reshape(d, d) + floor] * self.k)
    self.weights = np.full(self.k, 1 / self.k)
    self.history = []
    for _ in range(self.steps):
      # E step: with the Gaussians fixed, what share of each row does each one own?
      log_joint = self._log_joint(X)
      top = log_joint.max(axis=1, keepdims=True)
      log_total = top + np.log(np.exp(log_joint - top).sum(axis=1, keepdims=True))
      share = np.exp(log_joint - log_total)
      self.history.append(log_total.mean())            # the log likelihood, which EM never lowers
      # M step: with the shares fixed, refit each Gaussian to the rows it owns
      owned = share.sum(axis=0) + 1e-12
      self.weights = owned / owned.sum()
      self.means = share.T @ X / owned[:, None]
      for c in range(self.k):
        away = X - self.means[c]
        self.covs[c] = (share[:, c, None] * away).T @ away / owned[c] + floor
    return self

  def predict(self, X):
    return self._log_joint(X).argmax(axis=1)
