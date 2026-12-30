import numpy as np

# Getting rows ready for a model. Anything learned from data (a mean, a category list) is learned from the training rows
# only, then applied to the rest. Learning it from all rows leaks the test set into training and inflates the score.


class StandardScaler:
  """Mean 0 and spread 1 for every column."""
  def fit(self, X):
    self.mean = X.mean(axis=0)
    self.std = X.std(axis=0)
    self.std = np.where(self.std == 0, 1, self.std)  # a constant column stays constant
    return self

  def transform(self, X):
    return (X - self.mean) / self.std


class MinMaxScaler:
  """Every column into 0..1. One huge outlier squashes everything else, so prefer StandardScaler."""
  def fit(self, X):
    self.low = X.min(axis=0)
    self.span = X.max(axis=0) - self.low
    self.span = np.where(self.span == 0, 1, self.span)
    return self

  def transform(self, X):
    return (X - self.low) / self.span


class MedianImputer:
  """Fills each NaN with its column's median, and adds a column that says it was missing, which is often a signal itself."""
  def fit(self, X):
    self.median = np.nanmedian(X, axis=0)
    return self

  def transform(self, X):
    missing = np.isnan(X)
    return np.hstack([np.where(missing, self.median, X), missing.astype(float)])


class OneHotEncoder:
  """One column per category. A category never seen in training becomes all zeros."""
  def fit(self, values):
    self.categories = np.unique(values)
    return self

  def transform(self, values):
    return (np.asarray(values)[:, None] == self.categories).astype(float)


class TargetEncoder:
  """Replaces a category by the average label of its rows. For a column with too many categories to one-hot."""
  def __init__(self, smoothing=10.0):
    self.smoothing = smoothing

  def fit(self, values, y):
    self.overall = y.mean()
    self.table = {}
    for v in np.unique(values):
      rows = y[values == v]
      # a category with 2 rows says little, so lean on the overall average until there are more
      self.table[v] = (rows.sum() + self.smoothing * self.overall) / (len(rows) + self.smoothing)
    return self

  def transform(self, values):
    return np.array([self.table.get(v, self.overall) for v in values])

  def fit_transform(self, values, y, folds=5, seed=0):
    """For training rows. A row's own label must not be in its feature, so encode each fold from the others."""
    out = np.zeros(len(y))
    for train, held_out in k_fold(len(y), folds, seed):
      out[held_out] = TargetEncoder(self.smoothing).fit(values[train], y[train]).transform(values[held_out])
    self.fit(values, y)
    return out


# --- splitting: the test set has to look like the future the model will meet ---

def k_fold(n, folds=5, seed=0):
  """Yields (train rows, held-out rows), each row held out exactly once."""
  order = np.random.default_rng(seed).permutation(n)
  for held_out in np.array_split(order, folds):
    yield np.setdiff1d(order, held_out), held_out


def stratified_split(y, test_share=0.2, seed=0):
  """Splits each class separately, so a rare class is as common in the test rows as in the training rows."""
  rng = np.random.default_rng(seed)
  test = np.concatenate([rng.permutation(np.flatnonzero(y == c))[:round((y == c).sum() * test_share)] for c in np.unique(y)])
  return np.setdiff1d(np.arange(len(y)), test), np.sort(test)


def group_split(groups, test_share=0.2, seed=0):
  """Keeps every group (a patient, a video) on one side. Two frames of one video are nearly the same image."""
  names = np.random.default_rng(seed).permutation(np.unique(groups))
  in_test = np.isin(groups, names[:max(1, round(len(names) * test_share))])
  return np.flatnonzero(~in_test), np.flatnonzero(in_test)


def time_split(times, cutoff, gap=0):
  """Trains on the past and tests on the future. `gap` leaves out training rows whose label wasn't known by the cutoff."""
  return np.flatnonzero(times < cutoff - gap), np.flatnonzero(times >= cutoff)


def point_in_time_join(event_times, feature_times, feature_values, missing=np.nan):
  """For each event, the latest feature value known by then. Joining today's value to an old event leaks the future."""
  order = np.argsort(feature_times, kind="stable")
  times, values = np.asarray(feature_times)[order], np.asarray(feature_values, dtype=float)[order]
  latest = np.searchsorted(times, event_times, side="right") - 1  # -1: nothing was known yet
  return np.where(latest >= 0, values[np.maximum(latest, 0)], missing)
