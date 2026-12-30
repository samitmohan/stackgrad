import numpy as np

# A decision tree asks yes/no questions about one feature at a time. One deep tree memorizes its training rows; a forest
# averages many of them to cancel their mistakes, and boosting adds small trees that each fix what is left.


class Node:
  def __init__(self, value, feature=None, threshold=None, left=None, right=None):
    self.value = value                          # the answer, if this node is a leaf
    self.feature, self.threshold = feature, threshold
    self.left, self.right = left, right         # rows with x[feature] <= threshold go left


def best_split(X, targets, features, impurity_times_n, min_leaf):
  """The (feature, threshold) whose two sides are purest. impurity_times_n maps running sums of targets to a score per row."""
  n = len(X)
  best_score, best = impurity_times_n(targets.sum(axis=0)[None], np.array([n]))[0] - 1e-12, None
  for f in features:
    order = np.argsort(X[:, f], kind="stable")
    x = X[order, f]
    # with the rows sorted, one running sum gives the left side of every possible cut, and the rest is the right side
    left = targets[order].cumsum(axis=0)[:-1]
    right = targets.sum(axis=0) - left
    n_left = np.arange(1, n)
    score = impurity_times_n(left, n_left) + impurity_times_n(right, n - n_left)
    allowed = (x[1:] > x[:-1]) & (n_left >= min_leaf) & (n - n_left >= min_leaf)  # can't cut between equal values
    score = np.where(allowed, score, np.inf)
    i = score.argmin()
    if score[i] < best_score:
      best_score, best = score[i], (f, (x[i] + x[i + 1]) / 2)
  return best


class _Tree:
  """Grows by taking the best split, then doing the same to each side. Subclasses say what "best" and "answer" mean."""
  def __init__(self, max_depth=5, min_leaf=1, max_features=None, rng=None):
    self.max_depth, self.min_leaf, self.max_features = max_depth, min_leaf, max_features
    self.rng = rng or np.random.default_rng(0)

  def grow(self, X, targets, depth=0):
    node = Node(self.leaf_value(targets))
    if depth == self.max_depth or len(X) < 2 * self.min_leaf or len(X) < 2:
      return node
    features = np.arange(X.shape[1])
    if self.max_features:  # a random few per split, so the trees of a forest don't all ask the same first question
      features = self.rng.choice(features, self.max_features, replace=False)
    split = best_split(X, targets, features, self.impurity_times_n, self.min_leaf)
    if split is None:
      return node
    node.feature, node.threshold = split
    left = X[:, node.feature] <= node.threshold
    node.left = self.grow(X[left], targets[left], depth + 1)
    node.right = self.grow(X[~left], targets[~left], depth + 1)
    return node

  def leaf_values(self, X):
    out = []
    for row in X:
      node = self.root
      while node.left:
        node = node.left if row[node.feature] <= node.threshold else node.right
      out.append(node.value)
    return np.array(out)


class DecisionTreeClassifier(_Tree):
  """Splits to lower Gini impurity: the chance that two rows drawn from a node belong to different classes."""
  def fit(self, X, y, weights=None, n_classes=None):
    weights = np.ones(len(y)) if weights is None else weights * len(y)
    one_hot = np.eye(n_classes or y.max() + 1)[y]
    self.root = self.grow(X, one_hot * weights[:, None])
    return self

  def impurity_times_n(self, class_weight, n):
    total = np.maximum(class_weight.sum(axis=1), 1e-12)
    return total - (class_weight ** 2).sum(axis=1) / total  # total * (1 - sum p^2)

  def leaf_value(self, targets):
    return targets.sum(axis=0) / max(targets.sum(), 1e-12)

  def predict_proba(self, X):
    return self.leaf_values(X)

  def predict(self, X):
    return self.predict_proba(X).argmax(axis=1)


class DecisionTreeRegressor(_Tree):
  """Splits to lower squared error, and answers with the average of the rows in the leaf."""
  def fit(self, X, y):
    self.root = self.grow(X, np.asarray(y, float)[:, None])
    return self

  def impurity_times_n(self, y_sum, n):
    return -(y_sum[:, 0] ** 2) / n  # squared error is sum(y^2) - sum(y)^2 / n, and sum(y^2) is the same for every split

  def leaf_value(self, targets):
    return targets.mean()

  def predict(self, X):
    return self.leaf_values(X)


class RandomForest:
  """Bagging plus random features: trees that make different mistakes, averaged. max_features=None is plain bagging."""
  def __init__(self, n_trees=50, max_depth=10, max_features="sqrt", seed=0):
    self.n_trees, self.max_depth, self.max_features = n_trees, max_depth, max_features
    self.rng = np.random.default_rng(seed)

  def fit(self, X, y):
    n, d = X.shape
    k = max(1, int(np.sqrt(d))) if self.max_features == "sqrt" else self.max_features
    n_classes = y.max() + 1
    self.trees = []
    votes = np.zeros((n, n_classes))
    for _ in range(self.n_trees):
      rows = self.rng.integers(0, n, n)  # a bootstrap sample: n draws with replacement leave out about 37% of the rows
      tree = DecisionTreeClassifier(self.max_depth, max_features=k, rng=self.rng).fit(X[rows], y[rows], n_classes=n_classes)
      self.trees.append(tree)
      left_out = np.setdiff1d(np.arange(n), rows)
      votes[left_out] += tree.predict_proba(X[left_out])
    # each row judged only by trees that never saw it: a test score without a test set
    judged = votes.sum(axis=1) > 0
    self.out_of_bag_accuracy = (votes[judged].argmax(axis=1) == y[judged]).mean()
    return self

  def predict_proba(self, X):
    return np.mean([tree.predict_proba(X) for tree in self.trees], axis=0)

  def predict(self, X):
    return self.predict_proba(X).argmax(axis=1)


class AdaBoost:
  """Tiny trees in a row, each trained with more weight on the rows the ones before it got wrong. Labels are 0 and 1."""
  def __init__(self, n_trees=50, max_depth=1):
    self.n_trees, self.max_depth = n_trees, max_depth

  def fit(self, X, y):
    weights = np.full(len(y), 1 / len(y))
    self.trees, self.say = [], []
    for _ in range(self.n_trees):
      tree = DecisionTreeClassifier(self.max_depth).fit(X, y, weights, n_classes=2)
      wrong = tree.predict(X) != y
      error = np.clip(weights[wrong].sum(), 1e-10, 1 - 1e-10)
      if error >= 0.5:  # no better than a coin flip, so there is nothing left to learn from
        break
      say = 0.5 * np.log((1 - error) / error)  # a more accurate tree gets a louder vote
      self.trees.append(tree)
      self.say.append(say)
      weights = weights * np.exp(np.where(wrong, say, -say))
      weights /= weights.sum()
    return self

  def predict(self, X):
    score = sum((say * (2 * tree.predict(X) - 1) for say, tree in zip(self.say, self.trees)), np.zeros(len(X)))
    return (score > 0).astype(int)


class _BoostedTree(_Tree):
  """A tree on (gradient, hessian) pairs, XGBoost's way: each leaf holds the best Newton step for its rows."""
  def __init__(self, max_depth, l2, min_gain):
    super().__init__(max_depth)
    self.l2, self.min_gain = l2, min_gain

  def impurity_times_n(self, sums, n):
    # the loss left after a leaf takes its best step, -G^2 / (H + l2) / 2, plus a price for having the leaf at all
    g, h = sums[:, 0], sums[:, 1]
    return -0.5 * g ** 2 / (h + self.l2) + self.min_gain

  def leaf_value(self, targets):
    g, h = targets.sum(axis=0)
    return -g / (h + self.l2)


class GradientBoosting:
  """Adds up small trees, each fit to the gradient of the loss at the current prediction. loss is "squared" or "logistic"."""
  def __init__(self, n_trees=100, lr=0.1, max_depth=3, l2=1.0, min_gain=0.0, loss="squared"):
    self.n_trees, self.lr, self.max_depth = n_trees, lr, max_depth
    self.l2, self.min_gain, self.loss = l2, min_gain, loss

  def fit(self, X, y):
    self.start = np.mean(y)
    if self.loss == "logistic":
      self.start = np.log(self.start / (1 - self.start))  # scores are log-odds
    self.trees = []
    score = np.full(len(y), self.start, float)
    for _ in range(self.n_trees):
      if self.loss == "logistic":
        p = 1 / (1 + np.exp(-score))
        gradient, hessian = p - y, p * (1 - p)
      else:
        gradient, hessian = score - y, np.ones(len(y))
      tree = _BoostedTree(self.max_depth, self.l2, self.min_gain)
      tree.root = tree.grow(X, np.stack([gradient, hessian], axis=1))
      self.trees.append(tree)
      score += self.lr * tree.leaf_values(X)  # a small step, so no single tree matters much
    return self

  def decision(self, X):
    return self.start + self.lr * sum(tree.leaf_values(X) for tree in self.trees)

  def predict_proba(self, X):
    return 1 / (1 + np.exp(-self.decision(X)))

  def predict(self, X):
    return (self.decision(X) > 0).astype(int) if self.loss == "logistic" else self.decision(X)


class Stacking:
  """Trains one last model on the other models' predictions, so it learns whom to trust. Takes functions that build models."""
  def __init__(self, make_models, make_final, folds=5):
    self.make_models, self.make_final, self.folds = make_models, make_final, folds

  def fit(self, X, y):
    # the last model must see predictions on rows the first models did not train on, or it trusts whichever memorized best
    fold = np.random.default_rng(0).permutation(len(X)) % self.folds
    features = np.zeros((len(X), len(self.make_models)))
    for f in range(self.folds):
      train, held_out = fold != f, fold == f
      for j, make in enumerate(self.make_models):
        features[held_out, j] = make().fit(X[train], y[train]).predict(X[held_out])
    self.models = [make().fit(X, y) for make in self.make_models]
    self.final = self.make_final().fit(features, y)
    return self

  def predict(self, X):
    return self.final.predict(np.stack([m.predict(X) for m in self.models], axis=1).astype(float))


def permutation_importance(model, X, y, score, rng, repeats=5):
  """How much the score drops when one feature is shuffled. Measure it on held-out rows."""
  base = score(y, model.predict(X))
  drops = np.zeros(X.shape[1])
  for j in range(X.shape[1]):
    for _ in range(repeats):
      shuffled = X.copy()
      shuffled[:, j] = rng.permutation(shuffled[:, j])
      drops[j] += (base - score(y, model.predict(shuffled))) / repeats
  return drops


def _average_depth(n):
  """The average depth of a random tree on n rows, which turns a depth into a score that doesn't depend on n."""
  if n <= 1:
    return 0.0
  harmonic = (1 / np.arange(1, n)).sum()
  return 2 * harmonic - 2 * (n - 1) / n


class IsolationForest:
  """Cuts at random until every row is alone. An outlier has empty space around it, so it takes few cuts."""
  def __init__(self, n_trees=100, sample=256, seed=0):
    self.n_trees, self.sample = n_trees, sample
    self.rng = np.random.default_rng(seed)

  def fit(self, X):
    self.n = min(self.sample, len(X))
    max_depth = int(np.ceil(np.log2(max(self.n, 2))))
    self.trees = [self._grow(X[self.rng.choice(len(X), self.n, replace=False)], 0, max_depth) for _ in range(self.n_trees)]
    return self

  def _grow(self, X, depth, max_depth):
    low, high = X.min(axis=0), X.max(axis=0)
    splittable = np.flatnonzero(high > low)
    if depth == max_depth or len(splittable) == 0:
      return Node(depth + _average_depth(len(X)))  # a leaf stores its depth, plus what more cutting would have added
    f = self.rng.choice(splittable)
    cut = self.rng.uniform(low[f], high[f])
    left = X[:, f] <= cut
    return Node(None, f, cut, self._grow(X[left], depth + 1, max_depth), self._grow(X[~left], depth + 1, max_depth))

  def score(self, X):
    """Near 1 for an outlier, below 0.5 for an ordinary row."""
    depth = np.zeros(len(X))
    for root in self.trees:
      for i, row in enumerate(X):
        node = root
        while node.left:
          node = node.left if row[node.feature] <= node.threshold else node.right
        depth[i] += node.value / self.n_trees
    return 2 ** (-depth / _average_depth(self.n))
