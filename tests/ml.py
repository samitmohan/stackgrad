import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from stackgrad.ml import bayes, cluster, linear, metrics, monitor, prepare, reduce, stats, trees

rng = np.random.default_rng(0)


def blobs(centers, n=60, spread=0.6):
  X = np.concatenate([rng.normal(c, spread, (n, len(c))) for c in centers])
  y = np.repeat(np.arange(len(centers)), n)
  order = rng.permutation(len(X))
  return X[order], y[order]


def rings(n=300):
  """Two classes no straight line can separate."""
  X = rng.uniform(-1, 1, (n, 2))
  return X, ((X ** 2).sum(axis=1) < 0.5).astype(int)


def same_grouping(a, b):
  """Cluster labels are arbitrary names, so compare which rows share one."""
  return ((a[:, None] == a) == (b[:, None] == b)).all()


def test_linear_regression():
  X = rng.normal(size=(80, 4))
  y = X @ [2.0, -1.0, 0.0, 0.5] + 3 + rng.normal(0, 0.1, 80)
  with_ones = np.hstack([X, np.ones((80, 1))])
  want = np.linalg.lstsq(with_ones, y, rcond=None)[0]
  m = linear.LinearRegression().fit(X, y)
  assert np.allclose([*m.w, m.b], want)
  # ridge: the gradient of its loss is 0 at the answer
  m = linear.LinearRegression(l2=5.0).fit(X, y)
  error = m.predict(X) - y
  assert np.allclose(X.T @ error + 5.0 * m.w, 0, atol=1e-8) and abs(error.sum()) < 1e-8
  # lasso's optimality: each used weight has correlation l1 with the error, and each unused one has less
  m = linear.Lasso(l1=0.2).fit(X, y)
  pull = X.T @ (y - m.predict(X)) / len(X)
  used = m.w != 0
  assert not used[2] and np.allclose(pull[used], 0.2 * np.sign(m.w[used])) and (np.abs(pull[~used]) <= 0.2).all()


def test_linear_classifiers():
  X, y = blobs([(0, 0), (3, 3)])
  for model in [linear.LogisticRegression(), linear.LinearSVM(), linear.AveragedPerceptron()]:
    assert metrics.accuracy(y, model.fit(X, y).predict(X)) > 0.97, type(model).__name__
  # logistic regression against torch's second-order optimizer on the same penalized loss
  m = linear.LogisticRegression(steps=5000, l2=0.1).fit(X, y)
  w, b = torch.zeros(2, dtype=torch.float64, requires_grad=True), torch.zeros(1, dtype=torch.float64, requires_grad=True)
  opt = torch.optim.LBFGS([w, b], max_iter=200, tolerance_grad=1e-10)

  def closure():
    opt.zero_grad()
    scores = torch.tensor(X) @ w + b
    loss = torch.nn.functional.binary_cross_entropy_with_logits(scores, torch.tensor(y, dtype=torch.float64)) + 0.05 * (w ** 2).sum()
    loss.backward()
    return loss
  opt.step(closure)
  assert np.allclose([*m.w, m.b], [*w.tolist(), b.item()], atol=1e-4)

  X, y = blobs([(0, 0), (4, 0), (0, 4)])
  assert metrics.accuracy(y, linear.SoftmaxRegression(2, 3).fit(X, y).predict(X)) > 0.97
  online = linear.SoftmaxRegression(2, 3, lr=0.1)
  for i in range(len(X)):
    online.partial_fit(X[i:i + 1], y[i:i + 1])
  assert metrics.accuracy(y, online.predict(X)) > 0.95


def test_bayes_and_neighbors():
  A, B = rng.normal(size=(5, 3)), rng.normal(size=(4, 3))
  for metric, one in [("euclidean", lambda a, b: np.sqrt(((a - b) ** 2).sum())), ("manhattan", lambda a, b: np.abs(a - b).sum()),
                      ("cosine", lambda a, b: 1 - a @ b / np.linalg.norm(a) / np.linalg.norm(b))]:
    assert np.allclose(bayes.distances(A, B, metric), [[one(a, b) for b in B] for a in A])
  X, y = blobs([(0, 0), (3, 3), (0, 5)])
  for model in [bayes.KNN(5), bayes.GaussianNB(), bayes.LDA()]:
    assert metrics.accuracy(y, model.fit(X, y).predict(X)) > 0.95, type(model).__name__
  nb = bayes.GaussianNB().fit(X, y)
  per_class = [torch.distributions.Normal(torch.tensor(m), torch.tensor(v).sqrt()).log_prob(torch.tensor(X)).sum(-1) for m, v in zip(nb.mean, nb.var)]
  want = torch.softmax(torch.stack(per_class, -1) + torch.tensor(nb.prior).log(), -1)
  assert np.allclose(nb.predict_proba(X), want)


def test_trees():
  # the first split against trying every feature and every cut
  X, y = rng.normal(size=(40, 3)).round(1), rng.integers(0, 3, 40)

  def gini(labels):
    return len(labels) * (1 - ((np.bincount(labels, minlength=3) / max(len(labels), 1)) ** 2).sum())
  tree = trees.DecisionTreeClassifier(max_depth=1).fit(X, y)
  left = X[:, tree.root.feature] <= tree.root.threshold
  slow = min(gini(y[X[:, f] <= t]) + gini(y[X[:, f] > t]) for f in range(3) for t in X[:, f])
  assert np.isclose(gini(y[left]) + gini(y[~left]), slow)

  target = rng.normal(size=40)
  tree = trees.DecisionTreeRegressor(max_depth=1).fit(X, target)
  slow = min(((target - np.where(X[:, f] <= t, target[X[:, f] <= t].mean(), target[X[:, f] > t].mean() if (X[:, f] > t).any() else 0)) ** 2).sum()
             for f in range(3) for t in X[:, f])
  assert np.isclose(((tree.predict(X) - target) ** 2).sum(), slow)

  X, y = rings(600)
  train, test = slice(0, 400), slice(400, None)
  assert metrics.accuracy(y[test], linear.LogisticRegression().fit(X[train], y[train]).predict(X[test])) < 0.75  # it is not linear
  for name, model in [("tree", trees.DecisionTreeClassifier(8)), ("forest", trees.RandomForest(30)), ("adaboost", trees.AdaBoost(200)),
                      ("boosting", trees.GradientBoosting(60, 0.3, loss="logistic"))]:
    score = metrics.accuracy(y[test], model.fit(X[train], y[train]).predict(X[test]))
    print(f"       {name:9s} {score:.3f}")
    assert score > 0.88, name
    if name == "forest":
      assert abs(model.out_of_bag_accuracy - score) < 0.05

  curve = np.sin(3 * X[:, 0]) + X[:, 1]
  fit = trees.GradientBoosting(100).fit(X[train], curve[train])
  assert metrics.regression_scores(curve[test], fit.predict(X[test]))["r2"] > 0.95
  # one leaf, squared loss: the step is the average error, shrunk by n / (n + l2)
  leaf = trees._BoostedTree(0, l2=3.0, min_gain=0.0).leaf_value(np.stack([curve, np.ones(len(curve))], axis=1))
  assert np.isclose(leaf, -curve.sum() / (len(curve) + 3))


def test_stacking_importance_outliers():
  X, y = rings(400)
  stack = trees.Stacking([lambda: bayes.KNN(5), lambda: linear.LogisticRegression(), lambda: trees.DecisionTreeClassifier(6)],
                         lambda: linear.LogisticRegression())
  assert metrics.accuracy(y[300:], stack.fit(X[:300], y[:300]).predict(X[300:])) > 0.9
  X = np.hstack([X, rng.normal(size=(400, 1))])  # a useless third feature
  forest = trees.RandomForest(20).fit(X[:300], y[:300])
  drop = trees.permutation_importance(forest, X[300:], y[300:], metrics.accuracy, rng)
  assert drop[:2].min() > 0.1 > drop[2]
  normal = rng.normal(size=(200, 2))
  score = trees.IsolationForest(50).fit(normal).score(np.array([[0.0, 0.0], [6.0, 6.0]]))
  assert score[0] < 0.5 and score[1] > 0.65


def test_clustering():
  X, y = blobs([(0, 0), (6, 0), (0, 6)], n=30, spread=0.5)
  km = cluster.KMeans(3).fit(X)
  assert same_grouping(km.predict(X), y)
  assert same_grouping(cluster.GMM(3).fit(X).predict(X), y)
  for linkage in ["single", "complete", "average"]:
    assert same_grouping(cluster.agglomerative(X, 3, linkage), y)
  # overlapping, stretched clusters: the likelihood climbs every step
  stretched = np.concatenate([rng.normal(size=(100, 2)) * [4, 0.5], rng.normal(size=(100, 2)) * [0.5, 4]])
  assert (np.diff(cluster.GMM(2, steps=40).fit(stretched).history) > -1e-9).all()
  # a ring around a blob: k-means cuts it in half, DBSCAN follows it
  angle = np.linspace(0, 2 * np.pi, 100, endpoint=False)
  ring = np.concatenate([np.stack([5 * np.cos(angle), 5 * np.sin(angle)], axis=1), rng.normal(0, 0.3, (50, 2)), [[20.0, 20.0]]])
  truth = np.array([0] * 100 + [1] * 50 + [-1])
  assert (cluster.dbscan(ring, 0.8, 4) == truth).all()
  assert not same_grouping(cluster.KMeans(2).fit(ring[:150]).predict(ring[:150]), truth[:150])


def test_dimension_reduction():
  X = rng.normal(size=(100, 5)) * [5, 3, 1, 0.1, 0.1]
  pca = reduce.PCA(2).fit(X)
  variance = np.sort(np.linalg.eigvalsh(np.cov(X.T)))[::-1]
  assert np.allclose(pca.explained, variance[:2] / variance.sum())
  assert np.allclose(np.cov(pca.transform(X).T), np.diag(variance[:2]))  # the new columns are uncorrelated
  assert np.allclose(reduce.PCA(5).fit(X).inverse(reduce.PCA(5).fit(X).transform(X)), X)

  X, y = blobs([(0,) * 10, (5,) * 10, (-5,) * 10], n=25)
  P = reduce.tsne_affinities(X, perplexity=10)
  assert np.isclose(P.sum(), 1) and np.allclose(P, P.T)
  plane = reduce.tsne(X, perplexity=10, steps=300)
  assert metrics.accuracy(y, bayes.KNN(5).fit(plane, y).predict(plane)) == 1.0


def test_metrics():
  y = np.array([1, 0, 1, 1, 0, 0, 1, 0])
  s = np.array([0.9, 0.8, 0.7, 0.7, 0.7, 0.2, 0.1, 0.05])
  pairs = [(a > b) + 0.5 * (a == b) for a in s[y == 1] for b in s[y == 0]]
  assert np.isclose(metrics.roc_auc(y, s), np.mean(pairs))
  # thresholds 0.9, 0.8, 0.7, 0.2, 0.1: recall 1/4, 1/4, 3/4, 3/4, 1 at precision 1, 1/2, 3/5, 1/2, 4/7
  assert np.isclose(metrics.average_precision(y, s), 1 / 4 * 1 + 1 / 2 * 3 / 5 + 1 / 4 * 4 / 7)
  predicted = (s >= 0.5).astype(int)
  assert metrics.confusion_matrix(y, predicted).tolist() == [[2, 2], [1, 3]]
  assert np.allclose(metrics.precision_recall_f1(y, predicted), (3 / 5, 3 / 4, 2 / 3))
  assert metrics.pick_threshold(y, s, 0.6) == 0.7 and metrics.pick_threshold(1 - y, s, 0.99) is None
  many, guess = rng.integers(0, 3, 50), rng.integers(0, 3, 50)
  assert np.isclose(metrics.f1_averages(many, guess, 3)["micro"], metrics.accuracy(many, guess))
  want = torch.nn.functional.binary_cross_entropy(torch.tensor(s), torch.tensor(y, dtype=torch.float64)).item()
  assert np.isclose(metrics.log_loss(y, s), want)
  assert metrics.slice_scores(y, predicted, np.array(list("aabbaabb"))) == {"a": (0.5, 4), "b": (0.75, 4)}
  got = metrics.regression_scores(np.array([1.0, 2, 3]), np.array([1.0, 2, 5]))
  assert np.isclose(got["mae"], 2 / 3) and np.isclose(got["rmse"], np.sqrt(4 / 3)) and got["r2"] == -1.0
  assert np.isclose(metrics.perplexity(np.log(np.full(7, 1 / 50))), 50)


def test_calibration():
  p = rng.random(20_000)
  y = (rng.random(20_000) < p).astype(int)
  assert metrics.expected_calibration_error(y, p) < 0.02
  overconfident = p ** 3
  assert metrics.expected_calibration_error(y, overconfident) > 0.1
  fixed = metrics.IsotonicCalibration().fit(overconfident[:10_000], y[:10_000]).predict(overconfident[10_000:])
  assert metrics.expected_calibration_error(y[10_000:], fixed) < 0.03
  # PAV against the definition: the best non-decreasing fit is a max over starts of a min over ends of averages
  few = rng.integers(0, 2, 12).astype(float)
  curve = metrics.IsotonicCalibration().fit(np.arange(12.0), few).rate
  slow = [max(min(few[a:b + 1].mean() for b in range(i, 12)) for a in range(i + 1)) for i in range(12)]
  assert np.allclose(curve, slow)
  # 2% positives, 10% of the negatives kept: training odds are 10 times too high
  assert np.isclose(metrics.undo_downsampling(0.02 / (0.02 + 0.98 * 0.1), 0.1), 0.02)


def test_preparation():
  X = np.array([[1.0, np.nan], [3.0, 4.0], [np.nan, 8.0]])
  assert np.allclose(prepare.MedianImputer().fit(X).transform(X), [[1, 6, 0, 1], [3, 4, 0, 0], [2, 8, 1, 0]])
  Z = rng.normal(3, 5, (50, 2))
  scaled = prepare.StandardScaler().fit(Z).transform(Z)
  assert np.allclose(scaled.mean(axis=0), 0) and np.allclose(scaled.std(axis=0), 1)
  squeezed = prepare.MinMaxScaler().fit(Z).transform(Z)
  assert squeezed.min() == 0 and squeezed.max() == 1
  hot = prepare.OneHotEncoder().fit(np.array(["b", "a"])).transform(["a", "c"])
  assert hot.tolist() == [[1, 0], [0, 0]]

  # 500 categories that mean nothing: encoding a row with its own label makes them look useful
  category, y = rng.integers(0, 500, 1000), rng.integers(0, 2, 1000)
  leaky = metrics.roc_auc(y, prepare.TargetEncoder(1.0).fit(category, y).transform(category))
  honest = metrics.roc_auc(y, prepare.TargetEncoder(1.0).fit_transform(category, y))
  print(f"       a useless feature's AUC: {leaky:.2f} leaky, {honest:.2f} out of fold")
  assert leaky > 0.75 and abs(honest - 0.5) < 0.06


def test_splits():
  held = [h for _, h in prepare.k_fold(23, 5)]
  assert sorted(np.concatenate(held)) == list(range(23))
  assert all(not set(t) & set(h) and len(t) + len(h) == 23 for t, h in prepare.k_fold(23, 5))
  y = np.array([0] * 95 + [1] * 5)
  train, test = prepare.stratified_split(y)
  assert y[test].sum() == 1 and y[train].sum() == 4 and len(test) == 20
  groups = rng.integers(0, 10, 100)
  train, test = prepare.group_split(groups)
  assert not set(groups[train]) & set(groups[test]) and len(train) + len(test) == 100
  train, test = prepare.time_split(np.arange(10), cutoff=7, gap=2)
  assert train.tolist() == [0, 1, 2, 3, 4] and test.tolist() == [7, 8, 9]
  joined = prepare.point_in_time_join([5, 10, 1], [10, 2, 7], [30.0, 10.0, 20.0])
  assert joined[:2].tolist() == [10.0, 30.0] and np.isnan(joined[2])


def test_statistics():
  assert abs(stats.normal_quantile(0.975) - 1.959964) < 1e-6
  n = 100_000
  samples = [
      (stats.sample_bernoulli(0.3, n, rng), 0.3, 0.21),
      (stats.sample_binomial(10, 0.3, n, rng), 3, 2.1),
      (stats.sample_exponential(2.0, n, rng), 0.5, 0.25),
      (stats.sample_poisson(3.0, n // 10, rng), 3, 3),
      (stats.sample_normal(n, rng), 0, 1),
  ]
  for x, mean, var in samples:
    assert abs(x.mean() - mean) < 0.08 and abs(x.var() - var) < 0.2
  # means of 50 draws from a lopsided distribution are close to normal, with spread std / sqrt(50)
  means = stats.sample_means(lambda size: stats.sample_exponential(1.0, size, rng), 50, 5000)
  z = (means - 1) * np.sqrt(50)
  assert abs(z.std() - 1) < 0.05 and abs((np.abs(z) < 1.96).mean() - 0.95) < 0.02

  assert np.isclose(stats.bayes(0.001, 0.99, 0.01), 0.0901639)
  assert stats.beta_update(1, 1, 7, 3) == (8, 4)
  mean, var = stats.normal_mle(rng.normal(5, 2, n))
  assert abs(mean - 5) < 0.05 and abs(var - 4) < 0.1


def test_hypothesis_tests():
  z, p = stats.z_test_proportions(100, 1000, 130, 1000)
  assert abs(z - 2.1027) < 1e-3 and abs(p - 0.0355) < 1e-3
  same, shifted = rng.normal(0, 1, 40), rng.normal(1.2, 1, 40)
  assert stats.permutation_test(same, shifted, rng, 2000) < 0.01 and stats.permutation_test(same, same.copy(), rng, 500) == 1.0
  # a 95% interval should hold the true value about 95% of the time
  covered = 0
  for _ in range(200):
    low, high = stats.bootstrap_interval(rng.normal(0, 1, 60), np.mean, rng, repeats=300)
    covered += low <= 0 <= high
  assert covered / 200 > 0.88

  # run the experiment the sample size promises: a real lift should be caught about 80% of the time, a tie called 5%
  n = stats.ab_sample_size(0.10, 0.11)
  assert 14_700 < n < 14_800
  caught = np.mean([stats.z_test_proportions(rng.binomial(n, 0.10), n, rng.binomial(n, 0.11), n)[1] < 0.05 for _ in range(2000)])
  fooled = np.mean([stats.z_test_proportions(rng.binomial(n, 0.10), n, rng.binomial(n, 0.10), n)[1] < 0.05 for _ in range(2000)])
  print(f"       A/B with {n} per arm: catches the lift {caught:.0%}, false alarms {fooled:.0%}")
  assert abs(caught - 0.8) < 0.04 and abs(fooled - 0.05) < 0.02
  assert stats.benjamini_hochberg([0.001, 0.9, 0.015, 0.025, 0.5]).tolist() == [True, False, True, True, False]
  assert not stats.benjamini_hochberg([0.04, 0.9, 0.8, 0.7]).any()  # 0.04 alone among four tests is not enough


def test_monitoring():
  reference = rng.normal(size=5000)
  assert monitor.psi(reference, rng.normal(size=5000)) < 0.02 and monitor.psi(reference, rng.normal(1, 1, 5000)) > 0.25
  assert monitor.ks_statistic(reference, reference) == 0 and monitor.ks_statistic(np.zeros(3), np.ones(3)) == 1
  schema = {"age": (int, 0, 120), "score": (float, 0.0, 1.0)}
  assert monitor.validate({"age": 30, "score": 0.5}, schema) == []
  assert len(monitor.validate({"age": True, "score": float("nan"), "extra": 1}, schema)) == 3
  skew = monitor.serving_skew({"a": np.array([1.0, 2, np.nan])}, {"a": np.array([1.0, 5, np.nan])})
  assert np.isclose(skew["a"], 1 / 3)
  shadow = monitor.Shadow(lambda x: x > 0, lambda x: 1 / x > 0.5)
  assert [shadow.predict(x) for x in [1, 3, 0]] == [True, True, False]
  assert (shadow.requests, shadow.disagreements, shadow.errors) == (3, 1, 1)
  live = {"x": rng.normal(2, 1, 5000)}
  assert monitor.should_retrain({"x": reference}, live, 0.80, 0.90) == ["x drifted", "score fell from 0.900 to 0.800"]


if __name__ == "__main__":
  for name, test in list(globals().items()):
    if name.startswith("test_"):
      test()
      print(f"[ok]   {name[5:].replace('_', ' ')}")
