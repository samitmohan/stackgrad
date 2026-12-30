import numpy as np

# Models that score a row by a weighted sum, w . x + b. They differ only in the loss that picks w.
# Plain NumPy with the gradients written out, so every formula is on the page. X is (rows, features), y is (rows,).


class LinearRegression:
  """Least squares, solved exactly. `l2` above 0 makes it ridge regression, which pulls the weights toward 0."""
  def __init__(self, l2=0.0):
    self.l2 = l2

  def fit(self, X, y):
    # the error is smallest where its gradient, X^T (X w - y) + l2 w, is 0. Rearranged: (X^T X + l2 I) w = X^T y
    X = np.column_stack([X, np.ones(len(X))])  # a feature that is always 1, so its weight is the bias
    penalty = self.l2 * np.eye(X.shape[1])
    penalty[-1, -1] = 0                        # the bias only shifts the line, so leave it free
    w = np.linalg.solve(X.T @ X + penalty, X.T @ y)  # shortcut: no single answer if one feature repeats another, set l2 above 0 then
    self.w, self.b = w[:-1], w[-1]
    return self

  def predict(self, X):
    return X @ self.w + self.b


class Lasso(LinearRegression):
  """Least squares with an absolute-value penalty, which sets useless weights to exactly 0."""
  def __init__(self, l1=0.1, steps=200):
    self.l1, self.steps = l1, steps

  def fit(self, X, y):
    # |w| has no slope at 0, so instead of a gradient step, solve for one weight at a time with the others held still
    n, d = X.shape
    x_mean, y_mean = X.mean(axis=0), y.mean()
    Xc, yc = X - x_mean, y - y_mean
    self.w = np.zeros(d)
    for _ in range(self.steps):
      for j in range(d):
        others = yc - Xc @ self.w + Xc[:, j] * self.w[j]  # what the other features leave unexplained
        pull = Xc[:, j] @ others / n
        size = max((Xc[:, j] ** 2).mean(), 1e-12)
        # ridge shrinks a weight by a fraction, so it never arrives at 0. This subtracts a fixed amount, so it does
        self.w[j] = np.sign(pull) * max(abs(pull) - self.l1, 0) / size
    self.b = y_mean - x_mean @ self.w
    return self


def sigmoid(z):
  return 1 / (1 + np.exp(-np.clip(z, -500, 500)))


def softmax(z):
  e = np.exp(z - z.max(axis=1, keepdims=True))  # the largest exponent is now 0, so nothing overflows
  return e / e.sum(axis=1, keepdims=True)


class LogisticRegression:
  """The probability of class 1: sigmoid(w . x + b), trained by gradient descent on log loss."""
  def __init__(self, lr=0.5, steps=1000, l2=0.0):
    self.lr, self.steps, self.l2 = lr, steps, l2

  def fit(self, X, y):
    self.w, self.b = np.zeros(X.shape[1]), 0.0
    for _ in range(self.steps):
      error = self.predict_proba(X) - y  # the gradient of log loss through a sigmoid is just prediction - label
      self.w -= self.lr * (X.T @ error / len(X) + self.l2 * self.w)
      self.b -= self.lr * error.mean()
    return self

  def predict_proba(self, X):
    return sigmoid(X @ self.w + self.b)

  def predict(self, X):
    return (self.predict_proba(X) >= 0.5).astype(int)


class SoftmaxRegression:
  """Logistic regression for K classes: one weight column per class, and softmax in place of sigmoid."""
  def __init__(self, n_features, n_classes, lr=0.5):
    self.W, self.b, self.lr = np.zeros((n_features, n_classes)), np.zeros(n_classes), lr

  def partial_fit(self, X, y):
    """One step on whatever rows just arrived, so it can learn from a stream it never stores."""
    error = self.predict_proba(X)
    error[np.arange(len(y)), y] -= 1  # prediction - one-hot label
    self.W -= self.lr * X.T @ error / len(X)
    self.b -= self.lr * error.mean(axis=0)

  def fit(self, X, y, steps=500):
    for _ in range(steps):
      self.partial_fit(X, y)
    return self

  def predict_proba(self, X):
    return softmax(X @ self.W + self.b)

  def predict(self, X):
    return self.predict_proba(X).argmax(axis=1)


class LinearSVM:
  """Separates two classes with the widest gap it can. Only rows inside the gap, or on the wrong side, move the line."""
  def __init__(self, l2=0.01, steps=2000):
    self.l2, self.steps = l2, steps

  def fit(self, X, y):
    sign = np.where(y == 1, 1.0, -1.0)
    self.w, self.b = np.zeros(X.shape[1]), 0.0
    for step in range(1, self.steps + 1):
      lr = 1 / (self.l2 * (step + 100))
      # hinge loss is max(0, 1 - sign * score): 0 for a row that is right by a margin of 1 or more, so it has no gradient
      inside = sign * self.decision(X) < 1
      self.w -= lr * (self.l2 * self.w - (sign[inside] @ X[inside]) / len(X))
      self.b += lr * sign[inside].sum() / len(X)
    return self

  def decision(self, X):
    return X @ self.w + self.b

  def predict(self, X):
    return (self.decision(X) > 0).astype(int)


class AveragedPerceptron:
  """On a mistake, add the row to w or subtract it. Averaging every w along the way stops the last few rows from deciding."""
  def __init__(self, epochs=10):
    self.epochs = epochs

  def fit(self, X, y):
    w, b = np.zeros(X.shape[1]), 0.0
    w_sum, b_sum = np.zeros(X.shape[1]), 0.0
    for _ in range(self.epochs):
      for row, label in zip(X, np.where(y == 1, 1, -1)):
        if label * (row @ w + b) <= 0:
          w, b = w + label * row, b + label
        w_sum += w
        b_sum += b
    n = self.epochs * len(X)
    self.w, self.b = w_sum / n, b_sum / n
    return self

  def predict(self, X):
    return (X @ self.w + self.b > 0).astype(int)
