import math

import numpy as np

# Probability and statistics, mostly by simulation. When a formula is hard to trust, sample 100,000 times and count.


def normal_cdf(z):
  """The chance that a standard normal lands below z."""
  return 0.5 * (1 + math.erf(z / math.sqrt(2)))


def normal_quantile(p):
  """The z with P(Z < z) = p, found by halving the range. normal_quantile(0.975) is the famous 1.96."""
  low, high = -40.0, 40.0
  for _ in range(100):
    middle = (low + high) / 2
    if normal_cdf(middle) < p:
      low = middle
    else:
      high = middle
  return (low + high) / 2


# --- distributions, each built from uniform random numbers ---

def sample_bernoulli(p, n, rng):
  return (rng.random(n) < p).astype(int)


def sample_binomial(trials, p, n, rng):
  """Successes in `trials` coin flips. Mean trials * p, variance trials * p * (1 - p)."""
  return (rng.random((n, trials)) < p).sum(axis=1)


def sample_exponential(rate, n, rng):
  """The wait for the next event. Inverse transform: put a uniform through the inverse of the CDF."""
  return -np.log(1 - rng.random(n)) / rate


def sample_poisson(rate, n, rng):
  """How many events fit in one unit of time, when each one waits exponentially after the last."""
  counts = np.zeros(n, int)
  for i in range(n):
    clock = sample_exponential(rate, 1, rng)[0]
    while clock < 1:
      counts[i] += 1
      clock += sample_exponential(rate, 1, rng)[0]
  return counts


def sample_normal(n, rng):
  """Box-Muller: a random angle and a random radius give a point whose x is normal."""
  return np.sqrt(-2 * np.log(1 - rng.random(n))) * np.cos(2 * np.pi * rng.random(n))


def sample_means(draw, size, repeats):
  """The means of many samples. The central limit theorem: they look normal, whatever `draw` looks like."""
  return np.array([draw(size).mean() for _ in range(repeats)])


# --- Bayes and maximum likelihood ---

def bayes(prior, hit_rate, false_alarm_rate):
  """P(sick | positive test). A 99% accurate test for a 1-in-1000 disease is still wrong most times it fires."""
  positive = prior * hit_rate + (1 - prior) * false_alarm_rate
  return prior * hit_rate / positive


def beta_update(a, b, successes, failures):
  """Belief about a rate, held as Beta(a, b): each success adds 1 to a, each failure 1 to b. The mean is a / (a + b)."""
  return a + successes, b + failures


def normal_mle(x):
  """The mean and variance that make the data most likely. It divides by n, so the variance comes out slightly small."""
  return x.mean(), ((x - x.mean()) ** 2).mean()


# --- hypothesis tests. A p-value is how often chance alone would give a result at least this extreme. ---

def z_test_proportions(successes_a, n_a, successes_b, n_b):
  """Do two rates differ? Returns (z, two-sided p-value)."""
  rate_a, rate_b = successes_a / n_a, successes_b / n_b
  pooled = (successes_a + successes_b) / (n_a + n_b)  # if there were no difference, both would share this rate
  standard_error = math.sqrt(pooled * (1 - pooled) * (1 / n_a + 1 / n_b))
  z = (rate_b - rate_a) / standard_error
  return z, 2 * (1 - normal_cdf(abs(z)))


def permutation_test(a, b, rng, repeats=10_000):
  """Do two groups have different means? Shuffle who is in which group and count how often the gap is as big."""
  gap = abs(a.mean() - b.mean())
  both = np.concatenate([a, b])
  extreme = 0
  for _ in range(repeats):
    shuffled = rng.permutation(both)
    extreme += abs(shuffled[:len(a)].mean() - shuffled[len(a):].mean()) >= gap - 1e-12
  return (extreme + 1) / (repeats + 1)  # +1 counts the real grouping, so p is never 0


def bootstrap_interval(x, statistic, rng, repeats=2000, confidence=0.95):
  """A confidence interval for any statistic: resample the data with replacement and see how much the answer moves."""
  values = [statistic(x[rng.integers(0, len(x), len(x))]) for _ in range(repeats)]
  tail = (1 - confidence) / 2
  low, high = np.quantile(values, [tail, 1 - tail])
  return float(low), float(high)


# --- A/B tests ---

def ab_sample_size(base_rate, new_rate, alpha=0.05, power=0.8):
  """Users per arm needed to detect a move from base_rate to new_rate. Half the effect needs about four times the users."""
  z_alpha = normal_quantile(1 - alpha / 2)  # how rarely we accept calling a tie a win
  z_power = normal_quantile(power)          # how often we want to catch a real win
  variance = base_rate * (1 - base_rate) + new_rate * (1 - new_rate)
  return math.ceil((z_alpha + z_power) ** 2 * variance / (new_rate - base_rate) ** 2)


def benjamini_hochberg(p_values, false_discovery_rate=0.05):
  """Which of many tests to believe. At p < 0.05, twenty useless ideas give one "win" on average."""
  p = np.asarray(p_values)
  order = np.argsort(p)
  limit = false_discovery_rate * np.arange(1, len(p) + 1) / len(p)
  passing = np.flatnonzero(p[order] <= limit)
  believe = np.zeros(len(p), bool)
  if len(passing):
    believe[order[:passing[-1] + 1]] = True
  return believe
