import numpy as np

from . import functional as F
from .loss import kl_divergence
from .tensor import where

# Teaching a language model what people prefer. The losses take one number per reply or per token, so they work with any
# model. train_grpo.py runs GRPO, the fourth method in this family, on real math problems.


def reply_log_probs(model, ids, reply_mask):
  """The log probability of each token under the model, (B, T - 1), and the mask of the ones that belong to the reply."""
  log_probs = F.log_softmax(model(ids[:, :-1]))
  B, T = ids.shape[0], ids.shape[1] - 1
  # position t predicts token t + 1, so targets and mask both shift by one
  chosen = log_probs[np.arange(B)[:, None], np.arange(T), ids[:, 1:]]
  return chosen, reply_mask[:, 1:].astype(np.float32)


def reward_loss(better, worse):
  """Bradley-Terry: P(better beats worse) = sigmoid(difference of their rewards). Trains a reward model on pairs."""
  return softplus(worse - better).mean()  # -log sigmoid(x) = softplus(-x)


def softplus(x):
  """log(1 + e^x), written so that a large x doesn't overflow."""
  size = x.abs()
  return (x + size) / 2 + (1.0 + (-size).exp()).log()


def dpo_loss(better, worse, ref_better, ref_worse, beta=0.1):
  """Direct preference optimization: the reward model and the policy in one loss, with no sampling.

  Each argument holds one summed reply log probability per pair; `ref_` ones come from the model before training.
  """
  # how much more likely each reply became since training began plays the part of its reward
  gain_better, gain_worse = better - ref_better, worse - ref_worse
  return reward_loss(beta * gain_better, beta * gain_worse)


def ppo_loss(log_probs, old_log_probs, advantages, mask, clip=0.2):
  """Policy gradient on replies sampled a few updates ago, which stops pushing once a token's probability moved by `clip`."""
  ratio = (log_probs - old_log_probs).exp()  # reweights old samples to the current policy
  push = ratio * advantages
  capped = ratio.clamp(1 - clip, 1 + clip) * advantages
  worst = where(push < capped, push, capped)  # the smaller one, so clipping can only take away a reason to move
  return -(worst * mask).sum() / mask.sum()


def advantages_from_values(rewards, values, gamma=1.0, lam=0.95):
  """Generalized advantage estimation: was each step better than the value model expected? One reply, one reward per token."""
  advantages, running = np.zeros(len(rewards), np.float32), 0.0
  for t in reversed(range(len(rewards))):
    next_value = values[t + 1] if t + 1 < len(rewards) else 0.0
    surprise = rewards[t] + gamma * next_value - values[t]
    running = surprise + gamma * lam * running  # lam trades noise (1: wait for the real reward) for bias (0: trust values)
    advantages[t] = running
  return advantages


def drift_penalty(log_probs, ref_log_probs, beta=0.1):
  """Keeps the policy near where it started, full distributions in: reward models are easy to fool far from their data."""
  return beta * kl_divergence(log_probs, ref_log_probs)
