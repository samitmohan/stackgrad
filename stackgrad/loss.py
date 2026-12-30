import numpy as np

from . import functional as F
from .tensor import Tensor, where

# --- regression ---

def mse_loss(input, target):
  """Mean squared error between predictions and targets."""
  return ((input - target) ** 2).mean()


def smooth_l1_loss(input, target, beta=1.0):
  """Squared error up close, absolute error past `beta`, so one bad box can't dominate the gradient."""
  error = (input - target).abs()
  return where(error < beta, 0.5 * error ** 2 / beta, error - 0.5 * beta).mean()


# --- classification ---

def bce_loss(input, target):
  """Binary cross-entropy on probabilities. Prefer bce_with_logits: here the clamp zeroes the gradient of a confident mistake."""
  p = input.clamp(1e-7, 1 - 1e-7)
  return -(target * p.log() + (1.0 - target) * (1.0 - p).log()).mean()


def bce_with_logits(logits, target, reduction="mean"):
  """Binary cross-entropy on raw scores: never takes log(0), and its gradient is always sigmoid(z) - y."""
  # -y log s(z) - (1 - y) log(1 - s(z)) simplifies to max(z, 0) - y z + log(1 + e^-|z|), where no exponent is positive
  size = logits.abs()
  larger = (logits + size) / 2  # max(z, 0), written so that its slope at z = 0 cancels size's and leaves sigmoid(0) - y
  loss = larger - logits * target + (1.0 + (-size).exp()).log()
  return loss.mean() if reduction == "mean" else loss


def cross_entropy_loss(input, target, label_smoothing=0.0):
  """Softmax cross-entropy over the last axis; `target` holds class indices or one-hot rows."""
  n_classes = input.shape[-1]
  log_probs = F.log_softmax(input, axis=-1).reshape(-1, n_classes)
  target = target.numpy() if isinstance(target, Tensor) else np.asarray(target)
  if target.shape == input.shape:
    loss = -(log_probs * target.reshape(-1, n_classes)).sum() / log_probs.shape[0]
  else:
    # a one-hot row keeps only the true class's term, so read that one number instead of multiplying by zeros
    labels = target.reshape(-1).astype(np.int64)
    loss = -log_probs[np.arange(len(labels)), labels].mean()
  if label_smoothing:  # give a little of the target to every class, so the model never needs infinite logits
    loss = (1 - label_smoothing) * loss - label_smoothing * log_probs.mean()
  return loss


def focal_loss(logits, target, alpha=0.25, gamma=2.0):
  """BCE scaled down where the model is already right, so a detector's thousands of easy background anchors don't drown
  its few objects. A sum: divide by the number of objects."""
  p = logits.sigmoid()
  p_correct = p * target + (1.0 - p) * (1.0 - target)  # the probability given to the true label
  balance = alpha * target + (1.0 - alpha) * (1.0 - target)
  return (balance * (1.0 - p_correct) ** gamma * bce_with_logits(logits, target, reduction="none")).sum()


def dice_loss(logits, target, eps=1.0):
  """1 - overlap / size of two masks. It scores the shape as a whole, so a tiny object counts as much as a big background."""
  p = logits.sigmoid()
  overlap = (p * target).sum()
  return 1.0 - (2.0 * overlap + eps) / (p.sum() + target.sum() + eps)


# --- comparing two models, or two kinds of input ---

def kl_divergence(log_p, log_q):
  """KL(p || q), averaged over rows: the extra nats paid for believing q when the truth is p."""
  return (log_p.exp() * (log_p - log_q)).sum(axis=-1).mean()


def distillation_loss(student_logits, teacher_logits, labels, temperature=4.0, alpha=0.5):
  """Learn from the true label and from the teacher's full distribution, softened so its near-misses show."""
  teacher = F.log_softmax(teacher_logits.detach() / temperature)
  student = F.log_softmax(student_logits / temperature)
  # softening shrinks gradients by temperature^2, so scale them back
  soft = kl_divergence(teacher, student) * temperature ** 2
  return alpha * soft + (1 - alpha) * cross_entropy_loss(student_logits, labels)


def _unit(x):
  return x / ((x * x).sum(axis=-1, keepdims=True) + 1e-12) ** 0.5


def clip_loss(images, texts, scale=100.0):
  """Row i of `images` matches row i of `texts`: pick the right text for each image, and the right image for each text."""
  similarity = _unit(images) @ _unit(texts).T * scale
  matches = np.arange(similarity.shape[0])
  return (cross_entropy_loss(similarity, matches) + cross_entropy_loss(similarity.T, matches)) / 2


def siglip_loss(images, texts, scale=10.0, bias=-10.0):
  """CLIP without the softmax: every (image, text) pair is its own yes/no question, so no pair needs the whole batch."""
  similarity = _unit(images) @ _unit(texts).T * scale + bias
  n = similarity.shape[0]
  return bce_with_logits(similarity, np.eye(n, dtype=np.float32), reduction="none").sum() / n
