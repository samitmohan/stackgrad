import numpy as np

from . import functional as F
from .layers import Linear, SwiGLU
from .module import Module
from .tensor import cat


class MoE(Module):
  """Mixture of experts: a router sends each token to its top_k feed-forward networks, so most weights sit out each token."""
  def __init__(self, d_model, d_ff, n_experts=4, top_k=2):
    super().__init__()
    assert top_k <= n_experts, "a token can't visit more experts than there are"
    self.n_experts, self.top_k = n_experts, top_k
    self.router = Linear(d_model, n_experts, bias=False)
    self.experts = [SwiGLU(d_model, d_ff) for _ in range(n_experts)]
    self.aux_loss = None  # set by forward: add a little of it to the training loss

  def forward(self, x):
    tokens = x.reshape(-1, x.shape[-1])                                 # (N, D)
    N, K = tokens.shape[0], self.top_k
    probs = F.softmax(self.router(tokens))                              # (N, n_experts)

    # which experts each token visits is a choice, not a number, so no gradient flows through it
    chosen = np.argsort(-probs.numpy(), axis=-1)[:, :K]                 # (N, K)
    weights = probs[np.arange(N)[:, None], chosen]                      # (N, K): the router learns through these
    weights = weights / weights.sum(axis=-1, keepdims=True)

    # a visit is one (token, expert) pair; run each expert once, on all of its visits together
    visit_token, visit_expert = np.repeat(np.arange(N), K), chosen.reshape(-1)
    outputs, order = [], []
    for e, expert in enumerate(self.experts):
      visits = np.flatnonzero(visit_expert == e)
      if len(visits):
        outputs.append(expert(tokens[visit_token[visits]]))
        order.append(visits)
    back = np.argsort(np.concatenate(order))                            # from expert order back to token order
    y = cat(outputs)[back].reshape(N, K, -1)                            # (N, K, D)

    self.aux_loss = self.load_balancing_loss(probs, chosen)
    return (y * weights.unsqueeze(-1)).sum(axis=1).reshape(*x.shape)

  def load_balancing_loss(self, probs, chosen):
    """1.0 when every expert gets an equal share, up to n_experts when one takes all (Switch Transformer, eq. 4)."""
    # without it the router feeds the expert that is ahead, which trains more and gets further ahead
    share = np.bincount(chosen.reshape(-1), minlength=self.n_experts) / chosen.size
    return self.n_experts * (probs.mean(axis=0) * share.astype(np.float32)).sum()
