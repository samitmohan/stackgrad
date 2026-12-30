# Back-of-the-envelope sizes of a transformer. An interviewer asks "will it fit?" before "how does it work?".


def parameters(vocab, d_model, n_layers, n_heads, d_ff, n_kv_heads=None, head_dim=None, tied=False):
  """Weights in a TransformerLM: attention, SwiGLU and two norms per layer, then a final norm and the embedding tables."""
  n_kv_heads, head_dim = n_kv_heads or n_heads, head_dim or d_model // n_heads
  attention = 2 * d_model * n_heads * head_dim + 2 * d_model * n_kv_heads * head_dim  # q and out, then k and v
  feed_forward = 3 * d_model * d_ff
  norms = 2 * d_model
  tables = vocab * d_model * (1 if tied else 2)
  return n_layers * (attention + feed_forward + norms) + d_model + tables


def forward_flops(n_params, tokens, n_layers, n_heads, head_dim):
  """Flops to read `tokens` tokens: every weight multiplies and adds once per token, and every token scores every key."""
  weights = 2 * n_params * tokens
  scores = 2 * 2 * n_layers * n_heads * head_dim * tokens ** 2  # q @ k.T, then the weighted sum of v
  return weights + scores


def training_flops(*args):
  """Backward costs about two forwards: one matmul for the input's gradient and one for the weight's."""
  return 3 * forward_flops(*args)


def kv_cache_bytes(tokens, n_layers, n_kv_heads, head_dim, batch=1, bytes_per_number=2):
  """A key and a value per head, layer and token. MHA has n_kv_heads = n_heads, GQA a few, MQA one."""
  return 2 * n_layers * n_kv_heads * head_dim * tokens * batch * bytes_per_number


def mla_cache_bytes(tokens, n_layers, latent, rope_dim, batch=1, bytes_per_number=2):
  """Multi-head latent attention (DeepSeek) caches one small vector per token and rebuilds every head's k and v from it."""
  return n_layers * (latent + rope_dim) * tokens * batch * bytes_per_number  # rope_dim: a bit of k can't be compressed


def training_bytes_per_worker(n_params, workers=1, zero_stage=0):
  """Weights, gradients and Adam state under mixed precision, without activations. ZeRO splits more of it at each stage."""
  weights, gradients = 2 * n_params, 2 * n_params   # 16-bit
  optimizer = (4 + 4 + 4) * n_params                # a 32-bit copy of the weights, and Adam's m and v
  optimizer = optimizer / workers if zero_stage >= 1 else optimizer
  gradients = gradients / workers if zero_stage >= 2 else gradients
  weights = weights / workers if zero_stage >= 3 else weights
  return weights + gradients + optimizer
