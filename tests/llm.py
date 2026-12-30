import json
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as TF

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from stackgrad import AdamW, Linear, ReLU, Sequential, Tensor, TransformerLM, align, count, cross_entropy_loss, no_grad, parallel
from stackgrad.quant import dequantize, quantize, quantize_asymmetric, quantize_symmetric
from stackgrad.sampling import beam_search
from stackgrad.serve.kv_cache import BlockManager
from stackgrad.serve.metrics import goodput, latency_report
from stackgrad.serve.prefix import PrefixCache
from stackgrad.serve.runner import StackgradRunner
from stackgrad.serve.scheduler import Request, Scheduler
from stackgrad.state import load_training, save_training
from stackgrad.structured import generate_matching, schema_pattern

rng = np.random.default_rng(0)


def tiny_lm(**options):
  np.random.seed(0)
  return TransformerLM(vocab_size=50, context_length=96, d_model=32, n_layers=2, n_heads=4, d_ff=48, n_kv_heads=2, **options)


def r(*shape):
  return rng.normal(size=shape).astype(np.float32)


def check_against_torch(mine, theirs, *arrays):
  a, b = [Tensor(x, requires_grad=True) for x in arrays], [torch.tensor(x, requires_grad=True) for x in arrays]
  out, ref = mine(*a), theirs(*b)
  out.backward()
  ref.backward()
  assert np.isclose(out.item(), ref.item(), atol=1e-5)
  for p, q in zip(a, b):
    assert np.allclose(p.grad, q.grad.numpy(), atol=1e-5)


def test_preference_losses():
  ref_b, ref_w = r(6), r(6)
  check_against_torch(lambda b, w: align.dpo_loss(b, w, ref_b, ref_w, beta=0.5),
                      lambda b, w: -TF.logsigmoid(0.5 * ((b - torch.tensor(ref_b)) - (w - torch.tensor(ref_w)))).mean(), r(6), r(6))
  check_against_torch(align.reward_loss, lambda b, w: -TF.logsigmoid(b - w).mean(), r(6) * 20, r(6) * 20)
  old, adv, mask = r(3, 4), r(3, 4), np.array([[1, 1, 1, 1], [1, 1, 0, 0], [1, 0, 0, 0]], np.float32)

  def torch_ppo(new):
    ratio, a, m = (new - torch.tensor(old)).exp(), torch.tensor(adv), torch.tensor(mask)
    return -(torch.minimum(ratio * a, ratio.clamp(0.8, 1.2) * a) * m).sum() / m.sum()
  check_against_torch(lambda new: align.ppo_loss(new, old, adv, mask), torch_ppo, r(3, 4))
  # GAE at its two ends: lam = 1 is the return minus the value, lam = 0 is the one-step surprise
  rewards, values = r(5), r(5)
  returns = np.cumsum(rewards[::-1])[::-1]
  assert np.allclose(align.advantages_from_values(rewards, values, lam=1.0), returns - values, atol=1e-5)
  assert np.allclose(align.advantages_from_values(rewards, values, lam=0.0), rewards + np.append(values[1:], 0) - values, atol=1e-5)


def test_dpo_trains_a_model():
  model, reference = tiny_lm(), tiny_lm()
  ids = rng.integers(0, 50, (8, 12))
  ids[4:, :5] = ids[:4, :5]  # row i + 4 is the reply to row i's prompt that people liked less
  mask = np.zeros_like(ids)
  mask[:, 5:] = 1

  def summed(m):
    log_probs, reply = align.reply_log_probs(m, ids, mask)
    return (log_probs * reply).sum(axis=1)
  with no_grad():
    ref = summed(reference).numpy()
    logits = TF.log_softmax(torch.tensor(model(ids).numpy()), -1)
    want = sum(logits[0, t, ids[0, t + 1]] for t in range(4, 11)).item()  # tokens 5 .. 11, by hand
  assert np.isclose(ref[0], want, atol=1e-4)
  opt = AdamW(model.parameters(), lr=1e-3)
  for _ in range(30):
    now = summed(model)
    loss = align.dpo_loss(now[:4], now[4:], ref[:4], ref[4:], beta=1.0)
    opt.zero_grad()
    loss.backward()
    opt.step()
  with no_grad():
    moved = summed(model).numpy() - ref
  assert loss.item() < 0.1 and moved[:4].min() > moved[4:].max()


def test_all_reduce():
  for n in [1, 2, 3, 8]:
    arrays = [r(5, 7) for _ in range(n)]
    results, sent = parallel.ring_all_reduce(arrays)
    assert all(np.allclose(x, sum(arrays), atol=1e-5) for x in results)
    assert sent <= 2 * arrays[0].nbytes  # however many workers there are


def test_parallel_training():
  np.random.seed(0)
  model = Sequential(Linear(6, 16), ReLU(), Linear(16, 3))
  x, y = r(12, 6), rng.integers(0, 3, 12)
  split = parallel.data_parallel_gradients(model.parameters(), lambda x, y: cross_entropy_loss(model(Tensor(x)), y), x, y, n_workers=4)
  for p in model.parameters():
    p.grad = None
  cross_entropy_loss(model(Tensor(x)), y).backward()
  assert all(np.allclose(a, p.grad, atol=1e-6) for a, p in zip(split, model.parameters()))

  x, W1, W2 = r(4, 8), r(8, 12), r(12, 8)
  assert np.allclose(parallel.tensor_parallel_mlp(x, W1, W2, 3), np.maximum(x @ W1, 0) @ W2, atol=1e-5)

  weights, grads = r(10), [r(10) for _ in range(3)]
  p = Tensor(weights.copy(), requires_grad=True)
  adam, zero, w = AdamW([p], lr=0.01, weight_decay=0.0), parallel.ZeroAdam(10, 4, lr=0.01), weights
  for g in grads:
    p.grad = g
    adam.step()
    w = zero.step(w, g)
  assert np.allclose(p.numpy(), w, atol=1e-6) and max(len(m) for m in zero.m) == 3


def test_accumulated_gradients():
  # four quarter batches, each loss divided by 4, leave the same gradient as the whole batch
  model = tiny_lm()
  x, y = rng.integers(0, 50, (8, 10)), rng.integers(0, 50, (8, 10))
  cross_entropy_loss(model(x), y).backward()
  whole = [p.grad for p in model.parameters()]
  for p in model.parameters():
    p.grad = None
  for i in range(0, 8, 2):
    (cross_entropy_loss(model(x[i:i + 2]), y[i:i + 2]) / 4).backward()
  assert all(np.allclose(a, p.grad, atol=1e-5) for a, p in zip(whole, model.parameters()))


def test_resume():
  def run(steps, path=None, stop_at=None):
    np.random.seed(1)
    model = tiny_lm()
    np.random.seed(2)
    opt = AdamW(model.parameters(), lr=1e-2)
    step = 0
    while step < steps:
      if step == stop_at:
        save_training(path, model, opt, step)
        np.random.seed(99)  # a new process: other random state, a fresh model and optimizer
        model = tiny_lm()
        opt = AdamW(model.parameters(), lr=1e-2)
        assert load_training(path, model, opt) == stop_at
      ids = np.random.randint(0, 50, (2, 9))
      loss = cross_entropy_loss(model(ids[:, :-1]), ids[:, 1:])
      opt.zero_grad()
      loss.backward()
      opt.step()
      step += 1
    return [p.numpy() for p in model.parameters()]
  with tempfile.TemporaryDirectory() as folder:
    resumed = run(6, Path(folder) / "run.npz", stop_at=3)
  assert all(np.array_equal(a, b) for a, b in zip(run(6), resumed))  # bit for bit


def test_counting():
  model = tiny_lm()
  assert count.parameters(50, 32, 2, 4, 48, n_kv_heads=2) == sum(p.data.size for p in model.parameters())
  assert count.parameters(50, 32, 2, 4, 48, n_kv_heads=2, tied=True) == sum(p.data.size for p in tiny_lm(tie_embeddings=True).parameters())
  caches = PrefixCache().lookup([1] * 10, 2)
  with no_grad():
    model.hidden(np.ones((1, 10), int), caches)
  stored = sum(t[:, :, :c.n].numpy().nbytes for c in caches for t in (c.k, c.v))
  assert stored == count.kv_cache_bytes(10, 2, 2, 8, bytes_per_number=4)
  per_param = [count.training_bytes_per_worker(1, workers=4, zero_stage=s) for s in range(4)]
  assert per_param == [16, 7, 5.5, 4]


def test_quantization():
  w = r(8, 64)
  w[3] *= 0.01  # one row of small weights
  errors = {}
  for axis in (None, 0):
    codes, scale = quantize_symmetric(w, axis=axis)
    assert codes.dtype == np.int8 and (np.abs(codes * scale - w) <= scale / 2 + 1e-7).all()
    errors[axis] = np.abs(codes * scale - w)[3].max()
  assert errors[0] < errors[None] / 20  # its own scale saves the small row
  x = np.maximum(r(1000), 0)
  codes, scale, zero = quantize_asymmetric(x)
  assert zero == 0 and codes.max() == 255 and np.abs((codes.astype(int) - zero) * scale - x).max() <= scale / 2 + 1e-6
  codes, scale, zero = quantize_asymmetric(x - 1)
  assert 0 < zero <= 255 and np.abs((codes.astype(int) - zero) * scale - (x - 1)).max() <= scale + 1e-6
  packed, scales, biases = quantize(w, 4, 32)
  assert packed.nbytes == w.size // 2 and (np.abs(dequantize(packed, scales, biases, 4, 32, np) - w) <= scales.repeat(32, axis=1) / 2 + 1e-6).all()


def test_beam_search():
  # greedy takes a (0.6) and then the best it can reach is 0.6 * 0.4; the best sequence starts with b: 0.4 * 0.9
  table = {(): [0.6, 0.4, 0.0], (0,): [0.3, 0.3, 0.4], (1,): [0.05, 0.05, 0.9]}

  def next_log_probs(sequences):
    with np.errstate(divide="ignore"):
      return np.log(np.array([table[tuple(s)] for s in sequences]))
  assert beam_search(next_log_probs, [], 1, 2) == [0, 2] and beam_search(next_log_probs, [], 2, 2) == [1, 2]
  assert beam_search(next_log_probs, [], 2, 2, eos_id=2) == [1, 2]

  model = tiny_lm()

  def lm_log_probs(sequences):
    with no_grad():
      return TF.log_softmax(torch.tensor(model(np.array(sequences)).numpy()[:, -1]), -1).numpy()
  assert beam_search(lm_log_probs, [3, 1, 4], 1, 8) == model.generate(np.array([[3, 1, 4]]), 8, temperature=0)[0].tolist()


def test_structured_output():
  schema = {"type": "object", "properties": {
      "tool": {"enum": ["search", "calculator"]},
      "count": {"type": "integer"},
      "tags": {"type": "array", "items": {"type": "string"}},
      "ok": {"type": "boolean"},
  }}
  tokens = ["<eos>", *'{}[]":,.-0123456789abcdefghijklmnopqrstuvwxyz', "tool", '"s', '":', "true"]
  np.random.seed(0)
  seen = set()
  for _ in range(20):  # random logits are the worst model there is, and the output still parses
    text, _ = generate_matching(lambda ids: np.random.randn(len(tokens)), tokens, schema_pattern(schema), 400, temperature=1.0, eos_id=0)
    out = json.loads(text)
    assert list(out) == ["tool", "count", "tags", "ok"] and type(out["count"]) is int and type(out["ok"]) is bool
    seen.add(out["tool"])
  assert seen == {"search", "calculator"}
  # sampling follows the model's own odds among the legal tokens: here 3 to 1, with an illegal favorite
  logits = np.log([1e-9, 3.0, 1.0, 50.0])
  picks = [generate_matching(lambda ids: logits, ["", "a", "b", "x"], "[ab]", 1, temperature=1.0)[0] for _ in range(4000)]
  assert abs(np.mean([p == "a" for p in picks]) - 0.75) < 0.03


def test_prefix_cache():
  model = tiny_lm()
  shared = rng.integers(0, 50, 37).tolist()  # a system prompt
  prompts = [shared + rng.integers(0, 50, n).tolist() for n in (5, 9, 3)] + [shared]
  want = [model.generate(np.array([p]), 10, temperature=0)[0, len(p):].tolist() for p in prompts]
  cache = PrefixCache(block_size=8)
  scheduler = Scheduler(StackgradRunner(model, cache), BlockManager(64, 8), max_batch=2)
  requests = [Request(i, p, 10, temperature=0) for i, p in enumerate(prompts)]
  for request in requests:
    scheduler.add(request)
  while scheduler.has_work():
    scheduler.step()
  assert [q.out for q in requests] == want  # same tokens as without a cache
  assert cache.hit_tokens == 32 * 3         # four full blocks of the shared part, for every prompt after the first
  small = PrefixCache(block_size=8, max_blocks=3)
  for p in prompts:
    StackgradRunner(model, small).prefill(0, p)
  assert len(small.blocks) == 3
  report = latency_report(requests)
  assert report["ttft"]["p50"] > 0 and report["tokens_per_second"] > 0


def test_serving_metrics():
  a = SimpleNamespace(arrived=0.0, times=[1.0, 1.1, 1.2, 1.3])
  b = SimpleNamespace(arrived=1.0, times=[1.5, 2.5])
  report = latency_report([a, b])
  assert np.isclose(report["ttft"]["p50"], 0.75) and np.isclose(report["tpot"]["p50"], 0.55) and np.isclose(report["itl"]["p50"], 0.1)
  assert np.isclose(report["tokens_per_second"], 6 / 2.5)
  assert goodput([a, b], max_ttft=2, max_tpot=0.2) == 0.5 and goodput([a, b], 2, 2) == 1.0


if __name__ == "__main__":
  for name, test in list(globals().items()):
    if name.startswith("test_"):
      test()
      print(f"[ok]   {name[5:].replace('_', ' ')}")
