import itertools
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as TF

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import stackgrad as sg
from stackgrad import loss as L
from stackgrad import micrograd
from stackgrad.conv import conv_output_size, receptive_field
from stackgrad.grad_check import check_gradient
from stackgrad.moe import MoE

rng = np.random.default_rng(0)


def r(*shape):
  return rng.standard_normal(shape).astype(np.float32)


def close(a, b, atol=1e-5):
  b = b.detach().numpy() if isinstance(b, torch.Tensor) else b
  assert np.allclose(a, b, atol=atol, rtol=1e-4), f"max diff {np.abs(a - b).max():.3g}"


# runs both functions on x, then compares the outputs and the gradients of a random weighting of them
def same_as_torch(mine, theirs, x, params=()):
  a, b = sg.Tensor(x, requires_grad=True), torch.tensor(x, requires_grad=True)
  out, ref = mine(a), theirs(b)
  close(out.numpy(), ref)
  w = r(*out.shape) if out.shape else np.float32(1)
  (out * w).sum().backward()
  (ref * torch.tensor(w)).sum().backward()
  close(a.grad, b.grad)
  for p, q in params:
    close(p.grad.reshape(q.grad.shape), q.grad)


def copy_to(p, shape):
  return torch.tensor(p.numpy().reshape(shape), requires_grad=True)


def test_micrograd():
  # x is used three times, so this fails if gradients overwrite each other or run in the wrong order
  x, y = micrograd.Value(0.7), micrograd.Value(-1.3)
  ((x * y + x).tanh() * x - y ** 2 / x).backward()
  tx, ty = torch.tensor(0.7, requires_grad=True, dtype=torch.float64), torch.tensor(-1.3, requires_grad=True, dtype=torch.float64)
  ((tx * ty + tx).tanh() * tx - ty ** 2 / tx).backward()
  assert abs(x.grad - tx.grad.item()) < 1e-9 and abs(y.grad - ty.grad.item()) < 1e-9


def test_conv_variants():
  for stride, padding, dilation, groups in itertools.product([1, 2], [0, 1], [1, 2], [1, 2, 4]):
    conv = sg.Conv2d(4, 8, 3, stride, padding, dilation, groups)
    w, b = copy_to(conv.weight, (8, 4 // groups, 3, 3)), copy_to(conv.bias, (8,))
    x = r(2, 4, 9, 8)
    same_as_torch(conv, lambda t, w=w, b=b, k=(stride, padding, dilation, groups): TF.conv2d(t, w, b, *k), x, [(conv.weight, w), (conv.bias, b)])


def test_conv_transpose():
  for stride, padding in itertools.product([1, 2, 3], [0, 1]):
    conv = sg.ConvTranspose2d(3, 5, 4, stride, padding)
    w, b = copy_to(conv.weight, (3, 5, 4, 4)), copy_to(conv.bias, (5,))
    same_as_torch(conv, lambda t, w=w, b=b, k=(stride, padding): TF.conv_transpose2d(t, w, b, *k), r(2, 3, 5, 6), [(conv.weight, w), (conv.bias, b)])


def test_pool_and_upsample():
  same_as_torch(sg.AvgPool2d(3, 2, 1), lambda t: TF.avg_pool2d(t, 3, 2, 1), r(2, 3, 7, 7))
  same_as_torch(sg.Upsample(2), lambda t: TF.interpolate(t, scale_factor=2, mode="nearest"), r(2, 3, 4, 5))


def test_receptive_field():
  assert receptive_field([(3, 1)] * 3) == 7 and receptive_field([(3, 2)] * 2) == 7
  # measured: which input pixels can change the middle output pixel?
  layers = [(3, 2), (3, 1), (5, 2)]
  x = sg.Tensor(np.ones((1, 1, 41, 41)), requires_grad=True)
  out = x
  for k, s in layers:
    conv = sg.Conv2d(1, 1, k, s)
    conv.weight.data[:] = 1.0
    out = conv(out)
  mid = out.shape[2] // 2
  out[0, 0, mid, mid].backward()
  assert (x.grad[0, 0].sum(axis=0) > 0).sum() == receptive_field(layers)
  assert conv_output_size(224, 7, 2, 3) == 112


def test_batchnorm2d():
  mine, ref = sg.BatchNorm2d(3), torch.nn.BatchNorm2d(3)
  same_as_torch(mine, ref, r(4, 3, 5, 5), [(mine.gamma, ref.weight), (mine.beta, ref.bias)])


def test_recurrent():
  x = r(2, 6, 3)
  for name in ["RNN", "LSTM", "GRU"]:
    mine = getattr(sg, name)(3, 5)

    def loss(mine=mine):
      out, _ = mine(sg.Tensor(x.astype(np.float64)))
      return (out * out).sum()
    check_gradient(loss, mine.parameters())
  # torch's LSTM orders its gates (input, forget, cell, output); ours are (forget, write, read, new value)
  mine, ref = sg.LSTM(3, 5), torch.nn.LSTM(3, 5, batch_first=True)
  W, b = mine.linear.weight.numpy().T.reshape(4, 5, 8), mine.linear.bias.numpy().reshape(4, 5)
  order = [1, 0, 3, 2]
  with torch.no_grad():
    ref.weight_ih_l0.copy_(torch.tensor(W[order, :, :3].reshape(20, 3)))
    ref.weight_hh_l0.copy_(torch.tensor(W[order, :, 3:].reshape(20, 5)))
    ref.bias_ih_l0.copy_(torch.tensor(b[order].reshape(-1)))
    ref.bias_hh_l0.zero_()
  same_as_torch(lambda t: mine(t)[0], lambda t: ref(t)[0], x)


def test_moe():
  moe = MoE(8, 16, n_experts=4, top_k=2)
  x = r(2, 5, 8)
  out = moe(sg.Tensor(x))
  # the slow, obvious version: one token at a time
  scores = x.reshape(-1, 8) @ moe.router.weight.numpy()
  probs = np.exp(scores) / np.exp(scores).sum(axis=1, keepdims=True)
  for i, token in enumerate(x.reshape(-1, 8)):
    top = np.argsort(-probs[i])[:2]
    want = sum(probs[i, e] / probs[i, top].sum() * moe.experts[e](sg.Tensor(token[None])).numpy()[0] for e in top)
    close(out.numpy().reshape(-1, 8)[i], want)
  check_gradient(lambda: (moe(sg.Tensor(x.astype(np.float64))) ** 2).sum() + moe.aux_loss, [moe.router.weight, moe.experts[0].w1.weight])
  # balanced routing scores 1; every token to one expert scores n_experts
  even = sg.Tensor(np.full((4, 4), 0.25))
  assert abs(moe.load_balancing_loss(even, np.arange(4)[:, None]).item() - 1) < 1e-6
  one = sg.Tensor(np.eye(4)[[0, 0, 0, 0]])
  assert abs(moe.load_balancing_loss(one, np.zeros((4, 1), int)).item() - 4) < 1e-6

  lm = sg.TransformerLM(20, 16, 16, 2, 2, 32, ffn="moe")
  assert lm(np.arange(8)[None]).shape == (1, 8, 20)


def test_losses():
  y = (rng.random((6, 4)) > 0.5).astype(np.float32)
  z = r(6, 4) * 30
  z[0, 0] = 0.0  # where relu and abs have a corner
  ty = torch.tensor(y)
  same_as_torch(lambda t: L.bce_with_logits(t, y), lambda t: TF.binary_cross_entropy_with_logits(t, ty), z)

  def torch_focal(t):
    p = t.sigmoid()
    right = p * ty + (1 - p) * (1 - ty)
    return ((0.25 * ty + 0.75 * (1 - ty)) * (1 - right) ** 2 * TF.binary_cross_entropy_with_logits(t, ty, reduction="none")).sum()
  same_as_torch(lambda t: L.focal_loss(t, y), torch_focal, r(6, 4))
  same_as_torch(lambda t: L.smooth_l1_loss(t, y), lambda t: TF.smooth_l1_loss(t, ty), r(6, 4) * 3)
  labels = rng.integers(0, 4, 6)
  same_as_torch(lambda t: L.cross_entropy_loss(t, labels, label_smoothing=0.1),
                lambda t: TF.cross_entropy(t, torch.tensor(labels), label_smoothing=0.1), r(6, 4))
  close(L.cross_entropy_loss(sg.Tensor(z), np.eye(4)[labels], 0.1).numpy(), L.cross_entropy_loss(sg.Tensor(z), labels, 0.1).numpy())

  teacher = r(6, 4)

  def torch_distill(t):
    soft = TF.kl_div(TF.log_softmax(t / 4, -1), TF.log_softmax(torch.tensor(teacher) / 4, -1), log_target=True, reduction="batchmean")
    return 0.5 * soft * 16 + 0.5 * TF.cross_entropy(t, torch.tensor(labels))
  same_as_torch(lambda t: L.distillation_loss(t, sg.Tensor(teacher), labels), torch_distill, r(6, 4))

  other = r(6, 4)
  tn = TF.normalize(torch.tensor(other), dim=-1)

  def torch_clip(t):
    s, m = TF.normalize(t, dim=-1) @ tn.T * 100, torch.arange(6)
    return (TF.cross_entropy(s, m) + TF.cross_entropy(s.T, m)) / 2
  same_as_torch(lambda t: L.clip_loss(t, sg.Tensor(other)), torch_clip, r(6, 4))
  same_as_torch(lambda t: L.siglip_loss(t, sg.Tensor(other)),
                lambda t: -TF.logsigmoid((2 * torch.eye(6) - 1) * (TF.normalize(t, dim=-1) @ tn.T * 10 - 10)).sum() / 6, r(6, 4))

  big = sg.Tensor(np.full((2, 3), 50.0))
  assert L.dice_loss(big, np.ones((2, 3), np.float32)).item() < 1e-6
  assert L.dice_loss(big, np.zeros((2, 3), np.float32)).item() > 0.8


def test_warm_restarts():
  p = torch.nn.Parameter(torch.zeros(1))
  opt = torch.optim.SGD([p], lr=1.0)
  sched = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(opt, T_0=5, T_mult=2, eta_min=0.1)
  for step in range(40):
    assert abs(sg.cosine_restarts_lr(step, 1.0, 0.1, 5, 2) - opt.param_groups[0]["lr"]) < 1e-9, step
    opt.step()
    sched.step()


if __name__ == "__main__":
  for name, test in list(globals().items()):
    if name.startswith("test_"):
      test()
      print(f"[ok]   {name[5:].replace('_', ' ')}")
