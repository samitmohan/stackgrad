import time
from collections import deque
from dataclasses import dataclass, field

from ..sampling import sample


@dataclass(eq=False)  # requests compare by identity: two can hold the same tokens
class Request:
  id: int
  prompt: list
  max_tokens: int
  temperature: float = 1.0
  top_p: float | None = None
  eos_id: int | None = None
  out: list = field(default_factory=list)
  done: bool = False
  arrived: float = field(default_factory=time.perf_counter)
  times: list = field(default_factory=list)  # when each token of `out` was made, for serve/metrics.py


class Scheduler:
  """Continuous batching: requests join and leave the running batch between decode steps."""
  def __init__(self, runner, blocks, max_batch=8):
    self.runner, self.blocks, self.max_batch = runner, blocks, max_batch
    self.waiting, self.running = deque(), []
    self.preemptions = 0

  def fits(self, request):
    """Whether the request could ever run: its prompt plus all its new tokens within the context and the cache."""
    total = len(request.prompt) + request.max_tokens
    return total <= self.runner.context_length and total <= self.blocks.num_blocks * self.blocks.block_size

  def add(self, request):
    if not self.fits(request):
      raise ValueError(f"request {request.id}: {len(request.prompt) + request.max_tokens} tokens can never fit")
    self.waiting.append(request)

  def has_work(self):
    return bool(self.waiting or self.running)

  def step(self):
    """Admit, prefill, decode once. Returns the (request, token) pairs produced this step."""
    # a GPU decodes 8 sequences in about the time of 1. Batching whole requests would keep the short ones waiting for the
    # longest, so the batch is put together anew before every token
    already_running = list(self.running)
    emitted = self._admit()  # reading a prompt also produces its first token, so new requests skip this step's decode
    self._retire()
    emitted += self._decode(already_running)
    self._retire()
    return emitted

  def _admit(self):
    """Moves waiting requests into the batch, oldest first, while there is room."""
    emitted = []
    while self.waiting and len(self.running) < self.max_batch:
      req = self.waiting[0]
      tokens = req.prompt + req.out  # a preempted request also replays what it already generated
      if not self.blocks.can_append(req.id, len(tokens)):
        break
      self.waiting.popleft()
      self.blocks.append(req.id, len(tokens))
      logits = self.runner.prefill(req.id, tokens)
      emitted.append(self._emit(req, logits[None]))
      self.running.append(req)
    return emitted

  def _decode(self, requests):
    """One more token for each request that still has cache room."""
    for req in requests:
      while req in self.running and not self.blocks.can_append(req.id, 1):
        self._preempt(self.running[-1])  # the newest has the least work to redo. It may be req itself, which ends the loop
      if req in self.running:
        self.blocks.append(req.id, 1)
    batch = [req for req in requests if req in self.running]
    if not batch:
      return []
    logits = self.runner.decode([req.id for req in batch], [req.out[-1] for req in batch])
    return [self._emit(req, row[None]) for req, row in zip(batch, logits)]

  def _retire(self):
    for req in [r for r in self.running if r.done]:
      self.running.remove(req)
      self.blocks.release(req.id)
      self.runner.release(req.id)

  def _emit(self, req, logits):
    token = int(sample(logits, req.temperature, top_p=req.top_p)[0])
    req.out.append(token)
    req.times.append(time.perf_counter())
    req.done = token == req.eos_id or len(req.out) >= req.max_tokens
    return req, token

  def _preempt(self, req):
    """Takes a request's memory back. It waits at the front of the line and reads its tokens again when readmitted."""
    self.running.remove(req)
    self.blocks.release(req.id)
    self.runner.release(req.id)
    self.waiting.appendleft(req)
    self.preemptions += 1
