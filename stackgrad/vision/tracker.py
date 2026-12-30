import numpy as np

from .boxes import iou, to_center, to_corners

# Tracking by detection: a detector finds boxes in each frame, and the tracker decides which box is the same object as before.
# Predict where every track should be now, match detections to the predictions, correct the matched tracks.


def assign(cost):
  """The Hungarian algorithm: pairs each row with its own column at the lowest total cost. Returns (rows, cols)."""
  cost = np.asarray(cost, dtype=float)
  if cost.shape[0] > cost.shape[1]:  # it needs at least as many columns as rows
    cols, rows = assign(cost.T)
    order = np.argsort(rows)
    return rows[order], cols[order]
  n, m = cost.shape
  # each row and column carries a price, and a pair is only used when its cost equals its two prices. Rows join one at a
  # time; a newcomer may push others to different columns, along the cheapest chain of moves that ends in a free column
  row_price, col_price = np.zeros(n + 1), np.zeros(m + 1)
  owner = np.zeros(m + 1, int)          # the row holding each column, 0 for free. Rows and columns count from 1 here
  for row in range(1, n + 1):
    owner[0], col = row, 0              # column 0 is a waiting room for the newcomer
    slack = np.full(m + 1, np.inf)      # how far each column is from being usable
    came_from = np.zeros(m + 1, int)
    visited = np.zeros(m + 1, bool)
    while owner[col] != 0:
      visited[col] = True
      current = owner[col]
      over = np.append(np.inf, cost[current - 1] - row_price[current]) - col_price
      better = ~visited & (over < slack)
      slack[better], came_from[better] = over[better], col
      step = np.where(visited, np.inf, slack)
      col = step.argmin()
      row_price[owner[visited]] += step[col]
      col_price[visited] -= step[col]
      slack[~visited] -= step[col]
    while col != 0:                     # walk the chain back, moving each owner over by one
      owner[col], col = owner[came_from[col]], came_from[col]
  cols = np.zeros(n, int)
  taken = np.flatnonzero(owner[1:])
  cols[owner[1:][taken] - 1] = taken
  return np.arange(n), cols


class KalmanBox:
  """A box that moves at a steady speed: guess where it went, then lean toward what was seen."""
  # state: center x, center y, width, height, and the speed of each
  F = np.eye(8) + np.eye(8, k=4)        # one frame later, every value has grown by its speed
  H = np.eye(4, 8)                      # a detection shows the box but not the speeds

  def __init__(self, box, move_noise=0.05, see_noise=0.05):
    self.x = np.concatenate([to_center(box[None])[0], np.zeros(4)])
    self.move_noise, self.see_noise = move_noise, see_noise
    self.P = np.diag((self._scale() * np.repeat([2 * see_noise, 10 * move_noise], 4)) ** 2)  # how unsure x is

  def _scale(self):
    return np.maximum(self.x[3], 1.0)   # errors grow with the box: 5 pixels is nothing on a bus, a lot on a ball

  def predict(self):
    noise = np.repeat([self.move_noise, self.move_noise / 10], 4) * self._scale()
    self.x = self.F @ self.x
    self.P = self.F @ self.P @ self.F.T + np.diag(noise ** 2)     # a guess about the future is less sure
    return self.box()

  def update(self, box):
    surprise = to_center(box[None])[0] - self.H @ self.x
    seen = np.eye(4) * (self.see_noise * self._scale()) ** 2
    # the gain weighs the two sources: near 1 it trusts the detection, near 0 its own prediction
    gain = self.P @ self.H.T @ np.linalg.inv(self.H @ self.P @ self.H.T + seen)
    self.x = self.x + gain @ surprise
    self.P = (np.eye(8) - gain @ self.H) @ self.P

  def box(self):
    return to_corners(self.x[None, :4])[0]


class Track:
  def __init__(self, track_id, box):
    self.id, self.filter = track_id, KalmanBox(box)
    self.box = box
    self.hits, self.missed = 1, 0       # frames seen in total, and frames since the last sighting


class ByteTracker:
  """SORT plus ByteTrack's second pass: a weak detection can't start a track, but it can keep one alive.

  A person walking behind a pole scores 0.3 for a few frames. SORT throws those boxes away and loses the track.
  """
  def __init__(self, high=0.5, low=0.1, min_iou=0.2, max_missed=30, min_hits=2, use_weak=True):
    self.high, self.low, self.min_iou = high, low, min_iou
    self.max_missed, self.min_hits, self.use_weak = max_missed, min_hits, use_weak
    self.tracks, self.next_id = [], 1

  def match(self, tracks, boxes):
    """Pairs tracks with boxes by overlap. Returns (pairs, leftover tracks, leftover box indices)."""
    if not tracks or not len(boxes):
      return [], tracks, list(range(len(boxes)))
    overlap = iou(np.array([t.box for t in tracks]), boxes)
    pairs = [(tracks[r], c) for r, c in zip(*assign(-overlap)) if overlap[r, c] >= self.min_iou]
    matched_tracks, matched_boxes = {t.id for t, _ in pairs}, {c for _, c in pairs}
    return pairs, [t for t in tracks if t.id not in matched_tracks], [c for c in range(len(boxes)) if c not in matched_boxes]

  def update(self, boxes, scores):
    """One frame of detections -> [(track id, box)] for the tracks seen in it."""
    for t in self.tracks:
      t.box = t.filter.predict()
    strong = boxes[scores >= self.high]
    weak = boxes[(scores >= self.low) & (scores < self.high)]

    pairs, lost, new = self.match(self.tracks, strong)
    seen = [(t, strong[c]) for t, c in pairs]
    if self.use_weak:
      recent = [t for t in lost if t.missed == 0]  # a track gone for a while shouldn't revive on a weak box
      pairs, _, _ = self.match(recent, weak)
      seen += [(t, weak[c]) for t, c in pairs]

    for t in self.tracks:
      t.missed += 1
    for t, box in seen:
      t.filter.update(box)
      t.box = t.filter.box()
      t.hits, t.missed = t.hits + 1, 0
    self.tracks = [t for t in self.tracks if t.missed <= self.max_missed]
    for c in new:
      self.tracks.append(Track(self.next_id, strong[c]))
      self.next_id += 1
    # a track shows only after min_hits sightings, so a one-frame false alarm never does
    return [(t.id, t.box) for t in self.tracks if t.missed == 0 and t.hits >= self.min_hits]


def tracking_scores(truth, tracked, min_iou=0.5):
  """MOTA, IDF1 and ID switches. Both inputs hold one list of (id, box) per frame."""
  missed = false_alarms = switches = 0
  last_match = {}                       # true id -> the track id it was last matched to
  together = {}                         # (true id, track id) -> frames they overlapped
  for real, found in zip(truth, tracked):
    pairs = []
    if real and found:
      overlap = iou(np.array([b for _, b in real]), np.array([b for _, b in found]))
      # the pair from the last frame goes first, so an equally good newcomer doesn't count as a switch
      same = np.array([[last_match.get(i) == j for j, _ in found] for i, _ in real])
      usable = overlap >= min_iou
      pairs = [(r, c) for r, c in zip(*assign(np.where(usable, -overlap - same, 10.0))) if usable[r, c]]
      for r, c in np.argwhere(usable):
        key = real[r][0], found[c][0]
        together[key] = together.get(key, 0) + 1
    for r, c in pairs:
      i, j = real[r][0], found[c][0]
      switches += i in last_match and last_match[i] != j
      last_match[i] = j
    missed += len(real) - len(pairs)
    false_alarms += len(found) - len(pairs)

  n_real, n_found = sum(map(len, truth)), sum(map(len, tracked))
  # IDF1 pairs each true id with one track id for the whole video, so it punishes a track that ends up on someone else
  true_ids, track_ids = sorted({i for i, _ in together}), sorted({j for _, j in together})
  frames = np.array([[together.get((i, j), 0) for j in track_ids] for i in true_ids]).reshape(len(true_ids), len(track_ids))
  shared = frames[assign(-frames)].sum() if together else 0
  return {"mota": 1 - (missed + false_alarms + switches) / max(n_real, 1), "idf1": 2 * shared / max(n_real + n_found, 1), "switches": int(switches)}
