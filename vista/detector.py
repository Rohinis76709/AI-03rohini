"""Detection, tracking and anomaly rules. No Streamlit imports here."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import cv2
import numpy as np

WIDTH = 640  # every frame is resized to this width before analysis
SEVERITY = {
    "Restricted-zone intrusion": "Critical",
    "Unattended object": "Critical",
    "Running": "Serious",
    "Loitering": "Warning",
    "Crowding": "Warning",
}
COLOURS = {"Critical": (75, 75, 235), "Serious": (36, 102, 231), "Warning": (30, 190, 250)}
NORMAL = (136, 200, 0)


@dataclass(frozen=True)
class Config:
    zone: tuple[float, float, float, float] = (0.72, 0.25, 0.98, 0.52)  # x0,y0,x1,y1 fractions
    zone_enabled: bool = True
    sensitivity: int = 28        # lower = detects fainter differences
    min_area: int = 200          # px, at 640 px width
    loiter_seconds: float = 6.0
    run_speed: float = 2.0       # body-heights per second
    crowd_size: int = 5
    object_seconds: float = 5.0
    max_seconds: int = 60
    sample_fps: int = 10


@dataclass
class Track:
    id: int
    box: tuple[int, int, int, int]
    history: deque = field(default_factory=lambda: deque(maxlen=900))  # (t, x, y, w, h)
    missed: int = 0
    raised: set = field(default_factory=set)
    zone_since: float | None = None
    run_since: float | None = None

    @property
    def foot(self):
        x, y, w, h = self.box
        return x + w / 2, y + h

    @property
    def size(self):
        recent = list(self.history)[-15:]
        return float(np.median([r[3] for r in recent])), float(np.median([r[4] for r in recent]))

    @property
    def is_person(self):
        w, h = self.size
        return h >= 1.25 * w

    def still_for(self, now: float) -> float:
        """Seconds the track has stayed within about half its own size."""
        x, y = self.foot
        radius = max(12.0, 0.5 * max(self.size))
        since = now
        for t, hx, hy, _, _ in reversed(self.history):
            if np.hypot(hx - x, hy - y) > radius:
                break
            since = t
        return now - since

    def speed(self, now: float) -> float:
        """Body-heights per second over roughly the last 0.6 seconds."""
        old = next((r for r in reversed(self.history) if now - r[0] >= 0.6), None)
        if old is None:
            return 0.0
        x, y = self.foot
        return float(np.hypot(x - old[1], y - old[2]) / (now - old[0]) / max(self.size[1], 1))


def resize(frame: np.ndarray) -> np.ndarray:
    h, w = frame.shape[:2]
    return cv2.resize(frame, (WIDTH, max(2, round(h * WIDTH / w))), interpolation=cv2.INTER_AREA)


def read_video(path: str, cfg: Config) -> tuple[list[np.ndarray], list[float]]:
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise ValueError("This file could not be opened as a video.")
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or not np.isfinite(fps) or fps > 240:
        fps = 25.0
    frames, times, i, due = [], [], 0, 0.0
    try:
        while i / fps < cfg.max_seconds and cap.grab():
            t = i / fps
            if t + 1e-6 >= due:
                ok, frame = cap.retrieve()
                if ok:
                    frames.append(resize(frame))
                    times.append(t)
                due += 1 / cfg.sample_fps
            i += 1
    finally:
        cap.release()
    if len(frames) < 5:
        raise ValueError("No usable frames were found in this video.")
    return frames, times


def background_of(frames: list[np.ndarray]) -> np.ndarray:
    """Per-pixel median of frames spread over the clip = the empty scene."""
    picks = np.linspace(0, len(frames) - 1, min(45, len(frames))).astype(int)
    return np.median(np.stack([frames[i] for i in picks]), axis=0).astype(np.uint8)


def detect(frame: np.ndarray, background: np.ndarray, cfg: Config) -> list[tuple[int, int, int, int]]:
    diff = cv2.absdiff(cv2.GaussianBlur(frame, (5, 5), 0), cv2.GaussianBlur(background, (5, 5), 0))
    mask = (diff.max(axis=2) > cfg.sensitivity).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((11, 5), np.uint8))
    count, _, stats, _ = cv2.connectedComponentsWithStats(mask)
    return [tuple(int(v) for v in stats[i, :4]) for i in range(1, count) if stats[i, 4] >= cfg.min_area]


class Tracker:
    """Greedy nearest-neighbour tracker."""

    def __init__(self):
        self.tracks: list[Track] = []
        self._next = 1

    def update(self, boxes, t: float) -> list[Track]:
        pairs = []
        for ti, tr in enumerate(self.tracks):
            tx, ty = tr.foot
            for bi, (x, y, w, h) in enumerate(boxes):
                dist = np.hypot(x + w / 2 - tx, y + h - ty)
                if dist < max(30.0, 0.8 * max(tr.box[2:])):
                    # Prefer candidates of a similar size
                    ratio = abs(np.log((w * h) / (tr.box[2] * tr.box[3])))
                    pairs.append((dist + 12 * ratio, ti, bi))
        used_t, used_b = set(), set()
        for _, ti, bi in sorted(pairs):
            if ti in used_t or bi in used_b:
                continue
            used_t.add(ti)
            used_b.add(bi)
            self.tracks[ti].box = boxes[bi]
            self.tracks[ti].missed = 0
        for ti, tr in enumerate(self.tracks):
            if ti not in used_t:
                tr.missed += 1
        for bi, box in enumerate(boxes):
            if bi not in used_b:
                self.tracks.append(Track(self._next, box))
                self._next += 1
        self.tracks = [tr for tr in self.tracks if tr.missed <= 8]
        visible = [tr for tr in self.tracks if tr.missed == 0]
        for tr in visible:
            tr.history.append((t, *tr.foot, *tr.box[2:]))
        # Ignore blobs until they have been seen a few times
        return [tr for tr in visible if len(tr.history) >= 3]


def in_zone(point, cfg: Config, shape) -> bool:
    h, w = shape[:2]
    x0, y0, x1, y1 = cfg.zone
    return cfg.zone_enabled and x0 * w <= point[0] <= x1 * w and y0 * h <= point[1] <= y1 * h


def _track_alerts(tr: Track, t: float, cfg: Config, shape) -> list[tuple[str, str]]:
    found = []
    if tr.is_person:
        if in_zone(tr.foot, cfg, shape):
            tr.zone_since = t if tr.zone_since is None else tr.zone_since
            if t - tr.zone_since >= 0.4:
                found.append(("Restricted-zone intrusion", f"Person #{tr.id} entered the restricted zone"))
        else:
            tr.zone_since = None
        speed = tr.speed(t)
        if speed >= cfg.run_speed:
            tr.run_since = t if tr.run_since is None else tr.run_since
            if t - tr.run_since >= 0.4:
                found.append(("Running", f"Person #{tr.id} moving at {speed:.1f} body-heights/s"))
        else:
            tr.run_since = None
        if tr.still_for(t) >= cfg.loiter_seconds:
            found.append(("Loitering", f"Person #{tr.id} stayed in one spot for {cfg.loiter_seconds:g} s"))
    elif tr.still_for(t) >= cfg.object_seconds:
        found.append(("Unattended object", f"Object #{tr.id} left in place for {cfg.object_seconds:g} s"))
    return found


def draw(frame, boxes, cfg: Config, banner: str = "") -> np.ndarray:
    """boxes: list of (x, y, w, h, label, severity-or-None)."""
    img = frame.copy()
    h, w = img.shape[:2]
    if cfg.zone_enabled:
        x0, y0, x1, y1 = cfg.zone
        a, b = (int(x0 * w), int(y0 * h)), (int(x1 * w), int(y1 * h))
        tint = img.copy()
        cv2.rectangle(tint, a, b, COLOURS["Critical"], -1)
        img = cv2.addWeighted(tint, 0.15, img, 0.85, 0)
        cv2.rectangle(img, a, b, COLOURS["Critical"], 1)
        cv2.putText(img, "RESTRICTED", (a[0] + 4, b[1] - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1, cv2.LINE_AA)
    for x, y, bw, bh, label, severity in boxes:
        colour = COLOURS.get(severity, NORMAL)
        cv2.rectangle(img, (x, y), (x + bw, y + bh), colour, 2)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.38, 1)
        ty = max(y, th + 6)
        lx = max(1, min(x, w - tw - 5))  # keep the label inside the picture
        cv2.rectangle(img, (lx - 1, ty - th - 6), (lx + tw + 4, ty), colour, -1)
        cv2.putText(img, label, (lx + 2, ty - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 0, 0), 1, cv2.LINE_AA)
    if banner:
        cv2.rectangle(img, (0, h - 20), (w, h), (25, 25, 25), -1)
        cv2.putText(img, banner, (8, h - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (240, 240, 240), 1, cv2.LINE_AA)
    return img


def to_jpeg(img: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 82])
    if not ok:
        raise RuntimeError("JPEG encoding failed")
    return buf.tobytes()


def analyse_video(path: str, cfg: Config = Config(), progress=None) -> dict:
    """Analyse a fixed-camera clip.

    Returns times, annotated JPEG frames, people counts per frame, alerts and
    a footfall heatmap.
    """
    frames, times = read_video(path, cfg)
    background = background_of(frames)
    tracker = Tracker()
    alerts, jpegs, people = [], [], []
    heat = np.zeros(frames[0].shape[:2], np.float32)
    crowd_since, crowd_raised = None, False

    for i, (frame, t) in enumerate(zip(frames, times)):
        tracks = tracker.update(detect(frame, background, cfg), t)
        persons = [tr for tr in tracks if tr.is_person]
        new, boxes = [], []
        for tr in tracks:
            active = _track_alerts(tr, t, cfg, frame.shape)
            for kind, detail in active:
                if kind not in tr.raised:
                    tr.raised.add(kind)
                    new.append((kind, detail))
            worst = min((SEVERITY[k] for k, _ in active), key=list(COLOURS).index, default=None)
            label = f"{'Person' if tr.is_person else 'Object'} #{tr.id}"
            if active:
                label += " " + active[0][0].split()[0].upper()
            boxes.append((*tr.box, label, worst))
        for tr in persons:
            fx, fy = tr.foot
            y0, y1 = max(0, int(fy) - 12), int(fy) + 12
            x0, x1 = max(0, int(fx) - 12), int(fx) + 12
            heat[y0:y1, x0:x1] += 1

        if len(persons) >= cfg.crowd_size:
            crowd_since = t if crowd_since is None else crowd_since
            if t - crowd_since >= 1.0 and not crowd_raised:
                crowd_raised = True
                new.append(("Crowding", f"{len(persons)} people in view (limit {cfg.crowd_size})"))
        else:
            crowd_since = None
            if len(persons) < cfg.crowd_size - 1:
                crowd_raised = False

        jpegs.append(to_jpeg(draw(frame, boxes, cfg, f"{t:05.1f}s   people: {len(persons)}")))
        people.append(len(persons))
        for kind, detail in new:
            alerts.append({"time": round(t, 1), "severity": SEVERITY[kind], "type": kind, "detail": detail, "frame": i})
        if progress and i % 10 == 0:
            progress((i + 1) / len(frames))

    heat = cv2.GaussianBlur(heat, (0, 0), 9)
    heat = (255 * heat / heat.max()).astype(np.uint8) if heat.max() > 0 else heat.astype(np.uint8)
    overlay = cv2.applyColorMap(heat, cv2.COLORMAP_INFERNO)
    alpha = (heat[..., None] / 255.0) ** 0.5 * 0.8
    heatmap = (background * (1 - alpha) + overlay * alpha).astype(np.uint8)
    return {"times": times, "frames": jpegs, "people": people, "alerts": alerts, "heatmap": to_jpeg(heatmap)}


def analyse_image(data: bytes, cfg: Config = Config(), min_score: float = 0.5) -> dict:
    """Find standing people in one photo with OpenCV's pre-trained HOG+SVM model."""
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("This file could not be read as an image.")
    img = resize(img)
    hog = cv2.HOGDescriptor()
    hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
    rects, weights = hog.detectMultiScale(img, winStride=(4, 4), padding=(8, 8), scale=1.05)
    rects = [tuple(int(v) for v in r) for r in rects]
    scores = [float(s) for s in np.ravel(weights)]
    keep = np.ravel(cv2.dnn.NMSBoxes(rects, scores, min_score, 0.4)).astype(int) if rects else []
    boxes, alerts = [], []
    for n, i in enumerate(keep, 1):
        x, y, w, h = rects[i]
        hit = in_zone((x + w / 2, y + h * 0.9), cfg, img.shape)
        boxes.append((x, y, w, h, f"Person {scores[i]:.2f}", "Critical" if hit else None))
        if hit:
            alerts.append(("Restricted-zone intrusion", f"Person {n} is inside the restricted zone"))
    if len(boxes) >= cfg.crowd_size:
        alerts.append(("Crowding", f"{len(boxes)} people in view (limit {cfg.crowd_size})"))
    return {
        "image": to_jpeg(draw(img, boxes, cfg)),
        "people": len(boxes),
        "alerts": [{"severity": SEVERITY[k], "type": k, "detail": d} for k, d in alerts],
    }
