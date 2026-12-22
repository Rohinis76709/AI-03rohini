"""Generate the synthetic campus clip used by the demo (no real people)."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import cv2
import numpy as np

W, H, FPS, SECONDS = 640, 360, 15, 40
BODY = 56  # height of a person in pixels

# Each actor: (shirt colour in BGR, [(time_s, foot_x, foot_y), ...]).
# Positions are interpolated linearly; an actor is visible between its first
# and last waypoint.
ACTORS = [
    # Ordinary passers-by
    ((180, 120, 40), [(0, -20, 300), (12, 660, 300)]),
    ((60, 140, 60), [(2, 660, 235), (15, -20, 235)]),
    # Loiterer: stands by the building for 11 seconds
    ((40, 40, 170), [(5, -20, 150), (8, 150, 150), (19, 150, 150), (22, -20, 150)]),
    # Intruder: leaves the door and enters the fenced yard
    ((30, 30, 30), [(14, 330, 112), (16, 420, 160), (18.5, 540, 165),
                    (22, 540, 165), (24.5, 420, 160), (27, 330, 112)]),
    # Runner
    ((20, 110, 230), [(20, 660, 300), (24, -20, 300)]),
    # Person who leaves a bag behind
    ((150, 60, 130), [(23, -20, 215), (27, 215, 215), (31, -20, 215)]),
    # Group gathering
    ((170, 90, 30), [(28, 660, 250), (31, 380, 250), (35, 380, 250), (38.5, 660, 250)]),
    ((50, 130, 50), [(28.5, 730, 250), (31, 450, 250), (35, 450, 250), (38, 660, 250)]),
    ((40, 40, 160), [(29, 730, 250), (31, 520, 250), (35, 520, 250), (37.5, 660, 250)]),
    ((140, 50, 120), [(28, 660, 335), (31, 415, 335), (35, 415, 335), (38.5, 660, 335)]),
    ((30, 100, 200), [(28.5, 700, 335), (31, 485, 335), (35, 485, 335), (38, 660, 335)]),
]
BAG = (27.0, 235, 215)  # appears at t, x, y and stays until the end


def _background() -> np.ndarray:
    img = np.full((H, W, 3), (92, 138, 104), np.uint8)
    cv2.rectangle(img, (0, 190), (W, H), (176, 180, 182), -1)
    for x in range(0, W, 80):
        cv2.line(img, (x, 190), (x - 60, H), (160, 164, 166), 1)
    cv2.rectangle(img, (0, 0), (W, 84), (150, 170, 190), -1)
    for x in range(20, W, 62):
        if not 290 < x < 350:
            cv2.rectangle(img, (x, 18), (x + 34, 56), (170, 140, 100), -1)
    cv2.rectangle(img, (306, 26), (354, 112), (112, 124, 134), -1)
    cv2.rectangle(img, (460, 92), (624, 184), (130, 150, 150), -1)
    for x in range(460, 625, 12):
        cv2.line(img, (x, 92), (x, 100), (90, 90, 90), 1)
    cv2.rectangle(img, (460, 92), (624, 184), (90, 90, 90), 1)
    cv2.rectangle(img, (580, 108), (616, 140), (100, 120, 110), -1)
    cv2.putText(img, "CAMPUS BLOCK A", (20, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (70, 80, 90), 1, cv2.LINE_AA)
    return img


def _position(path, t):
    if not path[0][0] <= t <= path[-1][0]:
        return None
    for (t0, x0, y0), (t1, x1, y1) in zip(path, path[1:]):
        if t <= t1:
            k = (t - t0) / (t1 - t0)
            moving = (x0, y0) != (x1, y1)
            return x0 + k * (x1 - x0), y0 + k * (y1 - y0), moving
    return None


def _person(img, x, y, colour, t, moving):
    x, y = int(round(x)), int(round(y))
    swing = int(7 * math.sin(t * 9)) if moving else 3
    hip = (x, y - 24)
    for s in (swing, -swing):
        cv2.line(img, hip, (x + s, y), (60, 45, 40), 6, cv2.LINE_AA)
    cv2.rectangle(img, (x - 8, y - 45), (x + 8, y - 22), colour, -1)
    cv2.circle(img, (x, y - BODY + 6), 7, (110, 140, 190), -1, cv2.LINE_AA)


def frames():
    """Yield every BGR frame of the clip."""
    rng = np.random.default_rng(7)
    base = _background()
    for i in range(FPS * SECONDS):
        t = i / FPS
        img = base.copy()
        if t >= BAG[0]:
            _, x, y = BAG
            cv2.rectangle(img, (x - 13, y - 15), (x + 13, y), (30, 40, 90), -1)
        for colour, path in sorted(ACTORS, key=lambda a: a[1][0][2]):
            pos = _position(path, t)
            if pos:
                _person(img, pos[0], pos[1], colour, t, pos[2])
        noise = rng.normal(0, 2, (H, W, 1))
        yield np.clip(img + noise, 0, 255).astype(np.uint8)


def write(path: str | Path) -> None:
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    if not out.isOpened():
        raise RuntimeError("OpenCV could not open the video writer")
    for frame in frames():
        out.write(frame)
    out.release()


if __name__ == "__main__":
    write(sys.argv[1] if len(sys.argv) > 1 else "samples/campus_demo.mp4")
