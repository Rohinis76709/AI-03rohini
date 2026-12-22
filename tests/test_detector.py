from pathlib import Path

import cv2
import numpy as np
import pytest

from vista.detector import Config, analyse_image, analyse_video

CLIP = str(Path(__file__).resolve().parents[1] / "samples" / "campus_demo.mp4")


@pytest.fixture(scope="module")
def result():
    return analyse_video(CLIP)


def test_each_scripted_anomaly_is_reported_once_at_the_right_time(result):
    expected = {  # type: (earliest, latest) second, from the script in vista/sample.py
        "Loitering": (13, 15),
        "Restricted-zone intrusion": (16.5, 18.5),
        "Running": (20, 23),
        "Crowding": (29, 33),
        "Unattended object": (31.5, 34),
    }
    assert sorted(a["type"] for a in result["alerts"]) == sorted(expected)
    for alert in result["alerts"]:
        low, high = expected[alert["type"]]
        assert low <= alert["time"] <= high, alert


def test_outputs_line_up(result):
    assert len(result["times"]) == len(result["frames"]) == len(result["people"]) == 400
    assert all(f[:2] == b"\xff\xd8" for f in result["frames"])


def test_rules_follow_the_config():
    cfg = Config(zone_enabled=False, crowd_size=20, run_speed=5, loiter_seconds=30, object_seconds=30)
    assert analyse_video(CLIP, cfg)["alerts"] == []


def test_empty_scene_has_no_people_or_alerts(tmp_path):
    path = str(tmp_path / "empty.avi")
    out = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), 10, (320, 240))
    for _ in range(40):
        out.write(np.full((240, 320, 3), 120, np.uint8))
    out.release()
    result = analyse_video(path)
    assert result["alerts"] == [] and max(result["people"]) == 0


def test_bad_files_raise_a_readable_error(tmp_path):
    bad = tmp_path / "bad.mp4"
    bad.write_bytes(b"not a video")
    with pytest.raises(ValueError):
        analyse_video(str(bad))
    with pytest.raises(ValueError):
        analyse_image(b"not an image")


def test_blank_photo_has_no_people():
    blank = cv2.imencode(".png", np.full((480, 640, 3), 128, np.uint8))[1].tobytes()
    assert analyse_image(blank)["people"] == 0
