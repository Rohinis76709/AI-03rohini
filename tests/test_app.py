from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "streamlit_app.py")


def test_dashboard_runs_and_reacts_to_controls():
    app = AppTest.from_file(APP, default_timeout=90).run()
    assert not app.exception
    metrics = {m.label: m.value for m in app.metric}
    assert metrics["Alerts"] == "5" and metrics["Critical alerts"] == "2"

    app.sidebar.toggle[0].set_value(False).run()
    assert not app.exception
    assert {m.label: m.value for m in app.metric}["Critical alerts"] == "1"


def test_upload_pages_wait_for_a_file():
    app = AppTest.from_file(APP, default_timeout=90).run()
    for page in ("Upload a video", "Check a photo"):
        app.sidebar.radio[0].set_value(page).run()
        assert not app.exception and app.info


def test_playback_reaches_the_end():
    app = AppTest.from_file(APP, default_timeout=90).run()
    app.main.slider[0].set_value(37.0).run()
    app.button[0].click().run()
    assert not app.exception
