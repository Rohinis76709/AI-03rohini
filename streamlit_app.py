"""VISTA - AI Smart Campus Surveillance dashboard. Run: streamlit run streamlit_app.py"""
from __future__ import annotations

import os
import tempfile
import time
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from vista.detector import SEVERITY, Config, analyse_image, analyse_video

SAMPLE = Path(__file__).parent / "samples" / "campus_demo.mp4"
ICONS = {"Critical": "🔴", "Serious": "🟠", "Warning": "🟡"}
BLUE = "#338ced"

st.set_page_config(page_title="VISTA Campus Surveillance", page_icon="🎥", layout="wide")


@st.cache_data(max_entries=3, show_spinner=False)
def run_video(data: bytes, suffix: str, cfg: Config) -> dict:
    # OpenCV needs a real file; it is deleted as soon as the analysis ends.
    fd, path = tempfile.mkstemp(suffix=suffix)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        return analyse_video(path, cfg)
    finally:
        os.unlink(path)


@st.cache_data(max_entries=8, show_spinner=False)
def run_image(data: bytes, cfg: Config, min_score: float) -> dict:
    return analyse_image(data, cfg, min_score)


def show_alert(alert: dict) -> None:
    when = f"{alert['time']:.1f}s · " if "time" in alert else ""
    st.markdown(f"{ICONS[alert['severity']]} **{alert['severity']} · {alert['type']}**  \n{when}{alert['detail']}")


def sidebar() -> tuple[str, object, Config]:
    with st.sidebar:
        st.title("🎥 VISTA")
        st.caption("AI Smart Campus Surveillance demo")
        source = st.radio("Source", ["Demo campus clip", "Upload a video", "Check a photo"])
        upload = None
        if source == "Upload a video":
            upload = st.file_uploader("Fixed-camera video", type=["mp4", "avi", "mov", "mkv"])
        elif source == "Check a photo":
            upload = st.file_uploader("Photo", type=["jpg", "jpeg", "png"])

        st.subheader("Alert rules")
        crowd = st.slider("Crowd limit (people)", 2, 20, 5)
        loiter = st.slider("Loitering after (s)", 2, 30, 6)
        unattended = st.slider("Unattended object after (s)", 2, 30, 5)
        speed = st.slider("Running speed (body-heights/s)", 1.0, 5.0, 2.0, 0.1)
        sensitivity = st.slider("Detection sensitivity", 1, 10, 6, help="Higher finds fainter movement but adds noise.")

        st.subheader("Restricted zone")
        zone_on = st.toggle("Enabled", True)
        zx = st.slider("Left to right (%)", 0, 100, (72, 98), disabled=not zone_on)
        zy = st.slider("Top to bottom (%)", 0, 100, (25, 52), disabled=not zone_on)
    return source, upload, Config(
        zone=(zx[0] / 100, zy[0] / 100, zx[1] / 100, zy[1] / 100),
        zone_enabled=zone_on,
        sensitivity=52 - 4 * sensitivity,
        loiter_seconds=float(loiter),
        run_speed=speed,
        crowd_size=crowd,
        object_seconds=float(unattended),
    )


def photo_page(upload, cfg: Config) -> None:
    st.header("Photo check")
    if upload is None:
        st.info("Upload a photo in the sidebar. This works best with standing, fully visible people.")
        return
    score = st.slider("Minimum detection score", 0.0, 2.0, 0.5, 0.1)
    try:
        with st.spinner("Looking for people..."):
            result = run_image(upload.getvalue(), cfg, score)
    except ValueError as err:
        st.error(str(err))
        return
    left, right = st.columns([3, 1])
    left.image(result["image"], width="stretch")
    with right:
        st.metric("People found", result["people"])
        for alert in result["alerts"]:
            show_alert(alert)
        if not result["alerts"]:
            st.success("No alerts for this photo.")


def monitor_tab(result: dict) -> None:
    times, alerts = result["times"], result["alerts"]
    step = times[1] - times[0]
    left, right = st.columns([3, 1])
    with left:
        play = st.button("▶ Play from here", type="primary")
        start = st.slider("Time (s)", 0.0, float(times[-1]), 0.0, float(step), format="%.1f")
        screen = st.empty()
    with right:
        st.subheader("Live alerts")
        feed = st.empty()
    first = min(range(len(times)), key=lambda i: abs(times[i] - start))

    def show(i: int) -> None:
        screen.image(result["frames"][i], width="stretch")

    def show_feed(i: int) -> None:
        seen = [a for a in alerts if a["frame"] <= i]
        with feed.container():
            if not seen:
                st.caption("No alerts yet at this point in the clip.")
            for alert in reversed(seen[-6:]):
                show_alert(alert)

    show(first)
    show_feed(first)
    if play:
        # Touching any control stops playback, because Streamlit reruns the script.
        alert_frames = {a["frame"] for a in alerts}
        began = time.monotonic()
        i = first
        while i < len(times):
            show(i)
            if any(first < f <= i for f in alert_frames):
                show_feed(i)
                alert_frames = {f for f in alert_frames if f > i}
            time.sleep(max(0.03, step - 0.02))
            elapsed = times[first] + time.monotonic() - began
            i = max(i + 1, next((k for k in range(i, len(times)) if times[k] >= elapsed), len(times)))
        show(len(times) - 1)
        show_feed(len(times) - 1)


def alerts_tab(result: dict) -> None:
    if not result["alerts"]:
        st.success("No anomalies were found with the current rules.")
        return
    table = pd.DataFrame(result["alerts"])
    chosen = st.multiselect("Severity", list(ICONS), default=list(ICONS))
    table = table[table["severity"].isin(chosen)]
    if table.empty:
        st.info("No alerts match this filter.")
        return
    view = table[["time", "severity", "type", "detail"]]
    st.dataframe(
        view.assign(severity=view["severity"].map(lambda s: f"{ICONS[s]} {s}")),
        hide_index=True, width="stretch",
        column_config={"time": st.column_config.NumberColumn("time (s)", format="%.1f")},
    )
    st.download_button("Download alerts (CSV)", view.to_csv(index=False), "vista_alerts.csv", "text/csv")
    pick = st.selectbox("Evidence frame", table.index,
                        format_func=lambda i: f"{table.at[i, 'time']:.1f}s · {table.at[i, 'type']}")
    st.image(result["frames"][int(table.at[pick, "frame"])], width=720)


def analytics_tab(result: dict) -> None:
    left, right = st.columns(2)
    with left:
        st.subheader("People in view")
        data = pd.DataFrame({"Time (s)": result["times"], "People": result["people"]})
        st.altair_chart(
            alt.Chart(data).mark_line(color=BLUE, strokeWidth=2, interpolate="step-after").encode(
                x=alt.X("Time (s):Q"),
                y=alt.Y("People:Q", axis=alt.Axis(tickMinStep=1)),
                tooltip=[alt.Tooltip("Time (s):Q", format=".1f"), "People:Q"],
            ).properties(height=280), width="stretch")
        st.subheader("Alerts by type")
        counts = pd.Series([a["type"] for a in result["alerts"]], dtype="object").value_counts()
        data = pd.DataFrame({"Type": list(SEVERITY), "Alerts": [int(counts.get(k, 0)) for k in SEVERITY]})
        bars = alt.Chart(data).encode(
            x=alt.X("Alerts:Q", axis=alt.Axis(tickMinStep=1)),
            y=alt.Y("Type:N", sort="-x", title=None, axis=alt.Axis(labelLimit=220)),
            tooltip=["Type:N", "Alerts:Q"],
        )
        st.altair_chart(
            (bars.mark_bar(color=BLUE, size=18, cornerRadiusEnd=4)
             + bars.mark_text(align="left", dx=5, color="#efefef").encode(text="Alerts:Q")
             ).properties(height=220), width="stretch")
    with right:
        st.subheader("Footfall heatmap")
        st.image(result["heatmap"], width="stretch")
        st.caption("Brighter areas had people standing or walking there for longer.")


def video_page(source: str, upload, cfg: Config) -> None:
    st.header("Campus monitor")
    if source == "Demo campus clip":
        data, suffix = SAMPLE.read_bytes(), ".mp4"
        st.caption("Computer-generated sample clip. No real people are shown.")
    elif upload is None:
        st.info("Upload a video from a camera that does not move. The first 60 seconds are analysed.")
        return
    else:
        data, suffix = upload.getvalue(), Path(upload.name).suffix.lower()
    try:
        with st.spinner("Analysing video... this can take up to a minute."):
            result = run_video(data, suffix, cfg)
    except ValueError as err:
        st.error(str(err))
        return

    alerts = result["alerts"]
    cols = st.columns(4)
    cols[0].metric("Clip analysed", f"{result['times'][-1]:.0f} s")
    cols[1].metric("Peak people in view", max(result["people"]))
    cols[2].metric("Alerts", len(alerts))
    cols[3].metric("Critical alerts", sum(a["severity"] == "Critical" for a in alerts))

    monitor, log, analytics = st.tabs(["Monitor", "Alerts", "Analytics"])
    # Monitor is filled last so that playback does not hold up the other tabs.
    with log:
        alerts_tab(result)
    with analytics:
        analytics_tab(result)
    with monitor:
        monitor_tab(result)


source, upload, cfg = sidebar()
if source == "Check a photo":
    photo_page(upload, cfg)
else:
    video_page(source, upload, cfg)
