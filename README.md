# VISTA: AI Smart Campus Surveillance

A demo dashboard that watches a campus camera clip, tracks people and objects, and raises alerts when something unusual happens. It is built with Python, Streamlit and OpenCV, needs no GPU or API key, and comes with a sample video.

## What it does

| Alert | Severity | Raised when |
|---|---|---|
| Restricted-zone intrusion | 🔴 Critical | A person steps inside the marked zone |
| Unattended object | 🔴 Critical | A small object stays in place for 5 s |
| Running | 🟠 Serious | A person moves faster than 2 body-heights per second |
| Loitering | 🟡 Warning | A person stays in one spot for 6 s |
| Crowding | 🟡 Warning | 5 or more people are in view for 1 s |

You can change every limit, and the zone, in the sidebar.

- **Monitor:** plays the annotated clip with a live alert feed.
- **Alerts:** a filterable log with the evidence frame for each alert and a CSV download.
- **Analytics:** people over time, alerts by type and a footfall heatmap.
- **Your own files:** upload a fixed-camera video, or a photo to count the people in it.

## Run it locally

You need Python 3.12.

```bash
git clone https://github.com/Rohinis76709/AI-03rohini.git
cd AI-03rohini
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS or Linux
pip install -r requirements.txt
streamlit run streamlit_app.py
```

The dashboard opens at http://localhost:8501.

## Deploy on Streamlit Community Cloud

1. Sign in at https://share.streamlit.io with GitHub and choose **Create app**.
2. Fill in the form:

   | Field | Value |
   |---|---|
   | Repository | `Rohinis76709/AI-03rohini` |
   | Branch | `main` |
   | Main file path | `streamlit_app.py` |

3. Open **Advanced settings** and set **Python version** to **3.12**.
4. Choose **Deploy**. No secrets are needed.

## How it works

1. **Find the empty scene.** The median of frames spread across the clip gives the background.
2. **Detect.** Anything that differs from the background becomes a box. Tall boxes are treated as people, others as objects.
3. **Track.** Boxes are matched from frame to frame, so each person keeps an ID.
4. **Apply the rules.** Position, speed and time standing still are checked against the limits above.

Photos have no background to compare with, so they use OpenCV's pre-trained HOG + SVM people detector instead.

## Limits

This is a demo, not a security product.

- The video detector uses classical computer vision, not a deep-learning model. It decides "person" or "object" by shape.
- The camera must stay still. People who overlap can be counted as one, which can cause missed or false alerts.
- Anything that stays put for more than about half the clip becomes part of the background.
- Only the first 60 seconds of a video are analysed, at 10 frames per second.
- The sample clip is computer-generated. Results on real footage will be less clean, and the limits need tuning for each camera.

The app does no face recognition and does not identify anyone. Uploaded videos are written to a temporary file that is deleted after analysis. Results stay in the server's memory cache until they are replaced or the app restarts. Get permission before you upload footage of real people.

## Project layout

```text
streamlit_app.py        dashboard (main file)
vista/detector.py       detection, tracking and alert rules
vista/sample.py         creates the sample clip
samples/campus_demo.mp4 sample clip
tests/                  automated tests
requirements.txt        packages for running and deploying
```

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

To rebuild the sample clip, run `python -m vista.sample`.
