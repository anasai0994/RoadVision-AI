# RoadVision AI — Streamlit Dashboard

Upload a road video and run YOLOv8 vehicle tracking plus OpenCV lane visualization.

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Free deployment with Streamlit Community Cloud

1. Create a GitHub repository and upload `app.py`, `requirements.txt`, and `.streamlit/config.toml`.
2. Open https://share.streamlit.io/ and sign in with GitHub.
3. Choose **Create app**, select the repository, branch, and `app.py`.
4. Deploy. The app receives a public `*.streamlit.app` URL.

The free cloud runtime has limited CPU/RAM. Large 4K or long videos may be slow or exceed resource limits. Start with a short 720p/1080p clip. The app resizes frames to the selected processing width and uses YOLOv8n.

The first run downloads the pretrained `yolov8n.pt` weights.
