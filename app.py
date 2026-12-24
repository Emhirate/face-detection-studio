
"""Streamlit interface for image upload and browser webcam detection."""

import logging

import av
import cv2
import streamlit as st
from streamlit_webrtc import RTCConfiguration, VideoProcessorBase, webrtc_streamer

from src.config import (
    DEFAULT_MIN_NEIGHBORS,
    DEFAULT_SCALE_FACTOR,
    DEFAULT_BOX_THICKNESS,
    MIN_SCALE_FACTOR,
    MAX_SCALE_FACTOR,
    SCALE_FACTOR_STEP,
    MIN_NEIGHBORS,
    MAX_NEIGHBORS,
    MIN_BOX_THICKNESS,
    MAX_BOX_THICKNESS,
    SUPPORTED_IMAGE_TYPES,
    DEFAULT_OUTPUT_FILENAME,
)
from src.pipeline import FaceDetectionPipeline
from src.utils import decode_image, hex_to_bgr


st.set_page_config(
    page_title="Face Detection Studio",
    page_icon="👁️",
    layout="wide",
    initial_sidebar_state="expanded",
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)

logger = logging.getLogger(__name__)


# --------------------------------------------------
# Interface styling
# --------------------------------------------------

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
    }

    .stApp {
        background:
            radial-gradient(ellipse at 15% 0%, rgba(37, 99, 235, 0.13), transparent 35%),
            radial-gradient(ellipse at 90% 10%, rgba(124, 58, 237, 0.10), transparent 30%),
            #080d19;
        color: #edf2ff;
    }

    [data-testid="stHeader"] {
        background: rgba(8, 13, 25, 0.85);
    }

    [data-testid="stSidebar"] {
        background: #0d1526;
        border-right: 1px solid rgba(148, 163, 184, 0.13);
    }

    [data-testid="stSidebar"] > div:first-child {
        padding-top: 2rem;
    }

    h1, h2, h3 {
        color: #f4f7ff !important;
        letter-spacing: -0.6px;
    }

    p, label, .stMarkdown {
        color: #bdc9df;
    }

    .hero {
        padding: 30px 34px;
        border-radius: 22px;
        background: linear-gradient(115deg, #142b50 0%, #172344 52%, #30245a 100%);
        border: 1px solid rgba(147, 171, 255, 0.20);
        margin-bottom: 25px;
        box-shadow: 0 15px 45px rgba(0, 0, 0, 0.20);
    }

    .hero-tag {
        display: inline-block;
        padding: 6px 12px;
        border-radius: 30px;
        background: rgba(96, 165, 250, 0.16);
        color: #a9ccff;
        font-size: 11px;
        font-weight: 700;
        letter-spacing: 1.5px;
        margin-bottom: 14px;
    }

    .hero h1 {
        font-size: 36px;
        font-weight: 800;
        margin: 0 0 9px 0;
    }

    .hero p {
        font-size: 14px;
        color: #c5d3ed;
        margin: 0;
        line-height: 1.7;
    }

    .section-heading {
        font-size: 21px;
        font-weight: 700;
        color: #f0f5ff;
        margin-bottom: 5px;
    }

    .section-description {
        font-size: 13px;
        color: #91a2bd;
        margin-bottom: 20px;
    }

    .sidebar-brand {
        padding: 15px;
        border-radius: 15px;
        background: linear-gradient(135deg, #172e53, #28234e);
        border: 1px solid rgba(147, 171, 255, 0.18);
        margin-bottom: 25px;
    }

    .sidebar-brand-title {
        font-size: 17px;
        font-weight: 800;
        color: #f4f7ff;
    }

    .sidebar-brand-caption {
        font-size: 11px;
        color: #a9bddc;
        margin-top: 4px;
    }

    div[data-testid="stTabs"] button {
        color: #9eacc5;
        font-weight: 600;
    }

    div[data-testid="stTabs"] button[aria-selected="true"] {
        color: #8bbcff;
    }

    div[data-testid="stTabs"] [data-baseweb="tab-highlight"] {
        background-color: #60a5fa;
    }

    div[data-testid="stButton"] button,
    div[data-testid="stDownloadButton"] button {
        border-radius: 10px;
        border: 1px solid rgba(96, 165, 250, 0.45);
        background: linear-gradient(110deg, #2563eb, #6250d9);
        color: white;
        font-weight: 700;
        transition: all 0.2s ease;
    }

    div[data-testid="stButton"] button:hover,
    div[data-testid="stDownloadButton"] button:hover {
        border-color: #93c5fd;
        color: white;
        transform: translateY(-1px);
    }

    [data-testid="stFileUploader"] {
        border: 1px dashed rgba(125, 164, 230, 0.45);
        border-radius: 15px;
        padding: 10px;
        background: rgba(28, 44, 72, 0.35);
    }

    [data-testid="stImage"] img {
        border-radius: 12px;
    }

    [data-testid="stMetric"] {
        background: linear-gradient(135deg, #142541, #182443);
        border: 1px solid rgba(125, 164, 230, 0.18);
        padding: 18px;
        border-radius: 14px;
    }

    [data-testid="stMetricValue"] {
        color: #83baff;
        font-weight: 800;
    }

    div[data-baseweb="slider"] div[role="slider"] {
        background-color: #60a5fa;
    }

    .stAlert {
        border-radius: 12px;
    }

    hr {
        border-color: rgba(148, 163, 184, 0.15);
    }

    </style>
    """,
    unsafe_allow_html=True,
)


# --------------------------------------------------
# Header
# --------------------------------------------------

st.markdown(
    """
    <div class="hero">
        <div class="hero-tag">COMPUTER VISION • OPENCV</div>
        <h1>Face Detection Studio</h1>
        <p>A modular OpenCV implementation of the Viola–Jones face detection approach.</p>
    </div>
    """,
    unsafe_allow_html=True,
)


# --------------------------------------------------
# Sidebar settings
# --------------------------------------------------

with st.sidebar:

    st.markdown(
        """
        <div class="sidebar-brand">
            <div class="sidebar-brand-title">👁️ Face Detection Studio</div>
            <div class="sidebar-brand-caption">Computer Vision Workspace</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.header("Detection settings")

    scale_factor = st.slider(
        "Scale factor",
        min_value=MIN_SCALE_FACTOR,
        max_value=MAX_SCALE_FACTOR,
        value=DEFAULT_SCALE_FACTOR,
        step=SCALE_FACTOR_STEP,
        help="Smaller values scan more scales and may detect more faces, at a higher computational cost.",
    )

    min_neighbors = st.slider(
        "Minimum neighbors",
        min_value=MIN_NEIGHBORS,
        max_value=MAX_NEIGHBORS,
        value=DEFAULT_MIN_NEIGHBORS,
        step=1,
        help="Higher values generally make detections more conservative.",
    )

    box_color = st.color_picker("Bounding-box color", "#FF0000")

    box_thickness = st.slider(
        "Bounding-box thickness",
        MIN_BOX_THICKNESS,
        MAX_BOX_THICKNESS,
        DEFAULT_BOX_THICKNESS,
    )


# --------------------------------------------------
# Detection pipeline factory
# --------------------------------------------------

def make_pipeline():
    return FaceDetectionPipeline(
        scale_factor=scale_factor,
        min_neighbors=min_neighbors,
        box_color=hex_to_bgr(box_color),
        box_thickness=box_thickness,
    )


# --------------------------------------------------
# Main navigation
# --------------------------------------------------

image_tab, camera_tab, about_tab = st.tabs(
    ["🖼️ Image upload", "📷 Live camera", "ℹ️ About"]
)


# --------------------------------------------------
# Image upload interface
# --------------------------------------------------

with image_tab:

    st.markdown(
        '<div class="section-heading">Detect faces in an image</div>',
        unsafe_allow_html=True,
    )

    uploaded = st.file_uploader(
        "Choose an image",
        type=SUPPORTED_IMAGE_TYPES,
    )

    if uploaded is not None:

        try:
            original = decode_image(uploaded.getvalue())
            result = make_pipeline().process(original)

            logger.info(
                "Image processing completed. Faces detected: %d",
                result.num_faces,
            )

            st.divider()

            left, right = st.columns(2, gap="large")

            with left:
                st.image(
                    cv2.cvtColor(original, cv2.COLOR_BGR2RGB),
                    caption="Original image",
                    use_container_width=True,
                )

            with right:
                st.image(
                    cv2.cvtColor(result.image, cv2.COLOR_BGR2RGB),
                    caption="Detection result",
                    use_container_width=True,
                )

            st.divider()

            metric_col, download_col = st.columns([1, 2])

            with metric_col:
                st.metric("Faces detected", result.num_faces)

            with download_col:
                ok, encoded = cv2.imencode(".png", result.image)

                if ok:
                    st.download_button(
                        "⬇️ Download annotated image",
                        data=encoded.tobytes(),
                        file_name=DEFAULT_OUTPUT_FILENAME,
                        mime="image/png",
                        use_container_width=True,
                    )

            if result.num_faces == 0:
                st.info(
                    "No faces were detected. Try adjusting the detection settings or using a clearer, front-facing image."
                )

        except (ValueError, TypeError, FileNotFoundError) as exc:
            logger.exception("Image processing failed.")
            st.error(str(exc))


# --------------------------------------------------
# Live camera interface
# --------------------------------------------------

with camera_tab:

    st.markdown(
        '<div class="section-heading">Run face detection from your browser camera</div>',
        unsafe_allow_html=True,
    )

    st.write(
        "Allow camera access when your browser prompts you. Use the Start/Stop control to manage the stream."
    )

    class FaceVideoProcessor(VideoProcessorBase):

        def __init__(self):
            self.pipeline = make_pipeline()
            self.consecutive_face_frames = 0
            self.required_consecutive_frames = 3

        def recv(self, frame: av.VideoFrame) -> av.VideoFrame:

            bgr = frame.to_ndarray(format="bgr24")
            result = self.pipeline.process(bgr)

            if result.num_faces > 0:
                self.consecutive_face_frames += 1
            else:
                self.consecutive_face_frames = 0

            if self.consecutive_face_frames >= self.required_consecutive_frames:
                output = result.image
            else:
                output = bgr

            return av.VideoFrame.from_ndarray(output, format="bgr24")

    webrtc_streamer(
        key="face-detection-camera",
        video_processor_factory=FaceVideoProcessor,
        media_stream_constraints={"video": True, "audio": False},
        rtc_configuration=RTCConfiguration(
            {"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]}
        ),
        async_processing=True,
    )


# --------------------------------------------------
# About interface
# --------------------------------------------------

with about_tab:

    st.markdown(
        '<div class="section-heading">How it works</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        Frames and uploaded images pass through a reusable processing pipeline:

        1. **Input:** image upload or browser camera frame.
        2. **Preprocessing:** validate the image and convert it to grayscale.
        3. **Detection:** OpenCV Haar Cascade (`haarcascade_frontalface_default.xml`).
        4. **Annotation:** draw configurable bounding boxes.
        5. **Output:** display, download, or reuse the annotated image.

        This application performs **face detection**, not face recognition. It locates
        faces but does not identify who a person is.
        """
    )

    st.caption(
        "Camera access requires browser permission. Live streaming may require HTTPS and a working WebRTC network path."
    )
