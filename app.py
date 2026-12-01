import base64
import binascii
import html
import math
import os
from io import BytesIO
from pathlib import Path

import requests
import streamlit as st
from PIL import Image, ImageDraw, ImageOps


def decode_image(value, field):
    if not isinstance(value, str):
        raise ValueError(f"{field} must be a base64-encoded image.")
    try:
        image_bytes = base64.b64decode(value, validate=True)
    except (binascii.Error, ValueError) as error:
        raise ValueError(f"{field} is not valid base64.") from error
    if not image_bytes:
        raise ValueError(f"{field} cannot be empty.")
    return image_bytes


def parse_confidence(value, field):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field} must be a number between 0 and 1.")
    if not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError(f"{field} must be a number between 0 and 1.")
    return float(value)


def display_confidence(confidence):
    return min(confidence, 0.999999) * 100


def format_confidence(confidence):
    return f"{display_confidence(confidence):.4f}%"


def parse_yolo_response(payload):
    if not isinstance(payload, dict):
        raise ValueError("The YOLO API response must be a JSON object.")

    raw_detections = payload.get("detections")
    if not isinstance(raw_detections, list):
        raise ValueError("The YOLO response must include a detections list.")

    detections = []
    for index, detection in enumerate(raw_detections, start=1):
        field = f"detections[{index - 1}]"
        if not isinstance(detection, dict):
            raise ValueError(f"{field} must be an object.")

        bbox = detection.get("bbox")
        if (
            not isinstance(bbox, list)
            or len(bbox) != 4
            or any(isinstance(value, bool) or not isinstance(value, (int, float)) for value in bbox)
        ):
            raise ValueError(f"{field}.bbox must contain [x1, y1, x2, y2] pixel coordinates.")
        if not all(math.isfinite(value) for value in bbox) or bbox[0] >= bbox[2] or bbox[1] >= bbox[3]:
            raise ValueError(f"{field}.bbox must contain finite coordinates with positive width and height.")

        species = detection.get("species")
        if not isinstance(species, str) or not species.strip():
            raise ValueError(f"{field}.species must be a non-empty string.")

        detections.append({
            "bbox": bbox,
            "crop_image": decode_image(detection.get("crop_image"), f"{field}.crop_image"),
            "species": species,
            "confidence": parse_confidence(detection.get("confidence"), f"{field}.confidence"),
        })

    return detections


def parse_classifier_response(payload):
    if not isinstance(payload, list) or not payload or not isinstance(payload[0], dict):
        raise ValueError("The classifier response must be a non-empty list of prediction results.")

    predictions = payload[0].get("predictions")
    if not isinstance(predictions, list) or not predictions:
        raise ValueError("The classifier response must include a non-empty predictions list.")

    parsed_predictions = []
    for index, prediction in enumerate(predictions):
        if not isinstance(prediction, dict):
            raise ValueError(f"Classifier prediction {index + 1} must be an object.")
        species = prediction.get("species")
        if not isinstance(species, str) or not species.strip():
            raise ValueError(f"Classifier prediction {index + 1} must include a species name.")
        parsed_predictions.append({
            "species": species,
            "confidence": parse_confidence(
                prediction.get("confidence"),
                f"classifier prediction {index + 1} confidence",
            ),
        })
    return parsed_predictions


def post_image(url, filename, image_bytes):
    response = requests.post(
        f"{url}/predict",
        files={"img": (filename, image_bytes, "image/png")},
        timeout=120,
    )
    response.raise_for_status()
    try:
        return response.json()
    except requests.exceptions.JSONDecodeError as error:
        raise ValueError(f"{url}/predict returned invalid JSON.") from error


def draw_detection_boxes(image, detections):
    annotated = image.copy()
    draw = ImageDraw.Draw(annotated)
    line_width = max(3, image.width // 300)
    for detection in detections:
        x1, y1, x2, y2 = (int(coordinate) for coordinate in detection["bbox"])
        draw.rectangle((x1, y1, x2, y2), outline="red", width=line_width)
    return annotated


st.set_page_config(page_title="Egg Hunt", page_icon="🔬", layout="wide")
logo_base64 = base64.b64encode(
    (Path(__file__).parent / "assets" / "egg-hunt-logo.png").read_bytes()
).decode("ascii")
emblem_base64 = base64.b64encode(
    (Path(__file__).parent / "assets" / "egg-hunt-emblem.png").read_bytes()
).decode("ascii")
species_guide_base64 = base64.b64encode(
    (Path(__file__).parent / "assets" / "species-guide.png").read_bytes()
).decode("ascii")
st.markdown(
    """
    <style>
    :root {
        --ink: #321c32;
        --berry: #9c2635;
        --berry-dark: #741b2a;
        --pink: #fff0ee;
        --paper: #fffaf7;
        --blue: #20b9ca;
        --violet: #7748dc;
        --muted: #765f71;
    }

    .stApp {
        background:
            radial-gradient(ellipse at 92% 8%, rgba(255, 206, 214, .42), transparent 28rem),
            linear-gradient(180deg, #fff8f5 0%, #fffaf7 46%, #fffdfb 100%);
        color: var(--ink);
        font-family: 'Avenir Next', 'Trebuchet MS', sans-serif;
    }
    [data-testid="stHeader"] {
        background: transparent;
        height: 0;
    }
    [data-testid="stHeader"] * { visibility: hidden; }
    [data-testid="stMainBlockContainer"] { padding-top: .65rem; }
    h1, h2, h3, h4 {
        color: var(--ink);
        font-family: 'Avenir Next', 'Trebuchet MS', sans-serif;
        letter-spacing: -.025em;
    }
    .hero {
        padding: .65rem 1rem;
        margin: 0 0 .55rem;
        border: 1px solid rgba(156, 38, 53, .10);
        border-radius: 1.6rem;
        background:
            radial-gradient(ellipse at 85% 50%, rgba(255, 255, 255, .76), transparent 20rem),
            linear-gradient(112deg, #ffe5e2 0%, #fff1ed 54%, #f5ecff 100%);
        box-shadow: 0 12px 32px rgba(109, 52, 74, .08);
    }
    .hero-inner {
        display: grid;
        grid-template-columns: minmax(0, 1fr) 112px;
        align-items: center;
        gap: 1rem;
        max-width: 860px;
        margin: 0 auto;
    }
    .hero-brand {
        min-width: 0;
        text-align: center;
    }
    .hero-kicker {
        margin-bottom: .45rem;
        color: var(--berry);
        font-size: .68rem;
        font-weight: 800;
        letter-spacing: .14em;
        text-transform: uppercase;
    }
    .hero-inner img.hero-logo {
        display: block;
        width: 100%;
        max-width: 380px;
        height: auto;
        margin: .25rem auto .4rem;
    }
    .hero-inner img.hero-emblem {
        display: block;
        width: 112px;
        max-width: 112px;
        height: auto;
        margin: 0 auto;
        justify-self: center;
    }
    .hero-copy {
        max-width: 42rem;
        margin: .35rem 0 0;
        color: #594257;
        font-size: .86rem;
        line-height: 1.35;
    }
    .species-guide {
        margin: 0 0 .65rem;
        padding: .65rem 1rem .75rem;
        border: 1px solid rgba(156, 38, 53, .13);
        border-radius: 1.15rem;
        background: rgba(255, 255, 255, .76);
        text-align: center;
    }
    .species-guide-title {
        margin: 0 0 .4rem;
        color: var(--berry);
        font-size: .72rem;
        font-weight: 800;
        letter-spacing: .1em;
        text-transform: uppercase;
    }
    .species-guide img {
        display: block;
        width: 100%;
        max-width: 720px;
        max-height: 320px;
        margin: 0 auto;
        object-fit: contain;
        border-radius: .65rem;
    }
    [data-testid="stImage"] img {
        border-radius: .9rem;
    }
    @media (min-width: 701px) {
        .st-key-landing-layout [data-testid="stHorizontalBlock"] {
            align-items: flex-start;
        }
    }
    @media (max-width: 700px) {
        .hero { padding: .7rem .8rem; }
        .hero-inner {
            grid-template-columns: minmax(0, 1fr) 92px;
            gap: .5rem;
        }
        .hero-kicker { font-size: .62rem; letter-spacing: .09em; }
        .hero-inner img.hero-logo { max-width: 300px; }
        .hero-inner img.hero-emblem {
            width: 92px;
            max-width: 92px;
        }
        .hero-copy { max-width: 100%; font-size: .78rem; }
        .species-guide {
            margin-bottom: .5rem;
            padding: .45rem .6rem .55rem;
        }
        .species-guide img { max-height: 270px; }
        .st-key-landing-layout [data-testid="stHorizontalBlock"] {
            flex-direction: column;
            gap: .65rem;
        }
        .st-key-landing-layout [data-testid="column"] {
            width: 100% !important;
            flex: 1 1 100% !important;
        }
    }
    @media (max-width: 460px) {
        .hero-inner { grid-template-columns: 1fr; }
        .hero-inner img.hero-emblem { display: none; }
        .hero-brand { display: grid; grid-template-columns: minmax(0, 1fr); justify-items: center; }
        .hero-inner img.hero-logo { max-width: 260px; }
        .hero-kicker { margin-bottom: .2rem; }
        .hero-copy { margin-top: .2rem; }
    }
    .section-label {
        margin: 1.2rem 0 .45rem;
        color: var(--berry);
        font-size: .75rem;
        font-weight: 800;
        letter-spacing: .13em;
        text-transform: uppercase;
    }
    .stButton > button[kind="primary"], [data-testid="stFormSubmitButton"] button {
        min-height: 3.6rem;
        padding: 0 1.5rem;
        border: 0;
        border-radius: 999px;
        background: linear-gradient(100deg, #a52e3e, #7d236f);
        color: white;
        font-family: 'Avenir Next', 'Trebuchet MS', sans-serif;
        font-size: 1.1rem;
        font-weight: 800;
        box-shadow: 0 7px 16px rgba(132, 37, 71, .2);
        transition: transform .15s ease, box-shadow .15s ease;
    }
    .stButton > button[kind="primary"]:hover, [data-testid="stFormSubmitButton"] button:hover {
        border: 0;
        color: white;
        box-shadow: 0 10px 20px rgba(132, 37, 71, .26);
        transform: translateY(-1px);
    }
    [data-testid="stFileUploader"] section {
        border: 1.5px dashed #e2a8ad;
        border-radius: 1.1rem;
        background: rgba(255, 255, 255, .68);
        padding: .45rem .7rem;
    }
    [data-testid="stFileUploader"] section:hover {
        border-color: var(--berry);
        background: #fff7f5;
    }
    [data-testid="stVerticalBlockBorderWrapper"] {
        border-color: rgba(156, 38, 53, .13) !important;
        border-radius: 1.15rem !important;
        background: rgba(255, 255, 255, .76);
        box-shadow: 0 7px 20px rgba(76, 44, 64, .055);
    }
    [data-testid="stMetric"] {
        padding: .8rem 1rem;
        border-radius: .85rem;
        background: #fff4f1;
    }
    [data-testid="stMetricLabel"] { color: var(--muted); }
    [data-testid="stMetricValue"] {
        color: var(--berry-dark);
        font-family: 'Nunito', 'Trebuchet MS', sans-serif;
        font-weight: 800;
    }
    .model-species {
        min-height: 4.7rem;
        margin: .25rem 0 .7rem;
        padding: .8rem .9rem;
        border-radius: .85rem;
        background: #fff4f1;
    }
    .model-species-label {
        display: block;
        margin-bottom: .3rem;
        color: #594257;
        font-size: .78rem;
        font-weight: 700;
    }
    .model-species-name {
        display: block;
        color: var(--berry-dark);
        font-family: 'Nunito', 'Trebuchet MS', sans-serif;
        font-size: 1.2rem;
        font-weight: 800;
        line-height: 1.35;
        overflow-wrap: anywhere;
    }
    .confidence-label {
        margin: .45rem 0 .15rem;
        color: #594257;
        font-size: .85rem;
        font-weight: 800;
    }
    .confidence-value {
        margin-top: -.25rem;
        color: var(--berry-dark);
        font-size: 1rem;
        font-weight: 800;
    }
    [data-testid="stProgressBar"] > div > div {
        background: linear-gradient(90deg, var(--blue), var(--violet), #c24985);
    }
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #f8efff, #fff7f4 75%);
        border-right: 1px solid rgba(119, 72, 220, .10);
    }
    [data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3 {
        color: #583583;
    }
    [data-testid="stAlert"] { border-radius: 1rem; }
    hr { border-color: rgba(156, 38, 53, .13); }
    [data-testid="stExpander"] { margin-top: .15rem; }
    [data-testid="stMainBlockContainer"] > div > div { gap: .4rem; }
    </style>

    <div class="hero">
      <div class="hero-inner">
        <div class="hero-brand">
          <div class="hero-kicker">🔬 &nbsp; Le Wagon · Data Science Project</div>
          <img class="hero-logo" src="data:image/png;base64,__LOGO_IMAGE_DATA__" alt="Egg Hunt">
          <p class="hero-copy">
            Parasitic Egg Detection and Classification in Microscopic Images
          </p>
        </div>
        <img class="hero-emblem" src="data:image/png;base64,__EMBLEM_IMAGE_DATA__" alt="Microscope view of a parasite egg">
      </div>
    </div>
    """
    .replace("__LOGO_IMAGE_DATA__", logo_base64)
    .replace("__EMBLEM_IMAGE_DATA__", emblem_base64),
    unsafe_allow_html=True,
)

with st.sidebar:
    st.header("🧪 Lab settings")
    st.caption("Connect the two model services.")
    yolo_api_url = st.text_input(
        "YOLO API URL",
        value=os.getenv("EGG_HUNT_YOLO_API_URL", "http://127.0.0.1:8081"),
        help="For local Docker, map the YOLO container port 8080 to host port 8081.",
    ).rstrip("/")
    class_api_url = st.text_input(
        "Classifier API URL",
        value=os.getenv("EGG_HUNT_CLASS_API_URL", "http://127.0.0.1:8080"),
        help="For local Docker, map the classifier container port 8080 to host port 8080.",
    ).rstrip("/")

with st.container(key="landing-layout"):
    species_column, controls_column = st.columns([1.15, 0.85], gap="medium")
    with species_column:
        st.markdown(
            '<div class="species-guide">'
            '<div class="species-guide-title">11 parasite egg species our models can identify</div>'
            f'<img src="data:image/png;base64,{species_guide_base64}" '
            'alt="Microscope reference images of the 11 parasite egg species supported by the models">'
            '</div>',
            unsafe_allow_html=True,
        )

    with controls_column:
        st.markdown(
            '<div class="section-label">01 · Choose a specimen</div>',
            unsafe_allow_html=True,
        )
        uploaded_file = st.file_uploader(
            "Drop a microscope image here, or browse",
            type=["jpg", "jpeg", "png"],
            label_visibility="collapsed",
        )

        example_dir = Path(__file__).parent / "assets" / "examples"
        example_images = sorted(
            path for path in example_dir.iterdir()
            if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png"}
        ) if example_dir.is_dir() else []

        selected_example = None
        if example_images:
            with st.expander("Or try an example image", expanded=False):
                selected_example = st.selectbox(
                    "Choose a sample",
                    example_images,
                    index=None,
                    placeholder="Choose an example...",
                    format_func=lambda path: path.stem,
                    key="selected_example",
                    label_visibility="collapsed",
                )
                if selected_example is not None:
                    with Image.open(selected_example) as example_image:
                        thumbnail = ImageOps.contain(example_image.convert("RGB"), (280, 150))
                    preview = Image.new("RGB", (280, 150), "#fffaf7")
                    preview.paste(
                        thumbnail,
                        ((preview.width - thumbnail.width) // 2, (preview.height - thumbnail.height) // 2),
                    )
                    st.image(preview, caption=f"Example: {selected_example.stem}", width=280)

        if uploaded_file is not None:
            image_bytes = uploaded_file.getvalue()
            image_filename = uploaded_file.name
        elif selected_example is not None:
            image_bytes = selected_example.read_bytes()
            image_filename = selected_example.name
        else:
            image_bytes = None
            image_filename = None

        if image_filename:
            st.caption(f"Ready to analyze: **{image_filename}**")

        submitted = st.button("🔎  Find the egg", type="primary")

if submitted:
    if image_bytes is None:
        st.warning("Upload an image or choose one of the examples first.")
    elif not yolo_api_url or not class_api_url:
        st.error("Enter both API URLs in the sidebar.")
    else:
        try:
            with st.spinner("YOLO is locating eggs..."):
                yolo_payload = post_image(
                    yolo_api_url,
                    image_filename,
                    image_bytes,
                )
            detections = parse_yolo_response(yolo_payload)
            original_image = ImageOps.exif_transpose(
                Image.open(BytesIO(image_bytes)).convert("RGB")
            )

            st.markdown('<div class="section-label">02 · Detection map</div>', unsafe_allow_html=True)
            original_column, detection_column = st.columns(2)
            with original_column:
                st.markdown("#### Uploaded image")
                st.image(original_image, width=360)
            with detection_column:
                st.markdown("#### YOLO detection")
                st.image(
                    draw_detection_boxes(original_image, detections),
                    caption="Detected egg locations",
                    width=360,
                )

            if not detections:
                st.info("No eggs found this time. Try another image or check the detection service.")
            else:
                st.markdown('<div class="section-label">03 · Model Comparison</div>', unsafe_allow_html=True)
                st.subheader("One crop, two guesses")
                for index, detection in enumerate(detections, start=1):
                    with st.container(border=True):
                        st.markdown(f"### 🥚 Specimen {index}")
                        image_column, results_column = st.columns([1, 2], vertical_alignment="center")
                        with image_column:
                            st.image(
                                detection["crop_image"],
                                caption="The detected crop",
                                width=200,
                            )

                        with results_column:
                            cnn_column, yolo_column = st.columns(2)
                            top_prediction = None
                            with cnn_column:
                                st.markdown("#### 🧠 Our CNN")
                                try:
                                    with st.spinner(f"Classifying specimen {index}..."):
                                        classifier_payload = post_image(
                                            class_api_url,
                                            f"egg_{index}.png",
                                            detection["crop_image"],
                                        )
                                    cnn_predictions = parse_classifier_response(classifier_payload)
                                    top_prediction = cnn_predictions[0]
                                    st.markdown(
                                        '<div class="model-species">'
                                        '<span class="model-species-label">Top species</span>'
                                        f'<span class="model-species-name">{html.escape(top_prediction["species"])}</span>'
                                        '</div>',
                                        unsafe_allow_html=True,
                                    )
                                    st.markdown('<div class="confidence-label">Model confidence</div>', unsafe_allow_html=True)
                                    st.progress(min(top_prediction["confidence"], 0.999999))
                                    st.markdown(
                                        f'<div class="confidence-value">{format_confidence(top_prediction["confidence"])}</div>',
                                        unsafe_allow_html=True,
                                    )
                                    if len(cnn_predictions) > 1:
                                        with st.expander("See other CNN guesses"):
                                            for prediction in cnn_predictions[1:]:
                                                st.write(
                                                    f"{prediction['species']} · "
                                                    f"{format_confidence(prediction['confidence'])}"
                                                )
                                except requests.exceptions.RequestException as error:
                                    st.error(f"CNN service unavailable: {error}")
                                except ValueError as error:
                                    st.error(f"Could not read CNN result: {error}")

                            with yolo_column:
                                st.markdown("#### 👁️ YOLO says")
                                st.markdown(
                                    '<div class="model-species">'
                                    '<span class="model-species-label">Top species</span>'
                                    f'<span class="model-species-name">{html.escape(detection["species"])}</span>'
                                    '</div>',
                                    unsafe_allow_html=True,
                                )
                                st.markdown('<div class="confidence-label">Model confidence</div>', unsafe_allow_html=True)
                                st.progress(min(detection["confidence"], 0.999999))
                                st.markdown(
                                    f'<div class="confidence-value">{format_confidence(detection["confidence"])}</div>',
                                    unsafe_allow_html=True,
                                )

                            if top_prediction is not None:
                                if detection["species"] == top_prediction["species"]:
                                    st.success("Same guess! Both models agree.")
                                else:
                                    st.info("Different guesses")

                    if index < len(detections):
                        st.divider()
        except requests.exceptions.RequestException as error:
            st.error(f"Could not reach the YOLO API: {error}")
        except ValueError as error:
            st.error(f"Could not read the YOLO response: {error}")
