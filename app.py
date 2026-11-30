import base64
import binascii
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
    [data-testid="stMainBlockContainer"] { padding-top: 2rem; }
    h1, h2, h3, h4 {
        color: var(--ink);
        font-family: 'Avenir Next', 'Trebuchet MS', sans-serif;
        letter-spacing: -.025em;
    }
    .hero {
        position: relative;
        overflow: hidden;
        padding: 2rem 12rem 2.1rem 2.4rem;
        margin: .25rem 0 1.5rem;
        border: 1px solid rgba(156, 38, 53, .10);
        border-radius: 1.6rem;
        background:
            radial-gradient(ellipse at 85% 50%, rgba(255, 255, 255, .76), transparent 20rem),
            linear-gradient(112deg, #ffe5e2 0%, #fff1ed 54%, #f5ecff 100%);
        box-shadow: 0 12px 32px rgba(109, 52, 74, .08);
    }
    .hero:before {
        content: "🔬";
        position: absolute;
        right: 5.2rem;
        top: 1.6rem;
        font-size: 2.5rem;
        transform: rotate(12deg);
    }
    .hero:after {
        content: "";
        position: absolute;
        right: 3.8rem;
        top: 4.1rem;
        width: 4.6rem;
        height: 6rem;
        border-radius: 48% 48% 45% 45% / 58% 58% 42% 42%;
        background:
            radial-gradient(circle at 30% 42%, rgba(173, 104, 49, .38) 0 2px, transparent 3px),
            radial-gradient(circle at 66% 52%, rgba(173, 104, 49, .32) 0 2px, transparent 3px),
            radial-gradient(circle at 43% 72%, rgba(173, 104, 49, .3) 0 2px, transparent 3px),
            linear-gradient(125deg, #fffdf5 10%, #f6e5c6 72%, #e8c99a);
        box-shadow: inset -10px -8px 14px rgba(141, 91, 47, .12), 0 9px 14px rgba(107, 50, 56, .12);
        transform: rotate(12deg);
    }
    .hero-kicker {
        margin-bottom: .45rem;
        color: var(--berry);
        font-size: .76rem;
        font-weight: 800;
        letter-spacing: .14em;
        text-transform: uppercase;
    }
    .hero-title {
        margin: 0;
        color: var(--berry-dark);
        font-family: 'Avenir Next', 'Trebuchet MS', sans-serif;
        font-size: clamp(2.35rem, 5vw, 3.7rem);
        font-weight: 900;
        letter-spacing: -.055em;
        line-height: 1;
    }
    .hero-copy {
        max-width: 42rem;
        margin: .85rem 0 0;
        color: #594257;
        font-size: 1.03rem;
        line-height: 1.6;
    }
    [data-testid="stImage"] img {
        border-radius: .9rem;
    }
    @media (max-width: 700px) {
        .hero { padding: 1.6rem 1.4rem 7rem; }
        .hero:before { top: auto; right: 5rem; bottom: 3.4rem; }
        .hero:after { top: auto; right: 1.4rem; bottom: .4rem; }
        .hero-copy { max-width: 100%; }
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
        min-height: 3.1rem;
        border: 0;
        border-radius: 999px;
        background: linear-gradient(100deg, #a52e3e, #7d236f);
        color: white;
        font-family: 'Avenir Next', 'Trebuchet MS', sans-serif;
        font-size: 1rem;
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
    </style>

    <div class="hero">
      <div class="hero-kicker">🔬 &nbsp; Le Wagon · Data Science Project</div>
      <div class="hero-title">Egg Hunt</div>
      <p class="hero-copy">
        Parasitic Egg Detection and Classification in Microscopic Images
      </p>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.container(border=True):
    st.markdown('<div class="section-label">11 parasite egg species our models can identify</div>', unsafe_allow_html=True)
    st.image(
        Path(__file__).parent / "assets" / "species-guide.png",
        caption="Species supported by our detection and classification models",
        use_container_width=True,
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

st.markdown('<div class="section-label">01 · Choose a specimen</div>', unsafe_allow_html=True)
uploaded_file = st.file_uploader(
    "Drop a microscope image here, or browse",
    type=["jpg", "jpeg", "png"],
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
                                    st.metric("Top species", top_prediction["species"])
                                    st.progress(min(top_prediction["confidence"], 0.999999))
                                    st.caption(f"Confidence: {format_confidence(top_prediction['confidence'])}")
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
                                st.metric("Top species", detection["species"])
                                st.progress(min(detection["confidence"], 0.999999))
                                st.caption(f"Confidence: {format_confidence(detection['confidence'])}")

                            if top_prediction is not None:
                                if detection["species"] == top_prediction["species"]:
                                    st.success("Same guess! Both models agree.")
                                else:
                                    st.info("Different guesses — an interesting specimen to review.")

                    if index < len(detections):
                        st.divider()
        except requests.exceptions.RequestException as error:
            st.error(f"Could not reach the YOLO API: {error}")
        except ValueError as error:
            st.error(f"Could not read the YOLO response: {error}")
