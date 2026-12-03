import base64
import binascii
import hashlib
import html
import math
import re
from io import BytesIO
from pathlib import Path

import requests
import streamlit as st
from PIL import Image, ImageDraw, ImageOps

SPECIES_ORDER = (
    "Fasciolopsis buski",
    "Ascaris lumbricoides",
    "Hookworm egg",
    "Trichuris trichiura",
    "Taenia spp. egg",
    "Opisthorchis viverrine",
    "Paragonimus spp.",
    "Enterobius vermicularis",
    "Hymenolepis diminuta",
    "Capillaria philippinensis",
    "Hymenolepis nana",
)

GUIDE_SPECIES_ORDER = (
    "Ascaris lumbricoides",
    "Capillaria philippinensis",
    "Enterobius vermicularis",
    "Fasciolopsis buski",
    "Hookworm egg",
    "Hymenolepis diminuta",
    "Hymenolepis nana",
    "Opisthorchis viverrine",
    "Paragonimus spp.",
    "Taenia spp. egg",
    "Trichuris trichiura",
)

API_CLASS_URL=st.secrets["API_CLASS_URL"]
API_YOLO_URL=st.secrets["API_YOLO_URL"]


yolo_api_url = API_YOLO_URL.rstrip("/")
class_api_url = API_CLASS_URL.rstrip("/")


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


@st.cache_data
def create_example_thumbnail(image_bytes):
    with Image.open(BytesIO(image_bytes)) as example_image:
        thumbnail = ImageOps.contain(example_image.convert("RGB"), (280, 150))
    preview = Image.new("RGB", (280, 150), "#fffaf7")
    preview.paste(
        thumbnail,
        ((preview.width - thumbnail.width) // 2, (preview.height - thumbnail.height) // 2),
    )
    output = BytesIO()
    preview.save(output, format="PNG")
    return output.getvalue()


def create_detection_preview(image, detections=None):
    if isinstance(image, bytes):
        with Image.open(BytesIO(image)) as source_image:
            image = source_image.convert("RGB")
    else:
        image = image.convert("RGB")
    thumbnail = ImageOps.contain(image, (280, 150))
    offset_x = (280 - thumbnail.width) // 2
    offset_y = (150 - thumbnail.height) // 2
    preview = Image.new("RGB", (280, 150), "#fffaf7")
    preview.paste(thumbnail, (offset_x, offset_y))
    if not detections:
        return preview

    scale = thumbnail.width / image.width
    scaled_detections = []
    for detection in detections:
        x1, y1, x2, y2 = detection["bbox"]
        scaled_detections.append({
            "bbox": [
                offset_x + x1 * scale,
                offset_y + y1 * scale,
                offset_x + x2 * scale,
                offset_y + y2 * scale,
            ],
        })
    return draw_detection_boxes(preview, scaled_detections)


def select_guide_species(species):
    st.session_state["example_species"] = species
    st.session_state.pop("selected_example_path", None)


def begin_prediction():
    if (
        st.session_state.get("uploaded_image") is None
        and not st.session_state.get("selected_example_path")
    ):
        st.session_state["selection_error"] = (
            "Upload an image or select an example image before starting a prediction."
        )
        return

    st.session_state.pop("selection_error", None)
    st.session_state.pop("prediction_cache", None)
    st.session_state["app_view"] = "results"
    st.session_state["scroll_to_top"] = True


def return_to_selection():
    st.session_state["app_view"] = "selection"
    st.session_state["scroll_to_top"] = True


def is_species_prediction_correct(predicted_species, true_species):
    return predicted_species.strip().casefold() == true_species.casefold()


st.set_page_config(page_title="Egg Hunt", page_icon="🔬", layout="wide")


@st.dialog("Full-size image", width="large")
def show_full_size_image(image, caption):
    st.image(image, caption=caption, width="stretch")
    st.caption("Use the image fullscreen control to zoom in further.")


if "selection_defaults_initialized" not in st.session_state:
    st.session_state.pop("selected_example_path", None)
    st.session_state.pop("example_species", None)
    st.session_state["selection_defaults_initialized"] = True
st.session_state.setdefault("app_view", "selection")
app_view = st.session_state["app_view"]
scroll_to_top = st.session_state.pop("scroll_to_top", False)
if app_view == "results":
    app_view_styles = ".hero, .st-key-landing-layout { display: none !important; }"
else:
    app_view_styles = """
        @media (min-width: 701px) and (min-height: 700px) {
            html, body {
                height: 100% !important;
                overflow: hidden !important;
            }
            [data-testid="stAppViewContainer"] {
                height: 100vh !important;
                overflow: hidden !important;
            }
            [data-testid="stMain"] {
                height: 100% !important;
                overflow-y: auto !important;
            }
            [data-testid="stMainBlockContainer"] {
                min-height: 100%;
                padding-bottom: .2rem !important;
            }
        }
    """
logo_base64 = base64.b64encode(
    (Path(__file__).parent / "assets" / "egg-hunt-logo.png").read_bytes()
).decode("ascii")
emblem_base64 = base64.b64encode(
    (Path(__file__).parent / "assets" / "egg-hunt-emblem.png").read_bytes()
).decode("ascii")
species_guide_base64 = base64.b64encode(
    (
        Path(__file__).parent
        / "assets"
        / "Samples-of-parasite-eggs-extracted-from-the-Chula-ParasiteEgg-11-dataset-Images-are.webp"
    ).read_bytes()
).decode("ascii")
species_guide_hotspot_styles = []
for index, guide_species in enumerate(GUIDE_SPECIES_ORDER):
    row, column = divmod(index, 4)
    top = (0, 33.9, 67.8)[row]
    species_guide_hotspot_styles.append(
        f"""
        .st-key-guide-species-{index} {{
            position: absolute !important;
            left: {column * 25.3}%;
            top: {top}%;
            width: 24%;
            height: 26.8% !important;
            min-height: 0 !important;
            margin: 0 !important;
            padding: 0 !important;
            z-index: 2;
        }}
        .st-key-guide-species-{index} [data-testid="stButton"] {{
            position: absolute !important;
            inset: 0 !important;
            width: 100% !important;
            height: 100% !important;
            min-height: 0 !important;
        }}
        .st-key-guide-species-{index} button {{
            position: absolute !important;
            inset: 0 !important;
            width: 100% !important;
            height: 100% !important;
            min-height: 0 !important;
            padding: 0;
            border: 0;
            border-radius: .25rem;
            background: transparent;
            color: transparent;
            cursor: pointer;
            font-size: 0;
            box-shadow: none;
        }}
        .st-key-guide-species-{index} button:hover,
        .st-key-guide-species-{index} button:focus-visible {{
            outline: 2px solid var(--berry);
            outline-offset: -2px;
            background: rgba(156, 38, 53, .12);
        }}
        """
    )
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
    .st-key-species-guide-panel {
        margin: 0 0 .65rem;
        padding: .55rem .65rem .65rem;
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
    .species-guide-hint {
        margin: 0 0 .45rem;
        color: var(--muted);
        font-size: .78rem;
    }
    .st-key-species-guide-hotspots {
        position: relative;
        width: 100%;
        max-width: 520px;
        aspect-ratio: 850 / 763;
        margin: 0 auto;
        overflow: hidden;
        border-radius: .65rem;
        background-image: url("data:image/webp;base64,__SPECIES_GUIDE_IMAGE_DATA__");
        background-position: center;
        background-repeat: no-repeat;
        background-size: 100% 100%;
    }
    __SPECIES_GUIDE_HOTSPOT_STYLES__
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
        .st-key-species-guide-panel {
            margin-bottom: .5rem;
            padding: .45rem .6rem .55rem;
        }
        .st-key-landing-layout [data-testid="stHorizontalBlock"] {
            flex-direction: column;
            gap: .65rem;
        }
        .st-key-landing-layout [data-testid="column"] {
            width: 100% !important;
            flex: 1 1 100% !important;
        }
        .st-key-prediction-results [data-testid="stHorizontalBlock"] {
            flex-direction: column;
            gap: .35rem;
        }
        .st-key-prediction-results [data-testid="column"] {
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
    .model-species-primary {
        min-height: 0;
        margin: .1rem 0 .6rem;
        padding: .8rem .95rem;
        border: 1px solid rgba(156, 38, 53, .2);
        border-left: .35rem solid var(--berry);
        background: linear-gradient(110deg, var(--pink), var(--paper));
        box-shadow: 0 6px 16px rgba(116, 27, 42, .1);
    }
    .model-species-secondary {
        min-height: 0;
        margin: .1rem 0 .4rem;
        padding: .45rem .6rem;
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
    .model-species-primary .model-species-name {
        font-size: 1.7rem;
    }
    .model-species-secondary .model-species-name {
        font-size: 1.05rem;
    }
    .model-species-match {
        display: block;
        margin-top: .4rem;
        padding-top: .35rem;
        border-top: 1px solid rgba(156, 38, 53, .13);
        color: var(--muted);
        font-size: .78rem;
        font-weight: 700;
    }
    .model-species-match strong {
        color: var(--berry-dark);
    }
    .st-key-prediction-results .section-label {
        margin-top: .45rem;
        margin-bottom: .2rem;
    }
    .st-key-prediction-results .model-species-primary {
        margin: .1rem 0 .4rem;
        padding: .65rem .85rem;
    }
    .st-key-prediction-results .model-species-secondary {
        margin: .1rem 0 .3rem;
        padding: .4rem .55rem;
    }
    .st-key-prediction-results .model-species-match {
        margin-top: .3rem;
        padding-top: .25rem;
    }
    .st-key-prediction-results .confidence-summary {
        margin: .1rem 0 .3rem;
    }
    .confidence-summary {
        display: flex;
        align-items: baseline;
        justify-content: space-between;
        gap: .35rem;
        margin: .1rem 0 .35rem;
        color: var(--muted);
        font-size: .8rem;
        font-weight: 800;
    }
    .confidence-summary strong {
        color: var(--berry-dark);
        font-size: 1rem;
    }
    [data-testid="stProgressBar"] > div > div {
        background: linear-gradient(90deg, var(--blue), var(--violet), #c24985);
    }
    [data-testid="stAlert"] { border-radius: 1rem; }
    hr { border-color: rgba(156, 38, 53, .13); }
    [data-testid="stExpander"] { margin-top: .15rem; }
    [data-testid="stMainBlockContainer"] > div > div { gap: .4rem; }
    __APP_VIEW_STYLES__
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
    .replace("__EMBLEM_IMAGE_DATA__", emblem_base64)
    .replace("__SPECIES_GUIDE_IMAGE_DATA__", species_guide_base64)
    .replace("__SPECIES_GUIDE_HOTSPOT_STYLES__", "".join(species_guide_hotspot_styles))
    .replace("__APP_VIEW_STYLES__", app_view_styles),
    unsafe_allow_html=True,
)

if scroll_to_top:
    st.html(
        "<script>requestAnimationFrame(() => {"
        "const main = document.querySelector('[data-testid=\"stMain\"]');"
        "if (main) main.scrollTo({top: 0, behavior: 'smooth'});"
        "window.scrollTo({top: 0, behavior: 'smooth'});"
        "});</script>",
        unsafe_allow_javascript=True,
    )

with st.container(key="landing-layout"):
    species_column, controls_column = st.columns([1.15, 0.85], gap="medium")
    with species_column:
        with st.container(key="species-guide-panel"):
            st.markdown(
                '<div class="species-guide-title">11 parasite egg species our models can identify</div>'
                '<p class="species-guide-hint">Click an egg image to see its two examples</p>',
                unsafe_allow_html=True,
            )
            with st.container(key="species-guide-hotspots"):
                for index, guide_species in enumerate(GUIDE_SPECIES_ORDER):
                    st.button(
                        guide_species,
                        key=f"guide-species-{index}",
                        help=f"Show examples for {guide_species}",
                        use_container_width=True,
                        on_click=select_guide_species,
                        args=(guide_species,),
                    )

    with controls_column:
        st.markdown(
            '<div class="section-label">01 · Choose a specimen</div>',
            unsafe_allow_html=True,
        )
        uploaded_file = st.file_uploader(
            "Drop a microscope image here, or browse",
            type=["jpg", "jpeg", "png"],
            key="uploaded_image",
            label_visibility="collapsed",
        )

        example_dir = Path(__file__).parent / "assets" / "examples"
        example_images = sorted(
            path for path in example_dir.iterdir()
            if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png"}
        ) if example_dir.is_dir() else []
        if uploaded_file is not None:
            st.session_state.pop("selected_example_path", None)

        species_by_name = {species.casefold(): species for species in SPECIES_ORDER}
        images_by_species = {}
        for path in example_images:
            species_name = re.sub(r"\s+\d+$", "", path.stem).strip()
            species = species_by_name.get(species_name.casefold(), "Other")
            images_by_species.setdefault(species, []).append(path)
        selected_example = None
        if example_images:
            st.markdown(
                '<div class="section-label">…or pick an example</div>',
                unsafe_allow_html=True,
            )
            selected_species = st.session_state.get("example_species")
            if selected_species in images_by_species:
                st.markdown(f"#### {selected_species} examples")
                species_images = images_by_species[selected_species]
                thumbnail_columns = st.columns(min(2, len(species_images)))
                for index, example_path in enumerate(species_images):
                    with thumbnail_columns[index % len(thumbnail_columns)]:
                        is_selected = (
                            st.session_state.get("selected_example_path") == str(example_path)
                        )
                        caption = example_path.stem
                        if is_selected:
                            caption += " · Selected"
                        st.image(
                            create_example_thumbnail(example_path.read_bytes()),
                            caption=caption,
                            use_container_width=True,
                        )
                        st.button(
                            "Use this image",
                            key=f"use-example-{example_path.name}",
                            use_container_width=True,
                            disabled=uploaded_file is not None,
                            on_click=lambda path=str(example_path): st.session_state.update(
                                selected_example_path=path
                            ),
                        )
            else:
                st.info(
                    "Select one of the species on the left to see optional examples. "
                    "You can also upload your own image above."
                )

            selected_example_path = st.session_state.get("selected_example_path")
            if selected_example_path:
                selected_example = next(
                    (path for path in example_images if str(path) == selected_example_path),
                    None,
                )
                if selected_example is None:
                    st.session_state.pop("selected_example_path", None)

        example_true_species = None
        if uploaded_file is None and selected_example is not None:
            example_species_name = re.sub(r"\s+\d+$", "", selected_example.stem).strip()
            example_true_species = species_by_name.get(example_species_name.casefold())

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
            st.session_state.pop("selection_error", None)

        st.button(
            "🔎  Find the egg",
            type="primary",
            on_click=begin_prediction,
        )
        if st.session_state.get("selection_error"):
            st.error(st.session_state["selection_error"])

if app_view == "results":
    with st.container(key="prediction-results"):
        st.button(
            "← Back to selection",
            key="back-to-selection",
            on_click=return_to_selection,
        )
        if example_true_species is not None:
            st.caption(f"Example reference species: **{example_true_species}**")
        if image_bytes is None:
            st.warning("Upload an image or choose one of the examples first.")
        elif not yolo_api_url or not class_api_url:
            st.error("API URLs are missing.")
        else:
            try:
                image_key = hashlib.sha256(image_bytes).hexdigest()
                prediction_cache = st.session_state.get("prediction_cache")
                if (
                    prediction_cache is None
                    or prediction_cache.get("image_key") != image_key
                ):
                    with st.spinner("YOLO is locating eggs..."):
                        yolo_payload = post_image(
                            yolo_api_url,
                            image_filename,
                            image_bytes,
                        )
                    detections = parse_yolo_response(yolo_payload)
                    prediction_cache = {
                        "image_key": image_key,
                        "detections": detections,
                        "classifications": [None] * len(detections),
                    }
                    st.session_state["prediction_cache"] = prediction_cache
                detections = prediction_cache["detections"]
                original_image = ImageOps.exif_transpose(
                    Image.open(BytesIO(image_bytes)).convert("RGB")
                )

                st.markdown(
                    '<div class="section-label">YOLO egg detection</div>',
                    unsafe_allow_html=True,
                )
                st.caption(
                    "Select View full size on either image to inspect the full-resolution version."
                )
                detection_image = draw_detection_boxes(original_image, detections)
                original_column, detection_column = st.columns(2)
                with original_column:
                    with st.container(border=True):
                        st.markdown("#### Uploaded image")
                        st.image(
                            create_detection_preview(original_image),
                            caption="Input image",
                            width=280,
                        )
                        if st.button(
                            "View full size",
                            key="zoom-input-image",
                            use_container_width=True,
                        ):
                            show_full_size_image(original_image, "Input image")
                with detection_column:
                    with st.container(border=True):
                        if detections:
                            st.markdown("#### YOLO found area(s) of interest")
                        else:
                            st.markdown("#### YOLO found no area of interest")
                        st.image(
                            create_detection_preview(original_image, detections),
                            caption=(
                                "Red boxes mark detections"
                                if detections
                                else "No eggs detected"
                            ),
                            width=280,
                        )
                        if st.button(
                            "View full size",
                            key="zoom-detection-image",
                            use_container_width=True,
                        ):
                            show_full_size_image(
                                detection_image,
                                "YOLO detections (red boxes)",
                            )

                if not detections:
                    st.info("No eggs found this time. Try another image or check the detection service.")
                else:
                    st.markdown(
                        '<div class="section-label">CNN and YOLO predictions</div>',
                        unsafe_allow_html=True,
                    )
                    for index, detection in enumerate(detections, start=1):
                        with st.container(border=True):
                            st.markdown(f"### 🥚 Specimen {index}")
                            classification_result = prediction_cache["classifications"][index - 1]
                            if classification_result is None:
                                cnn_predictions = None
                                cnn_error = None
                                try:
                                    with st.spinner(f"Classifying specimen {index}..."):
                                        classifier_payload = post_image(
                                            class_api_url,
                                            f"egg_{index}.png",
                                            detection["crop_image"],
                                        )
                                    cnn_predictions = parse_classifier_response(classifier_payload)
                                except requests.exceptions.RequestException as error:
                                    cnn_error = f"CNN service unavailable: {error}"
                                except ValueError as error:
                                    cnn_error = f"Could not read CNN result: {error}"
                                classification_result = {
                                    "predictions": cnn_predictions,
                                    "error": cnn_error,
                                }
                                prediction_cache["classifications"][index - 1] = classification_result
                                st.session_state["prediction_cache"] = prediction_cache
                            else:
                                cnn_predictions = classification_result["predictions"]
                                cnn_error = classification_result["error"]

                            top_prediction = (
                                cnn_predictions[0] if cnn_predictions is not None else None
                            )
                            cnn_status = None
                            yolo_status = None
                            if example_true_species is not None:
                                if top_prediction is None:
                                    cnn_status = "Unavailable"
                                elif is_species_prediction_correct(
                                    top_prediction["species"],
                                    example_true_species,
                                ):
                                    cnn_status = "Correct"
                                else:
                                    cnn_status = "Incorrect"
                                yolo_status = (
                                    "Correct"
                                    if is_species_prediction_correct(
                                        detection["species"],
                                        example_true_species,
                                    )
                                    else "Incorrect"
                                )
                            cnn_match = (
                                '<span class="model-species-match">Example check: '
                                f'<strong>{cnn_status}</strong></span>'
                                if cnn_status is not None
                                else ""
                            )
                            yolo_match = (
                                '<span class="model-species-match">Example check: '
                                f'<strong>{yolo_status}</strong></span>'
                                if yolo_status is not None
                                else ""
                            )
                            image_column, predictions_column = st.columns(
                                [1.2, 3],
                                vertical_alignment="center",
                            )
                            with image_column:
                                st.image(
                                    create_detection_preview(detection["crop_image"]),
                                    caption="Detected crop",
                                    width=280,
                                )

                            with predictions_column:
                                st.markdown("### ✨ Our Model")
                                if top_prediction is not None:
                                    cnn_species_column, cnn_confidence_column = st.columns(
                                        [1.75, 1],
                                        gap="small",
                                        vertical_alignment="center",
                                    )
                                    with cnn_species_column:
                                        st.markdown(
                                            '<div class="model-species model-species-primary">'
                                            '<span class="model-species-label">Top species</span>'
                                            f'<span class="model-species-name">{html.escape(top_prediction["species"])}</span>'
                                            f'{cnn_match}'
                                            '</div>',
                                            unsafe_allow_html=True,
                                        )
                                    with cnn_confidence_column:
                                        st.markdown(
                                            '<div class="confidence-summary">'
                                            '<span>Confidence</span>'
                                            f'<strong>{format_confidence(top_prediction["confidence"])}</strong>'
                                            '</div>',
                                            unsafe_allow_html=True,
                                        )
                                        st.progress(min(top_prediction["confidence"], 0.999999))
                                    if len(cnn_predictions) > 1:
                                        with st.expander("See other CNN guesses"):
                                            for prediction in cnn_predictions[1:]:
                                                st.write(
                                                    f"{prediction['species']} · "
                                                    f"{format_confidence(prediction['confidence'])}"
                                                )
                                else:
                                    st.error(cnn_error or "No valid CNN prediction was returned.")

                                st.divider()
                                st.markdown("#### YOLO (Industry Standard)")
                                yolo_species_column, yolo_confidence_column = st.columns(
                                    [1.75, 1],
                                    gap="small",
                                    vertical_alignment="center",
                                )
                                with yolo_species_column:
                                    st.markdown(
                                        '<div class="model-species model-species-secondary">'
                                        '<span class="model-species-label">Top species</span>'
                                        f'<span class="model-species-name">{html.escape(detection["species"])}</span>'
                                        f'{yolo_match}'
                                        '</div>',
                                        unsafe_allow_html=True,
                                    )
                                with yolo_confidence_column:
                                    st.markdown(
                                        '<div class="confidence-summary">'
                                        '<span>Confidence</span>'
                                        f'<strong>{format_confidence(detection["confidence"])}</strong>'
                                        '</div>',
                                        unsafe_allow_html=True,
                                    )
                                    st.progress(min(detection["confidence"], 0.999999))
                                if top_prediction is not None:
                                    if detection["species"] == top_prediction["species"]:
                                        st.caption("Both models agree.")
                                    else:
                                        st.caption("The model predictions differ.")

                        if index < len(detections):
                            st.divider()
            except requests.exceptions.RequestException as error:
                st.error(f"Could not reach the YOLO API: {error}")
            except ValueError as error:
                st.error(f"Could not read the YOLO response: {error}")
