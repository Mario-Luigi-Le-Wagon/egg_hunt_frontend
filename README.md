# Egg Hunt frontend

Streamlit interface that uses YOLO to locate eggs, then sends each returned
crop to the baseline CNN for classification. YOLO's species prediction is
displayed separately for comparison; the CNN's top prediction is the app's
primary classification result.

The interface uses a warm, playful field-notes theme inspired by the project
presentation, with pastel blush colors, teal-to-violet accents, and specimen
cards. The hero subtitle describes the project, and the species names are
presented as a microscopy reference image in `assets/species-guide.png`. The
header combines the wordmark in `assets/egg-hunt-logo.png` with its microscope
emblem in `assets/egg-hunt-emblem.png`. On wider screens, the species guide is
displayed beside the upload and example controls; on narrow screens, the
sections stack while keeping the guide image at a readable size.

## Run locally

Install dependencies with `uv sync`, then start the app:

```bash
uv run streamlit run app.py
```

By default, the app expects the classifier API at
`http://127.0.0.1:8080/predict` and the YOLO API at
`http://127.0.0.1:8081/predict`. Each container listens on port `8080`, so map
them to separate host ports when running locally. You can configure the URLs
with `EGG_HUNT_CLASS_API_URL` and `EGG_HUNT_YOLO_API_URL`, or edit them in the
sidebar.

## API contract

The YOLO `POST /predict` route accepts the original image as multipart field
`img` and returns the annotated original plus one entry per detection:

```json
{
  "annotated_image": "<base64 PNG>",
  "detections": [
    {
      "bbox": [120, 80, 460, 390],
      "crop_image": "<base64 PNG crop for the CNN>",
      "species": "Ascaris lumbricoides",
      "confidence": 0.91
    }
  ]
}
```

`bbox` uses `[x1, y1, x2, y2]` pixel coordinates in the original image.
The frontend draws these boxes without labels over the uploaded original, then
shows each crop and sends it as the multipart `img` field to the classifier's
`POST /predict` route.

The classifier returns a list of results; each result contains a `predictions`
list with `species` and `confidence` fields. The app displays the top CNN
prediction as the primary classification and YOLO's prediction as a comparison.
The CNN result is displayed first, beside YOLO's species/confidence comparison.

## Example images

Place JPG, JPEG, or PNG files in `assets/examples/` to make them available in
the app's "Try one of our examples" gallery. Selecting an example sends it
through the same YOLO detection and CNN classification flow as an uploaded
image. Add a verified species label in the filename or accompanying project
notes if you want to show the ground truth; the app does not infer labels from
example filenames.
