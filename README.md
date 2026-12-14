# RoadLens

Road damage mapped from a single drive.

A phone on the dashboard films the road. The app reads frames from the clip, finds cracks and potholes, tags each detection to a position on the route, and merges repeat sightings so one pothole becomes one marker on the map instead of one per frame.

Everything runs in the browser: no server, no API key, nothing uploaded.

## How it works

1. Frames are sampled from the clip at a fixed interval and resized to 256x256, the size the detector was trained at.
2. A single-stage detector returns boxes with a class and a confidence for each frame. Four classes: longitudinal crack, transverse crack, alligator crack, pothole.
3. Detections within 14 m of each other are merged, so a defect seen in twenty frames counts once.
4. The route is drawn by damage density, with defects per km and a 0-100 condition index.

The model is a small anchor-based detector (depthwise-separable backbone, stride-8 head, four anchors) trained from scratch on the Indian subset of RDD2022. Weights are exported to `js/model.json` and the forward pass is plain JavaScript in `js/infer.js`, so inference runs on the device.

## Running it

Any static server:

    python3 -m http.server 8080

Then open http://localhost:8080. The sample clip is a run of consecutive frames from RDD2022 India, paired with an illustrative route; the dataset does not publish capture coordinates. Drop your own clip in, and it uses the same illustrative track unless you supply one.

## Results

Trained on the Indian subset of RDD2022: 7,706 images, 6,831 boxes across the four official classes. Held-out numbers come from a split blocked by frame sequence, so neighbouring frames never sit on both sides of the split. See `train/` for the training and evaluation code.

## Data

RDD2022, the Road Damage Dataset released for the CRDDC'2022 IEEE BigData Cup (Arya et al., figshare DOI 10.6084/m9.figshare.21431547). Used for research with citation. The dataset record carries no explicit open licence.

## Note

This is a survey aid. It flags candidates for a road agency to inspect; it does not replace an engineer's assessment.
