# RoadVision AI — RoadEcho Edition

## Distinctive feature: RoadEcho Intelligence
RoadEcho groups observations of the same damage class when their supplied GPS coordinates are within 30 metres. It creates a repeat-location table with observation count, open-event count, coordinates and linked event IDs. This helps inspectors identify recurring locations for review.

The RoadEcho index is a transparent recurrence indicator only. It is not a physical severity, structural-integrity or repair-urgency measurement.

## Main modules
- Image-based road-damage detection using a compatible trained YOLOv8 model
- Sampled-frame video scanning
- Four target classes: D00 longitudinal crack, D10 transverse crack, D20 alligator crack, D40 pothole
- SQLite event history with confidence, timestamp, evidence and optional GPS
- RoadEcho repeat-location intelligence and map
- Human review and repair-status tracking
- CSV report export

## Model requirement
Upload your own road-damage-trained YOLOv8 `.pt` weights in the detector page. Generic YOLO weights do not automatically recognize road defects. The model's class names should match D00, D10, D20, D40 or common names such as pothole, longitudinal, transverse and alligator. If your trained model uses other labels, update the class mapping in `app.py`.

## Windows setup
```bat
py -3.11 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

The app creates `roadvision.db` and an `evidence` folder automatically.

## Academic limitations
- GPS is optional; no coordinates are invented.
- Video detections are sampled-frame observations and may include repeat observations.
- RoadEcho groups by class and distance, not by visual identity; inspectors should review the grouped records.
- A bounding box and confidence score do not measure pothole depth, calibrated area or structural integrity.
- This is an academic prototype, not a certified road-safety tool or an official municipal reporting service.
