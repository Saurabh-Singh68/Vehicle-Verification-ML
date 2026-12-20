# Vehicle Verification ML

A daytime vehicle-verification prototype for a college deep learning project. It detects and tracks vehicles, samples visible plate text, and compares it with a fictional registry.

## Features

- YOLO vehicle detection and ByteTrack tracking
- EasyOCR plate-text recognition across frames
- Vehicle-type comparison and approximate color comparison
- Red review bars and local photo/JSON alerts
- Optional Telegram photo alerts with the recognized full plate

Brand, model and detailed shape can be stored as reference metadata. The current model does not predict those attributes. Color estimates can be affected by reflections and background pixels. Alerts require human review.

## Setup

Python 3.11 or 3.13 and an internet connection for initial model downloads are recommended.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m unittest -v
.\.venv\Scripts\python.exe stream.py --source 0 --preview
```

Use `--source road.mp4` for a local video. Use `python main.py --video road.mp4 --output annotated.mp4` for an annotated file. Edit `registry.json` with fictional plate records for your staged demo. Three consistent OCR readings are required for a registry comparison.

## Optional Telegram alerts

Set `TELEGRAM_BOT_TOKEN` and `TELEGRAM_CHAT_ID` in your environment, then add `--telegram` to the stream command. This sends the vehicle crop and recognized plate to the configured chat. Keep credentials private and use footage you are authorized to process.

## Data and limitations

The repository excludes raw plate images, model weights and credentials. The [DataCluster Labs Indian Number Plates sample](https://www.kaggle.com/datasets/dataclusterlabs/indian-number-plates-dataset) is listed as CC0 on Kaggle. Obtain it separately and review its terms before use. The registry included here is fictional. There is no connection to government records or driver identification.

This is a prototype. OCR and tracking can fail, and live camera performance depends on hardware and footage. Review the licenses of Ultralytics, EasyOCR and any model weights before distributing or deploying.
