"""Bounded-memory vehicle verification demo for a local camera or video stream."""
import argparse
import json
import logging
import re
import time
import uuid
import os
import queue
import threading
from datetime import datetime, timezone
from collections import Counter, deque
from pathlib import Path

from main import decide_type


class TrackStore:
    def __init__(self, ttl=100, capacity=256, samples=12):
        self.ttl = ttl
        self.capacity = capacity
        self.samples = samples
        self.tracks = {}

    def expire(self, frame):
        for key in list(self.tracks):
            if frame - self.tracks[key]['seen'] > self.ttl:
                del self.tracks[key]

    def touch(self, key, frame):
        if key not in self.tracks:
            if len(self.tracks) >= self.capacity:
                oldest = min(self.tracks, key=lambda k: self.tracks[k]['seen'])
                del self.tracks[oldest]
            self.tracks[key] = {'seen': frame, 'last_ocr': -1000000,
                                'readings': deque(maxlen=self.samples),
                                'colors': deque(maxlen=self.samples), 'alerted': False}
        track = self.tracks[key]
        track['seen'] = frame
        return track


def parse_source(source):
    return int(source) if source.isdecimal() else source


def estimate_color(crop):
    """Approximate dominant color from the central region; None for weak evidence."""
    import cv2
    import numpy as np
    if crop.size == 0:
        return None
    h, w = crop.shape[:2]
    roi = crop[int(h*.35):max(int(h*.72), int(h*.35)+1),
               int(w*.2):max(int(w*.8), int(w*.2)+1)]
    roi = cv2.resize(roi, (32, 32), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV).reshape(-1, 3)
    counts = Counter()
    for hue, sat, val in hsv:
        if val < 45:
            color = 'black'
        elif sat < 35:
            color = 'white' if val > 195 else 'gray'
        elif sat < 65:
            continue
        elif hue < 10 or hue >= 170:
            color = 'red'
        elif hue < 25:
            color = 'orange'
        elif hue < 36:
            color = 'yellow'
        elif hue < 85:
            color = 'green'
        elif hue < 135:
            color = 'blue'
        else:
            color = 'purple'
        counts[color] += 1
    if not counts:
        return None
    color, n = counts.most_common(1)[0]
    return color if n / max(1, len(hsv)) >= .45 else None


def color_discrepancy(samples, reference):
    valid = Counter(c for c in samples if c)
    if not reference or sum(valid.values()) < 3:
        return None
    color, count = valid.most_common(1)[0]
    if count / sum(valid.values()) < .75 or color == reference.lower():
        return None
    return color


def save_alert(directory, crop, plate, detected_type, registered_type, details=None):
    """Save a local review photo and its full-plate metadata once per track."""
    import cv2
    folder = Path(directory)
    folder.mkdir(parents=True, exist_ok=True)
    event_id = uuid.uuid4().hex
    photo = folder / f'{event_id}.jpg'
    if not cv2.imwrite(str(photo), crop):
        raise RuntimeError('Could not save alert photo')
    event = {'plate': plate, 'detected_type': detected_type,
             'registered_type': registered_type, 'status': 'review',
             'time_utc': datetime.now(timezone.utc).isoformat(), 'photo': photo.name}
    if details:
        event['details'] = details
    (folder / f'{event_id}.json').write_text(json.dumps(event, indent=2), encoding='utf-8')
    logging.warning('Vehicle mismatch saved for review: %s', event_id)
    return photo, event


class TelegramAlerts:
    """Opt-in bounded notification worker. Credentials come from environment variables."""
    def __init__(self):
        self.token = os.environ.get('TELEGRAM_BOT_TOKEN')
        self.chat = os.environ.get('TELEGRAM_CHAT_ID')
        if not self.token or not self.chat:
            raise RuntimeError('Set TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID first')
        self.pending = queue.Queue(maxsize=100)
        threading.Thread(target=self.worker, daemon=True).start()

    def enqueue(self, photo, event):
        try:
            self.pending.put_nowait((photo, event))
        except queue.Full:
            logging.error('Alert queue full; photo remains saved locally')

    def worker(self):
        import requests
        while True:
            photo, event = self.pending.get()
            try:
                caption = (f"Vehicle review required\nPlate: {event['plate']}\n"
                           f"Detected: {event['detected_type']}\nRegistered: {event['registered_type']}\n"
                           f"UTC: {event['time_utc']}")
                difference = event.get('details', {}).get('color_difference')
                if difference:
                    caption += f"\nColor observed: {difference['observed']}; reference: {difference['reference']}"
                with photo.open('rb') as f:
                    response = requests.post(f'https://api.telegram.org/bot{self.token}/sendPhoto',
                                             data={'chat_id': self.chat, 'caption': caption},
                                             files={'photo': f}, timeout=15)
                if not response.ok:
                    logging.error('Telegram delivery failed (HTTP %s); photo saved locally', response.status_code)
            except Exception:
                logging.error('Telegram delivery failed; photo saved locally')
            finally:
                self.pending.task_done()


def run(args):
    import cv2
    import easyocr
    from ultralytics import YOLO

    registry = json.loads(Path(args.registry).read_text(encoding='utf-8'))
    notifier = TelegramAlerts() if args.telegram else None
    model = YOLO(args.weights)
    reader = easyocr.Reader(['en'], gpu=args.ocr_gpu)
    source = parse_source(args.source)
    live = isinstance(source, int) or str(source).lower().startswith(('rtsp://', 'http://', 'https://'))
    frame_no = 0
    started = time.monotonic()
    detections = 0
    store = TrackStore()
    cap = None
    try:
        while True:
            if cap is None:
                cap = cv2.VideoCapture(source)
                if not cap.isOpened():
                    cap.release()
                    cap = None
                    if not live:
                        raise RuntimeError('Cannot open video file')
                    logging.warning('Camera unavailable; reconnecting')
                    time.sleep(3)
                    continue
            ok, frame = cap.read()
            if not ok:
                cap.release()
                cap = None
                if not live:
                    break
                logging.warning('Stream interrupted; reconnecting')
                store = TrackStore()
                predictor = getattr(model, 'predictor', None)
                for tracker in getattr(predictor, 'trackers', []):
                    tracker.reset()
                time.sleep(3)
                continue
            image = frame
            result = model.track(image, persist=True, tracker='bytetrack.yaml',
                                 classes=[2, 3, 5, 7], imgsz=args.size,
                                 device=args.device, verbose=False)[0]
            store.expire(frame_no)
            boxes = result.boxes
            if boxes is not None and boxes.id is not None:
                rows = zip(boxes.xyxy.cpu().numpy(), boxes.id.cpu().numpy(), boxes.cls.cpu().numpy())
                for coords, identity, cls in rows:
                    detections += 1
                    tid = int(identity)
                    kind = model.names[int(cls)]
                    x1, y1, x2, y2 = map(int, coords)
                    h, w = image.shape[:2]
                    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
                    track = store.touch(tid, frame_no)
                    if frame_no - track['last_ocr'] >= args.ocr_interval and x2 > x1 and y2 > y1:
                        track['last_ocr'] = frame_no
                        crop = image[y1:y2, x1:x2]
                        track['colors'].append(estimate_color(crop))
                        readings = reader.readtext(crop, detail=1,
                                                   allowlist='ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789')
                        candidates = [(re.sub(r'[^A-Z0-9]', '', str(s).upper()), float(c))
                                      for _, s, c in readings]
                        candidates = [(s, c) for s, c in candidates if s in registry]
                        if candidates:
                            plate, confidence = max(candidates, key=lambda item: item[1])
                            track['readings'].append((plate, confidence, kind))
                    status = decide_type(track['readings'], registry)
                    plate = None
                    details = {}
                    if status in ('match', 'review'):
                        plate = Counter(p for p, c, _ in track['readings'] if c >= .65).most_common(1)[0][0]
                        reference = registry[plate]
                        observed_color = color_discrepancy(track['colors'], reference.get('color'))
                        if observed_color:
                            status = 'review'
                            details['color_difference'] = {'observed': observed_color, 'reference': reference['color']}
                        for field in ('brand', 'model', 'shape'):
                            if reference.get(field):
                                details[f'reference_{field}'] = reference[field]
                        if status == 'review' and kind != reference['type']:
                            details['type_difference'] = True
                    color = (0, 200, 0) if status == 'match' else (0, 180, 255)
                    if status == 'review' and x2 > x1 and y2 > y1:
                        color = (0, 0, 255)
                        cv2.rectangle(frame, (x1, y1), (x2, min(y2, y1 + 10)), color, -1)
                        if not track['alerted']:
                            photo, event = save_alert(args.alerts_dir, image[y1:y2, x1:x2], plate, kind, registry[plate]['type'], details)
                            if notifier:
                                notifier.enqueue(photo, event)
                            track['alerted'] = True
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    cv2.putText(frame, f'{tid} {kind} {status}', (x1, max(18, y1-7)),
                                cv2.FONT_HERSHEY_SIMPLEX, .5, color, 2)
            frame_no += 1
            if frame_no % 300 == 0:
                logging.info('Processed %d frames; %d active tracks; %.1f fps',
                             frame_no, len(store.tracks), frame_no / max(time.monotonic() - started, .001))
            if args.preview:
                cv2.imshow('Vehicle consistency demo', frame)
                if cv2.waitKey(1) & 0xff == ord('q'):
                    break
    finally:
        if cap is not None:
            cap.release()
        if args.preview:
            cv2.destroyAllWindows()
        logging.info('Stopped after %d frames; %d tracked detections; %.1f fps',
                     frame_no, detections, frame_no / max(time.monotonic() - started, .001))


def main_cli():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', required=True, help='Video file, camera index or stream URL')
    parser.add_argument('--registry', default=str(Path(__file__).with_name('registry.json')))
    parser.add_argument('--weights', default='yolo11n.pt')
    parser.add_argument('--preview', action='store_true')
    parser.add_argument('--size', type=int, default=640)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--ocr-gpu', action='store_true')
    parser.add_argument('--ocr-interval', type=int, default=10)
    parser.add_argument('--alerts-dir', default='alerts', help='Local folder for mismatch photos and event metadata')
    parser.add_argument('--telegram', action='store_true', help='Send mismatch photos and full plates to configured Telegram chat')
    args = parser.parse_args()
    if args.ocr_interval < 1:
        parser.error('--ocr-interval must be positive')
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
    run(args)


if __name__ == '__main__':
    main_cli()
