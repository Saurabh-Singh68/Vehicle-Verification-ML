"""Offline vehicle consistency demo. Use only footage you have permission to process."""
import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path


def decide_type(observations, registry):
    """Conservative demo decision from repeated (plate, confidence, class) readings."""
    votes = Counter(plate for plate, confidence, _ in observations if confidence >= 0.65)
    if not votes:
        return 'uncertain'
    plate, count = votes.most_common(1)[0]
    if count < 3 or count / sum(votes.values()) < 0.75 or plate not in registry:
        return 'uncertain'
    classes = Counter(kind for p, c, kind in observations if p == plate and c >= 0.65)
    if not classes or classes.most_common(1)[0][1] / sum(classes.values()) < 0.75:
        return 'uncertain'
    return 'match' if classes.most_common(1)[0][0] == registry[plate]['type'] else 'review'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--video', required=True, help='Local video file')
    parser.add_argument('--output', default='annotated.mp4')
    parser.add_argument('--registry', default=str(Path(__file__).with_name('registry.json')))
    parser.add_argument('--weights', default='yolo11n.pt')
    args = parser.parse_args()
    import cv2
    import easyocr
    from ultralytics import YOLO

    registry = json.loads(Path(args.registry).read_text(encoding='utf-8'))
    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise SystemExit('Cannot open input video')
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if width < 1 or height < 1:
        raise SystemExit('Invalid video dimensions')
    if Path(args.video).resolve() == Path(args.output).resolve():
        raise SystemExit('Input and output must differ')
    model = YOLO(args.weights)
    reader = easyocr.Reader(['en'], gpu=False)
    out = cv2.VideoWriter(args.output, cv2.VideoWriter_fourcc(*'mp4v'), fps, (width, height))
    if not out.isOpened():
        raise SystemExit('Cannot create output video')
    history = defaultdict(list)
    frame_no = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            result = model.track(frame, persist=True, tracker='bytetrack.yaml',
                                 classes=[2, 3, 5, 7], verbose=False)[0]
            boxes = result.boxes
            if boxes is not None and boxes.id is not None:
                for xyxy, tid, cls in zip(boxes.xyxy.cpu().numpy(), boxes.id.cpu().numpy(), boxes.cls.cpu().numpy()):
                    x1, y1, x2, y2 = map(int, xyxy)
                    x1, y1 = max(0, x1), max(0, y1)
                    x2, y2 = min(width, x2), min(height, y2)
                    tid = int(tid)
                    kind = model.names[int(cls)]
                    if frame_no % 10 == 0 and x2 > x1 and y2 > y1:
                        crop = frame[y1:y2, x1:x2]
                        readings = reader.readtext(crop, detail=1, allowlist='ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789')
                        candidates = [(re.sub(r'[^A-Z0-9]', '', str(s).upper()), float(c)) for _, s, c in readings]
                        candidates = [(s, c) for s, c in candidates if s in registry]
                        if candidates:
                            plate, confidence = max(candidates, key=lambda item: item[1])
                            history[tid].append((plate, confidence, kind))
                    status = decide_type(history[tid], registry)
                    color = (0, 200, 0) if status == 'match' else (0, 180, 255)
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    cv2.putText(frame, f'ID {tid} {kind}: {status}', (x1, max(18, y1-7)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
            out.write(frame)
            frame_no += 1
    finally:
        cap.release()
        out.release()
    print(f'Processed {frame_no} frames. Output: {args.output}')


if __name__ == '__main__':
    main()
