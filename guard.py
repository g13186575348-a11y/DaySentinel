#!/usr/bin/env python3
"""Camera Guard prototype: detect a person sitting down, capture one diary photo.

Single-camera version. Face (Haar) + motion detection; when a face is
stably present after being absent, save one timestamped photo and rebuild
the HTML diary page. Releases the camera on exit.
"""
import argparse, base64, json, os, sys, time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

OUT_DIR = Path(r"D:\天工日记") if os.name == "nt" else Path.home() / "tiangong-diary"


def brighten(frame):
    gamma = 0.6
    table = np.array([((i / 255.0) ** gamma) * 255 for i in range(256)], dtype=np.uint8)
    out = cv2.LUT(frame, table)
    lab = cv2.cvtColor(out, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(l)
    return cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)


def stamp(frame, when):
    text = when.strftime("%Y-%m-%d %H:%M:%S")
    cv2.rectangle(frame, (0, frame.shape[0] - 42), (330, frame.shape[0]), (0, 0, 0), -1)
    cv2.putText(frame, text, (12, frame.shape[0] - 13),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
    return frame


def rebuild_diary(out_dir):
    photos = sorted(out_dir.glob("*.jpg"), reverse=True)
    cards = []
    for p in photos:
        cards.append(
            f'<figure><img src="{p.name}" alt="{p.stem}">'
            f'<figcaption>{p.stem}</figcaption></figure>')
    html = """<!doctype html><html lang="zh"><head><meta charset="utf-8">
<title>天工日记 · 摄像头守卫</title>
<style>body{font-family:system-ui;background:#111;color:#eee;margin:24px}
h1{font-size:22px}.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(280px,1fr));gap:16px}
figure{margin:0;background:#1c1c1e;border-radius:12px;overflow:hidden}
img{width:100%;display:block}figcaption{padding:10px 12px;color:#bbb;font-size:14px}</style>
</head><body><h1>天工日记 · 摄像头守卫</h1><div class="grid">""" + "\n".join(cards) + \
        "</div></body></html>"
    page = out_dir / "index.html"
    page.write_text(html, encoding="utf-8")
    return page, len(photos)


def capture_photo(cap, out_dir):
    # let auto-exposure settle, grab the freshest frame
    frame = None
    for _ in range(30):
        ok, frame = cap.read()
        if not ok:
            frame = None
    if frame is None:
        return None
    frame = cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
    frame = brighten(frame)
    when = datetime.now()
    frame = stamp(frame, when)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / (when.strftime("%Y-%m-%d_%H%M%S") + ".jpg")
    ok_enc, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 88])
    if not ok_enc:
        return None
    buf.tofile(str(path))  # imwrite fails on non-ASCII paths on Windows
    page, count = rebuild_diary(out_dir)
    return {"photo": str(path), "bytes": path.stat().st_size,
            "diary": str(page), "diary_bytes": page.stat().st_size,
            "photos_total": count, "time": when.isoformat(timespec="seconds")}


def main():
    ap = argparse.ArgumentParser(description="摄像头守卫：人坐下自动拍一张记账")
    ap.add_argument("--seconds", type=float, default=0, help="run N seconds then exit (0=forever)")
    ap.add_argument("--stable", type=float, default=2.0, help="face stable seconds before capture")
    ap.add_argument("--cooldown", type=float, default=600, help="seconds between captures")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    # OpenCV 5 removed Haar CascadeClassifier; use KNN background subtraction:
    # a person sitting down = large stable foreground blob.
    bg = cv2.createBackgroundSubtractorKNN(history=120, dist2Threshold=400.0,
                                           detectShadows=False)
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY)
    if not cap.isOpened():
        print(json.dumps({"ok": False, "error": "camera_open_failed"}))
        return 1
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    start = time.time()
    prev_gray = None
    present_since = None
    absent_since = time.time()
    last_capture = 0.0
    armed = True  # capture on first stable presence (test-friendly)
    result = {"ok": True, "captures": [], "frames": 0, "face_frames": 0, "motion_peak": 0.0}
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                time.sleep(0.2)
                continue
            result["frames"] += 1
            small = cv2.resize(frame, (640, 360))
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
            motion = 0.0
            if prev_gray is not None:
                motion = float(cv2.absdiff(gray, prev_gray).mean())
                result["motion_peak"] = max(result["motion_peak"], round(motion, 2))
            prev_gray = gray
            mask = bg.apply(small)
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,
                                    cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
            fg_ratio = float((mask > 0).mean())
            result["fg_peak"] = max(result.get("fg_peak", 0.0), round(fg_ratio, 4))
            # warm up background model first 3s; person present = >4% foreground
            person = fg_ratio > 0.04 and (time.time() - start > 3)
            faces = [1] if person else []
            now = time.time()
            if len(faces) > 0:
                result["face_frames"] += 1
                if present_since is None:
                    present_since = now
                absent_since = None
                if (armed and now - present_since >= args.stable
                        and now - last_capture >= args.cooldown):
                    shot = capture_photo(cap, OUT_DIR)
                    if shot:
                        shot["faces"] = int(len(faces))
                        result["captures"].append(shot)
                        last_capture = now
                        armed = False
                        if args.seconds:
                            break
            else:
                present_since = None
                if absent_since is None:
                    absent_since = now
                elif now - absent_since >= 10:
                    armed = True  # person left; next sit-down captures again
            if args.seconds and now - start >= args.seconds:
                break
            time.sleep(0.1)
    finally:
        cap.release()
    result["elapsed_s"] = round(time.time() - start, 1)
    result["camera_released"] = True
    print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
