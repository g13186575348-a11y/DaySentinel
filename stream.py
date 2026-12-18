#!/usr/bin/env python3
"""Local camera MJPEG live stream, token-protected."""
import sys, time, threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs
import cv2, numpy as np

TOKEN = sys.argv[1]
PORT = int(sys.argv[2]) if len(sys.argv) > 2 else 28780
TABLE = np.array([((i / 255.0) ** 0.45) * 255 for i in range(256)], dtype=np.uint8)

latest = {"jpg": None, "t": 0.0}
lock = threading.Lock()

def capture_loop():
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    while True:
        ok, frame = cap.read()
        if not ok:
            time.sleep(0.5)
            continue
        frame = cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
        frame = cv2.LUT(frame, TABLE)
        ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 72])
        if ok:
            with lock:
                latest["jpg"] = buf.tobytes()
                latest["t"] = time.time()
        time.sleep(0.08)

class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass
    def do_GET(self):
        u = urlparse(self.path)
        q = parse_qs(u.query)
        if q.get("token", [""])[0] != TOKEN:
            self.send_response(403); self.end_headers()
            self.wfile.write(b"forbidden"); return
        if u.path == "/":
            html = f"""<!doctype html><html><head><meta charset=utf-8>
<meta name=viewport content='width=device-width,initial-scale=1'>
<title>宿舍摄像头</title><style>body{{margin:0;background:#000;display:flex;justify-content:center}}
img{{width:100vw;max-width:560px;height:auto}}</style></head>
<body><img src='/stream?token={TOKEN}'></body></html>""".encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(html)))
            self.end_headers(); self.wfile.write(html); return
        if u.path == "/stream":
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            last = 0.0
            try:
                while True:
                    with lock:
                        jpg, t = latest["jpg"], latest["t"]
                    if jpg and t != last:
                        last = t
                        self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n")
                        self.wfile.write(f"Content-Length: {len(jpg)}\r\n\r\n".encode())
                        self.wfile.write(jpg + b"\r\n")
                    time.sleep(0.05)
            except (BrokenPipeError, ConnectionResetError):
                pass
            return
        self.send_response(404); self.end_headers()

if __name__ == "__main__":
    threading.Thread(target=capture_loop, daemon=True).start()
    print(f"stream on {PORT}", flush=True)
    ThreadingHTTPServer(("0.0.0.0", PORT), H).serve_forever()
