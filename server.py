import base64
import io
import json
import os
import re
import secrets
import subprocess
import sys
import tempfile
import threading
import uuid
from pathlib import Path

import cv2
import numpy as np
from fastapi import Depends, FastAPI, File, HTTPException, Security, UploadFile
from fastapi.responses import FileResponse
from fastapi.security import APIKeyHeader
from PIL import Image
from ultralytics import YOLO

# Exported TF model: SavedModel dir, .pb, or .tflite
MODEL_PATH = os.getenv("MODEL_PATH", "model")
TASK = os.getenv("MODEL_TASK", "detect")
CONF = float(os.getenv("CONF", "0.25"))
IMGSZ = int(os.getenv("IMGSZ", "640"))
OCR_MODEL = os.getenv("OCR_MODEL", "PP-OCRv5_server_rec")
OUTPUT_DIR = Path(os.getenv("OUTPUT_DIR", "outputs"))
OUTPUT_DIR.mkdir(exist_ok=True)

NIK_CLS, DOB_CLS = "nik", "tanggal_lahir"  # each box = whole column
MAX_ROWS = int(os.getenv("MAX_ROWS", "2"))
FIX = str.maketrans({"O": "0", "o": "0", "Q": "0", "D": "0", "I": "1", "l": "1",
                     "|": "1", "i": "1", "Z": "2", "S": "5", "s": "5", "B": "8",
                     "G": "6", "T": "7"})

# Load .env next to this file (real env vars win). Docker uses --env-file instead.
_env = Path(__file__).with_name(".env")
if _env.is_file():
    for _line in _env.read_text().splitlines():
        _k, _sep, _v = _line.strip().partition("=")
        if _sep and not _k.startswith("#"):
            os.environ.setdefault(_k.strip(), _v.strip().strip("\"'"))

# API keys: comma-separated list in env API_KEYS. Server refuses to start without it.
API_KEYS = [k.strip() for k in os.getenv("API_KEYS", "").split(",") if k.strip()]
if not API_KEYS:
    raise RuntimeError("API_KEYS env var is required (comma-separated keys)")
_api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


def require_key(key: str = Security(_api_key_header)):
    if not key or not any(secrets.compare_digest(key, k) for k in API_KEYS):
        raise HTTPException(401, "invalid or missing API key", headers={"WWW-Authenticate": "ApiKey"})


app = FastAPI(title="YOLO TF inference + PaddleOCR")


def _resolve_model(path: str) -> str:
    """Ultralytics only detects a SavedModel dir if its name ends with `_saved_model`.
    For any other dir name, expose it through a correctly named symlink."""
    p = Path(path).resolve()
    if p.is_dir() and (p / "saved_model.pb").is_file() and not p.name.endswith("_saved_model"):
        link = Path(tempfile.mkdtemp(prefix="yolo_")) / "model_saved_model"
        link.symlink_to(p, target_is_directory=True)
        return str(link)
    return path


model = YOLO(_resolve_model(MODEL_PATH), task=TASK)

# PaddleOCR runs in a separate process: importing paddle in the same process as
# TensorFlow deadlocks.
_worker = subprocess.Popen(
    [sys.executable, str(Path(__file__).with_name("ocr_worker.py"))],
    stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1,
    env={**os.environ, "OCR_MODEL": OCR_MODEL},
)
_lock = threading.Lock()


def _worker_read() -> str:
    for line in _worker.stdout:
        if line.startswith("@@"):
            return line[2:].strip()
    raise RuntimeError("ocr worker died")


_worker_read()  # wait for READY


@app.on_event("shutdown")
def _stop_worker():
    _worker.kill()


def read_image(data: bytes) -> Image.Image:
    try:
        return Image.open(io.BytesIO(data)).convert("RGB")
    except Exception:
        raise HTTPException(400, "invalid image")


def save_rgb(arr: np.ndarray, filename: str) -> dict:
    name = f"{Path(filename or 'img').stem}_{uuid.uuid4().hex[:8]}.jpg"
    path = OUTPUT_DIR / name
    Image.fromarray(arr).save(path, quality=95)
    return {"image_path": str(path), "image_url": f"/outputs/{name}"}


def save_annotated(r, filename: str) -> dict:
    return save_rgb(r.plot()[..., ::-1], filename)  # BGR -> RGB


def draw_label(img: np.ndarray, box, text: str, color):
    x1, y1, x2, y2 = [int(v) for v in box]
    cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
    ty = y1 - 6 if y1 - th - 10 > 0 else y2 + th + 6
    cv2.rectangle(img, (x1, ty - th - 4), (x1 + tw + 6, ty + 4), color, -1)
    cv2.putText(img, text, (x1 + 3, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)


def ocr_lines(col_rgb: np.ndarray, offset_y: float = 0.0, offset_x: float = 0.0):
    """OCR a column crop (multi-line). Returns lines with absolute y/h, sorted top to bottom."""
    scale = max(1.0, 600 / col_rgb.shape[1], 3.0 if col_rgb.shape[1] < 300 else 1.0)
    big = cv2.resize(col_rgb, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    ok, png = cv2.imencode(".png", big[..., ::-1])  # RGB -> BGR
    with _lock:
        _worker.stdin.write(base64.b64encode(png.tobytes()).decode() + "\n")
        _worker.stdin.flush()
        res = json.loads(_worker_read())
    lines = []
    for r in res:
        x1, y1, x2, y2 = [v / scale for v in r["box"]]
        lines.append({"text": r["text"], "score": r["score"],
                      "yc": offset_y + (y1 + y2) / 2, "h": y2 - y1,
                      "box": [offset_x + x1, offset_y + y1, offset_x + x2, offset_y + y2]})
    return sorted(lines, key=lambda l: l["yc"])


def clean_nik(text: str):
    t = text.translate(FIX)
    digits = re.sub(r"\D", "", t)
    return digits, bool(re.fullmatch(r"\d{16}", digits))


def clean_dob(text: str):
    t = text.translate(FIX)
    m = re.search(r"(\d{2})\D?(\d{2})\D?(\d{4})", t)
    if not m:
        return t.strip(), False
    d, mo, y = m.groups()
    ok = 1 <= int(d) <= 31 and 1 <= int(mo) <= 12
    return f"{d}-{mo}-{y}", ok


def dob_matches_nik(nik: str, dob: str) -> bool:
    """NIK digits 7-12 = DDMMYY (day +40 for women)."""
    try:
        d, m, y = int(nik[6:8]), int(nik[8:10]), nik[10:12]
        if d > 40:
            d -= 40
        return dob == f"{d:02d}-{m:02d}-{dob[-4:]}" and dob[-2:] == y
    except Exception:
        return False


def crop(img: np.ndarray, box, pad=3):
    h, w = img.shape[:2]
    x1, y1, x2, y2 = [int(v) for v in box]
    return img[max(0, y1 - pad):min(h, y2 + pad), max(0, x1 - pad):min(w, x2 + pad)]


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/outputs/{name}", dependencies=[Depends(require_key)])
def get_output(name: str):
    path = OUTPUT_DIR / Path(name).name  # strip any path components
    if not path.is_file():
        raise HTTPException(404, "not found")
    return FileResponse(path)


def best_box(r, cls_name):
    best = None
    for b, sc, c in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist(), r.boxes.cls.tolist()):
        if r.names[int(c)] == cls_name and (best is None or sc > best[1]):
            best = (b, sc)
    return best[0] if best else None


def column_lines(arr, box, parser):
    """OCR one column, keep lines accepted by parser -> list of (value, valid, line)."""
    if box is None:
        return []
    h, w = arr.shape[:2]
    x1, y1, x2, y2 = [int(v) for v in box]
    x1, y1, x2, y2 = max(0, x1 - 3), max(0, y1 - 3), min(w, x2 + 3), min(h, y2 + 3)
    out = []
    for ln in ocr_lines(arr[y1:y2, x1:x2], offset_y=y1, offset_x=x1):
        val = parser(ln["text"])
        if val:
            out.append((val, ln))
    return out


def parse_nik(text: str):
    digits, ok = clean_nik(text)
    return digits if len(digits) >= 14 else None


def parse_dob(text: str):
    m = re.search(r"\d{2}\D?\d{2}\D?\d{4}", text.translate(FIX))
    return clean_dob(text)[0] if m else None


@app.post("/predict", dependencies=[Depends(require_key)])
async def predict(file: UploadFile = File(...), conf: float = CONF, rows: int = MAX_ROWS,
                  save_image: bool = False):
    """Detect NIK + tanggal_lahir columns, OCR them, return the first `rows` rows."""
    img = read_image(await file.read())
    arr = np.array(img)
    r = model.predict(img, conf=conf, imgsz=IMGSZ, verbose=False)[0]

    niks = column_lines(arr, best_box(r, NIK_CLS), parse_nik)[:rows]
    dobs = column_lines(arr, best_box(r, DOB_CLS), parse_dob)

    used, out = set(), []
    canvas = arr.copy()
    for idx, (nik, n) in enumerate(niks, 1):
        best, best_d = None, None
        for j, (_, d) in enumerate(dobs):
            dy = abs(d["yc"] - n["yc"])
            if j not in used and dy <= max(n["h"], d["h"]) and (best_d is None or dy < best_d):
                best, best_d = j, dy
        dob, dob_line = None, None
        if best is not None:
            used.add(best)
            dob, dob_line = dobs[best]
            draw_label(canvas, dob_line["box"], f"{idx}. {dob}", (220, 120, 0))
        draw_label(canvas, n["box"], f"{idx}. {nik}", (0, 140, 0))
        d_ok = bool(dob) and clean_dob(dob)[1]
        out.append({
            "row": idx,
            "nik": nik, "nik_valid": len(nik) == 16, "nik_score": n["score"],
            "tanggal_lahir": dob, "tanggal_lahir_valid": d_ok,
            "tanggal_lahir_score": dob_line["score"] if dob_line else None,
            "consistent": bool(len(nik) == 16 and d_ok and dob_matches_nik(nik, dob)),
        })

    print(f"\n=== {file.filename} (rows={rows}) ===", flush=True)
    for x in out:
        print(f"Row {x['row']}: NIK={x['nik']} | TGL={x['tanggal_lahir']}", flush=True)
    if not out:
        print("tidak ada nik terdeteksi", flush=True)

    img_info = save_rgb(canvas, file.filename) if save_image else {}
    return {**img_info, "results": out}
