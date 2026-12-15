# KK OCR API

FastAPI service that reads **NIK** and **tanggal lahir** from Kartu Keluarga images.

- YOLO (TensorFlow SavedModel, `model/`) detects the `nik` and `tanggal_lahir` columns.
- PaddleOCR (`PP-OCRv5`) reads each column in a separate subprocess (`ocr_worker.py`).
- Results are cleaned, validated (16-digit NIK, date format) and cross-checked (NIK digits 7-12 vs. birth date).

## Project layout

| File | Purpose |
|---|---|
| `server.py` | FastAPI app (`/predict`, `/health`, `/outputs`) |
| `ocr_worker.py` | PaddleOCR subprocess, talks via stdin/stdout |
| `model/` | Exported YOLO model |
| `requirements.txt` | Pinned dependencies |
| `Dockerfile` | Container image |

## Run locally

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
uvicorn server:app --host 0.0.0.0 --port 8000
```

## Run with Docker

```bash
docker build -t kk-ocr .
docker run -d --name kk-ocr -p 8000:8000 --env-file .env \
  -v kk-ocr-models:/app/.paddlex \
  -v kk-ocr-outputs:/app/outputs \
  kk-ocr
```

- First start downloads PaddleOCR models (needs internet). The `.paddlex` volume caches them.
- Startup takes a while (TensorFlow + Paddle load). Healthcheck waits 180 s.
- Image is large (several GB: TensorFlow + Paddle). Build on the target arch (`--platform linux/amd64` for most servers).
- Run one container replica per ~4 GB RAM. Do not use multiple uvicorn workers.

## Environment variables

| Var | Default | Meaning |
|---|---|---|
| `MODEL_PATH` | `model` | YOLO model path |
| `MODEL_TASK` | `detect` | Ultralytics task |
| `CONF` | `0.25` | Detection confidence |
| `IMGSZ` | `640` | Inference size |
| `MAX_ROWS` | `2` | Rows returned per image |
| `OUTPUT_DIR` | `outputs` | Annotated image folder |
| `OCR_MODEL` | `PP-OCRv5_server_rec` | Recognition model |
| `OCR_DET_MODEL` | `PP-OCRv5_server_det` | Detection model |
| `API_KEYS` | **required** | Comma-separated valid API keys |

Example: `docker run -e CONF=0.3 -e MAX_ROWS=5 ...`

## Authentication

`/predict` and `/outputs/*` need header `X-API-Key`. `/health` stays open (returns only `{"status":"ok"}`). Wrong or missing key → `401`. Server won't start if `API_KEYS` is unset.

```bash
openssl rand -hex 32                 # generate a key
echo "API_KEYS=<key>" > .env           # put the key in .env
docker run -d -p 8000:8000 --env-file .env kk-ocr
```

Multiple keys (one per client, easy to rotate): `API_KEYS=key1,key2`. Never commit `.env`.

## API

### `GET /health`

```bash
curl http://localhost:8000/health
```

### `POST /predict`

Multipart field `file`. Query params: `conf`, `rows`, `save_image` (bool).

```bash
curl -X POST "http://localhost:8000/predict?rows=2&save_image=true" \
  -H "X-API-Key: $API_KEY" \
  -F "file=@kk.jpg"
```

Response:

```json
{
  "image_url": "/outputs/kk_ab12cd34.jpg",
  "results": [
    {
      "row": 1,
      "nik": "3201012345670001",
      "nik_valid": true,
      "nik_score": 0.99,
      "tanggal_lahir": "05-07-1990",
      "tanggal_lahir_valid": true,
      "tanggal_lahir_score": 0.98,
      "consistent": true
    }
  ]
}
```

`image_url` appears only with `save_image=true`; fetch it from `/outputs/...` with the same `X-API-Key` header.

## Deployment notes

- Put the service behind a reverse proxy (nginx, Traefik) with TLS, otherwise keys travel in plaintext.
- `/outputs` now needs the API key. Mount a volume and clean it periodically, or leave `save_image` off. Images contain personal data (NIK).
- Update `.dockerignore` if you add model files elsewhere. `outputs/` and `.venv/` are excluded from the build context.
# ocr-kk-paddle
# ocr-kk-paddle
# ocr-kk-rust
