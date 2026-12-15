# Handoff (2026-12-14)

Read `MAP.md` first, then `DECISIONS.md`.

## Where the port stands
- The Python original (`server.py`, `ocr_worker.py`, `requirements.txt`, `.venv/`, the
  TensorFlow `model/`) was deleted on the user's instruction. The three tracked files
  are still in git history; `.venv/` and `model/` are gone.
- `rust/app` (binary `kk-ocr`) is a standalone Rust server: no fallback, no Python.
- `rust/kk-text` is a plain Rust library. What the Python functions returned for 3,560
  inputs is kept in `cases.jsonl` and checked by `cargo test`.
- `rust/app-cases/` holds what the Python server answered to 36 requests. The Rust
  server matches 32. The four that differ are `predict-kk3`, `predict-kk4`,
  `predict-rows-float`, `predict-rows-negative`: two photos where an OCR digit differs.
  Why: `research/ocr-fidelity.md`. The user chose to remove Python with these open.
- `rust-anything gate`, `app record`, `obligations` and `app lift` can no longer run:
  they need the original. `app replay --build` still works.

## Commands
```sh
cd rust/app && cargo build --release && cargo test --release
cd rust/kk-text && cargo test
# from the repository root; needs samples/ and model_onnx/
API_KEYS=<key> rust/app/target/release/kk-ocr          # listens on PORT, default 8000
rust-anything app replay . --build 'sh -c "API_KEYS=test-key exec rust/app/target/release/kk-ocr"'
```

## Measured (macOS arm64, 4 sample photos, 8 warm requests, before Python was removed)
- Python: 9.07 s a request. Rust: 1.57 s a request.
- Peak memory is about the same, near 6 GB: it is the detection model's working memory.

## Not done
- `Dockerfile`, `.dockerignore` and `README.md` still describe the Python server.
- A linux/amd64 build has not been tried.
- No recorded case fetches a saved image (`GET /outputs/{name}` with 200); checked by hand.
- `IMGSZ`, `MODEL_TASK`, `OCR_MODEL`, `OCR_DET_MODEL` are not read: the ONNX files fix them.
- FastAPI's `/docs`, `/redoc`, `/openapi.json` answer 404.
- Whether `model_onnx/` (204 MB) is committed or gitignored.
