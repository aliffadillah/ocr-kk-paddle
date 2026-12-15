# Decisions

## ADR-001: Same HTTP shape, axum
Status: accepted (2026-12-14)
Context: The original is a FastAPI server (`server.py`) with `/health`, `/predict`, `/outputs/{name}`, `X-API-Key` auth and env-var configuration. Clients already call it.
Decision: Port it as one axum server with the same routes, header, query parameters and environment variables. `ocr_worker.py` is folded into the same process (it only existed because TensorFlow and Paddle deadlock in one Python process).
Consequences: No subprocess, no base64/JSON hop. One binary.

## ADR-002: ONNX Runtime for all three models
Status: accepted (2026-12-14)
Context: YOLO runs through TensorFlow, OCR through PaddlePaddle. Neither has a usable Rust runtime. `model_onnx/exp.onnx` is the YOLO export (input `[1,3,640,640]`, output `[1,27,8400]`, no NMS). PP-OCRv5 server det and rec were converted with `paddle2onnx` (opset 14).
Decision: Use the `ort` crate. Models live in `model_onnx/`: `exp.onnx`, `ppocrv5_server_det.onnx`, `ppocrv5_server_rec.onnx`, `ppocrv5_dict.txt`. Letterbox, NMS, DB postprocess and CTC decode are written in Rust.
Consequences: TensorFlow and Paddle are gone. `OCR_MODEL` / `OCR_DET_MODEL` no longer pick a Paddle model by name; `MODEL_PATH` points at the ONNX folder.

## ADR-003: Pure Rust image operations
Status: accepted (2026-12-14)
Context: The original uses OpenCV (resize, rectangle, putText) and Pillow (decode, JPEG encode).
Decision: Use `image` and `imageproc`, not the `opencv` crate.
Consequences: Small binary, no C++ OpenCV in the image. Cubic resize and font rendering differ slightly from `cv2`; annotated images are not pixel-identical.

## ADR-004: Equivalence bar
Status: accepted (2026-12-14)
Context: ONNX Runtime and different resize kernels do not give bit-identical floats to TensorFlow and Paddle.
Decision: On `samples/kk1-4.jpeg`, `nik`, `tanggal_lahir`, `nik_valid`, `tanggal_lahir_valid`, `consistent` and `row` must match exactly. Scores may differ by up to 0.05. Annotated image pixels are not compared. The random part of `image_path` / `image_url` is noise.
Consequences: App cases are recorded with `--float-tolerance 0.05 --allow-large-tolerance`: a weaker pass than exact, by the user's decision.

## ADR-005: Error bodies
Status: accepted (2026-12-14)
Context: Clients may read `{"detail": ...}`.
Decision: 401, 400 and 404 bodies match exactly. 422 (FastAPI validation) matches on status only.
Consequences: The 422 body wording is free.

## ADR-006: Targets and cutover
Status: accepted (2026-12-14)
Context: Deployed with Docker on linux/amd64; developed on macOS.
Decision: Targets are `x86_64-unknown-linux-gnu` (Docker) and macOS for development. The Python app stays in place as reference until the user approves the cutover. Checkpoints: after the pure functions pass `gate`, and after the whole-app replay.
Consequences: The Dockerfile is replaced only at cutover.

## ADR-007: App cases are not committed
Status: accepted (2026-12-14)
Context: `samples/` holds real Kartu Keluarga images and is gitignored. Recorded cases contain the NIKs read from them. Cases are recorded with `API_KEYS=test-key`, never the real key.
Decision: `rust/app-cases/` and `rust/inputs/` are gitignored.
Consequences: Replay needs local samples; CI cannot replay the predict cases.

## ADR-008: One checkpoint, after the whole-app replay
Status: decided by the agent under the user's "apply your best practice" (2026-12-14), for the user to confirm; supersedes the checkpoints of ADR-006
Context: The text functions passed `gate` with no loosened verdict and nothing for the user to decide. The user asked for the recommended practice to be applied without a round of questions.
Decision: Do not stop after the text functions. Stop once, after the whole-app replay, with its results.
Consequences: The user sees the text-function results and the replay results together.

## ADR-009: The Python original is removed before the lift
Status: accepted (2026-12-14); supersedes the cutover of ADR-006
Context: The Rust server answered every route itself (fallback rate 0) and matched 32 of 36 recorded cases; the four others differ by an OCR digit on two photos (`research/ocr-fidelity.md`). The obligation registry was still open. Asked what to delete, the user chose the Python application as well, at once, knowing the replay against Python could not be repeated.
Decision: `server.py`, `ocr_worker.py`, `requirements.txt`, `pyref/`, `.venv/` and `model/` are deleted. The fallback to the original and the PyO3 bindings are removed from the Rust crates by hand, in place of `app lift`. The recorded cases stay as the reference.
Consequences: `gate`, `app record`, `obligations` and `app lift` cannot run any more. The four differing cases and the obligations were not settled through the tool. `.venv/` and `model/` were not in git and cannot be restored from it.
