# Port map

Goal: `server.py` + `ocr_worker.py` (FastAPI, TensorFlow YOLO, PaddleOCR) as one pure Rust axum server running the same models through ONNX Runtime.

## Decisions (see DECISIONS.md)
- ADR-001 same HTTP shape, axum
- ADR-002 ONNX Runtime for all three models
- ADR-003 pure Rust image operations
- ADR-004 equivalence bar (text exact, scores within 0.05)
- ADR-005 error bodies (401/400/404 exact, 422 status only; recorded exact in the end)
- ADR-006 targets and cutover
- ADR-007 app cases are not committed
- ADR-008 one checkpoint, after the whole-app replay
- ADR-009 the Python original is removed before the lift

## Units
| Unit | What | Where | State |
|---|---|---|---|
| text functions | `clean_nik`, `clean_dob`, `dob_matches_nik`, `parse_nik`, `parse_dob` | `rust/kk-text` | done: gate passed with 3560/3560 cases and a review before the original was removed; the cases now run under `cargo test` |
| HTTP + pipeline | routes, auth, YOLO detect, row matching, drawing | `rust/app/src/{http,pipeline,yolo,draw,config,image_ops}.rs` | done; replay 32 of 36 (HANDOFF.md) |
| OCR | text detection + recognition | `rust/app/src/{ocr,geometry}.rs` | done; see `research/ocr-fidelity.md` |

The Python original was deleted on 2026-12-14 (ADR-009). `kk-ocr` is standalone.

## Open questions (the user's to answer)
- Whether `model_onnx/` (204 MB) is committed, gitignored, or stored elsewhere.
- Dockerfile and README for the Rust server.

## Out of scope
- FastAPI's `/docs`, `/redoc` and `/openapi.json` pages: the Rust server answers 404 there.
