# How close the Rust OCR is to PaddleOCR, and why not closer

Measured on 2026-12-14, macOS arm64, PaddleOCR 3.8.0 / PaddlePaddle 3.3.1 / OpenCV 4.10.0
in `.venv`, ONNX Runtime 1.31 through `ort` 2.0.0-rc.15.

## What was checked, stage by stage

| Stage | Check | Result |
|---|---|---|
| ONNX conversion (det) | Paddle's own input tensor through `ppocrv5_server_det.onnx` (onnxruntime) against Paddle's output | max difference 0.0003, 0 pixels of the bitmap differ |
| Paddle native vs PaddleOCR pipeline | same tensor through `paddle.inference` | identical |
| Recognition (model + resize + CTC) | Rust on the line crops PaddleOCR made | same text on every line; scores within 0.001 |
| Detection boxes | Rust against PaddleOCR on the same column image, upright lines | identical after copying pyclipper's rounding (`geometry::unclip`) |
| Detection preprocessing | PaddleOCR's resize is `cv2.resize` linear, BGR, ImageNet mean/std | confirmed by dumping the pipeline's arrays |

Defaults read from PaddleX 3.8 (`configs/pipelines/OCR.yaml`): detection
`limit_side_len=64`, `limit_type=min`, `thresh=0.3`, `box_thresh=0.6`,
`unclip_ratio=1.5`; recognition `batch_size=6`, `score_thresh=0.0`.

## Why some digits still differ

The detector is very sensitive on the blurry, enlarged columns of the sample photos.
Adding noise of one intensity level (±1 of 255) to PaddleOCR's own input tensor changes
12,781 of about 94,600 text pixels of the detection bitmap (column `tanggal_lahir` of
`kk3`). OpenCV 5.1 and OpenCV 4.10 already differ by one level on 12% of the resized
pixels, and that alone changes 8,730 bitmap pixels.

A box that moves by a pixel changes the crop the recognizer sees, and on these photos
some digits are on the edge: PaddleOCR itself reads `3507130704670004` on the column
image the Rust code produced, where the Python server (its own column image) read
`3507130704870004`.

Sources of one-level or one-pixel differences that cannot be removed:

- YOLO runs on ONNX Runtime instead of TensorFlow: box corners differ by fractions of a
  pixel, and the column crop is cut at whole pixels.
- JPEG decoding (`image`/zune-jpeg instead of Pillow/libjpeg-turbo).
- `cv2.resize` and `cv2.warpPerspective` use fixed-point arithmetic that differs between
  OpenCV versions and CPU architectures; the Rust code computes in `f32`.
- `cv2.minAreaRect` for tilted lines: its result depends on float rounding and on the
  order of the hull points.

So the Python server's own output on these digits is not stable across OpenCV versions
or machines (arm64 here, amd64 in Docker). Exact equality with one Python run is not a
property the port can have.

## Traps found

- pyclipper cuts coordinates to whole numbers before offsetting, and rounds the offset
  polygon. Ignoring this moves boxes by a pixel and flipped a digit of `kk1`.
- `CropByPolys` for quads runs `cv2.minAreaRect` on the box first; float error there can
  make the crop one pixel smaller than the box (a 164 by 80 box became 163 by 79). Not
  copied: it depends on the CPU's float contraction.
- PaddleX registers `ReadImage(format="RGB")` and then overwrites it with the model's
  `DecodeImage` (`BGR`): the models see BGR.
