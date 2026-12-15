//! PP-OCRv5 text detection and recognition, with the steps PaddleOCR's pipeline runs
//! around the two models: resize and normalize, boxes from the probability map (DB),
//! sort, straighten each line, recognize in batches, CTC decode.
//!
//! The numbers are PaddleOCR 3.8's defaults for the general OCR pipeline, which is what
//! `ocr_worker.py` ran.

use anyhow::{Context, Result};
use ort::environment::Environment;
use ort::session::Session;
use ort::value::Tensor;

use crate::geometry::{self, Point, Quad};
use crate::image_ops::{Rgb, round_half_even};

/// Detection: the short side is brought up to this, and sides are multiples of 32.
const DET_MIN_SIDE: f64 = 64.0;
const DET_MAX_SIDE: usize = 4000;
/// Detection: mean and standard deviation per channel, applied to blue, green, red in
/// that order, as PaddleOCR does on its BGR images.
const DET_MEAN: [f32; 3] = [0.485, 0.456, 0.406];
const DET_STD: [f32; 3] = [0.229, 0.224, 0.225];
/// DB postprocessing.
const DET_THRESH: f32 = 0.3;
const DET_BOX_THRESH: f32 = 0.6;
const DET_UNCLIP_RATIO: f32 = 1.5;
const DET_MAX_CANDIDATES: usize = 1000;
const DET_MIN_SIZE: f32 = 3.0;
/// Recognition: line height, the narrowest and widest input, lines per batch.
const REC_HEIGHT: usize = 48;
const REC_BASE_WIDTH: usize = 320;
const REC_MAX_WIDTH: usize = 3200;
const REC_BATCH: usize = 6;

/// One line of text: what it says, how sure the model is, and its upright bounding box
/// (`x1, y1, x2, y2`) in the image that was read.
#[derive(Clone, Debug, PartialEq)]
pub struct Line {
    pub text: String,
    pub score: f32,
    pub bbox: [f32; 4],
}

pub struct Ocr {
    det: Session,
    rec: Session,
    /// The CTC alphabet: index 0 is the blank, the last one a space.
    chars: Vec<String>,
}

/// The size detection resizes an image to (`resize_image_type0` with `limit_type="min"`).
fn det_size(w: usize, h: usize) -> (usize, usize) {
    let ratio = if (w.min(h) as f64) < DET_MIN_SIDE {
        DET_MIN_SIDE / w.min(h) as f64
    } else {
        1.0
    };
    let (mut rw, mut rh) = ((w as f64 * ratio) as usize, (h as f64 * ratio) as usize);
    if rw.max(rh) > DET_MAX_SIDE {
        let shrink = DET_MAX_SIDE as f64 / rw.max(rh) as f64;
        (rw, rh) = ((rw as f64 * shrink) as usize, (rh as f64 * shrink) as usize);
    }
    let to_32 = |v: usize| (round_half_even(v as f64 / 32.0) as usize * 32).max(32);
    (to_32(rw), to_32(rh))
}

/// The pixels of each connected blob (touching sides or corners) of the map above the
/// threshold.
fn blobs(map: &[f32], w: usize, h: usize) -> Vec<Vec<Point>> {
    let mut seen = vec![false; w * h];
    let mut found = Vec::new();
    let mut stack = Vec::new();
    for start in 0..w * h {
        if seen[start] || map[start] <= DET_THRESH {
            continue;
        }
        seen[start] = true;
        stack.push(start);
        let mut points = Vec::new();
        while let Some(i) = stack.pop() {
            let (x, y) = (i % w, i / w);
            points.push([x as f32, y as f32]);
            for ny in y.saturating_sub(1)..=(y + 1).min(h - 1) {
                for nx in x.saturating_sub(1)..=(x + 1).min(w - 1) {
                    let n = ny * w + nx;
                    if !seen[n] && map[n] > DET_THRESH {
                        seen[n] = true;
                        stack.push(n);
                    }
                }
            }
        }
        found.push(points);
    }
    found
}

/// `box_score_fast`: the mean of the map inside the box.
fn box_score(map: &[f32], w: usize, h: usize, quad: &Quad) -> f32 {
    let clamp = |v: f32, max: usize| (v.max(0.0) as usize).min(max - 1);
    let xs = quad.map(|p| p[0]);
    let ys = quad.map(|p| p[1]);
    let x_min = clamp(xs.iter().copied().fold(f32::MAX, f32::min).floor(), w);
    let x_max = clamp(xs.iter().copied().fold(f32::MIN, f32::max).ceil(), w);
    let y_min = clamp(ys.iter().copied().fold(f32::MAX, f32::min).floor(), h);
    let y_max = clamp(ys.iter().copied().fold(f32::MIN, f32::max).ceil(), h);
    // The mask is filled from the corners cut to whole pixels.
    let whole = quad.map(|p| [p[0].trunc(), p[1].trunc()]);
    let (mut sum, mut count) = (0f64, 0u32);
    for y in y_min..=y_max {
        for x in x_min..=x_max {
            if geometry::in_quad(&whole, [x as f32, y as f32]) {
                sum += f64::from(map[y * w + x]);
                count += 1;
            }
        }
    }
    if count == 0 {
        0.0
    } else {
        (sum / f64::from(count)) as f32
    }
}

/// `boxes_from_bitmap`: the text boxes of a probability map `w` by `h`, in the
/// coordinates of the `src_w` by `src_h` image it was computed from.
fn boxes_from_map(map: &[f32], w: usize, h: usize, src_w: usize, src_h: usize) -> Vec<Quad> {
    let mut boxes = Vec::new();
    for points in blobs(map, w, h).into_iter().take(DET_MAX_CANDIDATES) {
        let Some((quad, short)) = geometry::mini_box(&points) else {
            continue;
        };
        if short < DET_MIN_SIZE || box_score(map, w, h, &quad) < DET_BOX_THRESH {
            continue;
        }
        let (grown, short) = geometry::unclip(quad, DET_UNCLIP_RATIO);
        if short < DET_MIN_SIZE + 2.0 {
            continue;
        }
        let scale = |v: f32, from: usize, to: usize| {
            round_half_even(f64::from(v) * to as f64 / from as f64).clamp(0.0, to as f64) as f32
        };
        boxes.push(grown.map(|p| [scale(p[0], w, src_w), scale(p[1], h, src_h)]));
    }
    boxes
}

/// `SortQuadBoxes`: top to bottom by the top-left corner, and left to right among boxes
/// whose tops are within ten pixels.
fn sort_boxes(mut boxes: Vec<Quad>) -> Vec<Quad> {
    boxes.sort_by(|a, b| {
        a[0][1]
            .total_cmp(&b[0][1])
            .then(a[0][0].total_cmp(&b[0][0]))
    });
    for i in 0..boxes.len().saturating_sub(1) {
        for j in (0..=i).rev() {
            let same_row = (boxes[j + 1][0][1] - boxes[j][0][1]).abs() < 10.0;
            if same_row && boxes[j + 1][0][0] < boxes[j][0][0] {
                boxes.swap(j, j + 1);
            } else {
                break;
            }
        }
    }
    boxes
}

/// `get_rotate_crop_image`: the box straightened, and turned upright when it is tall.
fn crop_line(img: &Rgb, quad: &Quad) -> Rgb {
    let side = |a: usize, b: usize| (quad[a][0] - quad[b][0]).hypot(quad[a][1] - quad[b][1]);
    let w = side(0, 1).max(side(2, 3)) as usize;
    let h = side(0, 3).max(side(1, 2)) as usize;
    let line = img.warp_quad(*quad, w.max(1), h.max(1));
    if line.h as f32 / line.w as f32 >= 1.5 {
        line.rot90()
    } else {
        line
    }
}

/// The width recognition gives a line (`resize_norm_img`): the width of its input, and
/// how much of it the resized line fills.
fn rec_widths(w: usize, h: usize) -> (usize, usize) {
    let ratio = w as f64 / h as f64;
    let wide = (REC_BASE_WIDTH as f64 / REC_HEIGHT as f64).max(ratio);
    let input = (REC_HEIGHT as f64 * wide) as usize;
    if input > REC_MAX_WIDTH {
        return (REC_MAX_WIDTH, REC_MAX_WIDTH);
    }
    let filled = (REC_HEIGHT as f64 * ratio).ceil() as usize;
    (input, filled.min(input))
}

impl Ocr {
    pub fn load(
        env: &Environment,
        det: &std::path::Path,
        rec: &std::path::Path,
        dict: &std::path::Path,
    ) -> Result<Self> {
        let open = |path: &std::path::Path| {
            Session::builder(env)?
                .commit_from_file(path)
                .with_context(|| format!("loading {}", path.display()))
        };
        let text =
            std::fs::read_to_string(dict).with_context(|| format!("reading {}", dict.display()))?;
        let mut chars = vec![String::new()];
        chars.extend(text.lines().map(str::to_owned));
        chars.push(" ".to_owned());
        Ok(Self {
            det: open(det)?,
            rec: open(rec)?,
            chars,
        })
    }

    /// The lines of text in the image, in PaddleOCR's reading order.
    pub fn read(&mut self, img: &Rgb) -> Result<Vec<Line>> {
        let boxes = sort_boxes(self.detect(img)?);
        let crops: Vec<Rgb> = boxes.iter().map(|quad| crop_line(img, quad)).collect();
        let texts = self.recognize(&crops)?;
        Ok(boxes
            .iter()
            .zip(texts)
            .map(|(quad, (text, score))| {
                let min = |k: usize| quad.iter().map(|p| p[k]).fold(f32::MAX, f32::min);
                let max = |k: usize| quad.iter().map(|p| p[k]).fold(f32::MIN, f32::max);
                Line {
                    text,
                    score,
                    bbox: [min(0), min(1), max(0), max(1)],
                }
            })
            .collect())
    }

    fn detect(&mut self, img: &Rgb) -> Result<Vec<Quad>> {
        let (w, h) = det_size(img.w, img.h);
        let resized = if (w, h) == (img.w, img.h) {
            img.clone()
        } else {
            img.resize_linear(w, h)
        };
        let plane = w * h;
        let mut input = vec![0f32; 3 * plane];
        for (i, px) in resized.data.as_chunks::<3>().0.iter().enumerate() {
            for c in 0..3 {
                // Channel c of the BGR image is channel 2 - c of ours.
                input[c * plane + i] = (f32::from(px[2 - c]) / 255.0 - DET_MEAN[c]) / DET_STD[c];
            }
        }
        let tensor = Tensor::from_array(([1, 3, h, w], input))?;
        let outputs = self.det.run(ort::inputs![tensor])?;
        let (shape, map) = outputs[0].try_extract_tensor::<f32>()?;
        let (map_h, map_w) = (shape[2] as usize, shape[3] as usize);
        Ok(boxes_from_map(map, map_w, map_h, img.w, img.h))
    }

    /// The text and score of each line image, in the order given. Lines go through the
    /// model in batches of six, narrowest first, each batch as wide as its widest line.
    fn recognize(&mut self, crops: &[Rgb]) -> Result<Vec<(String, f32)>> {
        let mut order: Vec<usize> = (0..crops.len()).collect();
        let ratio = |i: usize| crops[i].w as f32 / crops[i].h as f32;
        order.sort_by(|&a, &b| ratio(a).total_cmp(&ratio(b)));
        let mut texts = vec![(String::new(), 0.0); crops.len()];
        for batch in order.chunks(REC_BATCH) {
            let widths: Vec<(usize, usize)> = batch
                .iter()
                .map(|&i| rec_widths(crops[i].w, crops[i].h))
                .collect();
            let width = widths
                .iter()
                .map(|&(input, _)| input)
                .max()
                .unwrap_or(REC_BASE_WIDTH);
            let plane = REC_HEIGHT * width;
            let mut input = vec![0f32; batch.len() * 3 * plane];
            for (n, (&i, &(_, filled))) in batch.iter().zip(&widths).enumerate() {
                let line = crops[i].resize_linear(filled, REC_HEIGHT);
                for y in 0..REC_HEIGHT {
                    for x in 0..filled {
                        let px = line.pixel(x, y);
                        for c in 0..3 {
                            let at = (n * 3 + c) * plane + y * width + x;
                            input[at] = (f32::from(px[2 - c]) / 255.0 - 0.5) / 0.5;
                        }
                    }
                }
            }
            let tensor = Tensor::from_array(([batch.len(), 3, REC_HEIGHT, width], input))?;
            let outputs = self.rec.run(ort::inputs![tensor])?;
            let (shape, probs) = outputs[0].try_extract_tensor::<f32>()?;
            let (steps, classes) = (shape[1] as usize, shape[2] as usize);
            for (n, &i) in batch.iter().enumerate() {
                let line = &probs[n * steps * classes..(n + 1) * steps * classes];
                texts[i] = decode(&self.chars, line, classes);
            }
        }
        Ok(texts)
    }
}

/// `CTCLabelDecode`: the likeliest character at each step, repeats and blanks dropped;
/// the score is the mean probability of the characters kept, 0 when there are none.
fn decode(chars: &[String], probs: &[f32], classes: usize) -> (String, f32) {
    let (mut text, mut sum, mut kept, mut previous) = (String::new(), 0f32, 0u32, usize::MAX);
    for step in probs.chunks_exact(classes) {
        let (mut top, mut top_prob) = (0, f32::MIN);
        for (c, &p) in step.iter().enumerate() {
            if p > top_prob {
                (top, top_prob) = (c, p);
            }
        }
        if top != 0 && top != previous {
            if let Some(ch) = chars.get(top) {
                text.push_str(ch);
            }
            sum += top_prob;
            kept += 1;
        }
        previous = top;
    }
    (text, if kept == 0 { 0.0 } else { sum / kept as f32 })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detection_size_is_a_multiple_of_32() {
        assert_eq!(det_size(600, 1000), (608, 992));
        assert_eq!(det_size(640, 640), (640, 640));
        // A short side below 64 is brought up to it first.
        assert_eq!(det_size(600, 32), (1216, 64));
        assert_eq!(det_size(8000, 100), (4000, 64));
    }

    #[test]
    fn a_bright_block_becomes_one_grown_box() {
        let (w, h) = (64, 32);
        let mut map = vec![0f32; w * h];
        for y in 10..=19 {
            for x in 10..=49 {
                map[y * w + x] = 0.9;
            }
        }
        // The block spans 39 by 9 between pixel centers: grown by 39*9*1.5/96 = 5.48 on each
        // side and rounded, then doubled into a 128 by 64 source.
        let boxes = boxes_from_map(&map, w, h, 128, 64);
        assert_eq!(
            boxes,
            [[[10.0, 10.0], [108.0, 10.0], [108.0, 48.0], [10.0, 48.0]]]
        );
    }

    #[test]
    fn faint_and_thin_blobs_are_dropped() {
        let (w, h) = (64, 32);
        let mut map = vec![0f32; w * h];
        for x in 5..40 {
            map[3 * w + x] = 0.9; // one pixel high
        }
        for y in 10..20 {
            for x in 10..50 {
                map[y * w + x] = 0.4; // above the pixel threshold, below the box threshold
            }
        }
        assert!(boxes_from_map(&map, w, h, 64, 32).is_empty());
    }

    #[test]
    fn boxes_sort_by_row_then_column() {
        let at = |x: f32, y: f32| [[x, y], [x + 5.0, y], [x + 5.0, y + 5.0], [x, y + 5.0]];
        let sorted = sort_boxes(vec![at(50.0, 100.0), at(60.0, 4.0), at(10.0, 8.0)]);
        let corners: Vec<Point> = sorted.iter().map(|q| q[0]).collect();
        assert_eq!(corners, [[10.0, 8.0], [60.0, 4.0], [50.0, 100.0]]);
    }

    #[test]
    fn recognition_width_follows_the_line() {
        assert_eq!(rec_widths(100, 50), (320, 96));
        assert_eq!(rec_widths(1000, 50), (960, 960));
        assert_eq!(rec_widths(10_000, 48), (3200, 3200));
    }

    #[test]
    fn ctc_drops_repeats_and_blanks() {
        let chars: Vec<String> = ["", "a", "b", " "].map(str::to_owned).into();
        // Steps: a, a, blank, a, b.
        let probs = [
            [0.1, 0.8, 0.1, 0.0],
            [0.1, 0.6, 0.3, 0.0],
            [0.9, 0.1, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.2, 0.6, 0.2],
        ]
        .concat();
        let (text, score) = decode(&chars, &probs, 4);
        assert_eq!(text, "aab");
        assert!((score - (0.8 + 1.0 + 0.6) / 3.0).abs() < 1e-6);
        assert_eq!(
            decode(&chars, &[0.9, 0.1, 0.0, 0.0], 4),
            (String::new(), 0.0)
        );
    }
}
