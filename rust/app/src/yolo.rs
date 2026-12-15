//! The YOLO column detector (`model_onnx/exp.onnx`), with the pre- and postprocessing
//! Ultralytics does around it: letterbox to the model's square input, pick the best box of
//! each wanted class, map it back to the photo.

use anyhow::{Context, Result, anyhow, bail};
use ort::environment::Environment;
use ort::session::Session;
use ort::value::Tensor;

use crate::image_ops::{Rgb, round_half_even};

/// Ultralytics pads the letterbox with this gray.
const PAD: u8 = 114;

pub struct Yolo {
    session: Session,
    size: usize,
    names: Vec<String>,
}

/// How a photo was fitted into the model's square: the scale and the padding on the left
/// and on top.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Fit {
    gain: f64,
    pad_x: f64,
    pad_y: f64,
}

/// `LetterBox` and `scale_boxes` of Ultralytics agree on these numbers.
fn fit(w: usize, h: usize, size: usize) -> (Fit, usize, usize) {
    let gain = (size as f64 / h as f64).min(size as f64 / w as f64);
    let new_w = round_half_even(w as f64 * gain) as usize;
    let new_h = round_half_even(h as f64 * gain) as usize;
    let pad_x = round_half_even((size as f64 - new_w as f64) / 2.0 - 0.1);
    let pad_y = round_half_even((size as f64 - new_h as f64) / 2.0 - 0.1);
    (Fit { gain, pad_x, pad_y }, new_w, new_h)
}

/// The class names Ultralytics writes into the model's metadata, as the text of a Python
/// dict: `{0: 'TGL', 1: 'TandaTangan', ...}`.
fn parse_names(text: &str) -> Vec<String> {
    let mut names = Vec::new();
    let mut rest = text;
    while let Some(start) = rest.find(['\'', '"']) {
        let quote = rest[start..].chars().next().unwrap_or('\'');
        let Some(len) = rest[start + 1..].find(quote) else {
            break;
        };
        names.push(rest[start + 1..start + 1 + len].to_owned());
        rest = &rest[start + len + 2..];
    }
    names
}

impl Yolo {
    pub fn load(env: &Environment, path: &std::path::Path) -> Result<Self> {
        let session = Session::builder(env)?
            .commit_from_file(path)
            .with_context(|| format!("loading {}", path.display()))?;
        let names = session
            .metadata()?
            .custom("names")
            .map(|text| parse_names(&text))
            .unwrap_or_default();
        if names.is_empty() {
            bail!("{} has no class names in its metadata", path.display());
        }
        let size = session.inputs()[0]
            .dtype()
            .tensor_shape()
            .and_then(|shape| shape.last().copied())
            .and_then(|side| usize::try_from(side).ok())
            .unwrap_or(640);
        Ok(Self {
            session,
            size,
            names,
        })
    }

    pub fn class(&self, name: &str) -> Result<usize> {
        self.names
            .iter()
            .position(|n| n == name)
            .ok_or_else(|| anyhow!("the model has no class `{name}`"))
    }

    /// The highest-scoring box (`x1, y1, x2, y2` in the photo) of each class in `classes`
    /// whose score is above `conf`. Non-maximum suppression never removes the best box of
    /// a class, so it is not needed to find it.
    pub fn best_boxes(
        &mut self,
        img: &Rgb,
        conf: f32,
        classes: &[usize],
    ) -> Result<Vec<Option<[f32; 4]>>> {
        let size = self.size;
        let (fit, new_w, new_h) = fit(img.w, img.h, size);
        let mut boxed = Rgb::new(size, size, PAD);
        let resized = if (new_w, new_h) == (img.w, img.h) {
            img.clone()
        } else {
            img.resize_linear(new_w, new_h)
        };
        boxed.paste(&resized, fit.pad_x as usize, fit.pad_y as usize);

        let plane = size * size;
        let mut input = vec![0f32; 3 * plane];
        for (i, px) in boxed.data.as_chunks::<3>().0.iter().enumerate() {
            for (c, value) in px.iter().enumerate() {
                input[c * plane + i] = f32::from(*value) / 255.0;
            }
        }
        let tensor = Tensor::from_array(([1, 3, size, size], input))?;
        let outputs = self.session.run(ort::inputs![tensor])?;
        let (shape, data) = outputs[0].try_extract_tensor::<f32>()?;
        let (rows, anchors) = (shape[1] as usize, shape[2] as usize);
        let class_count = rows.checked_sub(4).context("unexpected YOLO output")?;

        let mut best: Vec<Option<(f32, usize)>> = vec![None; classes.len()];
        for a in 0..anchors {
            let (mut top, mut top_class) = (f32::MIN, 0);
            for c in 0..class_count {
                let score = data[(4 + c) * anchors + a];
                if score > top {
                    (top, top_class) = (score, c);
                }
            }
            if top <= conf {
                continue;
            }
            if let Some(slot) = classes.iter().position(|&c| c == top_class)
                && best[slot].is_none_or(|(score, _)| top > score)
            {
                best[slot] = Some((top, a));
            }
        }

        let (w, h) = (img.w as f64, img.h as f64);
        Ok(best
            .into_iter()
            .map(|found| {
                let (_, a) = found?;
                let at = |row: usize| f64::from(data[row * anchors + a]);
                let (cx, cy, bw, bh) = (at(0), at(1), at(2), at(3));
                let x = |v: f64| ((v - fit.pad_x) / fit.gain).clamp(0.0, w) as f32;
                let y = |v: f64| ((v - fit.pad_y) / fit.gain).clamp(0.0, h) as f32;
                Some([
                    x(cx - bw / 2.0),
                    y(cy - bh / 2.0),
                    x(cx + bw / 2.0),
                    y(cy + bh / 2.0),
                ])
            })
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_are_read_from_the_metadata_text() {
        let names = parse_names("{0: 'TGL', 1: 'TandaTangan', 12: 'nik', 19: \"tanggal_lahir\"}");
        assert_eq!(names, ["TGL", "TandaTangan", "nik", "tanggal_lahir"]);
        assert!(parse_names("{}").is_empty());
    }

    #[test]
    fn a_wide_photo_is_padded_above_and_below() {
        let (fit, new_w, new_h) = fit(1280, 720, 640);
        assert_eq!((new_w, new_h), (640, 360));
        assert_eq!(
            fit,
            Fit {
                gain: 0.5,
                pad_x: 0.0,
                pad_y: 140.0
            }
        );
    }

    #[test]
    fn a_small_photo_is_scaled_up() {
        let (fit, new_w, new_h) = fit(100, 320, 640);
        assert_eq!((new_w, new_h), (200, 640));
        assert_eq!(
            fit,
            Fit {
                gain: 2.0,
                pad_x: 220.0,
                pad_y: 0.0
            }
        );
    }
}
