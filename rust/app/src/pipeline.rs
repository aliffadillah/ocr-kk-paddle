//! What `/predict` does with a photo of a Kartu Keluarga: find the NIK and birth-date
//! columns, read their lines, pair each NIK with the date on its row, check them.

use std::path::Path;
use std::sync::Mutex;

use anyhow::{Context, Result, anyhow};
use kk_text::port::{clean_dob, dob_matches_nik, parse_dob, parse_nik};
use serde::Serialize;

use crate::config::Config;
use crate::draw::draw_label;
use crate::image_ops::{Rgb, round_half_even};
use crate::ocr::{Line, Ocr};
use crate::yolo::Yolo;

/// The column classes of the detector; each box is a whole column.
const NIK_CLASS: &str = "nik";
const DOB_CLASS: &str = "tanggal_lahir";
const NIK_COLOR: [u8; 3] = [0, 140, 0];
const DOB_COLOR: [u8; 3] = [220, 120, 0];

pub struct Models {
    yolo: Mutex<Yolo>,
    ocr: Mutex<Ocr>,
    nik_class: usize,
    dob_class: usize,
    /// The ONNX Runtime environment the sessions run in, kept for as long as they are.
    _env: ort::environment::Environment,
}

/// One row of the card, in the field order of the original's JSON.
#[derive(Debug, PartialEq, Serialize)]
pub struct Row {
    pub row: usize,
    pub nik: String,
    pub nik_valid: bool,
    pub nik_score: f64,
    pub tanggal_lahir: Option<String>,
    pub tanggal_lahir_valid: bool,
    pub tanggal_lahir_score: Option<f64>,
    pub consistent: bool,
}

/// A line of a column, in the photo's coordinates.
#[derive(Clone, Debug, PartialEq)]
struct Found {
    value: String,
    score: f32,
    yc: f32,
    h: f32,
    bbox: [f32; 4],
}

/// `seq[:rows]`: how many items Python's slice keeps, for a negative count too.
fn slice_len(len: usize, rows: i64) -> usize {
    if rows >= 0 {
        len.min(usize::try_from(rows).unwrap_or(usize::MAX))
    } else {
        len.saturating_sub(usize::try_from(rows.unsigned_abs()).unwrap_or(usize::MAX))
    }
}

/// The enlargement `ocr_lines` gives a column before reading it: at least 600 pixels
/// wide, and three times for a column under 300.
fn column_scale(width: usize) -> f64 {
    let narrow = if width < 300 { 3.0 } else { 1.0 };
    1f64.max(600.0 / width as f64).max(narrow)
}

/// Pairs each NIK with the unused date line nearest in height, when that line is within
/// one line height of it. The index into `dobs` for each NIK.
fn pair_rows(niks: &[Found], dobs: &[Found]) -> Vec<Option<usize>> {
    let mut used = vec![false; dobs.len()];
    niks.iter()
        .map(|nik| {
            let mut best: Option<(usize, f32)> = None;
            for (j, dob) in dobs.iter().enumerate() {
                let dy = (dob.yc - nik.yc).abs();
                if !used[j] && dy <= nik.h.max(dob.h) && best.is_none_or(|(_, d)| dy < d) {
                    best = Some((j, dy));
                }
            }
            let (j, _) = best?;
            used[j] = true;
            Some(j)
        })
        .collect()
}

/// The rows for the paired lines, as the original builds them.
fn build_rows(niks: &[Found], dobs: &[Found], pairs: &[Option<usize>]) -> Result<Vec<Row>> {
    let text = |e: String| anyhow!(e);
    niks.iter()
        .zip(pairs)
        .enumerate()
        .map(|(i, (nik, pair))| {
            let dob = pair.map(|j| &dobs[j]);
            let nik_valid = nik.value.chars().count() == 16;
            let dob_valid = match dob {
                Some(d) => clean_dob(d.value.clone()).map_err(text)?.1,
                None => false,
            };
            let consistent = match dob {
                Some(d) if nik_valid && dob_valid => {
                    dob_matches_nik(nik.value.clone(), d.value.clone()).map_err(text)?
                }
                _ => false,
            };
            Ok(Row {
                row: i + 1,
                nik: nik.value.clone(),
                nik_valid,
                nik_score: f64::from(nik.score),
                tanggal_lahir: dob.map(|d| d.value.clone()),
                tanggal_lahir_valid: dob_valid,
                tanggal_lahir_score: dob.map(|d| f64::from(d.score)),
                consistent,
            })
        })
        .collect()
}

impl Models {
    pub fn load(config: &Config) -> Result<Self> {
        let dir = &config.model_dir;
        let env = ort::init().build()?;
        let yolo = Yolo::load(&env, &dir.join("exp.onnx"))?;
        let ocr = Ocr::load(
            &env,
            &dir.join("ppocrv5_server_det.onnx"),
            &dir.join("ppocrv5_server_rec.onnx"),
            &dir.join("ppocrv5_dict.txt"),
        )?;
        Ok(Self {
            nik_class: yolo.class(NIK_CLASS)?,
            dob_class: yolo.class(DOB_CLASS)?,
            yolo: Mutex::new(yolo),
            ocr: Mutex::new(ocr),
            _env: env,
        })
    }

    /// `column_lines`: the lines of one column that `parse` accepts, top to bottom.
    fn column(
        &self,
        img: &Rgb,
        bbox: Option<[f32; 4]>,
        parse: fn(String) -> std::result::Result<Option<String>, String>,
    ) -> Result<Vec<Found>> {
        let Some(bbox) = bbox else {
            return Ok(Vec::new());
        };
        let [x1, y1, x2, y2] = bbox.map(|v| v as usize);
        let (x1, y1) = (x1.saturating_sub(3), y1.saturating_sub(3));
        let (x2, y2) = ((x2 + 3).min(img.w), (y2 + 3).min(img.h));
        let column = img.crop(x1, y1, x2, y2);
        if column.w == 0 || column.h == 0 {
            return Err(anyhow!("the detected column is empty"));
        }
        let scale = column_scale(column.w);
        let big = column.resize_cubic(
            round_half_even(column.w as f64 * scale) as usize,
            round_half_even(column.h as f64 * scale) as usize,
        );
        let lines: Vec<Line> = self
            .ocr
            .lock()
            .map_err(|_| anyhow!("the OCR models are poisoned"))?
            .read(&big)?;
        let mut found = Vec::new();
        for line in lines {
            let [bx1, by1, bx2, by2] = line.bbox.map(|v| (f64::from(v) / scale) as f32);
            let (ox, oy) = (x1 as f32, y1 as f32);
            if let Some(value) = parse(line.text).map_err(|e| anyhow!(e))?
                && !value.is_empty()
            {
                found.push(Found {
                    value,
                    score: line.score,
                    yc: oy + (by1 + by2) / 2.0,
                    h: by2 - by1,
                    bbox: [ox + bx1, oy + by1, ox + bx2, oy + by2],
                });
            }
        }
        found.sort_by(|a, b| a.yc.total_cmp(&b.yc));
        Ok(found)
    }

    /// The first `rows` rows of the photo, and the photo with them drawn on.
    pub fn predict(&self, img: &Rgb, conf: f64, rows: i64) -> Result<(Vec<Row>, Rgb)> {
        let boxes = self
            .yolo
            .lock()
            .map_err(|_| anyhow!("the detector is poisoned"))?
            .best_boxes(img, conf as f32, &[self.nik_class, self.dob_class])?;
        let mut niks = self.column(img, boxes[0], parse_nik)?;
        niks.truncate(slice_len(niks.len(), rows));
        let dobs = self.column(img, boxes[1], parse_dob)?;
        let pairs = pair_rows(&niks, &dobs);
        let rows = build_rows(&niks, &dobs, &pairs)?;

        let mut canvas = img.clone();
        for ((nik, pair), row) in niks.iter().zip(&pairs).zip(&rows) {
            if let Some(j) = pair {
                let label = format!("{}. {}", row.row, dobs[*j].value);
                draw_label(&mut canvas, dobs[*j].bbox, &label, DOB_COLOR);
            }
            draw_label(
                &mut canvas,
                nik.bbox,
                &format!("{}. {}", row.row, nik.value),
                NIK_COLOR,
            );
        }
        Ok((rows, canvas))
    }
}

/// `read_image`: the upload decoded to RGB.
pub fn decode_image(data: &[u8]) -> Option<Rgb> {
    let img = image::load_from_memory(data).ok()?.into_rgb8();
    let (w, h) = (img.width() as usize, img.height() as usize);
    Rgb::from_raw(w, h, img.into_raw())
}

/// `Path(filename or "img").stem`: the last component without its last extension.
fn stem(filename: &str) -> String {
    let name = filename
        .trim_end_matches('/')
        .rsplit('/')
        .next()
        .unwrap_or("");
    let name = if name.is_empty() { "img" } else { name };
    match name.rfind('.') {
        Some(dot) if dot > 0 && dot + 1 < name.len() => name[..dot].to_owned(),
        _ => name.to_owned(),
    }
}

/// `save_rgb`: the image as a JPEG under a name no earlier upload has, and that name.
pub fn save_image(img: &Rgb, filename: &str, dir: &Path) -> Result<String> {
    let id = uuid::Uuid::new_v4().simple().to_string();
    let name = format!("{}_{}.jpg", stem(filename), &id[..8]);
    let file = std::fs::File::create(dir.join(&name))
        .with_context(|| format!("creating {}", dir.join(&name).display()))?;
    let mut encoder = image::codecs::jpeg::JpegEncoder::new_with_quality(file, 95);
    encoder.encode(
        &img.data,
        img.w as u32,
        img.h as u32,
        image::ExtendedColorType::Rgb8,
    )?;
    Ok(name)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn line(value: &str, yc: f32, h: f32) -> Found {
        Found {
            value: value.into(),
            score: 0.5,
            yc,
            h,
            bbox: [0.0, yc - h / 2.0, 10.0, yc + h / 2.0],
        }
    }

    #[test]
    fn slice_keeps_what_python_keeps() {
        assert_eq!(slice_len(5, 2), 2);
        assert_eq!(slice_len(5, 9), 5);
        assert_eq!(slice_len(5, 0), 0);
        assert_eq!(slice_len(5, -1), 4);
        assert_eq!(slice_len(5, -9), 0);
    }

    #[test]
    fn narrow_columns_are_enlarged() {
        assert_eq!(column_scale(200), 3.0);
        assert_eq!(column_scale(100), 6.0);
        assert_eq!(column_scale(400), 1.5);
        assert_eq!(column_scale(800), 1.0);
    }

    #[test]
    fn rows_pair_with_the_nearest_free_date() {
        let niks = [
            line("a", 100.0, 20.0),
            line("b", 130.0, 20.0),
            line("c", 300.0, 20.0),
        ];
        let dobs = [
            line("x", 128.0, 20.0),
            line("y", 104.0, 20.0),
            line("z", 400.0, 20.0),
        ];
        assert_eq!(pair_rows(&niks, &dobs), [Some(1), Some(0), None]);
        // A date already taken is not given twice.
        assert_eq!(pair_rows(&niks[..2], &dobs[1..2]), [Some(0), None]);
    }

    #[test]
    fn rows_are_checked_against_each_other() {
        let niks = [
            line("3303052706840001", 10.0, 5.0),
            line("33030527068400", 30.0, 5.0),
        ];
        let dobs = [line("27-06-1984", 10.0, 5.0)];
        let rows = build_rows(&niks, &dobs, &[Some(0), None]).unwrap();
        assert_eq!(rows[0].row, 1);
        assert!(rows[0].nik_valid && rows[0].tanggal_lahir_valid && rows[0].consistent);
        assert_eq!(rows[0].tanggal_lahir.as_deref(), Some("27-06-1984"));
        assert_eq!(rows[0].tanggal_lahir_score, Some(0.5));
        assert!(!rows[1].nik_valid && !rows[1].tanggal_lahir_valid && !rows[1].consistent);
        assert_eq!(rows[1].tanggal_lahir, None);
        let wrong = build_rows(&niks[..1], &[line("28-06-1984", 10.0, 5.0)], &[Some(0)]).unwrap();
        assert!(wrong[0].tanggal_lahir_valid && !wrong[0].consistent);
    }

    #[test]
    fn stem_drops_the_folder_and_the_last_extension() {
        assert_eq!(stem("kk1.jpeg"), "kk1");
        assert_eq!(stem("a/b/kk.tar.gz"), "kk.tar");
        assert_eq!(stem(""), "img");
        assert_eq!(stem(".hidden"), ".hidden");
        assert_eq!(stem("noext"), "noext");
    }

    #[test]
    fn bytes_that_are_no_image_do_not_decode() {
        assert!(decode_image(b"not an image").is_none());
    }
}
