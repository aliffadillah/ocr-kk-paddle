//! `draw_label` of `server.py`: a box with a filled tag holding the row's value.
//!
//! The original draws with OpenCV's Hershey font. Here the tag uses a small built-in
//! bitmap font for the characters a label holds (digits, `.`, `-`, space); annotated
//! images are for people to look at and are not compared pixel by pixel (ADR-004).

use crate::image_ops::Rgb;

/// Glyphs are 5 by 7 dots, drawn at this many pixels a dot, in a cell one dot wider.
const DOT: usize = 2;
const GLYPH_W: usize = 5;
const GLYPH_H: usize = 7;
const CELL_W: usize = (GLYPH_W + 1) * DOT;
const TEXT_H: usize = GLYPH_H * DOT;
const WHITE: [u8; 3] = [255, 255, 255];

/// The rows of a glyph, top to bottom, the leftmost dot in bit 4.
fn glyph(c: char) -> [u8; GLYPH_H] {
    match c {
        '0' => [0x0e, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0e],
        '1' => [0x04, 0x0c, 0x04, 0x04, 0x04, 0x04, 0x0e],
        '2' => [0x0e, 0x11, 0x01, 0x02, 0x04, 0x08, 0x1f],
        '3' => [0x1f, 0x02, 0x04, 0x02, 0x01, 0x11, 0x0e],
        '4' => [0x02, 0x06, 0x0a, 0x12, 0x1f, 0x02, 0x02],
        '5' => [0x1f, 0x10, 0x1e, 0x01, 0x01, 0x11, 0x0e],
        '6' => [0x06, 0x08, 0x10, 0x1e, 0x11, 0x11, 0x0e],
        '7' => [0x1f, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08],
        '8' => [0x0e, 0x11, 0x11, 0x0e, 0x11, 0x11, 0x0e],
        '9' => [0x0e, 0x11, 0x11, 0x0f, 0x01, 0x02, 0x0c],
        '.' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x0c, 0x0c],
        '-' => [0x00, 0x00, 0x00, 0x1f, 0x00, 0x00, 0x00],
        ' ' => [0x00; GLYPH_H],
        // Anything else (a digit of another script): a hollow box.
        _ => [0x1f, 0x11, 0x11, 0x11, 0x11, 0x11, 0x1f],
    }
}

fn fill(img: &mut Rgb, x1: i64, y1: i64, x2: i64, y2: i64, color: [u8; 3]) {
    for y in y1.max(0)..=y2.min(img.h as i64 - 1) {
        for x in x1.max(0)..=x2.min(img.w as i64 - 1) {
            img.set(x as usize, y as usize, color);
        }
    }
}

/// A rectangle outline two pixels thick, as `cv2.rectangle(..., 2)`.
fn outline(img: &mut Rgb, x1: i64, y1: i64, x2: i64, y2: i64, color: [u8; 3]) {
    fill(img, x1 - 1, y1 - 1, x2, y1, color);
    fill(img, x1 - 1, y2 - 1, x2, y2, color);
    fill(img, x1 - 1, y1 - 1, x1, y2, color);
    fill(img, x2 - 1, y1 - 1, x2, y2, color);
}

/// Text with its bottom-left corner at `(x, baseline)`.
fn text(img: &mut Rgb, x: i64, baseline: i64, label: &str) {
    for (n, c) in label.chars().enumerate() {
        let left = x + (n * CELL_W) as i64;
        for (row, bits) in glyph(c).iter().enumerate() {
            for col in 0..GLYPH_W {
                if bits & (0x10 >> col) != 0 {
                    let px = left + (col * DOT) as i64;
                    let py = baseline - TEXT_H as i64 + (row * DOT) as i64;
                    fill(img, px, py, px + DOT as i64 - 1, py + DOT as i64 - 1, WHITE);
                }
            }
        }
    }
}

/// The box `(x1, y1, x2, y2)` outlined, with `label` on a filled tag above it, or below
/// it when there is no room above.
pub fn draw_label(img: &mut Rgb, bbox: [f32; 4], label: &str, color: [u8; 3]) {
    let [x1, y1, x2, y2] = bbox.map(|v| v as i64);
    outline(img, x1, y1, x2, y2, color);
    let (tw, th) = ((label.chars().count() * CELL_W) as i64, TEXT_H as i64);
    let ty = if y1 - th - 10 > 0 {
        y1 - 6
    } else {
        y2 + th + 6
    };
    fill(img, x1, ty - th - 4, x1 + tw + 6, ty + 4, color);
    text(img, x1 + 3, ty, label);
}

#[cfg(test)]
mod tests {
    use super::*;

    const GREEN: [u8; 3] = [0, 140, 0];

    #[test]
    fn tag_goes_above_the_box_when_there_is_room() {
        let mut img = Rgb::new(200, 100, 0);
        draw_label(&mut img, [20.0, 50.0, 120.0, 70.0], "1. 27-06-1984", GREEN);
        assert_eq!(img.pixel(20, 50), GREEN);
        assert_eq!(img.pixel(120, 70), GREEN);
        assert_eq!(img.pixel(70, 60), [0, 0, 0]);
        assert_eq!(img.pixel(21, 30), GREEN);
        assert!(img.data.chunks(3).any(|px| px == WHITE));
    }

    #[test]
    fn tag_goes_below_the_box_at_the_top_edge() {
        let mut img = Rgb::new(200, 100, 0);
        draw_label(&mut img, [20.0, 5.0, 120.0, 25.0], "1", GREEN);
        assert_eq!(img.pixel(21, 40), GREEN);
        assert_eq!(img.pixel(21, 2), [0, 0, 0]);
    }

    #[test]
    fn drawing_outside_the_image_is_clipped() {
        let mut img = Rgb::new(10, 10, 0);
        draw_label(&mut img, [-5.0, -5.0, 50.0, 50.0], "9", GREEN);
        assert_eq!(img.data.len(), 300);
    }
}
