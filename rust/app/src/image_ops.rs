//! The image operations the original takes from OpenCV and NumPy, on an 8-bit RGB image:
//! crop, `cv2.resize` (linear and cubic), a cubic warp of a quadrilateral, `np.rot90`.
//!
//! The resizes follow OpenCV's sampling (pixel centers at half coordinates, no smoothing
//! when shrinking, edges repeated, cubic with a = -0.75), not the `image` crate's filters,
//! because the models were tuned on OpenCV's output.

/// An RGB image, rows top to bottom, three bytes a pixel.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Rgb {
    pub w: usize,
    pub h: usize,
    pub data: Vec<u8>,
}

/// OpenCV's cubic coefficient.
const CUBIC_A: f32 = -0.75;

/// The four cubic weights for the pixels at offsets -1, 0, 1, 2 around a sample that lies
/// `t` past the second one.
fn cubic_weights(t: f32) -> [f32; 4] {
    let a = CUBIC_A;
    let w0 = ((a * (t + 1.0) - 5.0 * a) * (t + 1.0) + 8.0 * a) * (t + 1.0) - 4.0 * a;
    let w1 = ((a + 2.0) * t - (a + 3.0)) * t * t + 1.0;
    let s = 1.0 - t;
    let w2 = ((a + 2.0) * s - (a + 3.0)) * s * s + 1.0;
    [w0, w1, w2, 1.0 - w0 - w1 - w2]
}

fn to_byte(v: f32) -> u8 {
    // The value is clamped to the byte range first, so the cast cannot truncate.
    v.round().clamp(0.0, 255.0) as u8
}

/// Rounds half to even, as Python's `round` and OpenCV's `cvRound` do.
pub fn round_half_even(v: f64) -> f64 {
    let r = v.round();
    if (v - v.trunc()).abs() == 0.5 && r % 2.0 != 0.0 {
        r - v.signum()
    } else {
        r
    }
}

impl Rgb {
    pub fn new(w: usize, h: usize, fill: u8) -> Self {
        Self {
            w,
            h,
            data: vec![fill; w * h * 3],
        }
    }

    pub fn from_raw(w: usize, h: usize, data: Vec<u8>) -> Option<Self> {
        (data.len() == w * h * 3).then_some(Self { w, h, data })
    }

    /// The pixel at `(x, y)`, with coordinates outside the image moved to its edge.
    fn at(&self, x: isize, y: isize) -> [u8; 3] {
        let x = x.clamp(0, self.w as isize - 1) as usize;
        let y = y.clamp(0, self.h as isize - 1) as usize;
        let i = (y * self.w + x) * 3;
        [self.data[i], self.data[i + 1], self.data[i + 2]]
    }

    pub fn pixel(&self, x: usize, y: usize) -> [u8; 3] {
        self.at(x as isize, y as isize)
    }

    pub fn set(&mut self, x: usize, y: usize, px: [u8; 3]) {
        if x < self.w && y < self.h {
            let i = (y * self.w + x) * 3;
            self.data[i..i + 3].copy_from_slice(&px);
        }
    }

    /// `img[y1:y2, x1:x2]` for bounds already inside the image.
    pub fn crop(&self, x1: usize, y1: usize, x2: usize, y2: usize) -> Self {
        let (x2, y2) = (x2.min(self.w), y2.min(self.h));
        let (x1, y1) = (x1.min(x2), y1.min(y2));
        let mut out = Self::new(x2 - x1, y2 - y1, 0);
        for y in y1..y2 {
            let src = &self.data[(y * self.w + x1) * 3..(y * self.w + x2) * 3];
            let row = (y - y1) * out.w * 3;
            out.data[row..row + src.len()].copy_from_slice(src);
        }
        out
    }

    /// Copies `other` into this image with its top-left corner at `(left, top)`.
    pub fn paste(&mut self, other: &Self, left: usize, top: usize) {
        for y in 0..other.h.min(self.h.saturating_sub(top)) {
            let n = other.w.min(self.w.saturating_sub(left)) * 3;
            let src = y * other.w * 3;
            let dst = ((y + top) * self.w + left) * 3;
            self.data[dst..dst + n].copy_from_slice(&other.data[src..src + n]);
        }
    }

    /// One sample at the real position `(sx, sy)`, linear between the four pixels around it.
    fn sample_linear(&self, sx: f32, sy: f32) -> [u8; 3] {
        let (x0, y0) = (sx.floor(), sy.floor());
        let (fx, fy) = (sx - x0, sy - y0);
        let (x0, y0) = (x0 as isize, y0 as isize);
        let (a, b) = (self.at(x0, y0), self.at(x0 + 1, y0));
        let (c, d) = (self.at(x0, y0 + 1), self.at(x0 + 1, y0 + 1));
        std::array::from_fn(|k| {
            let top = f32::from(a[k]) * (1.0 - fx) + f32::from(b[k]) * fx;
            let bottom = f32::from(c[k]) * (1.0 - fx) + f32::from(d[k]) * fx;
            to_byte(top * (1.0 - fy) + bottom * fy)
        })
    }

    /// One sample at the real position `(sx, sy)`, cubic over the sixteen pixels around it.
    fn sample_cubic(&self, sx: f32, sy: f32) -> [u8; 3] {
        let (x0, y0) = (sx.floor(), sy.floor());
        let (wx, wy) = (cubic_weights(sx - x0), cubic_weights(sy - y0));
        let (x0, y0) = (x0 as isize, y0 as isize);
        let mut acc = [0f32; 3];
        for (j, wyj) in wy.iter().enumerate() {
            for (i, wxi) in wx.iter().enumerate() {
                let px = self.at(x0 + i as isize - 1, y0 + j as isize - 1);
                for k in 0..3 {
                    acc[k] += f32::from(px[k]) * wxi * wyj;
                }
            }
        }
        acc.map(to_byte)
    }

    fn resize_with(&self, w: usize, h: usize, sample: impl Fn(&Self, f32, f32) -> [u8; 3]) -> Self {
        let mut out = Self::new(w, h, 0);
        if w == 0 || h == 0 || self.w == 0 || self.h == 0 {
            return out;
        }
        let (scale_x, scale_y) = (self.w as f32 / w as f32, self.h as f32 / h as f32);
        for y in 0..h {
            let sy = (y as f32 + 0.5) * scale_y - 0.5;
            for x in 0..w {
                let sx = (x as f32 + 0.5) * scale_x - 0.5;
                out.set(x, y, sample(self, sx, sy));
            }
        }
        out
    }

    /// `cv2.resize(img, (w, h))` with the default `INTER_LINEAR`.
    pub fn resize_linear(&self, w: usize, h: usize) -> Self {
        self.resize_with(w, h, Self::sample_linear)
    }

    /// `cv2.resize(img, (w, h), interpolation=cv2.INTER_CUBIC)`.
    pub fn resize_cubic(&self, w: usize, h: usize) -> Self {
        self.resize_with(w, h, Self::sample_cubic)
    }

    /// The quadrilateral `quad` (top-left, top-right, bottom-right, bottom-left) straightened
    /// into a `w` by `h` image, cubic, with the image's edge repeated outside it. For the
    /// near-rectangles text detection returns this is `cv2.warpPerspective`.
    pub fn warp_quad(&self, quad: [[f32; 2]; 4], w: usize, h: usize) -> Self {
        let mut out = Self::new(w, h, 0);
        let [p0, p1, p2, p3] = quad;
        for y in 0..h {
            let v = y as f32 / h as f32;
            for x in 0..w {
                let u = x as f32 / w as f32;
                let along = |k: usize| {
                    let top = p0[k] + (p1[k] - p0[k]) * u;
                    let bottom = p3[k] + (p2[k] - p3[k]) * u;
                    top + (bottom - top) * v
                };
                out.set(x, y, self.sample_cubic(along(0), along(1)));
            }
        }
        out
    }

    /// `np.rot90(img)`: a quarter turn counterclockwise.
    pub fn rot90(&self) -> Self {
        let mut out = Self::new(self.h, self.w, 0);
        for y in 0..self.h {
            for x in 0..self.w {
                out.set(y, self.w - 1 - x, self.pixel(x, y));
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn gradient(w: usize, h: usize) -> Rgb {
        let mut img = Rgb::new(w, h, 0);
        for y in 0..h {
            for x in 0..w {
                img.set(x, y, [(x * 10) as u8, (y * 10) as u8, 7]);
            }
        }
        img
    }

    #[test]
    fn same_size_resize_is_identity() {
        let img = gradient(6, 5);
        assert_eq!(img.resize_linear(6, 5), img);
        assert_eq!(img.resize_cubic(6, 5), img);
    }

    #[test]
    fn linear_doubling_matches_opencv() {
        // cv2.resize(np.array([[0, 100]], np.uint8), (4, 1)) is [[0, 25, 75, 100]].
        let mut img = Rgb::new(2, 1, 0);
        img.set(1, 0, [100, 100, 100]);
        let row: Vec<u8> = img
            .resize_linear(4, 1)
            .data
            .chunks(3)
            .map(|p| p[0])
            .collect();
        assert_eq!(row, [0, 25, 75, 100]);
    }

    #[test]
    fn cubic_weights_sum_to_one() {
        for t in [0.0, 0.25, 0.5, 0.9] {
            let w = cubic_weights(t);
            assert!((w.iter().sum::<f32>() - 1.0).abs() < 1e-6);
        }
        assert_eq!(cubic_weights(0.0), [0.0, 1.0, 0.0, 0.0]);
    }

    #[test]
    fn crop_paste_and_rot90() {
        let img = gradient(4, 3);
        let part = img.crop(1, 1, 3, 3);
        assert_eq!((part.w, part.h), (2, 2));
        assert_eq!(part.pixel(0, 0), img.pixel(1, 1));
        let mut canvas = Rgb::new(4, 3, 114);
        canvas.paste(&part, 2, 1);
        assert_eq!(canvas.pixel(3, 2), img.pixel(2, 2));
        assert_eq!(canvas.pixel(0, 0), [114; 3]);
        let turned = img.rot90();
        assert_eq!((turned.w, turned.h), (3, 4));
        assert_eq!(turned.pixel(0, 3), img.pixel(0, 0));
        assert_eq!(turned.pixel(0, 0), img.pixel(3, 0));
    }

    #[test]
    fn warp_of_an_upright_rectangle_is_a_crop() {
        let img = gradient(8, 8);
        let quad = [[2.0, 1.0], [6.0, 1.0], [6.0, 4.0], [2.0, 4.0]];
        assert_eq!(img.warp_quad(quad, 4, 3), img.crop(2, 1, 6, 4));
    }

    #[test]
    fn rounding_is_half_to_even() {
        assert_eq!(round_half_even(0.5), 0.0);
        assert_eq!(round_half_even(1.5), 2.0);
        assert_eq!(round_half_even(2.5), 2.0);
        assert_eq!(round_half_even(-0.5), 0.0);
        assert_eq!(round_half_even(2.4), 2.0);
    }
}
