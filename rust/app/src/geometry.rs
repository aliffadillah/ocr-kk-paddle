//! The geometry PaddleOCR's text detection takes from OpenCV and pyclipper: the smallest
//! rotated rectangle around a blob, its corners in reading order, and the rectangle grown
//! outwards.

pub type Point = [f32; 2];
/// Top-left, top-right, bottom-right, bottom-left.
pub type Quad = [Point; 4];

fn cross(o: Point, a: Point, b: Point) -> f32 {
    (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
}

fn distance(a: Point, b: Point) -> f32 {
    (a[0] - b[0]).hypot(a[1] - b[1])
}

/// The convex hull of the points, counterclockwise, without collinear points.
pub fn convex_hull(points: &[Point]) -> Vec<Point> {
    let mut sorted = points.to_vec();
    sorted.sort_by(|a, b| a[0].total_cmp(&b[0]).then(a[1].total_cmp(&b[1])));
    sorted.dedup();
    if sorted.len() < 3 {
        return sorted;
    }
    let mut hull: Vec<Point> = Vec::with_capacity(sorted.len() * 2);
    for pass in 0..2 {
        let floor = hull.len() + 1;
        let walk: Box<dyn Iterator<Item = &Point>> = if pass == 0 {
            Box::new(sorted.iter())
        } else {
            Box::new(sorted.iter().rev())
        };
        for &p in walk {
            while hull.len() > floor && cross(hull[hull.len() - 2], hull[hull.len() - 1], p) <= 0.0
            {
                hull.pop();
            }
            hull.push(p);
        }
        hull.pop();
    }
    hull
}

/// `cv2.minAreaRect` followed by PaddleOCR's `get_mini_boxes`: the smallest rectangle
/// around the points with its corners in reading order, and the length of its short side.
/// `None` when the points do not span an area.
pub fn mini_box(points: &[Point]) -> Option<(Quad, f32)> {
    let hull = convex_hull(points);
    if hull.len() < 3 {
        return None;
    }
    let mut best: Option<(f32, Quad, f32)> = None;
    for i in 0..hull.len() {
        let (a, b) = (hull[i], hull[(i + 1) % hull.len()]);
        let len = distance(a, b);
        if len == 0.0 {
            continue;
        }
        let u = [(b[0] - a[0]) / len, (b[1] - a[1]) / len];
        let v = [-u[1], u[0]];
        let (mut u_min, mut u_max, mut v_min, mut v_max) = (f32::MAX, f32::MIN, f32::MAX, f32::MIN);
        for p in &hull {
            let (pu, pv) = (p[0] * u[0] + p[1] * u[1], p[0] * v[0] + p[1] * v[1]);
            (u_min, u_max) = (u_min.min(pu), u_max.max(pu));
            (v_min, v_max) = (v_min.min(pv), v_max.max(pv));
        }
        let (width, height) = (u_max - u_min, v_max - v_min);
        if best
            .as_ref()
            .is_none_or(|(area, ..)| width * height < *area)
        {
            let corner = |pu: f32, pv: f32| [pu * u[0] + pv * v[0], pu * u[1] + pv * v[1]];
            let quad = [
                corner(u_min, v_min),
                corner(u_max, v_min),
                corner(u_max, v_max),
                corner(u_min, v_max),
            ];
            best = Some((width * height, quad, width.min(height)));
        }
    }
    best.map(|(_, quad, short)| (reading_order(quad), short))
}

/// The corners as `get_mini_boxes` orders them: the two leftmost are top-left and
/// bottom-left, the two rightmost top-right and bottom-right.
pub fn reading_order(mut quad: Quad) -> Quad {
    quad.sort_by(|a, b| a[0].total_cmp(&b[0]));
    let (top_left, bottom_left) = if quad[1][1] > quad[0][1] {
        (0, 1)
    } else {
        (1, 0)
    };
    let (top_right, bottom_right) = if quad[3][1] > quad[2][1] {
        (2, 3)
    } else {
        (3, 2)
    };
    [
        quad[top_left],
        quad[top_right],
        quad[bottom_right],
        quad[bottom_left],
    ]
}

/// PaddleOCR's `unclip`, then `get_mini_boxes` again: the box grown by
/// `area * ratio / perimeter` on every side, and the length of its short side.
///
/// pyclipper cuts the corners to whole pixels before it offsets them, and rounds the
/// offset polygon to whole pixels; the rectangle around that polygon (round joins) is the
/// box with each side moved out by the distance. For an upright box, which is what a line
/// of text gives, the result is exact: `round(side ± distance)`.
pub fn unclip(quad: Quad, ratio: f32) -> (Quad, f32) {
    let (width, height) = (distance(quad[0], quad[1]), distance(quad[0], quad[3]));
    let perimeter = 2.0 * (width + height);
    if perimeter == 0.0 || width == 0.0 || height == 0.0 {
        return (quad, 0.0);
    }
    let d = f64::from(width) * f64::from(height) * f64::from(ratio) / f64::from(perimeter);
    let [tl, tr, br, bl] = quad.map(|p| [p[0].trunc(), p[1].trunc()]);
    if tl[1] == tr[1] && tr[0] == br[0] && br[1] == bl[1] && bl[0] == tl[0] {
        let out = |v: f32, sign: f64| (f64::from(v) + sign * d).round() as f32;
        let (x1, y1, x2, y2) = (
            out(tl[0], -1.0),
            out(tl[1], -1.0),
            out(br[0], 1.0),
            out(br[1], 1.0),
        );
        return (
            [[x1, y1], [x2, y1], [x2, y2], [x1, y2]],
            (x2 - x1).min(y2 - y1),
        );
    }
    let (width, height) = (distance(tl, tr), distance(tl, bl));
    if width == 0.0 || height == 0.0 {
        return (quad, 0.0);
    }
    let d = d as f32;
    let u = [(tr[0] - tl[0]) / width, (tr[1] - tl[1]) / width];
    let v = [(bl[0] - tl[0]) / height, (bl[1] - tl[1]) / height];
    let moved = |p: Point, su: f32, sv: f32| {
        [
            p[0] + d * (su * u[0] + sv * v[0]),
            p[1] + d * (su * u[1] + sv * v[1]),
        ]
    };
    let grown = [
        moved(tl, -1.0, -1.0),
        moved(tr, 1.0, -1.0),
        moved(br, 1.0, 1.0),
        moved(bl, -1.0, 1.0),
    ];
    (reading_order(grown), width.min(height) + 2.0 * d)
}

/// Whether `p` is inside the convex quadrilateral or on its edge.
pub fn in_quad(quad: &Quad, p: Point) -> bool {
    let (mut positive, mut negative) = (false, false);
    for i in 0..4 {
        let side = cross(quad[i], quad[(i + 1) % 4], p);
        positive |= side > 0.0;
        negative |= side < 0.0;
    }
    !(positive && negative)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn block(x0: i32, y0: i32, x1: i32, y1: i32) -> Vec<Point> {
        let mut points = Vec::new();
        for y in y0..=y1 {
            for x in x0..=x1 {
                points.push([x as f32, y as f32]);
            }
        }
        points
    }

    #[test]
    fn hull_of_a_block_is_its_four_corners() {
        assert_eq!(convex_hull(&block(2, 3, 9, 6)).len(), 4);
        assert_eq!(convex_hull(&[[1.0, 1.0], [1.0, 1.0]]).len(), 1);
    }

    #[test]
    fn mini_box_of_a_block_is_in_reading_order() {
        let (quad, short) = mini_box(&block(2, 3, 9, 6)).unwrap();
        assert_eq!(quad, [[2.0, 3.0], [9.0, 3.0], [9.0, 6.0], [2.0, 6.0]]);
        assert_eq!(short, 3.0);
        assert!(mini_box(&block(0, 0, 5, 0)).is_none());
    }

    #[test]
    fn mini_box_follows_a_tilted_blob() {
        let diamond = [[5.0, 0.0], [10.0, 5.0], [5.0, 10.0], [0.0, 5.0]];
        let (_, short) = mini_box(&diamond).unwrap();
        assert!((short - 50f32.sqrt()).abs() < 1e-3);
    }

    #[test]
    fn unclip_moves_every_side_out() {
        let quad = [[10.0, 10.0], [30.0, 10.0], [30.0, 20.0], [10.0, 20.0]];
        // area 200, perimeter 60, ratio 1.5: 5 pixels a side.
        let (grown, short) = unclip(quad, 1.5);
        assert_eq!(grown, [[5.0, 5.0], [35.0, 5.0], [35.0, 25.0], [5.0, 25.0]]);
        assert_eq!(short, 20.0);
        // As pyclipper gives it: distance 18.52 around (60, 500)-(553, 526).
        let line = [[60.0, 500.0], [553.0, 500.0], [553.0, 526.0], [60.0, 526.0]];
        let (grown, short) = unclip(line, 1.5);
        assert_eq!(
            grown,
            [[41.0, 481.0], [572.0, 481.0], [572.0, 545.0], [41.0, 545.0]]
        );
        assert_eq!(short, 64.0);
        // A tilted box still grows by the distance on every side.
        let tilted = [[10.5, 10.2], [30.5, 12.2], [29.5, 22.2], [9.5, 20.2]];
        assert!(unclip(tilted, 1.5).1 > 15.0);
    }

    #[test]
    fn quad_contains_its_edge() {
        let quad = [[0.0, 0.0], [4.0, 0.0], [4.0, 2.0], [0.0, 2.0]];
        assert!(in_quad(&quad, [2.0, 1.0]));
        assert!(in_quad(&quad, [4.0, 2.0]));
        assert!(!in_quad(&quad, [4.5, 1.0]));
    }
}
