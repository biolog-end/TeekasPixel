//! The user's own drawing: strokes kept as shapes, so they can be undone and
//! fit a grid of any size.

use rayon::prelude::*;
use teekas_pixel_core::color::srgb8_to_oklab;
use teekas_pixel_core::Grid;

/// What a drawing used as picture A shows where nothing is painted.
pub const PAPER: [u8; 3] = [255, 255, 255];

/// How much more a painted slot's colour matters than an unpainted one's.
const PAINT_WEIGHT: f32 = 120.0;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Brush {
    /// `None` erases.
    pub color: Option<[u8; 3]>,
    /// Share of the picture's long side.
    pub radius: f32,
}

#[derive(Clone, Debug, PartialEq)]
enum Op {
    /// Points in shares of the picture's width and height.
    Stroke { brush: Brush, points: Vec<[f32; 2]> },
    Fill([u8; 3]),
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Drawing {
    ops: Vec<Op>,
}

impl Drawing {
    pub fn is_empty(&self) -> bool {
        self.ops.is_empty()
    }

    pub fn begin(&mut self, brush: Brush, at: [f32; 2]) {
        self.ops.push(Op::Stroke { brush, points: vec![at] });
    }

    /// Continues the stroke `begin` started.
    pub fn extend(&mut self, at: [f32; 2]) {
        if let Some(Op::Stroke { points, .. }) = self.ops.last_mut() {
            if points.last() != Some(&at) {
                points.push(at);
            }
        }
    }

    /// Covers everything painted so far.
    pub fn fill(&mut self, color: [u8; 3]) {
        self.ops.push(Op::Fill(color));
    }

    pub fn undo(&mut self) {
        self.ops.pop();
    }

    pub fn clear(&mut self) {
        self.ops.clear();
    }

    pub fn render(&self, w: u32, h: u32) -> Canvas {
        let mut canvas = Canvas {
            w,
            h,
            px: vec![None; w as usize * h as usize],
        };
        for op in &self.ops {
            match op {
                Op::Fill(c) => canvas.px.fill(Some(*c)),
                Op::Stroke { brush, points } => {
                    canvas.segment(*brush, points[0], points[0]);
                    for p in points.windows(2) {
                        canvas.segment(*brush, p[0], p[1]);
                    }
                }
            }
        }
        canvas
    }
}

/// A drawing at a fixed resolution; `None` where nothing is painted.
pub struct Canvas {
    w: u32,
    h: u32,
    px: Vec<Option<[u8; 3]>>,
}

impl Canvas {
    pub fn width(&self) -> u32 {
        self.w
    }

    pub fn height(&self) -> u32 {
        self.h
    }

    /// Paints a round-ended line and returns the pixels under it.
    pub fn segment(&mut self, brush: Brush, from: [f32; 2], to: [f32; 2]) -> Vec<usize> {
        let (w, h) = (self.w as f32, self.h as f32);
        let (a, b) = ([from[0] * w, from[1] * h], [to[0] * w, to[1] * h]);
        // Half a pixel's diagonal: the thinnest line that has no gaps.
        let r = (brush.radius * w.max(h)).max(0.71);
        let range = |p: f32, q: f32, side: u32| {
            let lo = (p.min(q) - r).floor().clamp(0.0, side as f32) as u32;
            let hi = (p.max(q) + r).ceil().clamp(0.0, side as f32) as u32;
            lo..hi
        };
        let d = [b[0] - a[0], b[1] - a[1]];
        let len2 = d[0] * d[0] + d[1] * d[1];
        let mut covered = Vec::new();
        for y in range(a[1], b[1], self.h) {
            for x in range(a[0], b[0], self.w) {
                let p = [x as f32 + 0.5 - a[0], y as f32 + 0.5 - a[1]];
                let t = if len2 > 0.0 {
                    ((p[0] * d[0] + p[1] * d[1]) / len2).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                let (dx, dy) = (p[0] - t * d[0], p[1] - t * d[1]);
                if dx * dx + dy * dy <= r * r {
                    let i = (y * self.w + x) as usize;
                    self.px[i] = brush.color;
                    covered.push(i);
                }
            }
        }
        covered
    }

    pub fn on_paper(&self) -> Vec<[u8; 3]> {
        self.px.iter().map(|p| p.unwrap_or(PAPER)).collect()
    }

    /// The target "picture A with this painted over it": looks and weights per
    /// slot. Unpainted zones ask for what A has there, so A stays put and only
    /// makes room for the paint. The canvas has `zones` pixels per slot side.
    pub fn over(&self, grid: Grid, zones: u32, source_looks: &[f32]) -> (Vec<f32>, Vec<f32>) {
        let z = zones as usize;
        assert_eq!(self.px.len(), grid.len() * z * z);
        let scale = 1.0 / zones as f32;
        let mut looks = source_looks.to_vec();
        let weight = looks
            .par_chunks_exact_mut(z * z * 3)
            .enumerate()
            .map(|(slot, look)| {
                let (sx, sy) = (slot % grid.width as usize, slot / grid.width as usize);
                let mut painted = 0;
                for (i, zone) in look.chunks_exact_mut(3).enumerate() {
                    let (x, y) = (sx * z + i % z, sy * z + i / z);
                    if let Some(c) = self.px[y * self.w as usize + x] {
                        zone.copy_from_slice(&srgb8_to_oklab(c).map(|v| v * scale));
                        painted += 1;
                    }
                }
                1.0 + (PAINT_WEIGHT - 1.0) * painted as f32 / (z * z) as f32
            })
            .collect();
        (looks, weight)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const RED: Brush = Brush {
        color: Some([255, 0, 0]),
        radius: 0.05,
    };

    #[test]
    fn strokes_undo_and_erase() {
        let mut d = Drawing::default();
        d.begin(RED, [0.1, 0.5]);
        d.extend([0.9, 0.5]);
        let line = d.render(40, 20).px;
        let at = |px: &[Option<[u8; 3]>], x: usize, y: usize| px[y * 40 + x];
        assert_eq!(at(&line, 20, 10), Some([255, 0, 0]));
        assert_eq!(at(&line, 20, 2), None);

        d.begin(Brush { color: None, ..RED }, [0.5, 0.5]);
        let erased = d.render(40, 20).px;
        assert_eq!(at(&erased, 20, 10), None);
        assert_eq!(at(&erased, 8, 10), Some([255, 0, 0]));

        d.undo();
        assert_eq!(d.render(40, 20).px, line);
        d.fill([1, 2, 3]);
        assert!(d.render(40, 20).px.iter().all(|p| *p == Some([1, 2, 3])));
        d.clear();
        assert!(d.is_empty() && d.render(40, 20).px.iter().all(Option::is_none));
    }

    #[test]
    fn thinnest_line_has_no_gaps() {
        let mut d = Drawing::default();
        d.begin(Brush { radius: 0.0, ..RED }, [0.03, 0.07]);
        d.extend([0.97, 0.81]);
        let px = d.render(50, 50).px;
        for x in 2..48 {
            assert!((0..50).any(|y| px[y * 50 + x].is_some()), "gap at column {x}");
        }
    }

    #[test]
    fn unpainted_zones_keep_the_source() {
        let grid = Grid::new(2, 1);
        let source: Vec<f32> = (0..24).map(|i| i as f32).collect();
        // 4×2 zones; only the top-left one is painted.
        let mut canvas = Drawing::default().render(4, 2);
        canvas.px[0] = Some([255, 255, 255]);
        let (looks, weight) = canvas.over(grid, 2, &source);
        assert!((looks[0] - 0.5).abs() < 1e-3);
        assert_eq!(looks[3..], source[3..]);
        assert_eq!(weight, [1.0 + (PAINT_WEIGHT - 1.0) / 4.0, 1.0]);
    }
}
