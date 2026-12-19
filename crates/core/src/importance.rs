use rayon::prelude::*;

use crate::cost::Grid;

/// Floor and ceiling of the contrast-based weight, relative to the mean (1.0).
const MIN_WEIGHT: f32 = 0.15;
const MAX_WEIGHT: f32 = 4.0;

/// Colour weight per slot from local contrast. Edges and detail get up to a
/// few times the average weight, flat areas (usually background) much less,
/// so background pixels settle for "close enough" and stay put.
///
/// `strength` blends from uniform weights (0) to the full contrast map (1).
pub fn contrast_weights(grid: Grid, lab: &[[f32; 3]], strength: f32) -> Vec<f32> {
    let n = grid.len();
    assert_eq!(lab.len(), n);
    let strength = strength.clamp(0.0, 1.0);
    if strength == 0.0 {
        return vec![1.0; n];
    }
    let (w, h) = (grid.width as usize, grid.height as usize);
    let at = |x: usize, y: usize| lab[y * w + x];
    let diff = |a: [f32; 3], b: [f32; 3]| ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt();

    let mut edge = vec![0.0f32; n];
    edge.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        for (x, e) in row.iter_mut().enumerate() {
            let gx = diff(at((x + 1).min(w - 1), y), at(x.saturating_sub(1), y));
            let gy = diff(at(x, (y + 1).min(h - 1)), at(x, y.saturating_sub(1)));
            *e = gx.max(gy);
        }
    });

    // Spread detail to its surroundings: the pixels that build an edge come
    // from around it, not only from the edge line itself.
    let radius = (w.max(h) / 48).max(1);
    let blurred = blur_cols(&blur_rows(&edge, w, radius), w, h, radius);

    let mean = blurred.par_iter().sum::<f32>() / n as f32;
    if mean <= 1e-6 {
        return vec![1.0; n];
    }
    blurred
        .par_iter()
        .map(|&e| {
            let imp = (e / mean).clamp(MIN_WEIGHT, MAX_WEIGHT);
            1.0 + strength * (imp - 1.0)
        })
        .collect()
}

/// Box blur of radius `r` along each row.
fn blur_rows(src: &[f32], w: usize, r: usize) -> Vec<f32> {
    let mut out = vec![0.0; src.len()];
    out.par_chunks_mut(w).zip(src.par_chunks(w)).for_each(|(o, s)| {
        let mut sum = 0.0;
        let mut count = 0.0;
        for &v in &s[..=r.min(w - 1)] {
            sum += v;
            count += 1.0;
        }
        for i in 0..w {
            o[i] = sum / count;
            if i + r + 1 < w {
                sum += s[i + r + 1];
                count += 1.0;
            }
            if i >= r {
                sum -= s[i - r];
                count -= 1.0;
            }
        }
    });
    out
}

/// Box blur of radius `r` along each column. Columns are processed in
/// strips so every task walks rows sequentially, then stitched back.
fn blur_cols(src: &[f32], w: usize, h: usize, r: usize) -> Vec<f32> {
    const STRIP: usize = 64;
    let strips: Vec<Vec<f32>> = (0..w.div_ceil(STRIP))
        .into_par_iter()
        .map(|b| {
            let x0 = b * STRIP;
            let sw = STRIP.min(w - x0);
            let row = |y: usize| &src[y * w + x0..y * w + x0 + sw];
            let mut sum = vec![0.0f32; sw];
            let mut count = 0.0f32;
            for y in 0..=r.min(h - 1) {
                sum.iter_mut().zip(row(y)).for_each(|(s, v)| *s += v);
                count += 1.0;
            }
            let mut out = vec![0.0f32; sw * h];
            for y in 0..h {
                out[y * sw..(y + 1) * sw].iter_mut().zip(&sum).for_each(|(o, s)| *o = s / count);
                if y + r + 1 < h {
                    sum.iter_mut().zip(row(y + r + 1)).for_each(|(s, v)| *s += v);
                    count += 1.0;
                }
                if y >= r {
                    sum.iter_mut().zip(row(y - r)).for_each(|(s, v)| *s -= v);
                    count -= 1.0;
                }
            }
            out
        })
        .collect();
    let mut out = vec![0.0; src.len()];
    out.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        for (b, strip) in strips.iter().enumerate() {
            let x0 = b * STRIP;
            let sw = STRIP.min(w - x0);
            row[x0..x0 + sw].copy_from_slice(&strip[y * sw..(y + 1) * sw]);
        }
    });
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn edges_outweigh_flat_areas() {
        let grid = Grid::new(64, 64);
        // Left half black, right half white: one vertical edge in the middle.
        let lab: Vec<[f32; 3]> = (0..grid.len()).map(|i| if i % 64 < 32 { [0.0; 3] } else { [1.0, 0.0, 0.0] }).collect();
        let wts = contrast_weights(grid, &lab, 1.0);
        let edge = wts[20 * 64 + 32];
        let flat = wts[20 * 64 + 2];
        assert!(edge > 2.0 && flat < 0.5, "edge {edge}, flat {flat}");
        assert_eq!(contrast_weights(grid, &lab, 0.0), vec![1.0; grid.len()]);
    }

    #[test]
    fn blurs_match_a_plain_window_mean() {
        let (w, h) = (150, 37);
        let src: Vec<f32> = (0..w * h).map(|i| ((i * 7919) % 101) as f32 / 100.0).collect();
        for r in [1, 3, 40] {
            let rows = blur_rows(&src, w, r);
            let cols = blur_cols(&src, w, h, r);
            for y in 0..h {
                for x in 0..w {
                    let (x0, x1) = (x.saturating_sub(r), (x + r).min(w - 1));
                    let (y0, y1) = (y.saturating_sub(r), (y + r).min(h - 1));
                    let row_mean = (x0..=x1).map(|i| src[y * w + i]).sum::<f32>() / (x1 - x0 + 1) as f32;
                    let col_mean = (y0..=y1).map(|j| src[j * w + x]).sum::<f32>() / (y1 - y0 + 1) as f32;
                    assert!((rows[y * w + x] - row_mean).abs() < 1e-4, "row r={r} ({x},{y})");
                    assert!((cols[y * w + x] - col_mean).abs() < 1e-4, "col r={r} ({x},{y})");
                }
            }
        }
    }
}
