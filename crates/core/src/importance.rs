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
    for y in 0..h {
        for x in 0..w {
            let gx = diff(at((x + 1).min(w - 1), y), at(x.saturating_sub(1), y));
            let gy = diff(at(x, (y + 1).min(h - 1)), at(x, y.saturating_sub(1)));
            edge[y * w + x] = gx.max(gy);
        }
    }

    // Spread detail to its surroundings: the pixels that build an edge come
    // from around it, not only from the edge line itself.
    let radius = (w.max(h) / 48).max(1);
    let blurred = box_blur(&box_blur(&edge, w, h, radius, true), w, h, radius, false);

    let mean = blurred.iter().sum::<f32>() / n as f32;
    if mean <= 1e-6 {
        return vec![1.0; n];
    }
    blurred
        .iter()
        .map(|&e| {
            let imp = (e / mean).clamp(MIN_WEIGHT, MAX_WEIGHT);
            1.0 + strength * (imp - 1.0)
        })
        .collect()
}

fn box_blur(src: &[f32], w: usize, h: usize, r: usize, horizontal: bool) -> Vec<f32> {
    let mut out = vec![0.0; src.len()];
    let (outer, inner) = if horizontal { (h, w) } else { (w, h) };
    let idx = |o: usize, i: usize| if horizontal { o * w + i } else { i * w + o };
    for o in 0..outer {
        let mut sum = 0.0;
        let mut count = 0.0;
        for i in 0..=r.min(inner - 1) {
            sum += src[idx(o, i)];
            count += 1.0;
        }
        for i in 0..inner {
            out[idx(o, i)] = sum / count;
            if i + r + 1 < inner {
                sum += src[idx(o, i + r + 1)];
                count += 1.0;
            }
            if i >= r {
                sum -= src[idx(o, i - r)];
                count -= 1.0;
            }
        }
    }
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
}
