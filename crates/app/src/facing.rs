//! Which way the mobs face where they stand. A heading is an angle in radians,
//! 0 for up the picture (north in the game), growing clockwise.

use std::f32::consts::{PI, TAU};

use rand::{rngs::SmallRng, Rng, SeedableRng};
use rayon::prelude::*;
use teekas_pixel_core::Grid;

use crate::tiles::{self, Tile};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Facing {
    Straight,
    Random,
    /// Along the contours of B, like brush strokes.
    Lines,
    /// Whichever way brings the mob's colours closest to its place in B.
    Colour,
}

/// Headings that are told apart when the colours of a turned mob matter.
pub const TURNS: usize = 16;
/// Turned mobs are compared at no more pixels than this, it is plenty for 4×4 zones.
const LOOK_PX: usize = 32;

/// Heading number `turn` of `TURNS`.
pub fn heading(turn: u8) -> f32 {
    turn as f32 * TAU / TURNS as f32
}

/// `p` turned clockwise by `angle`; y points down.
fn turn(p: [f32; 2], angle: f32) -> [f32; 2] {
    let (sin, cos) = angle.sin_cos();
    [p[0] * cos - p[1] * sin, p[0] * sin + p[1] * cos]
}

/// Value between the four samples around `x`, `y`; sample `i` sits at `i`.
fn between<const N: usize>(x: f32, y: f32, at: impl Fn(i32, i32) -> [f32; N]) -> [f32; N] {
    let (x0, y0) = (x.floor(), y.floor());
    let (fx, fy) = (x - x0, y - y0);
    let mut out = [0.0; N];
    for (dx, dy, share) in [(0, 0, (1.0 - fx) * (1.0 - fy)), (1, 0, fx * (1.0 - fy)), (0, 1, (1.0 - fx) * fy), (1, 1, fx * fy)] {
        if share > 1e-4 {
            let v = at(x0 as i32 + dx, y0 as i32 + dy);
            (0..N).for_each(|c| out[c] += v[c] * share);
        }
    }
    out
}

/// The look of a mob on the `bare` block for each of the `TURNS` headings.
pub fn turned_looks(mob: &Tile, bare: &Tile, zones: u32) -> Vec<Vec<f32>> {
    let level = mob.mips.iter().position(|m| m.len() <= LOOK_PX * LOOK_PX * 4).expect("mips go down to one pixel");
    let (rgba, floor) = (mob.mips[level].as_chunks::<4>().0, &bare.mips[level]);
    let px = rgba.len().isqrt() as i32;
    let half = (px - 1) as f32 / 2.0;
    let texel = |x: i32, y: i32| {
        let inside = (0..px).contains(&x) && (0..px).contains(&y);
        if inside { rgba[(y * px + x) as usize].map(f32::from) } else { [0.0; 4] }
    };
    let look = |t: usize| {
        let turned: Vec<u8> = (0..px * px)
            .flat_map(|i| {
                let from = turn([(i % px) as f32 - half, (i / px) as f32 - half], -heading(t as u8));
                between(from[0] + half, from[1] + half, texel).map(|v| v.round() as u8)
            })
            .collect();
        tiles::zone_look(&tiles::over(&turned, floor), px as u32, zones)
    };
    std::iter::once(mob.look.clone()).chain((1..TURNS).map(look)).collect()
}

/// The slot looks of B as seen by mobs that stand turned by `field`: matching
/// those with the look of a straight mob gives each part of it its true place.
pub fn turned_target(grid: Grid, zones: u32, looks: &[f32], field: &[f32]) -> Vec<f32> {
    let k = zones as i32;
    let (w, h) = (grid.width as i32 * k, grid.height as i32 * k);
    let zone = |x: i32, y: i32| {
        let (x, y) = (x.clamp(0, w - 1), y.clamp(0, h - 1));
        let slot = y / k * grid.width as i32 + x / k;
        let at = ((slot * k * k + y % k * k + x % k) * 3) as usize;
        [looks[at], looks[at + 1], looks[at + 2]]
    };
    let half = (k - 1) as f32 / 2.0;
    field
        .par_iter()
        .enumerate()
        .flat_map_iter(|(slot, &angle)| {
            let corner = [slot % grid.width as usize, slot / grid.width as usize].map(|v| v as f32 * k as f32);
            (0..k * k).flat_map(move |z| {
                let to = turn([(z % k) as f32 - half, (z / k) as f32 - half], angle);
                between(corner[0] + half + to[0], corner[1] + half + to[1], zone)
            })
        })
        .collect()
}

/// Mean over a Gaussian window that is cut off at the borders.
fn blur(grid: Grid, values: &[[f32; 3]], sigma: f32) -> Vec<[f32; 3]> {
    let reach = (sigma * 2.5).ceil() as i32;
    let weights: Vec<f32> = (0..=reach).map(|d| (-(d * d) as f32 / (2.0 * sigma * sigma)).exp()).collect();
    let (w, h) = (grid.width as i32, grid.height as i32);
    let pass = |values: &[[f32; 3]], dx: i32, dy: i32| -> Vec<[f32; 3]> {
        (0..grid.len())
            .into_par_iter()
            .map(|i| {
                let (x, y) = (i as i32 % w, i as i32 / w);
                let mut sum = [0.0; 3];
                let mut all = 0.0;
                for d in -reach..=reach {
                    let (x, y) = (x + d * dx, y + d * dy);
                    if (0..w).contains(&x) && (0..h).contains(&y) {
                        let weight = weights[d.unsigned_abs() as usize];
                        let v = values[(y * w + x) as usize];
                        (0..3).for_each(|c| sum[c] += v[c] * weight);
                        all += weight;
                    }
                }
                sum.map(|v| v / all)
            })
            .collect()
    };
    pass(&pass(values, 1, 0), 0, 1)
}

/// Per slot the heading along the contours of a picture. Flat areas continue
/// the contours around them; the crowd circles the middle clockwise.
pub fn contours(grid: Grid, colours: &[[f32; 3]]) -> Vec<f32> {
    let (w, h) = (grid.width as usize, grid.height as usize);
    let smooth = blur(grid, colours, 0.8);
    // Structure tensor: xx, yy and xy of the colour gradient.
    let tensor: Vec<[f32; 3]> = (0..grid.len())
        .map(|i| {
            let (x, y) = (i % w, i / w);
            let slope = |a: usize, b: usize, c: usize| smooth[b][c] - smooth[a][c];
            let (left, right) = (y * w + x.saturating_sub(1), y * w + (x + 1).min(w - 1));
            let (up, down) = (y.saturating_sub(1) * w + x, (y + 1).min(h - 1) * w + x);
            (0..3).fold([0.0; 3], |t, c| {
                let (gx, gy) = (slope(left, right, c), slope(up, down, c));
                [t[0] + gx * gx, t[1] + gy * gy, t[2] + gx * gy]
            })
        })
        .collect();
    // Wider views count only where the closer ones see nothing.
    let near = blur(grid, &tensor, 2.0);
    let wide = blur(grid, &tensor, 6.0);
    let far = blur(grid, &tensor, 16.0);
    (0..grid.len())
        .map(|i| {
            let [xx, yy, xy] = [0, 1, 2].map(|c| near[i][c] + 1e-2 * wide[i][c] + 1e-4 * far[i][c]);
            if xx + yy < 1e-12 {
                return 0.0;
            }
            let across = 0.5 * (2.0 * xy).atan2(xx - yy);
            let (dx, dy) = (-across.sin(), across.cos());
            let (x, y) = ((i % w) as f32 + 0.5 - w as f32 / 2.0, (i / w) as f32 + 0.5 - h as f32 / 2.0);
            let sign = if x * dy - y * dx < 0.0 { -1.0 } else { 1.0 };
            (dx * sign).atan2(-dy * sign)
        })
        .collect()
}

/// How the mobs of a session turn. The element index is the mob.
pub struct Headings {
    pub facing: Facing,
    /// Per kind and heading, see `turned_looks`; one heading if turns don't matter.
    pub looks: Vec<Vec<Vec<f32>>>,
    /// Per element: its kind and the heading its look in the solver has.
    pub of: Vec<(u32, u8)>,
    /// Headings in A.
    pub start: Vec<f32>,
    /// Per slot the contours of B, for `Facing::Lines`.
    pub field: Vec<f32>,
}

impl Headings {
    pub fn new(facing: Facing, looks: Vec<Vec<Vec<f32>>>, of: Vec<(u32, u8)>, seed: u64) -> Self {
        let mut rng = SmallRng::seed_from_u64(!seed);
        let start = of
            .iter()
            .map(|_| if facing == Facing::Straight { 0.0 } else { rng.gen_range(-PI..PI) })
            .collect();
        Self {
            facing,
            looks,
            of,
            start,
            field: Vec::new(),
        }
    }

    /// Per element the heading in B, whose looks are `target`, when element
    /// `e` stands in slot `slot_of[e]`.
    pub fn in_target(&self, slot_of: &[u32], target: &[f32]) -> Vec<f32> {
        match self.facing {
            Facing::Straight => vec![0.0; slot_of.len()],
            Facing::Random => self.of.iter().map(|&(_, t)| heading(t)).collect(),
            Facing::Lines => slot_of.iter().map(|&s| self.field[s as usize]).collect(),
            Facing::Colour => slot_of
                .par_iter()
                .zip(&self.of)
                .map(|(&s, &(kind, _))| {
                    let looks = &self.looks[kind as usize];
                    let dim = looks[0].len();
                    heading(closest(looks, &target[s as usize * dim..][..dim]).1)
                })
                .collect(),
        }
    }
}

/// Squared distance between two looks.
pub fn miss(look: &[f32], place: &[f32]) -> f32 {
    look.iter().zip(place).map(|(a, b)| (a - b) * (a - b)).sum()
}

/// The least miss of a mob in a place, and the heading that gives it.
pub fn closest(looks: &[Vec<f32>], place: &[f32]) -> (f32, u8) {
    let mut best = (f32::MAX, 0);
    for (t, look) in looks.iter().enumerate() {
        let m = miss(look, place);
        if m < best.0 {
            best = (m, t as u8);
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Red head at the top, blue below, on black.
    fn mob(px: usize, zones: u32) -> (Tile, Tile) {
        let rgba = (0..px * px).flat_map(|i| if i / px < px / 2 { [255, 0, 0, 255] } else { [0, 0, 255, 255] }).collect();
        let bare = tiles::tile([0, 0, 0, 255].repeat(px * px), px as u32, zones);
        (tiles::tile(rgba, px as u32, zones), bare)
    }

    fn close(a: f32, b: f32) -> bool {
        (a - b).abs() < 1e-3
    }

    #[test]
    fn looks_turn_clockwise_with_the_mob() {
        let (mob, bare) = mob(16, 2);
        let looks = turned_looks(&mob, &bare, 2);
        assert_eq!(looks.len(), TURNS);
        // Zones in reading order; a quarter turn takes the head to the right.
        let zone = |t: usize, z: usize| &looks[t][z * 3..z * 3 + 3];
        for (t, red, blue) in [(0, [0, 1], [2, 3]), (4, [1, 3], [0, 2]), (8, [2, 3], [0, 1]), (12, [0, 2], [1, 3])] {
            let same = |a: &[f32], b: &[f32]| a.iter().zip(b).all(|(a, b)| close(*a, *b));
            assert!(red.iter().all(|&z| same(zone(t, z), zone(0, 0))), "turn {t}");
            assert!(blue.iter().all(|&z| same(zone(t, z), zone(0, 2))), "turn {t}");
        }
    }

    #[test]
    fn mobs_turn_to_the_colours_of_their_place() {
        let (mob, bare) = mob(16, 2);
        let looks = vec![turned_looks(&mob, &bare, 2)];
        // Places that look like the mob turned by each of the headings.
        let turns = [0u8, 4, 8, 12, 3];
        let target: Vec<f32> = turns.iter().flat_map(|&t| looks[0][t as usize].clone()).collect();
        let h = Headings::new(Facing::Colour, looks, vec![(0, 0); 5], 1);
        // Element `e` stands in slot `4 - e`.
        let got = h.in_target(&[4, 3, 2, 1, 0], &target);
        assert_eq!(got, [3, 12, 8, 4, 0].map(heading));
    }

    #[test]
    fn turned_target_is_what_a_turned_mob_covers() {
        // One slot of 2×2 zones: a mob facing right has its head on zones 1 and 3.
        let looks: Vec<f32> = [1.0, 2.0, 3.0, 4.0].iter().flat_map(|&v| [v; 3]).collect();
        let seen = turned_target(Grid::new(1, 1), 2, &looks, &[PI / 2.0]);
        let zones: Vec<f32> = seen.iter().step_by(3).copied().collect();
        assert!(zones.iter().zip([2.0, 4.0, 1.0, 3.0]).all(|(a, b)| close(*a, b)), "{zones:?}");
        let same = turned_target(Grid::new(1, 1), 2, &looks, &[0.0]);
        assert!(same.iter().zip(&looks).all(|(a, b)| close(*a, *b)));
    }

    #[test]
    fn contours_go_around_a_disc() {
        let grid = Grid::new(41, 41);
        let from_middle = |i: usize| [(i % 41) as f32 - 20.0, (i / 41) as f32 - 20.0];
        let disc: Vec<[f32; 3]> = (0..grid.len())
            .map(|i| if from_middle(i)[0].hypot(from_middle(i)[1]) < 12.0 { [1.0, 0.0, 0.0] } else { [0.0; 3] })
            .collect();
        let field = contours(grid, &disc);
        for (i, heading) in field.iter().enumerate() {
            let [x, y] = from_middle(i);
            let r = x.hypot(y);
            if (6.0..16.0).contains(&r) {
                // Clockwise along the rim.
                let (dx, dy) = (heading.sin(), -heading.cos());
                assert!((x * dy - y * dx) / r > 0.85, "{x} {y}: {heading}");
            }
        }
        assert!(contours(grid, &vec![[0.3; 3]; grid.len()]).iter().all(|&a| a == 0.0));
    }
}
