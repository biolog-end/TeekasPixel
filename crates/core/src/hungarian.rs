use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use crate::cost::{CostParams, DistanceLaw, Grid, Target};

const NONE: u32 = u32::MAX;
const ROOT: u32 = u32::MAX - 1;

/// Exact minimum-cost assignment (Hungarian method, shortest augmenting paths
/// with potentials, O(n³)). Costs are computed on the fly, so memory stays O(n).
///
/// Returns `slot -> element`, or `None` when `cancel` was raised. `progress`
/// receives the number of elements placed so far.
///
/// Speed tricks over the textbook version:
/// - columns still unvisited in the current search are kept contiguous, so the
///   hot scan is a straight vectorisable loop over plain arrays;
/// - potential updates are deferred (a running offset `d` instead of touching
///   every column after each step), removing a second O(n) pass per step.
pub fn solve<const D: usize>(
    grid: Grid,
    elem_lab: &[[f32; D]],
    elem_anchor: &[[f32; 2]],
    target: &Target<D>,
    params: CostParams,
    progress: &AtomicUsize,
    cancel: &AtomicBool,
) -> Option<Vec<u32>> {
    let n = grid.len();
    assert_eq!(elem_lab.len(), n);
    assert_eq!(elem_anchor.len(), n);
    assert_eq!(target.len(), n);
    let k = params.distance_factor(grid);

    // Per-column data, stored by *position*; positions get permuted.
    let mut col: Vec<u32> = (0..n as u32).collect();
    let mut pos_of: Vec<u32> = (0..n as u32).collect();
    // Slot looks, one array per component.
    let mut sl: Vec<Vec<f32>> = (0..D).map(|d| target.lab.iter().map(|l| l[d]).collect()).collect();
    let mut sx: Vec<f32> = (0..n).map(|s| grid.slot_pos(s)[0]).collect();
    let mut sy: Vec<f32> = (0..n).map(|s| grid.slot_pos(s)[1]).collect();
    let mut sw = target.weight.clone();
    let mut v = vec![0.0f32; n];
    // `minv[p] - d` is the true reduced distance of the column at `p`.
    let mut minv = vec![f32::INFINITY; n];
    let mut way = vec![ROOT; n];
    let mut visited_at = vec![0.0f32; n];

    let mut u = vec![0.0f32; n]; // by element
    let mut owner = vec![NONE; n]; // by slot id

    for row in 0..n {
        if cancel.load(Ordering::Relaxed) {
            return None;
        }
        minv.fill(f32::INFINITY);
        // Positions [0, m) are unvisited, [m, n) visited in this search.
        let mut m = n;
        let mut d = 0.0f32;
        let mut i0 = row;
        let mut j0 = ROOT;
        let free_col = loop {
            let ui = u[i0];
            let lab = elem_lab[i0];
            let anchor = elem_anchor[i0];
            match params.law {
                DistanceLaw::Quadratic => scan::<D, false>(
                    Slots {
                        lab: std::array::from_fn(|d| &sl[d][..m]),
                        x: &sx[..m],
                        y: &sy[..m],
                        w: &sw[..m],
                        v: &v[..m],
                    },
                    lab,
                    anchor,
                    k,
                    d - ui,
                    j0,
                    &mut minv[..m],
                    &mut way[..m],
                ),
                DistanceLaw::Quartic => scan::<D, true>(
                    Slots {
                        lab: std::array::from_fn(|d| &sl[d][..m]),
                        x: &sx[..m],
                        y: &sy[..m],
                        w: &sw[..m],
                        v: &v[..m],
                    },
                    lab,
                    anchor,
                    k,
                    d - ui,
                    j0,
                    &mut minv[..m],
                    &mut way[..m],
                ),
            }
            let best = argmin(&minv[..m]);
            d = minv[best];

            let j = col[best];
            if owner[j as usize] == NONE {
                break j;
            }
            // Move the column into the visited region.
            m -= 1;
            for f in sl.iter_mut().chain([&mut sx, &mut sy, &mut sw, &mut v, &mut minv, &mut visited_at]) {
                f.swap(best, m);
            }
            swap_columns(best, m, &mut col, &mut way, &mut pos_of);
            visited_at[m] = d;
            j0 = j;
            i0 = owner[j as usize] as usize;
        };

        // Settle deferred potential updates for this search.
        u[row] += d;
        for p in m..n {
            let amount = d - visited_at[p];
            v[p] -= amount;
            u[owner[col[p] as usize] as usize] += amount;
        }

        // Flip the augmenting path back to the root.
        let mut j = free_col;
        loop {
            let prev = way[pos_of[j as usize] as usize];
            owner[j as usize] = if prev == ROOT {
                row as u32
            } else {
                owner[prev as usize]
            };
            if prev == ROOT {
                break;
            }
            j = prev;
        }
        progress.store(row + 1, Ordering::Relaxed);
    }

    Some(owner)
}

struct Slots<'a, const D: usize> {
    lab: [&'a [f32]; D],
    x: &'a [f32],
    y: &'a [f32],
    w: &'a [f32],
    v: &'a [f32],
}

/// Relaxes every unvisited column through row `i0`; the hot loop. Uses an
/// AVX2+FMA build of the same code when the CPU has it (~3x faster).
#[allow(clippy::too_many_arguments)]
fn scan<const D: usize, const QUARTIC: bool>(
    s: Slots<D>,
    lab: [f32; D],
    anchor: [f32; 2],
    k: f32,
    base: f32,
    j0: u32,
    minv: &mut [f32],
    way: &mut [u32],
) {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
        // SAFETY: the required CPU features were just detected.
        return unsafe { scan_avx2::<D, QUARTIC>(s, lab, anchor, k, base, j0, minv, way) };
    }
    scan_body::<D, QUARTIC>(s, lab, anchor, k, base, j0, minv, way)
}

#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx2,fma")]
unsafe fn scan_avx2<const D: usize, const QUARTIC: bool>(
    s: Slots<D>,
    lab: [f32; D],
    anchor: [f32; 2],
    k: f32,
    base: f32,
    j0: u32,
    minv: &mut [f32],
    way: &mut [u32],
) {
    scan_body::<D, QUARTIC>(s, lab, anchor, k, base, j0, minv, way)
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn scan_body<const D: usize, const QUARTIC: bool>(
    s: Slots<D>,
    lab: [f32; D],
    anchor: [f32; 2],
    k: f32,
    base: f32,
    j0: u32,
    minv: &mut [f32],
    way: &mut [u32],
) {
    let m = minv.len();
    let cols: [&[f32]; D] = std::array::from_fn(|d| &s.lab[d][..m]);
    let (x, y, w, v) = (&s.x[..m], &s.y[..m], &s.w[..m], &s.v[..m]);
    let way = &mut way[..m];
    for p in 0..m {
        let mut colour = 0.0;
        for d in 0..D {
            let t = lab[d] - cols[d][p];
            colour += t * t;
        }
        let dx = anchor[0] - x[p];
        let dy = anchor[1] - y[p];
        let dist = k * (dx * dx + dy * dy);
        let dist = if QUARTIC { dist * dist } else { dist };
        let cur = w[p] * colour + dist + base - v[p];
        let better = cur < minv[p];
        minv[p] = if better { cur } else { minv[p] };
        way[p] = if better { j0 } else { way[p] };
    }
}

/// Swaps the index arrays of two column positions; the float arrays are
/// swapped by the caller.
fn swap_columns(a: usize, b: usize, col: &mut [u32], way: &mut [u32], pos_of: &mut [u32]) {
    if a == b {
        return;
    }
    col.swap(a, b);
    way.swap(a, b);
    pos_of[col[a] as usize] = a as u32;
    pos_of[col[b] as usize] = b as u32;
}

/// Index of the smallest value. Lane-wise minimum first so it vectorises.
fn argmin(xs: &[f32]) -> usize {
    const L: usize = 8;
    let mut lanes = [f32::INFINITY; L];
    let chunks = xs.chunks_exact(L);
    let tail = chunks.remainder();
    for c in chunks {
        for i in 0..L {
            lanes[i] = if c[i] < lanes[i] { c[i] } else { lanes[i] };
        }
    }
    let mut best = lanes.iter().copied().fold(f32::INFINITY, f32::min);
    for &x in tail {
        best = best.min(x);
    }
    xs.iter().position(|&x| x == best).unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cost::cost;
    use rand::{rngs::SmallRng, Rng, SeedableRng};

    fn total(
        grid: Grid,
        lab: &[[f32; 3]],
        anc: &[[f32; 2]],
        tgt: &[[f32; 3]],
        p: CostParams,
        a: &[u32],
    ) -> f64 {
        let k = p.distance_factor(grid);
        a.iter()
            .enumerate()
            .map(|(s, &e)| {
                cost(
                    lab[e as usize],
                    anc[e as usize],
                    tgt[s],
                    1.0,
                    grid.slot_pos(s),
                    k,
                    p.law,
                ) as f64
            })
            .sum()
    }

    fn permutations(n: usize) -> Vec<Vec<u32>> {
        if n == 0 {
            return vec![vec![]];
        }
        let mut out = Vec::new();
        for p in permutations(n - 1) {
            for i in 0..n {
                let mut q = p.clone();
                q.insert(i, (n - 1) as u32);
                out.push(q);
            }
        }
        out
    }

    fn is_permutation(a: &[u32]) -> bool {
        let mut s = a.to_vec();
        s.sort();
        s == (0..a.len() as u32).collect::<Vec<_>>()
    }

    /// Textbook O(n³) Hungarian in f64, as a reference.
    fn reference(
        grid: Grid,
        lab: &[[f32; 3]],
        anc: &[[f32; 2]],
        tgt: &[[f32; 3]],
        p: CostParams,
    ) -> Vec<u32> {
        let n = grid.len();
        let k = p.distance_factor(grid);
        let c = |i: usize, j: usize| cost(lab[i], anc[i], tgt[j], 1.0, grid.slot_pos(j), k, p.law) as f64;
        let (mut u, mut v) = (vec![0.0; n + 1], vec![0.0; n + 1]);
        let (mut pp, mut way) = (vec![0usize; n + 1], vec![0usize; n + 1]);
        for i in 1..=n {
            pp[0] = i;
            let mut j0 = 0;
            let mut minv = vec![f64::INFINITY; n + 1];
            let mut used = vec![false; n + 1];
            loop {
                used[j0] = true;
                let (i0, mut delta, mut j1) = (pp[j0], f64::INFINITY, 0);
                for j in 1..=n {
                    if !used[j] {
                        let cur = c(i0 - 1, j - 1) - u[i0] - v[j];
                        if cur < minv[j] {
                            minv[j] = cur;
                            way[j] = j0;
                        }
                        if minv[j] < delta {
                            delta = minv[j];
                            j1 = j;
                        }
                    }
                }
                for j in 0..=n {
                    if used[j] {
                        u[pp[j]] += delta;
                        v[j] -= delta;
                    } else {
                        minv[j] -= delta;
                    }
                }
                j0 = j1;
                if pp[j0] == 0 {
                    break;
                }
            }
            loop {
                let j1 = way[j0];
                pp[j0] = pp[j1];
                j0 = j1;
                if j0 == 0 {
                    break;
                }
            }
        }
        (1..=n).map(|j| (pp[j] - 1) as u32).collect()
    }

    #[test]
    fn matches_brute_force() {
        let mut rng = SmallRng::seed_from_u64(7);
        let grid = Grid::new(3, 2);
        let n = grid.len();
        for round in 0..50 {
            let lab: Vec<[f32; 3]> = (0..n).map(|_| [rng.gen(), rng.gen(), rng.gen()]).collect();
            let tgt: Vec<[f32; 3]> = (0..n).map(|_| [rng.gen(), rng.gen(), rng.gen()]).collect();
            let anc: Vec<[f32; 2]> = (0..n).map(|s| grid.slot_pos(s)).collect();
            let p = CostParams {
                distance_weight: rng.gen_range(0.0..5.0),
                law: if round % 2 == 0 {
                    DistanceLaw::Quadratic
                } else {
                    DistanceLaw::Quartic
                },
                ..Default::default()
            };
            let res = solve(
                grid,
                &lab,
                &anc,
                &Target::uniform(tgt.clone()),
                p,
                &AtomicUsize::new(0),
                &AtomicBool::new(false),
            )
            .unwrap();
            assert!(is_permutation(&res));
            let best = permutations(n)
                .iter()
                .map(|a| total(grid, &lab, &anc, &tgt, p, a))
                .fold(f64::INFINITY, f64::min);
            let got = total(grid, &lab, &anc, &tgt, p, &res);
            assert!((got - best).abs() < 1e-4, "got {got}, best {best}");
        }
    }

    #[test]
    fn matches_reference_on_degenerate_inputs() {
        let mut rng = SmallRng::seed_from_u64(11);
        let grid = Grid::new(12, 10);
        let n = grid.len();
        for round in 0..6 {
            // Few distinct colours: lots of ties, the hard case for the search.
            let palette: Vec<[f32; 3]> =
                (0..4).map(|_| [rng.gen(), rng.gen(), rng.gen()]).collect();
            let lab: Vec<[f32; 3]> = (0..n).map(|_| palette[rng.gen_range(0..4)]).collect();
            let tgt: Vec<[f32; 3]> = (0..n).map(|_| palette[rng.gen_range(0..4)]).collect();
            let anc: Vec<[f32; 2]> = (0..n)
                .map(|_| [rng.gen_range(0.0..12.0), rng.gen_range(0.0..10.0)])
                .collect();
            let p = CostParams {
                distance_weight: [0.0, 0.2, 3.0][round % 3],
                law: if round < 3 {
                    DistanceLaw::Quadratic
                } else {
                    DistanceLaw::Quartic
                },
                ..Default::default()
            };
            let res = solve(
                grid,
                &lab,
                &anc,
                &Target::uniform(tgt.clone()),
                p,
                &AtomicUsize::new(0),
                &AtomicBool::new(false),
            )
            .unwrap();
            assert!(is_permutation(&res));
            let want = total(
                grid,
                &lab,
                &anc,
                &tgt,
                p,
                &reference(grid, &lab, &anc, &tgt, p),
            );
            let got = total(grid, &lab, &anc, &tgt, p, &res);
            assert!(
                (got - want).abs() < 1e-3 * want.max(1.0),
                "got {got}, want {want}"
            );
        }
    }

    #[test]
    fn matches_brute_force_on_zoned_looks() {
        // 2×2 zones: 12 floats per look.
        let mut rng = SmallRng::seed_from_u64(13);
        let grid = Grid::new(3, 2);
        let n = grid.len();
        for _ in 0..30 {
            let look = |rng: &mut SmallRng| -> [f32; 12] { std::array::from_fn(|_| rng.gen()) };
            let lab: Vec<[f32; 12]> = (0..n).map(|_| look(&mut rng)).collect();
            let tgt: Vec<[f32; 12]> = (0..n).map(|_| look(&mut rng)).collect();
            let anc: Vec<[f32; 2]> = (0..n).map(|s| grid.slot_pos(s)).collect();
            let p = CostParams {
                distance_weight: rng.gen_range(0.0..5.0),
                ..Default::default()
            };
            let k = p.distance_factor(grid);
            let total = |a: &[u32]| -> f64 {
                a.iter()
                    .enumerate()
                    .map(|(s, &e)| cost(lab[e as usize], anc[e as usize], tgt[s], 1.0, grid.slot_pos(s), k, p.law) as f64)
                    .sum()
            };
            let res = solve(
                grid,
                &lab,
                &anc,
                &Target::uniform(tgt.clone()),
                p,
                &AtomicUsize::new(0),
                &AtomicBool::new(false),
            )
            .unwrap();
            assert!(is_permutation(&res));
            let best = permutations(n).iter().map(|a| total(a)).fold(f64::INFINITY, f64::min);
            assert!((total(&res) - best).abs() < 1e-4);
        }
    }

    #[test]
    fn cancel_returns_none() {
        let grid = Grid::new(4, 4);
        let lab = vec![[0.0; 3]; 16];
        let anc: Vec<[f32; 2]> = (0..16).map(|s| grid.slot_pos(s)).collect();
        let r = solve(
            grid,
            &lab,
            &anc,
            &Target::uniform(lab.clone()),
            CostParams::default(),
            &AtomicUsize::new(0),
            &AtomicBool::new(true),
        );
        assert!(r.is_none());
    }
}
