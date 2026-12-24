use rand::{rngs::SmallRng, Rng, SeedableRng};
use rayon::prelude::*;

use crate::cost::{cost, cost_raw, CostParams, DistanceLaw, Grid, Target};

/// The element currently occupying a slot. Kept inline (not by index) so a
/// swap test touches two contiguous records instead of chasing pointers.
#[derive(Clone, Copy, Debug)]
pub struct Cell<const D: usize = 3> {
    pub lab: [f32; D],
    pub anchor: [f32; 2],
    pub id: u32,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct RoundStats {
    pub attempted: u64,
    pub accepted: u64,
    pub delta: f64,
}

impl RoundStats {
    fn merge(self, o: Self) -> Self {
        Self {
            attempted: self.attempted + o.attempted,
            accepted: self.accepted + o.accepted,
            delta: self.delta + o.delta,
        }
    }
}

/// Pairs every slot with the slot `(dx, dy)` away, without overlaps.
///
/// Along the axis that has a non-zero offset, slots are split into bands of
/// `|offset|`; even bands are the "first" member of a pair and their partner
/// always lands in an odd band. Each slot is in at most one pair, so all pairs
/// of a round can be tested in parallel without locks.
#[derive(Clone, Copy, Debug)]
pub struct Offset {
    pub dx: i32,
    pub dy: i32,
    pub phase: i32,
}

impl Offset {
    #[inline]
    pub fn is_first(&self, x: i32, y: i32) -> bool {
        let (coord, d) = if self.dx != 0 {
            (x, self.dx)
        } else {
            (y, self.dy)
        };
        let band = (coord + self.phase).div_euclid(d.abs());
        (band.rem_euclid(2) == 0) == (d > 0)
    }

    /// Random direction, log-uniform length from one slot up to `max_len`
    /// (0 = the whole picture): short hops polish detail, long ones carry
    /// colours across the picture.
    pub fn random(rng: &mut SmallRng, grid: Grid, max_len: u32) -> Self {
        let full = grid.width.max(grid.height);
        let max_len = if max_len == 0 { full } else { max_len.min(full) }.max(2) as f32;
        let len = (rng.gen::<f32>() * max_len.ln()).exp();
        let angle = rng.gen::<f32>() * std::f32::consts::TAU;
        let mut dx = (len * angle.cos()).round() as i32;
        let mut dy = (len * angle.sin()).round() as i32;
        if dx == 0 && dy == 0 {
            if rng.gen() {
                dx = 1;
            } else {
                dy = 1;
            }
        }
        let span = if dx != 0 { dx.abs() } else { dy.abs() };
        Self {
            dx,
            dy,
            phase: rng.gen_range(0..span * 2),
        }
    }
}

#[inline]
fn hash(index: u32, seed: u32) -> u32 {
    let mut v = index.wrapping_mul(0x9E37_79B9) ^ seed;
    v ^= v >> 16;
    v = v.wrapping_mul(0x7FEB_352D);
    v ^= v >> 15;
    v = v.wrapping_mul(0x846C_A68B);
    v ^ (v >> 16)
}

/// No `exp_sample` is above this: 25 ln 2, rounded up.
const EXP_SAMPLE_MAX: f32 = 17.4;

/// Exponential(1) sample from a hash of `(index, seed)`.
#[inline]
fn exp_sample(index: u32, seed: u32) -> f32 {
    let u = ((hash(index, seed) >> 8) as f32 + 0.5) / (1u32 << 24) as f32;
    -u.ln()
}

/// Knobs of one swap round.
#[derive(Clone, Copy, Debug)]
pub struct RoundOpts {
    /// `> 0` also accepts worse swaps with probability `exp(-delta / t)`
    /// (simulated annealing): lets chains of moves escape minima a single
    /// pair swap cannot.
    pub temperature: f32,
    /// Longest swap distance in slots, 0 = unlimited.
    pub max_radius: u32,
    /// A swap must lower the cost by more than this to be made.
    pub min_gain: f32,
}

impl Default for RoundOpts {
    fn default() -> Self {
        Self {
            temperature: 0.0,
            max_radius: 0,
            min_gain: 0.0,
        }
    }
}

/// An improving swap found by `best_swaps`: `(delta, slot a, slot b)`.
type Candidate = (f32, u32, u32);

struct SyncPtr<const D: usize>(*mut Cell<D>);
unsafe impl<const D: usize> Send for SyncPtr<D> {}
unsafe impl<const D: usize> Sync for SyncPtr<D> {}

/// A slot's look and weight side by side: one load per slot in the hot loop
/// instead of two (16 bytes for pixels).
#[derive(Clone, Copy)]
#[repr(C)]
struct SlotLook<const D: usize> {
    lab: [f32; D],
    w: f32,
}

fn pack<const D: usize>(t: Target<D>) -> Vec<SlotLook<D>> {
    t.lab.into_par_iter().zip(t.weight).map(|(lab, w)| SlotLook { lab, w }).collect()
}

/// What one round has to know about its pairs.
struct Round<'a, const D: usize> {
    width: i32,
    height: i32,
    offset: Offset,
    slots: &'a [SlotLook<D>],
    /// See `CostParams::distance_factor`.
    k: f32,
    opts: RoundOpts,
    seed: u32,
}

impl<const D: usize> Round<'_, D> {
    /// The pairs whose first member is in row `y`: slots with their positions.
    #[inline(always)]
    fn pairs(&self, y: i32) -> impl Iterator<Item = [(usize, [f32; 2]); 2]> {
        let (w, o, ny) = (self.width, self.offset, y + self.offset.dy);
        let none = ny < 0 || ny >= self.height || (o.dx == 0 && !o.is_first(0, y));
        (0..if none { 0 } else { w }).filter_map(move |x| {
            let nx = x + o.dx;
            if nx < 0 || nx >= w || (o.dx != 0 && !o.is_first(x, y)) {
                return None;
            }
            let at = |x: i32, y: i32| ((y * w + x) as usize, [x as f32 + 0.5, y as f32 + 0.5]);
            Some([at(x, y), at(nx, ny)])
        })
    }

    /// How the cost changes when the elements of a pair change places.
    #[inline(always)]
    fn delta<const QUARTIC: bool>(&self, ca: &Cell<D>, cb: &Cell<D>, [(a, pa), (b, pb)]: [(usize, [f32; 2]); 2]) -> f32 {
        let (sa, sb) = (self.slots[a], self.slots[b]);
        let cost = |c: &Cell<D>, s: SlotLook<D>, p| cost_raw::<D, QUARTIC>(c.lab, c.anchor, s.lab, s.w, p, self.k);
        let before = cost(ca, sa, pa) + cost(cb, sb, pb);
        let after = cost(ca, sb, pb) + cost(cb, sa, pa);
        after - before
    }

    /// # Safety
    /// `cells` points to a cell per slot, and no other task works on row `y`
    /// of the same round.
    #[inline(always)]
    unsafe fn sweep_row<const QUARTIC: bool>(&self, y: i32, cells: &SyncPtr<D>) -> RoundStats {
        let RoundOpts { temperature, min_gain, .. } = self.opts;
        let mut st = RoundStats::default();
        for pair in self.pairs(y) {
            let (a, b) = (pair[0].0, pair[1].0);
            // SAFETY: `Offset` pairs are disjoint and a != b, so no other
            // task touches either cell during this round.
            let (ca, cb) = unsafe { (&mut *cells.0.add(a), &mut *cells.0.add(b)) };
            let delta = self.delta::<QUARTIC>(ca, cb, pair);
            st.attempted += 1;
            // Most swaps are hopeless at any luck, which saves a logarithm.
            if delta < -min_gain
                || (temperature > 0.0
                    && delta < temperature * EXP_SAMPLE_MAX
                    && delta < temperature * exp_sample(a as u32, self.seed))
            {
                std::mem::swap(ca, cb);
                st.accepted += 1;
                st.delta += delta as f64;
            }
        }
        st
    }

    /// Tests row `y` without changing anything: how many pairs there were and
    /// which swaps are worth making.
    #[inline(always)]
    fn scan_row<const QUARTIC: bool>(&self, y: i32, cells: &[Cell<D>]) -> (u64, Vec<Candidate>) {
        let mut found = Vec::new();
        let mut attempted = 0;
        for pair in self.pairs(y) {
            let (a, b) = (pair[0].0, pair[1].0);
            let delta = self.delta::<QUARTIC>(&cells[a], &cells[b], pair);
            attempted += 1;
            if delta < -self.opts.min_gain {
                found.push((delta, a as u32, b as u32));
            }
        }
        (attempted, found)
    }

    /// `sweep_row` built for CPUs with AVX2 and FMA.
    ///
    /// # Safety
    /// As for `sweep_row`, on such a CPU.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn sweep_row_avx2<const QUARTIC: bool>(&self, y: i32, cells: &SyncPtr<D>) -> RoundStats {
        unsafe { self.sweep_row::<QUARTIC>(y, cells) }
    }
}

/// Fast engine: parallel rounds of improving pairwise swaps. Every round only
/// exchanges slot contents, so the multiset of colours is conserved exactly.
pub struct SwapSolver<const D: usize = 3> {
    grid: Grid,
    cells: Vec<Cell<D>>,
    slots: Vec<SlotLook<D>>,
    rng: SmallRng,
}

impl<const D: usize> SwapSolver<D> {
    /// Identity start: element `i` sits in slot `i` and is anchored there.
    pub fn new(grid: Grid, elem_lab: &[[f32; D]], target: Target<D>) -> Self {
        assert_eq!(elem_lab.len(), grid.len());
        assert_eq!(target.len(), grid.len());
        let cells = elem_lab
            .iter()
            .enumerate()
            .map(|(i, &lab)| Cell {
                lab,
                anchor: grid.slot_pos(i),
                id: i as u32,
            })
            .collect();
        Self {
            grid,
            cells,
            slots: pack(target),
            rng: SmallRng::seed_from_u64(0x7ee_ca5),
        }
    }

    pub fn grid(&self) -> Grid {
        self.grid
    }

    pub fn cells(&self) -> &[Cell<D>] {
        &self.cells
    }

    /// New target picture. Anchors move to the slots elements occupy now, so
    /// the travel penalty is measured from where they currently are.
    pub fn retarget(&mut self, target: Target<D>) {
        assert_eq!(target.len(), self.grid.len());
        self.slots = pack(target);
        self.reanchor();
    }

    /// Measures the travel penalty from where elements are now.
    pub fn reanchor(&mut self) {
        let grid = self.grid;
        self.cells
            .par_iter_mut()
            .enumerate()
            .for_each(|(s, c)| c.anchor = grid.slot_pos(s));
    }

    /// `retarget` for video/webcam frames: works in place and returns the new
    /// total cost, all in a single parallel pass.
    pub fn retarget_live(&mut self, target: Target<D>) -> f64 {
        assert_eq!(target.len(), self.grid.len());
        let grid = self.grid;
        self.cells
            .par_iter_mut()
            .zip(&mut self.slots)
            .zip(target.lab.par_iter().zip(&target.weight))
            .enumerate()
            .map(|(s, ((c, slot), (&lab, &w)))| {
                c.anchor = grid.slot_pos(s);
                *slot = SlotLook { lab, w };
                // Anchor == slot_pos, so travel distance is 0.
                cost_raw::<D, false>(c.lab, c.anchor, lab, w, c.anchor, 0.0) as f64
            })
            .sum()
    }

    /// The picture being built.
    pub fn target(&self) -> Target<D> {
        Target {
            lab: self.slots.iter().map(|s| s.lab).collect(),
            weight: self.slots.iter().map(|s| s.w).collect(),
        }
    }

    /// Changes how much each slot's colour matters, without re-anchoring.
    pub fn set_weights(&mut self, weight: &[f32]) {
        assert_eq!(weight.len(), self.grid.len());
        self.slots.par_iter_mut().zip(weight).for_each(|(s, &w)| s.w = w);
    }

    /// Exchanges the contents of two slots.
    pub fn swap_slots(&mut self, a: usize, b: usize) {
        self.cells.swap(a, b);
    }

    /// Takes over changed element looks, indexed by element id.
    pub fn set_looks(&mut self, elem_lab: &[[f32; D]]) {
        self.cells.par_iter_mut().for_each(|c| c.lab = elem_lab[c.id as usize]);
    }

    /// Changes the looks of a few elements, each given once.
    pub fn recolour(&mut self, mut looks: Vec<(u32, [f32; D])>) {
        looks.sort_unstable_by_key(|l| l.0);
        self.cells.par_iter_mut().for_each(|c| {
            if let Ok(i) = looks.binary_search_by_key(&c.id, |l| l.0) {
                c.lab = looks[i].1;
            }
        });
    }

    /// Per-element looks, indexed by element id.
    pub fn element_looks(&self) -> Vec<[f32; D]> {
        let mut out = vec![[0.0; D]; self.cells.len()];
        for c in &self.cells {
            out[c.id as usize] = c.lab;
        }
        out
    }

    /// Per-element anchors, indexed by element id.
    pub fn element_anchors(&self) -> Vec<[f32; 2]> {
        let mut out = vec![[0.0; 2]; self.cells.len()];
        for c in &self.cells {
            out[c.id as usize] = c.anchor;
        }
        out
    }

    /// Replace the assignment (e.g. with an exact solution), keeping anchors.
    pub fn set_assignment(&mut self, slot_to_elem: &[u32]) {
        let mut slot_of = vec![0u32; self.cells.len()];
        for (s, c) in self.cells.iter().enumerate() {
            slot_of[c.id as usize] = s as u32;
        }
        self.cells = slot_to_elem.iter().map(|&e| self.cells[slot_of[e as usize] as usize]).collect();
    }

    pub fn ids_into(&self, out: &mut Vec<u32>) {
        out.clear();
        out.par_extend(self.cells.par_iter().map(|c| c.id));
    }

    pub fn total_cost(&self, params: CostParams) -> f64 {
        self.cells
            .par_iter()
            .enumerate()
            .map(|(s, c)| self.cost_in(s, c, params) as f64)
            .sum()
    }

    /// Cost of having an element in slot `s`.
    pub fn cost_in(&self, s: usize, c: &Cell<D>, params: CostParams) -> f32 {
        let slot = &self.slots[s];
        let k = params.distance_factor(self.grid);
        cost(c.lab, c.anchor, slot.lab, slot.w, self.grid.slot_pos(s), k, params.law)
    }

    /// One parallel sweep over the disjoint pairs at a random offset.
    pub fn round(&mut self, params: CostParams, opts: RoundOpts) -> RoundStats {
        let offset = Offset::random(&mut self.rng, self.grid, opts.max_radius);
        let seed = self.rng.gen();
        self.round_with(params, offset, opts, seed)
    }

    pub fn round_with(&mut self, params: CostParams, o: Offset, opts: RoundOpts, seed: u32) -> RoundStats {
        match params.law {
            DistanceLaw::Quadratic => self.round_impl::<false>(params, o, opts, seed),
            DistanceLaw::Quartic => self.round_impl::<true>(params, o, opts, seed),
        }
    }

    fn round_impl<const QUARTIC: bool>(&mut self, params: CostParams, offset: Offset, opts: RoundOpts, seed: u32) -> RoundStats {
        let cells = SyncPtr(self.cells.as_mut_ptr());
        let round = self.pairing(params, offset, opts, seed);
        #[cfg(target_arch = "x86_64")]
        let avx2 = std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma");
        (0..round.height)
            .into_par_iter()
            // SAFETY: every row is one task, and the CPU features were just detected.
            .map(|y| unsafe {
                #[cfg(target_arch = "x86_64")]
                if avx2 {
                    return round.sweep_row_avx2::<QUARTIC>(y, &cells);
                }
                round.sweep_row::<QUARTIC>(y, &cells)
            })
            .reduce(RoundStats::default, RoundStats::merge)
    }

    fn pairing(&self, params: CostParams, offset: Offset, opts: RoundOpts, seed: u32) -> Round<'_, D> {
        Round {
            width: self.grid.width as i32,
            height: self.grid.height as i32,
            offset,
            slots: &self.slots,
            k: params.distance_factor(self.grid),
            opts,
            seed,
        }
    }

    /// Tests a whole round at a random offset but applies only the `limit`
    /// most improving swaps, so a slowed-down solve fixes the worst mismatches
    /// first. Pairs of one round are disjoint, so any subset is valid.
    pub fn best_swaps(&mut self, params: CostParams, opts: RoundOpts, limit: usize) -> RoundStats {
        match params.law {
            DistanceLaw::Quadratic => self.best_swaps_impl::<false>(params, opts, limit),
            DistanceLaw::Quartic => self.best_swaps_impl::<true>(params, opts, limit),
        }
    }

    fn best_swaps_impl<const QUARTIC: bool>(
        &mut self,
        params: CostParams,
        opts: RoundOpts,
        limit: usize,
    ) -> RoundStats {
        let offset = Offset::random(&mut self.rng, self.grid, opts.max_radius);
        let round = self.pairing(params, offset, opts, 0);
        let rows: Vec<(u64, Vec<Candidate>)> = (0..round.height)
            .into_par_iter()
            .map(|y| round.scan_row::<QUARTIC>(y, &self.cells))
            .collect();
        let attempted = rows.iter().map(|r| r.0).sum();
        let mut found: Vec<Candidate> = rows.into_iter().flat_map(|r| r.1).collect();
        if found.len() > limit {
            found.select_nth_unstable_by(limit, |x, y| x.0.total_cmp(&y.0));
            found.truncate(limit);
        }
        let mut st = RoundStats {
            attempted,
            ..Default::default()
        };
        for &(delta, a, b) in &found {
            self.cells.swap(a as usize, b as usize);
            st.accepted += 1;
            st.delta += delta as f64;
        }
        st
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hungarian;
    use std::sync::atomic::{AtomicBool, AtomicUsize};

    #[test]
    fn offsets_pair_disjointly() {
        let grid = Grid::new(13, 9);
        let mut rng = SmallRng::seed_from_u64(1);
        for _ in 0..2000 {
            let radius = [0, 3][rng.gen_range(0..2)];
            let o = Offset::random(&mut rng, grid, radius);
            let mut seen = vec![false; grid.len()];
            for y in 0..9 {
                for x in 0..13 {
                    let (nx, ny) = (x + o.dx, y + o.dy);
                    if !o.is_first(x, y) || !(0..13).contains(&nx) || !(0..9).contains(&ny) {
                        continue;
                    }
                    for s in [(y * 13 + x) as usize, (ny * 13 + nx) as usize] {
                        assert!(!seen[s], "slot {s} paired twice for {o:?}");
                        seen[s] = true;
                    }
                }
            }
        }
    }

    fn random_problem(grid: Grid, seed: u64) -> (Vec<[f32; 3]>, Vec<[f32; 3]>) {
        let mut rng = SmallRng::seed_from_u64(seed);
        let n = grid.len();
        let a = (0..n)
            .map(|_| [rng.gen(), rng.gen::<f32>() - 0.5, rng.gen::<f32>() - 0.5])
            .collect();
        let b = (0..n)
            .map(|_| [rng.gen(), rng.gen::<f32>() - 0.5, rng.gen::<f32>() - 0.5])
            .collect();
        (a, b)
    }

    #[test]
    fn conserves_elements_and_lowers_cost() {
        let grid = Grid::new(40, 30);
        let (lab, tgt) = random_problem(grid, 3);
        let p = CostParams::default();
        let mut s = SwapSolver::new(grid, &lab, Target::uniform(tgt));
        let start = s.total_cost(p);
        let mut tracked = start;
        for _ in 0..500 {
            tracked += s.round(p, RoundOpts::default()).delta;
        }
        let end = s.total_cost(p);
        assert!(end < start * 0.8, "start {start} end {end}");
        assert!((tracked - end).abs() < 1e-2 * start);

        let mut ids = Vec::new();
        s.ids_into(&mut ids);
        ids.sort();
        assert_eq!(ids, (0..grid.len() as u32).collect::<Vec<_>>());
        for c in s.cells() {
            assert_eq!(c.lab, lab[c.id as usize], "colour travels with its element");
        }
    }

    #[test]
    fn best_swaps_and_radius_limit_the_round() {
        let grid = Grid::new(64, 64);
        let (lab, tgt) = random_problem(grid, 4);
        let p = CostParams::default();
        let mut s = SwapSolver::new(grid, &lab, Target::uniform(tgt));
        let before = s.total_cost(p);
        let st = s.best_swaps(p, RoundOpts::default(), 7);
        assert!(st.accepted <= 7 && st.attempted > 7);
        assert!((s.total_cost(p) - (before + st.delta)).abs() < 1e-3);

        let mut rng = SmallRng::seed_from_u64(3);
        for _ in 0..500 {
            let o = Offset::random(&mut rng, grid, 5);
            assert!(o.dx.abs() <= 5 && o.dy.abs() <= 5, "{o:?}");
        }
    }

    #[test]
    fn swaps_approach_exact_optimum() {
        let grid = Grid::new(16, 16);
        let (lab, tgt) = random_problem(grid, 9);
        let tgt = Target::uniform(tgt);
        let anc: Vec<_> = (0..grid.len()).map(|i| grid.slot_pos(i)).collect();
        for (law, distance_weight) in [(DistanceLaw::Quadratic, 2.0), (DistanceLaw::Quartic, 8.0)] {
            let p = CostParams {
                distance_weight,
                law,
                ..Default::default()
            };
            let mut s = SwapSolver::new(grid, &lab, tgt.clone());
            let start_mean = s.total_cost(p) as f32 / grid.len() as f32;
            for r in 0..3000 {
                let temperature = if law == DistanceLaw::Quartic && r < 1000 {
                    start_mean * 0.2 * (1e-3f32).powf(r as f32 / 1000.0)
                } else {
                    0.0
                };
                s.round(p, RoundOpts { temperature, ..Default::default() });
            }
            let exact = hungarian::solve(
                grid,
                &lab,
                &anc,
                &tgt,
                p,
                &AtomicUsize::new(0),
                &AtomicBool::new(false),
            )
            .unwrap();
            let mut e = SwapSolver::new(grid, &lab, tgt.clone());
            e.set_assignment(&exact);
            let (opt, got) = (e.total_cost(p), s.total_cost(p));
            assert!(got >= opt - 1e-6);
            // Quartic has steeper pairwise barriers on white noise, so allow slightly wider margin.
            let tol = if law == DistanceLaw::Quartic { 1.35 } else { 1.25 };
            assert!(got < opt * tol, "{law:?}: swap {got} vs exact {opt}");
        }
    }
}
