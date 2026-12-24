use std::any::Any;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, Sender};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use rayon::prelude::*;

use crate::cost::{CostParams, Grid, Target, REFERENCE_SIDE};
use crate::hungarian;
use crate::swap::{RoundOpts, SwapSolver};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    /// Hungarian method: optimal, O(n³), practical for small pictures.
    Exact,
    /// Parallel random swaps: near-optimal, real time at any size.
    Swap,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EngineParams {
    pub mode: Mode,
    pub cost: CostParams,
    /// Swaps applied per second; 0 means as fast as possible. In exact mode
    /// the finished solution is revealed at this pace. When `cost.relative`,
    /// as on a `REFERENCE_SIDE`² grid and scaled by the slot count, so a
    /// transformation takes about as long at any size.
    pub moves_per_sec: f32,
    /// Longest swap distance (swap mode); 0 means unlimited. Percent of the
    /// picture's long side when `cost.relative`, otherwise slots.
    pub max_radius: f32,
    /// Minimum cost reduction required to accept a swap (swap mode); 0 means
    /// accept any improving swap. Stops endless tiny tweaks once the picture
    /// has settled.
    pub min_gain: f32,
    /// Start every new swap solve with a short simulated-annealing phase
    /// (skipped while `moves_per_sec` limits the pace).
    pub anneal: bool,
    pub paused: bool,
}

impl EngineParams {
    /// `moves_per_sec` as swaps per second on `grid` (0 = unlimited).
    pub fn swaps_per_sec(&self, grid: Grid) -> f32 {
        self.moves_per_sec * self.rate_scale(self.cost.relative, grid)
    }

    fn rate_scale(&self, relative: bool, grid: Grid) -> f32 {
        if relative {
            grid.len() as f32 / (REFERENCE_SIDE * REFERENCE_SIDE)
        } else {
            1.0
        }
    }

    /// `max_radius` in slots on `grid` (0 = unlimited).
    pub fn radius_slots(&self, grid: Grid) -> u32 {
        if self.max_radius <= 0.0 {
            0
        } else if self.cost.relative {
            ((self.max_radius / 100.0 * grid.width.max(grid.height) as f32).round() as u32).max(1)
        } else {
            (self.max_radius.round() as u32).max(1)
        }
    }

    /// The same settings with `relative` switched, converted so that nothing
    /// changes on `grid`.
    pub fn with_relative(&self, relative: bool, grid: Grid) -> Self {
        if relative == self.cost.relative {
            return *self;
        }
        let long = grid.width.max(grid.height) as f32;
        let max_radius = match (self.max_radius > 0.0, relative) {
            (false, _) => 0.0,
            (true, true) => (self.max_radius / long * 100.0).min(100.0),
            (true, false) => (self.max_radius / 100.0 * long).round().max(1.0),
        };
        Self {
            cost: CostParams {
                distance_weight: self.cost.weight_when(relative, grid),
                relative,
                ..self.cost
            },
            max_radius,
            moves_per_sec: self.moves_per_sec * self.rate_scale(self.cost.relative, grid) / self.rate_scale(relative, grid),
            ..*self
        }
    }
}

impl Default for EngineParams {
    fn default() -> Self {
        Self {
            mode: Mode::Swap,
            cost: CostParams::default(),
            moves_per_sec: 0.0,
            max_radius: 0.0,
            min_gain: 1e-3,
            anneal: true,
            paused: false,
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct Status {
    pub cost: f64,
    pub rounds: u64,
    pub attempted_per_sec: f64,
    pub accepted_per_sec: f64,
    pub converged: bool,
    pub annealing: bool,
    pub exact_running: bool,
    pub exact_started: Option<Instant>,
    pub exact_total: usize,
    pub last_exact_secs: Option<f32>,
    /// Swaps still to apply while revealing an exact solution slowly.
    pub reveal_left: usize,
    /// `finish()` is calming the solver down.
    pub finishing: bool,
}

enum Cmd {
    Params(EngineParams),
    /// A `Target<D>` of the worker's look size.
    Retarget(Box<dyn Any + Send>),
    /// Streaming video/camera frame: updates target in place without annealing.
    RetargetLive(Box<dyn Any + Send>),
    Weights(Vec<f32>),
    /// `(element, new look)` pairs, each element once, a `Vec<(u32, [f32; D])>`.
    Recolour(Box<dyn Any + Send>),
    /// Streaming source frame: every element's new look, a `Vec<[f32; D]>`.
    RecolourLive(Box<dyn Any + Send>),
    /// A ready `slot -> element` map.
    Place(Vec<u32>),
    Finish(bool),
    Stop,
}

/// The latest `slot -> element` map and which `ID_CHUNK`-slot chunks changed
/// since the front end last took them.
struct Published {
    ids: Vec<u32>,
    dirty: Vec<bool>,
}

/// Granularity of `Engine::take_changes`.
pub const ID_CHUNK: usize = 4096;

struct Shared {
    published: Mutex<Published>,
    version: AtomicU64,
    status: Mutex<Status>,
    interrupt: AtomicBool,
    exact_progress: AtomicUsize,
}

/// Background assignment solver. The front end feeds it targets and params and
/// polls `version()` / `read_ids()` for the current `slot -> element` map.
pub struct Engine {
    /// Floats per look (`D`).
    dim: usize,
    tx: Sender<Cmd>,
    shared: Arc<Shared>,
    handle: Option<JoinHandle<()>>,
}

impl Engine {
    /// Element `i` starts in slot `i`. `D` is the look size: 3 for pixels,
    /// more for tiles described by several colour zones.
    pub fn new<const D: usize>(grid: Grid, elem_lab: Vec<[f32; D]>, target: Target<D>, params: EngineParams) -> Self {
        let shared = Arc::new(Shared {
            published: Mutex::new(Published {
                ids: (0..grid.len() as u32).collect(),
                dirty: vec![false; grid.len().div_ceil(ID_CHUNK)],
            }),
            version: AtomicU64::new(1),
            status: Mutex::new(Status::default()),
            interrupt: AtomicBool::new(false),
            exact_progress: AtomicUsize::new(0),
        });
        let (tx, rx) = mpsc::channel();
        let worker_shared = shared.clone();
        let handle = std::thread::Builder::new()
            .name("assignment".into())
            .spawn(move || {
                let pool = rayon::ThreadPoolBuilder::new().num_threads(threads(grid)).build().expect("rayon pool");
                pool.install(|| Worker::new(grid, elem_lab, target, params, worker_shared, rx).run());
            })
            .expect("spawn assignment thread");
        Self {
            dim: D,
            tx,
            shared,
            handle: Some(handle),
        }
    }

    fn send(&self, cmd: Cmd) {
        self.shared.interrupt.store(true, Ordering::Relaxed);
        let _ = self.tx.send(cmd);
    }

    pub fn set_params(&self, params: EngineParams) {
        self.send(Cmd::Params(params));
    }

    /// New picture to build; travel is measured from where elements are now.
    pub fn retarget<const D: usize>(&self, target: Target<D>) {
        assert_eq!(D, self.dim, "look size differs from the engine's");
        self.send(Cmd::Retarget(Box::new(target)));
    }

    /// Streaming target frame (video / webcam): updates the goal immediately
    /// without restarting annealing, and drops older queued frames so latency
    /// never builds up.
    pub fn retarget_live<const D: usize>(&self, target: Target<D>) {
        assert_eq!(D, self.dim, "look size differs from the engine's");
        self.send(Cmd::RetargetLive(Box::new(target)));
    }

    /// New per-slot colour weights for the current target.
    pub fn set_weights(&self, weight: Vec<f32>) {
        self.send(Cmd::Weights(weight));
    }

    /// Gives elements, each once, new looks where they are now; the solve carries on from
    /// the current assignment without annealing.
    pub fn recolour<const D: usize>(&self, looks: Vec<(u32, [f32; D])>) {
        assert_eq!(D, self.dim, "look size differs from the engine's");
        self.send(Cmd::Recolour(Box::new(looks)));
    }

    /// Streaming source frame: every element gets a new look, indexed by
    /// element id. Like `retarget_live`, follows at once without annealing.
    pub fn recolour_live<const D: usize>(&self, looks: Vec<[f32; D]>) {
        assert_eq!(D, self.dim, "look size differs from the engine's");
        self.send(Cmd::RecolourLive(Box::new(looks)));
    }

    /// Puts elements where the caller already knows they belong.
    pub fn place(&self, slot_to_elem: Vec<u32>) {
        self.send(Cmd::Place(slot_to_elem));
    }

    /// `true`: wind the solve down — swaps must gain more and more to be
    /// made, so only big fixes still happen and then everything settles (a
    /// slow exact reveal completes at once). `false`: back to normal.
    pub fn finish(&self, on: bool) {
        self.send(Cmd::Finish(on));
    }

    /// Bumped every time a new assignment is published.
    pub fn version(&self) -> u64 {
        self.shared.version.load(Ordering::Acquire)
    }

    pub fn read_ids<R>(&self, f: impl FnOnce(&[u32]) -> R) -> R {
        f(&self.shared.published.lock().unwrap().ids)
    }

    /// Calls `f(first_slot, ids)` for every run of slots that changed since the
    /// last call, in `ID_CHUNK` granularity.
    pub fn take_changes(&self, mut f: impl FnMut(usize, &[u32])) {
        let mut p = self.shared.published.lock().unwrap();
        let Published { ids, dirty } = &mut *p;
        let mut c = 0;
        while c < dirty.len() {
            if !dirty[c] {
                c += 1;
                continue;
            }
            let start = c;
            while c < dirty.len() && dirty[c] {
                dirty[c] = false;
                c += 1;
            }
            let end = (c * ID_CHUNK).min(ids.len());
            f(start * ID_CHUNK, &ids[start * ID_CHUNK..end]);
        }
    }

    pub fn status(&self) -> Status {
        self.shared.status.lock().unwrap().clone()
    }

    pub fn exact_progress(&self) -> usize {
        self.shared.exact_progress.load(Ordering::Relaxed)
    }
}

impl Drop for Engine {
    fn drop(&mut self) {
        self.send(Cmd::Stop);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

/// Swaps are memory-bound: two thirds of the hardware threads keep ~95% of the
/// throughput and leave the rest to rendering. Rounds on a small grid are so
/// short that threads mostly wait for each other: there one third does as well.
fn threads(grid: Grid) -> usize {
    let all = std::thread::available_parallelism().map_or(1, |n| n.get());
    let share = if grid.len() <= SMALL_GRID { all / 3 } else { all * 2 / 3 };
    share.max(1)
}

/// Slots of a 128×128 grid.
const SMALL_GRID: usize = 1 << 14;

/// The solver goes idle only after this many rounds *and* this much time
/// without a single accepted swap: each round samples one offset out of ~4n,
/// so a few hundred idle rounds alone can stop while fixes remain.
const CONVERGED_AFTER: u32 = 256;
const CONVERGED_IDLE: Duration = Duration::from_secs(2);
const PUBLISH_EVERY: Duration = Duration::from_millis(12);
/// After a publish that changed more slots than this, the next one waits
/// proportionally longer (up to `PUBLISH_MAX_GAP`): uploading a few million
/// ids costs the front end milliseconds per frame.
const PUBLISH_SLOTS: usize = 1 << 20;
const PUBLISH_MAX_GAP: Duration = Duration::from_millis(60);
const BATCH_BUDGET: Duration = Duration::from_millis(4);
/// Pace of rate-limited work.
const TICK: Duration = Duration::from_micros(8333);
/// Annealing length (full sweeps, capped in time) and start temperature
/// relative to the mean slot cost. Tuned on a scrambled gradient: cuts the gap
/// to the exact optimum ~4x. The hot, noisy states are never published, so the
/// time cap bounds how long the picture waits on large grids.
const ANNEAL_SWEEPS: f32 = 3000.0;
const ANNEAL_MAX_TIME: Duration = Duration::from_millis(500);
const ANNEAL_HEAT: f64 = 0.2;
const ANNEAL_COOLING: f32 = 1e-3;
/// Winding down: the minimum gain per swap starts at this share of the mean
/// slot cost and doubles every `FINISH_DOUBLING`.
const FINISH_START: f64 = 1e-3;
const FINISH_DOUBLING: f64 = 0.4;

struct Anneal {
    start_temperature: f32,
    sweeps: f32,
    started: Instant,
}

impl Anneal {
    /// Current temperature, or `None` once the schedule is over.
    fn temperature(&self) -> Option<f32> {
        let by_sweeps = self.sweeps / ANNEAL_SWEEPS;
        let by_time = self.started.elapsed().as_secs_f32() / ANNEAL_MAX_TIME.as_secs_f32();
        let progress = by_sweeps.max(by_time);
        (progress < 1.0).then(|| self.start_temperature * ANNEAL_COOLING.powf(progress))
    }
}

/// Applies a finished exact solution one swap at a time, worst-matched
/// slots first.
struct Reveal {
    goal: Vec<u32>,
    order: Vec<u32>,
    next: usize,
    elem_slot: Vec<u32>,
}

impl Reveal {
    fn new<const D: usize>(solver: &SwapSolver<D>, goal: Vec<u32>, params: CostParams) -> Self {
        let cells = solver.cells();
        let mut elem_slot = vec![0u32; goal.len()];
        for (s, c) in cells.iter().enumerate() {
            elem_slot[c.id as usize] = s as u32;
        }
        let mut order: Vec<(f32, u32)> = (0..cells.len())
            .filter(|&s| cells[s].id != goal[s])
            .map(|s| {
                let incoming = &cells[elem_slot[goal[s] as usize] as usize];
                (solver.cost_in(s, &cells[s], params) - solver.cost_in(s, incoming, params), s as u32)
            })
            .collect();
        order.sort_by(|x, y| y.0.total_cmp(&x.0));
        let order = order.into_iter().map(|(_, s)| s).collect();
        Self {
            goal,
            order,
            next: 0,
            elem_slot,
        }
    }

    /// Puts one more element into its final slot; false when all are there.
    fn step<const D: usize>(&mut self, solver: &mut SwapSolver<D>) -> bool {
        while self.next < self.order.len() {
            let s = self.order[self.next] as usize;
            self.next += 1;
            let here = solver.cells()[s].id;
            let want = self.goal[s];
            if here == want {
                continue;
            }
            let from = self.elem_slot[want as usize] as usize;
            solver.swap_slots(s, from);
            self.elem_slot[want as usize] = s as u32;
            self.elem_slot[here as usize] = from as u32;
            return true;
        }
        false
    }

    fn left(&self) -> usize {
        self.order.len() - self.next
    }
}

struct Worker<const D: usize> {
    solver: SwapSolver<D>,
    params: EngineParams,
    shared: Arc<Shared>,
    rx: Receiver<Cmd>,
    need_exact: bool,
    live: bool,
    reveal: Option<Reveal>,
    idle_rounds: u32,
    idle_since: Instant,
    anneal: Option<Anneal>,
    finishing: Option<Instant>,
    cost: f64,
    rounds: u64,
    window_start: Instant,
    window_attempted: u64,
    window_accepted: u64,
    last_publish: Instant,
    publish_gap: Duration,
    dirty: bool,
    /// What the front end has been given, and room for the next map.
    shown: Vec<u32>,
    next: Vec<u32>,
    // Rate limiting.
    budget: f64,
    last_refill: Instant,
    next_tick: Instant,
}

impl<const D: usize> Worker<D> {
    fn new(
        grid: Grid,
        elem_lab: Vec<[f32; D]>,
        target: Target<D>,
        params: EngineParams,
        shared: Arc<Shared>,
        rx: Receiver<Cmd>,
    ) -> Self {
        let solver = SwapSolver::new(grid, &elem_lab, target);
        drop(elem_lab);
        let cost = solver.total_cost(params.cost);
        let now = Instant::now();
        let mut worker = Self {
            solver,
            params,
            shared,
            rx,
            need_exact: params.mode == Mode::Exact,
            live: false,
            reveal: None,
            idle_rounds: 0,
            idle_since: now,
            anneal: None,
            finishing: None,
            cost,
            rounds: 0,
            window_start: now,
            window_attempted: 0,
            window_accepted: 0,
            last_publish: now,
            publish_gap: PUBLISH_EVERY,
            dirty: false,
            shown: (0..grid.len() as u32).collect(),
            next: Vec::with_capacity(grid.len()),
            budget: 0.0,
            last_refill: now,
            next_tick: now,
        };
        worker.start_anneal();
        worker
    }

    fn limited(&self) -> bool {
        self.params.moves_per_sec > 0.0
    }

    fn start_anneal(&mut self) {
        self.anneal = None;
        if self.params.anneal
            && !self.limited()
            && self.params.mode == Mode::Swap
            && self.finishing.is_none()
            && !self.live
        {
            let mean = self.cost / self.solver.grid().len() as f64;
            self.anneal = Some(Anneal {
                start_temperature: (mean * ANNEAL_HEAT).clamp(1e-4, 0.1) as f32,
                sweeps: 0.0,
                started: Instant::now(),
            });
        }
    }

    fn busy(&self) -> bool {
        !self.params.paused
            && match self.params.mode {
                Mode::Exact if !self.live => self.need_exact || self.reveal.is_some(),
                _ => !self.swaps_settled(),
            }
    }

    fn swaps_settled(&self) -> bool {
        self.anneal.is_none() && self.idle_rounds >= CONVERGED_AFTER && self.idle_since.elapsed() >= CONVERGED_IDLE
    }

    fn reset_idle(&mut self) {
        self.idle_rounds = 0;
        self.idle_since = Instant::now();
    }

    /// Something changed what "best" means: start over from the current state.
    fn restart(&mut self) {
        self.finishing = None;
        self.cost = self.solver.total_cost(self.params.cost);
        self.need_exact = self.params.mode == Mode::Exact && !self.live;
        self.reveal = None;
        self.start_anneal();
        self.reset_idle();
    }

    fn run(mut self) {
        loop {
            let wait = if !self.busy() {
                Some(Duration::from_millis(100))
            } else if self.limited() && !(self.params.mode == Mode::Exact && self.need_exact) {
                Some(self.next_tick.saturating_duration_since(Instant::now()))
            } else {
                None
            };
            let first = match wait {
                Some(d) if !d.is_zero() => match self.rx.recv_timeout(d) {
                    Ok(cmd) => Some(cmd),
                    Err(RecvTimeoutError::Timeout) => None,
                    Err(RecvTimeoutError::Disconnected) => return,
                },
                _ => self.rx.try_recv().ok(),
            };
            if let Some(cmd) = first {
                let mut pending_live = None;
                let mut handle = |this: &mut Self, cmd: Cmd| -> bool {
                    match cmd {
                        Cmd::RetargetLive(t) => {
                            pending_live = Some(t);
                            true
                        }
                        other => {
                            if let Some(t) = pending_live.take() {
                                this.apply_live(t);
                            }
                            this.apply(other)
                        }
                    }
                };
                if !handle(&mut self, cmd) {
                    return;
                }
                while let Ok(cmd) = self.rx.try_recv() {
                    if !handle(&mut self, cmd) {
                        return;
                    }
                }
                if let Some(t) = pending_live.take() {
                    self.apply_live(t);
                }
            }
            self.shared.interrupt.store(false, Ordering::Relaxed);

            if !self.busy() {
                self.flush();
                continue;
            }
            match self.params.mode {
                Mode::Exact if !self.live && self.need_exact => self.run_exact(),
                Mode::Exact if !self.live => self.run_reveal(),
                _ => self.run_swaps(),
            }
        }
    }

    fn apply_live(&mut self, t: Box<dyn Any + Send>) {
        let t = t
            .downcast::<Target<D>>()
            .expect("look size checked by Engine::retarget_live");
        self.follow();
        self.cost = self.solver.retarget_live(*t);
        self.reset_idle();
        self.last_refill = Instant::now();
        self.budget = self.budget.min(1.0);
        self.publish_status();
    }

    /// Drops everything that assumes a goal which stays put.
    fn follow(&mut self) {
        self.live = true;
        self.finishing = None;
        self.anneal = None;
        self.need_exact = false;
        self.reveal = None;
    }

    fn apply(&mut self, cmd: Cmd) -> bool {
        match cmd {
            Cmd::Params(p) => {
                let old = self.params;
                self.params = p;
                if p.cost != old.cost {
                    self.restart();
                } else {
                    if p.mode == Mode::Exact && old.mode != Mode::Exact {
                        self.need_exact = !self.live;
                    }
                    if p.mode != Mode::Exact {
                        self.reveal = None;
                    }
                    if p.anneal && !old.anneal {
                        self.start_anneal();
                    } else if !p.anneal || self.limited() {
                        self.anneal = None;
                    }
                    self.reset_idle();
                }
            }
            Cmd::Retarget(t) => {
                let t = t.downcast::<Target<D>>().expect("look size checked by Engine::retarget");
                self.live = false;
                self.solver.retarget(*t);
                self.restart();
            }
            Cmd::RetargetLive(t) => {
                self.apply_live(t);
                return true;
            }
            Cmd::Weights(w) => {
                self.solver.set_weights(&w);
                self.restart();
            }
            Cmd::Recolour(looks) => {
                let looks = looks
                    .downcast::<Vec<(u32, [f32; D])>>()
                    .expect("look size checked by Engine::recolour");
                self.solver.recolour(*looks);
                self.restart();
                self.anneal = None;
            }
            Cmd::RecolourLive(looks) => {
                let looks = looks
                    .downcast::<Vec<[f32; D]>>()
                    .expect("look size checked by Engine::recolour_live");
                self.follow();
                self.solver.set_looks(&looks);
                self.solver.reanchor();
                self.cost = self.solver.total_cost(self.params.cost);
                self.reset_idle();
            }
            Cmd::Place(ids) => {
                self.solver.set_assignment(&ids);
                self.solver.reanchor();
                self.anneal = None;
                self.reveal = None;
                self.cost = self.solver.total_cost(self.params.cost);
                self.dirty = true;
                self.reset_idle();
            }
            Cmd::Finish(on) => {
                self.finishing = on.then(Instant::now);
                self.anneal = None;
                self.reset_idle();
            }
            Cmd::Stop => return false,
        }
        self.last_refill = Instant::now();
        self.budget = self.budget.min(1.0);
        self.publish_status();
        true
    }

    /// Adds the allowance earned since the last call; capped so a pause does
    /// not turn into a burst.
    fn refill(&mut self) {
        let now = Instant::now();
        let rate = self.params.swaps_per_sec(self.solver.grid()) as f64;
        let earned = now.duration_since(self.last_refill).as_secs_f64() * rate;
        self.budget = (self.budget + earned).min(rate * 0.1 + 1.0);
        self.last_refill = now;
        self.next_tick = now + TICK;
    }

    fn run_exact(&mut self) {
        let grid = self.solver.grid();
        self.shared.exact_progress.store(0, Ordering::Relaxed);
        {
            let mut st = self.shared.status.lock().unwrap();
            st.exact_running = true;
            st.exact_started = Some(Instant::now());
            st.exact_total = grid.len();
        }
        let started = Instant::now();
        let anchors = self.solver.element_anchors();
        let result = hungarian::solve(
            grid,
            &self.solver.element_looks(),
            &anchors,
            &self.solver.target(),
            self.params.cost,
            &self.shared.exact_progress,
            &self.shared.interrupt,
        );
        self.shared.status.lock().unwrap().exact_running = false;
        let Some(goal) = result else { return };
        self.need_exact = false;
        self.shared.status.lock().unwrap().last_exact_secs = Some(started.elapsed().as_secs_f32());
        if self.limited() {
            self.reveal = Some(Reveal::new(&self.solver, goal, self.params.cost));
            self.last_refill = Instant::now();
            self.budget = 0.0;
        } else {
            self.solver.set_assignment(&goal);
            self.cost = self.solver.total_cost(self.params.cost);
            self.dirty = true;
        }
        self.flush();
    }

    fn run_reveal(&mut self) {
        let Some(mut reveal) = self.reveal.take() else { return };
        let mut moves = 0u64;
        let finished = if self.limited() && self.finishing.is_none() {
            self.refill();
            let mut done = false;
            while self.budget >= 1.0 {
                if !reveal.step(&mut self.solver) {
                    done = true;
                    break;
                }
                self.budget -= 1.0;
                moves += 1;
            }
            done || reveal.left() == 0
        } else {
            while reveal.step(&mut self.solver) {
                moves += 1;
            }
            true
        };
        self.window_accepted += moves;
        if moves > 0 {
            self.dirty = true;
        }
        if !finished {
            self.reveal = Some(reveal);
        }
        self.cost = self.solver.total_cost(self.params.cost);
        self.flush();
    }

    fn one_round(&mut self) {
        let temperature = match self.anneal.as_mut() {
            Some(a) => match a.temperature() {
                Some(t) => {
                    a.sweeps += 1.0;
                    t
                }
                None => {
                    self.anneal = None;
                    0.0
                }
            },
            None => 0.0,
        };
        let opts = RoundOpts {
            temperature,
            ..self.round_opts()
        };
        let st = self.solver.round(self.params.cost, opts);
        self.record(st);
    }

    fn round_opts(&self) -> RoundOpts {
        let floor = self.params.min_gain.max(0.0);
        let min_gain = match self.finishing {
            Some(since) => {
                let mean = (self.cost / self.solver.grid().len() as f64).max(1e-6);
                let base = (mean * FINISH_START).max(floor as f64);
                (base * 2f64.powf(since.elapsed().as_secs_f64() / FINISH_DOUBLING)) as f32
            }
            None => floor,
        };
        RoundOpts {
            temperature: 0.0,
            max_radius: self.params.radius_slots(self.solver.grid()),
            min_gain,
        }
    }

    fn record(&mut self, st: crate::swap::RoundStats) {
        self.rounds += 1;
        self.cost += st.delta;
        self.window_attempted += st.attempted;
        self.window_accepted += st.accepted;
        if st.accepted > 0 {
            self.dirty = true;
            self.reset_idle();
        } else {
            self.idle_rounds += 1;
        }
    }

    fn run_swaps(&mut self) {
        if self.limited() {
            self.refill();
            let started = Instant::now();
            while self.budget >= 1.0 && started.elapsed() < BATCH_BUDGET {
                let st = self.solver.best_swaps(self.params.cost, self.round_opts(), self.budget as usize);
                self.budget -= st.accepted as f64;
                self.record(st);
                if self.swaps_settled() {
                    break;
                }
            }
            self.flush();
            return;
        }
        let started = Instant::now();
        loop {
            self.one_round();
            if self.swaps_settled() || started.elapsed() >= BATCH_BUDGET || self.shared.interrupt.load(Ordering::Relaxed) {
                break;
            }
        }
        if self.last_publish.elapsed() >= self.publish_gap {
            self.flush();
        }
    }

    /// Publishes the assignment if it changed, and refreshes the status.
    fn flush(&mut self) {
        if self.dirty && self.anneal.is_none() {
            self.solver.ids_into(&mut self.next);
            let changed: Vec<usize> = self
                .next
                .par_chunks(ID_CHUNK)
                .zip(self.shown.par_chunks(ID_CHUNK))
                .enumerate()
                .filter(|(_, (a, b))| a != b)
                .map(|(c, _)| c)
                .collect();
            if !changed.is_empty() {
                let mut p = self.shared.published.lock().unwrap();
                for &c in &changed {
                    let r = c * ID_CHUNK..((c + 1) * ID_CHUNK).min(self.next.len());
                    p.ids[r.clone()].copy_from_slice(&self.next[r]);
                    p.dirty[c] = true;
                }
                drop(p);
                std::mem::swap(&mut self.shown, &mut self.next);
                self.shared.version.fetch_add(1, Ordering::Release);
            }
            let load = (changed.len() * ID_CHUNK) as f64 / PUBLISH_SLOTS as f64;
            self.publish_gap = PUBLISH_EVERY.mul_f64(load.max(1.0)).min(PUBLISH_MAX_GAP);
            self.dirty = false;
            self.last_publish = Instant::now();
        }
        self.publish_status();
    }

    fn publish_status(&mut self) {
        let elapsed = self.window_start.elapsed().as_secs_f64();
        let mut st = self.shared.status.lock().unwrap();
        st.cost = self.cost;
        st.rounds = self.rounds;
        st.converged = !self.busy();
        st.annealing = self.anneal.is_some();
        st.reveal_left = self.reveal.as_ref().map_or(0, Reveal::left);
        st.finishing = self.finishing.is_some();
        if elapsed >= 0.5 {
            st.attempted_per_sec = self.window_attempted as f64 / elapsed;
            st.accepted_per_sec = self.window_accepted as f64 / elapsed;
            self.window_start = Instant::now();
            self.window_attempted = 0;
            self.window_accepted = 0;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn wait_for(e: &Engine, version: u64) {
        let start = Instant::now();
        while e.version() < version {
            assert!(start.elapsed() < Duration::from_secs(10));
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    fn reversed(n: usize) -> (Vec<[f32; 3]>, Target) {
        let lab: Vec<[f32; 3]> = (0..n).map(|i| [i as f32 / n as f32, 0.0, 0.0]).collect();
        let tgt = Target::uniform(lab.iter().rev().copied().collect());
        (lab, tgt)
    }

    #[test]
    fn exact_mode_publishes_a_permutation() {
        let (lab, tgt) = reversed(64);
        let params = EngineParams {
            mode: Mode::Exact,
            cost: CostParams {
                distance_weight: 0.0,
                ..Default::default()
            },
            ..Default::default()
        };
        let e = Engine::new(Grid::new(8, 8), lab, tgt, params);
        wait_for(&e, 2);
        let ids = e.read_ids(|ids| ids.to_vec());
        assert_eq!(ids, (0..64u32).rev().collect::<Vec<_>>());
    }

    #[test]
    fn changes_rebuild_the_published_map() {
        // Several chunks wide, so runs of changed chunks get merged and split.
        let grid = Grid::new(128, 100);
        let lab: Vec<[f32; 3]> = (0..grid.len()).map(|i| [((i * 7919) % 1024) as f32 / 1024.0, 0.0, 0.0]).collect();
        let tgt = Target::uniform((0..grid.len()).map(|i| [(i % 128) as f32 / 128.0, 0.0, 0.0]).collect());
        let e = Engine::new(grid, lab, tgt, EngineParams::default());
        let mut mirror: Vec<u32> = (0..grid.len() as u32).collect();
        let start = Instant::now();
        while start.elapsed() < Duration::from_millis(500) || !e.status().converged {
            assert!(start.elapsed() < Duration::from_secs(20), "never settled");
            e.take_changes(|first, ids| mirror[first..first + ids.len()].copy_from_slice(ids));
            std::thread::sleep(Duration::from_millis(5));
        }
        e.take_changes(|first, ids| mirror[first..first + ids.len()].copy_from_slice(ids));
        assert_ne!(mirror, (0..grid.len() as u32).collect::<Vec<_>>(), "nothing was published");
        assert_eq!(mirror, e.read_ids(|ids| ids.to_vec()));
    }

    #[test]
    fn switching_scale_keeps_the_effect() {
        let grid = Grid::new(300, 200);
        let p = EngineParams {
            cost: CostParams {
                distance_weight: 0.7,
                relative: true,
                ..Default::default()
            },
            max_radius: 5.0,
            moves_per_sec: 900.0,
            ..Default::default()
        };
        let abs = p.with_relative(false, grid);
        assert!((abs.swaps_per_sec(grid) - p.swaps_per_sec(grid)).abs() < 1e-2);
        assert!((p.swaps_per_sec(grid) - 900.0 * 60_000.0 / 16_384.0).abs() < 1e-2);
        assert!((abs.cost.distance_factor(grid) - p.cost.distance_factor(grid)).abs() < 1e-9);
        assert_eq!(abs.radius_slots(grid), p.radius_slots(grid));
        assert_eq!(p.radius_slots(grid), 15);
        let back = abs.with_relative(true, grid);
        assert!((back.cost.distance_weight - 0.7).abs() < 1e-5);
        // Relative settings scale with the picture, absolute ones do not.
        let big = Grid::new(600, 400);
        assert_eq!(p.radius_slots(big), 30);
        assert_eq!(abs.radius_slots(big), 15);
        assert!((p.swaps_per_sec(big) / p.swaps_per_sec(grid) - 4.0).abs() < 1e-4);
        assert_eq!(abs.swaps_per_sec(big), abs.swaps_per_sec(grid));
        let same = Grid::new(128, 128);
        let unit = CostParams::default();
        let flipped = CostParams {
            relative: false,
            ..unit
        };
        assert_eq!(unit.distance_factor(same), flipped.distance_factor(same));
    }

    #[test]
    fn finish_winds_swaps_down() {
        let grid = Grid::new(32, 32);
        let lab: Vec<[f32; 3]> = (0..grid.len()).map(|i| [((i * 7919) % 1024) as f32 / 1024.0, 0.0, 0.0]).collect();
        let tgt = Target::uniform((0..grid.len()).map(|i| [(i % 32) as f32 / 32.0, 0.0, 0.0]).collect());
        let params = EngineParams {
            anneal: false,
            min_gain: 0.0,
            cost: CostParams {
                distance_weight: 0.0,
                relative: false,
                ..Default::default()
            },
            max_radius: 1.0,
            ..Default::default()
        };
        let e = Engine::new(grid, lab, tgt, params);
        std::thread::sleep(Duration::from_millis(100));
        e.finish(true);
        let start = Instant::now();
        while !e.status().converged {
            assert!(start.elapsed() < Duration::from_secs(15), "never settled");
            std::thread::sleep(Duration::from_millis(50));
        }
        assert!(e.status().finishing);
        let v = e.version();
        std::thread::sleep(Duration::from_millis(300));
        assert_eq!(e.version(), v, "no more swaps once finished");
    }

    #[test]
    fn min_gain_stops_small_swaps_and_resumes_when_lowered() {
        let grid = Grid::new(32, 32);
        let lab: Vec<[f32; 3]> = (0..grid.len()).map(|i| [((i * 7919) % 1024) as f32 / 1024.0, 0.0, 0.0]).collect();
        let tgt = Target::uniform((0..grid.len()).map(|i| [(i % 32) as f32 / 32.0, 0.0, 0.0]).collect());
        let mut params = EngineParams {
            anneal: false,
            min_gain: 0.05,
            cost: CostParams {
                distance_weight: 0.0,
                relative: false,
                ..Default::default()
            },
            ..Default::default()
        };
        let e = Engine::new(grid, lab, tgt, params);
        let start = Instant::now();
        while !e.status().converged {
            assert!(start.elapsed() < Duration::from_secs(15), "never settled at high min_gain");
            std::thread::sleep(Duration::from_millis(25));
        }
        let coarse_cost = e.status().cost;
        let v_settled = e.version();
        assert!(v_settled > 1, "large swaps should still happen");
        std::thread::sleep(Duration::from_millis(150));
        assert_eq!(e.version(), v_settled, "no swaps once settled");

        // Lowering the threshold wakes the solver and improves the result further.
        params.min_gain = 1e-4;
        e.set_params(params);
        let start = Instant::now();
        while e.version() == v_settled || !e.status().converged {
            assert!(start.elapsed() < Duration::from_secs(15), "never resumed and settled");
            std::thread::sleep(Duration::from_millis(25));
        }
        assert!(e.status().cost < coarse_cost, "lowering min_gain should lower cost");
    }

    #[test]
    fn retarget_live_tracks_streaming_frames_without_anneal_delay() {
        let grid = Grid::new(16, 16);
        let lab: Vec<[f32; 3]> = (0..grid.len()).map(|i| [i as f32 / grid.len() as f32, 0.0, 0.0]).collect();
        let tgt0 = Target::uniform(lab.clone());
        let params = EngineParams {
            anneal: true,
            min_gain: 1e-4,
            cost: CostParams {
                distance_weight: 0.0,
                ..Default::default()
            },
            ..Default::default()
        };
        let e = Engine::new(grid, lab.clone(), tgt0, params);
        // Burst several frames; stale ones coalesce and the latest is solved immediately.
        let reversed: Vec<[f32; 3]> = lab.iter().rev().copied().collect();
        for _ in 0..5 {
            e.retarget_live(Target::uniform(lab.clone()));
        }
        e.retarget_live(Target::uniform(reversed));
        let start = Instant::now();
        while start.elapsed() < Duration::from_secs(3) {
            if e.version() > 1 && e.status().cost < 0.5 {
                break;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        assert!(e.version() > 1, "live retarget should publish promptly without 500ms anneal");
        assert!(!e.status().annealing, "live retarget must not trigger annealing");
        assert!(e.status().cost < 0.5, "cost should drop rapidly: {}", e.status().cost);
    }

    #[test]
    fn slow_reveal_respects_the_rate() {
        let (lab, tgt) = reversed(64);
        let params = EngineParams {
            mode: Mode::Exact,
            cost: CostParams {
                distance_weight: 0.0,
                relative: false,
                ..Default::default()
            },
            moves_per_sec: 40.0,
            ..Default::default()
        };
        let e = Engine::new(Grid::new(8, 8), lab, tgt, params);
        // Reversal is 32 transpositions: ~0.8 s at 40 swaps/s.
        let start = Instant::now();
        wait_for(&e, 2);
        std::thread::sleep(Duration::from_millis(250));
        let partial = e.read_ids(|ids| ids.iter().enumerate().filter(|(s, &id)| id as usize == 63 - s).count());
        assert!(partial > 0 && partial < 64, "after 0.25 s: {partial} in place");
        while e.status().reveal_left > 0 || e.read_ids(|ids| ids[0]) != 63 {
            assert!(start.elapsed() < Duration::from_secs(5));
            std::thread::sleep(Duration::from_millis(10));
        }
        assert!(start.elapsed() > Duration::from_millis(500));
        let ids = e.read_ids(|ids| ids.to_vec());
        assert_eq!(ids, (0..64u32).rev().collect::<Vec<_>>());
    }
}
