use std::sync::mpsc::{Receiver, TryRecvError};
use std::sync::Arc;

use teekas_pixel_core::importance::contrast_weights;
use teekas_pixel_core::{color, Engine, EngineParams, Grid, Mode, Target};

use crate::images::Picture;
use crate::sim::{Looks, Sim};
use crate::tiles::{self, GridBy, TileOptions};
use crate::video::{self, LiveOptions, LiveSource, LiveTarget, PreparedFrame, Started};

pub const MAX_SIDE: u32 = 4096;
/// Tile grids are capped lower: the target is sampled per zone, and a million
/// tiles is already far more than the eye can follow.
pub const MAX_TILE_SIDE: u32 = 1024;

/// Runs `$body` with `$D` bound to the const look size `$dim`.
macro_rules! with_dim {
    ($dim:expr, $D:ident => $body:expr) => {
        match $dim {
            3 => {
                const $D: usize = 3;
                $body
            }
            12 => {
                const $D: usize = 12;
                $body
            }
            27 => {
                const $D: usize = 27;
                $body
            }
            48 => {
                const $D: usize = 48;
                $body
            }
            d => unreachable!("unsupported look size {d}"),
        }
    };
}

enum Prepared {
    Pixels(Vec<[u8; 3]>),
    Tiles(tiles::TileSet),
}

fn chunk<const D: usize>(flat: &[f32]) -> Vec<[f32; D]> {
    flat.as_chunks::<D>().0.to_vec()
}

/// One running rearrangement: elements on the GPU, solver on the CPU.
pub struct Session {
    pub grid: Grid,
    /// Width / height of the target picture.
    pub aspect: f32,
    pub sim: Sim,
    pub engine: Engine,
    /// Floats per look.
    dim: usize,
    /// Per slot: the look of A and of B, and their mean colours.
    source_looks: Vec<f32>,
    target_looks: Vec<f32>,
    source_mean: Vec<[f32; 3]>,
    target_mean: Vec<[f32; 3]>,
    /// Building B (true) or going back to A (false).
    pub heading_to_target: bool,
    /// Starting slot of each element (`elem -> slot`) for the current transition,
    /// used by `replay()`.
    start_slots: Vec<u32>,
    /// Resets the melt timer when the solver publishes its first assignment for
    /// the current direction, so annealing or an exact solve does not eat the ramp.
    waiting_first_publish: bool,
    importance: f32,
    seen_version: u64,
    /// Pictures of the folder that could not be read.
    pub skipped: usize,
    /// Active video file or webcam stream when target B is dynamic.
    live: Option<LiveTarget>,
    live_opts: LiveOptions,
    /// The stream being restarted in the background, with the options it gets.
    restarting: Option<(LiveOptions, Receiver<Started>)>,
    /// A failed restart: the error and the options still in effect.
    live_failure: Option<(String, LiveOptions)>,
}

impl Session {
    /// Grid size follows the target's aspect ratio (width / height).
    pub fn grid_for(aspect: f32, width: u32, max_side: u32) -> Grid {
        let width = width.clamp(2, max_side);
        let height = ((width as f32 / aspect).round() as u32).clamp(2, max_side);
        Grid::new(width, height)
    }

    /// The grid a session with these settings gets; `pictures` is how many
    /// the source folder holds.
    pub fn plan_grid(source: &Picture, aspect: f32, width: u32, opts: TileOptions, pictures: usize) -> Grid {
        match source {
            Picture::Folder(_) if opts.grid_by == GridBy::Count => {
                tiles::grid_for_count(pictures, aspect, MAX_TILE_SIDE)
            }
            Picture::Folder(_) => Self::grid_for(aspect, width, MAX_TILE_SIDE),
            _ => Self::grid_for(aspect, width, MAX_SIDE),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new(
        device: Arc<wgpu::Device>,
        queue: Arc<wgpu::Queue>,
        format: wgpu::TextureFormat,
        source: &Picture,
        target: &Picture,
        width: u32,
        params: EngineParams,
        importance: f32,
        opts: TileOptions,
        live_opts: LiveOptions,
    ) -> Result<Self, String> {
        let (aspect, live_spec) = match target {
            Picture::Video(path) => {
                let info = video::probe_video(path)?;
                (info.aspect(), Some((LiveSource::File(path.clone()), info.fps)))
            }
            Picture::Camera(name) => (
                video::probe_camera(name).map_or(video::DEFAULT_CAMERA_ASPECT, |i| i.aspect()),
                Some((LiveSource::Camera(name.clone()), 30.0)),
            ),
            _ => (target.aspect()?, None),
        };
        let files = match source {
            Picture::Folder(dir) => Some(tiles::list_images(dir)?),
            _ => None,
        };
        let zones = if files.is_some() { opts.zones } else { 1 };
        let grid = Self::plan_grid(source, aspect, width, opts, files.as_ref().map_or(0, Vec::len));

        enum TargetInit {
            Static(Vec<[u8; 3]>),
            Live(LiveTarget, PreparedFrame),
        }

        let (prepared, target_init) = std::thread::scope(|sc| {
            let tgt = sc.spawn(|| match &live_spec {
                Some((src, fps)) => {
                    LiveTarget::start(src.clone(), grid, zones, *fps, importance, live_opts)
                        .map(|(live, first)| TargetInit::Live(live, first))
                }
                None => target
                    .pixels(grid.width * zones, grid.height * zones)
                    .map(TargetInit::Static),
            });
            let src = match &files {
                Some(files) => {
                    let seed = std::time::SystemTime::now()
                        .duration_since(std::time::UNIX_EPOCH)
                        .map_or(0, |d| d.as_nanos() as u64);
                    let arrangement = tiles::arrange(files.len(), grid.len(), opts.order, seed);
                    tiles::load(files, &arrangement, opts).map(Prepared::Tiles)
                }
                None => source.pixels(grid.width, grid.height).map(Prepared::Pixels),
            };
            (src, tgt.join().expect("target decoding panicked"))
        });
        let (prepared, target_init) = (prepared?, target_init?);
        let (sim, source_looks, skipped) = match &prepared {
            Prepared::Tiles(set) => {
                let looks = set
                    .tile_of
                    .iter()
                    .flat_map(|&t| set.tiles[t as usize].look.iter().copied())
                    .collect();
                let sim = Sim::new(device, queue, format, grid.width, grid.height, Looks::Tiles(set))?;
                (sim, looks, set.skipped.len())
            }
            Prepared::Pixels(rgb) => {
                let looks = color::to_oklab(rgb).into_flattened();
                let sim = Sim::new(device, queue, format, grid.width, grid.height, Looks::Colors(rgb))?;
                (sim, looks, 0)
            }
        };
        let source_mean = tiles::mean_colours(&source_looks, zones);
        let (live, target_looks, target_mean, weight) = match target_init {
            TargetInit::Static(target_rgb) => {
                let looks = tiles::slot_looks(grid, zones, &color::to_oklab(&target_rgb));
                let mean = tiles::mean_colours(&looks, zones);
                let weight = contrast_weights(grid, &mean, importance);
                (None, looks, mean, weight)
            }
            TargetInit::Live(live, first) => (Some(live), first.looks, first.mean, first.weight),
        };
        let dim = 3 * (zones * zones) as usize;
        let mut init_params = params;
        if live.is_some() {
            // Live streams need immediate responsiveness, not a 500 ms silent anneal.
            init_params.mode = Mode::Swap;
            init_params.anneal = false;
        }
        let engine = with_dim!(dim, D => Engine::new(
            grid,
            chunk::<D>(&source_looks),
            Target { lab: chunk::<D>(&target_looks), weight },
            init_params,
        ));
        Ok(Self {
            grid,
            aspect,
            sim,
            engine,
            dim,
            source_looks,
            target_looks,
            source_mean,
            target_mean,
            heading_to_target: true,
            start_slots: (0..grid.len() as u32).collect(),
            waiting_first_publish: true,
            importance,
            seen_version: 1,
            skipped,
            live,
            live_opts,
            restarting: None,
            live_failure: None,
        })
    }

    /// Floats per look: 3 for pixels, 3 per zone for tiles.
    pub fn dim(&self) -> usize {
        self.dim
    }

    pub fn is_live(&self) -> bool {
        self.live.is_some()
    }

    pub fn live_frames(&self) -> u64 {
        self.live.as_ref().map_or(0, LiveTarget::frames)
    }

    pub fn live_error(&self) -> Option<String> {
        self.live.as_ref().and_then(LiveTarget::error)
    }

    /// Applies loop / mirror by restarting the stream in the background; the
    /// old stream keeps playing until the new one delivers its first frame.
    pub fn set_live_options(&mut self, opts: LiveOptions) {
        if opts == self.live_opts {
            return;
        }
        self.live_opts = opts;
        let Some(live) = &self.live else { return };
        if live.needs_restart(opts) {
            let pending_differs = self
                .restarting
                .as_ref()
                .is_none_or(|(o, _)| o.looping != opts.looping || o.mirror != opts.mirror);
            if pending_differs {
                let effective = LiveOptions {
                    paused: opts.paused || !self.heading_to_target,
                    ..opts
                };
                self.restarting = Some((opts, live.restart(effective)));
            }
        } else {
            self.restarting = None;
        }
        if let Some(live) = &self.live {
            live.set_paused(opts.paused || !self.heading_to_target);
            live.set_speed(opts.speed);
        }
    }

    /// A restart that failed since the last call: the error and the options
    /// that are still in effect.
    pub fn take_live_failure(&mut self) -> Option<(String, LiveOptions)> {
        self.live_failure.take()
    }

    fn poll_restart(&mut self) {
        let Some((_, rx)) = &self.restarting else { return };
        match rx.try_recv() {
            Ok(Ok((live, first))) => {
                self.restarting = None;
                live.set_paused(self.live_opts.paused || !self.heading_to_target);
                live.set_speed(self.live_opts.speed);
                self.live = Some(live);
                self.target_looks = first.looks;
                self.target_mean = first.mean;
                if self.heading_to_target {
                    with_dim!(self.dim, D => self.engine.retarget_live(Target {
                        lab: chunk::<D>(&self.target_looks),
                        weight: first.weight,
                    }));
                }
            }
            Ok(Err(e)) => {
                self.restarting = None;
                let kept = self.live.as_ref().map_or(self.live_opts, |l| l.options_in_effect(self.live_opts));
                self.live_opts = kept;
                self.live_failure = Some((e, kept));
            }
            Err(TryRecvError::Empty) => {}
            Err(TryRecvError::Disconnected) => self.restarting = None,
        }
    }

    /// Feeds the latest live video/camera frame (if any) into the solver, and
    /// uploads the solver's latest assignment if it changed.
    pub fn sync(&mut self) -> bool {
        self.poll_restart();
        if self.heading_to_target {
            if let Some(frame) = self.live.as_ref().and_then(LiveTarget::take_latest) {
                self.target_looks = frame.looks;
                self.target_mean = frame.mean;
                with_dim!(self.dim, D => self.engine.retarget_live(Target {
                    lab: chunk::<D>(&self.target_looks),
                    weight: frame.weight,
                }));
            }
        }
        let v = self.engine.version();
        if v == self.seen_version {
            return false;
        }
        self.seen_version = v;
        if self.waiting_first_publish {
            self.waiting_first_publish = false;
            self.sim.reset_age();
        }
        let sim = &mut self.sim;
        self.engine.take_changes(|first, ids| sim.upload_ids(first, ids));
        true
    }

    fn active_mean(&self) -> &[[f32; 3]] {
        if self.heading_to_target {
            &self.target_mean
        } else {
            &self.source_mean
        }
    }

    /// Build B (`true`) or flow back into A (`false`).
    pub fn head_to(&mut self, to_target: bool) {
        if to_target != self.heading_to_target {
            let start = &mut self.start_slots;
            self.engine.read_ids(|slot_to_elem| {
                for (slot, &elem) in slot_to_elem.iter().enumerate() {
                    start[elem as usize] = slot as u32;
                }
            });
        }
        self.heading_to_target = to_target;
        if let Some(live) = &self.live {
            live.set_paused(self.live_opts.paused || !to_target);
        }
        self.waiting_first_publish = true;
        self.sim.reset_age();
        let looks = if to_target { &self.target_looks } else { &self.source_looks };
        let weight = contrast_weights(self.grid, self.active_mean(), self.importance);
        if to_target && self.live.is_some() {
            with_dim!(self.dim, D => self.engine.retarget_live(Target { lab: chunk::<D>(looks), weight }));
        } else {
            with_dim!(self.dim, D => self.engine.retarget(Target { lab: chunk::<D>(looks), weight }));
        }
    }

    /// Places all particles back at the start of the current transition and
    /// replays the morph smoothly toward the current assignment.
    pub fn replay(&mut self) {
        self.waiting_first_publish = false;
        self.sim.reset_positions(&self.start_slots);
    }

    /// Starts generation over from clean picture A without reloading images
    /// from disk (used when starting a recording in fast swap mode).
    pub fn restart_from_scratch(&mut self, mut params: EngineParams) {
        self.heading_to_target = true;
        self.start_slots = (0..self.grid.len() as u32).collect();
        self.waiting_first_publish = true;
        self.seen_version = 1;
        self.sim.reset_to_identity();
        if let Some(live) = &self.live {
            if !live.is_camera() {
                // Its first frame retargets the new engine once it arrives.
                self.restarting = Some((self.live_opts, live.restart(self.live_opts)));
            } else {
                live.set_paused(self.live_opts.paused);
            }
            params.mode = Mode::Swap;
            params.anneal = false;
        }
        let weight = contrast_weights(self.grid, &self.target_mean, self.importance);
        let grid = self.grid;
        self.engine = with_dim!(self.dim, D => Engine::new(
            grid,
            chunk::<D>(&self.source_looks),
            Target { lab: chunk::<D>(&self.target_looks), weight },
            params,
        ));
    }

    pub fn set_importance(&mut self, strength: f32) {
        if strength != self.importance {
            self.importance = strength;
            if let Some(live) = &self.live {
                live.set_importance(strength);
            }
            self.engine.set_weights(contrast_weights(self.grid, self.active_mean(), strength));
        }
    }
}
