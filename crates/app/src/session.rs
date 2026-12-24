use std::sync::mpsc::{Receiver, TryRecvError};
use std::sync::Arc;
use std::time::{Duration, Instant};

use rand::{rngs::SmallRng, Rng, SeedableRng};
use rayon::prelude::*;
use teekas_pixel_core::importance::contrast_weights;
use teekas_pixel_core::swap::{RoundOpts, SwapSolver};
use teekas_pixel_core::{color, CostParams, Engine, EngineParams, Grid, Mode, Target};

use crate::blocks::Block;
use crate::drawing::{Brush, Canvas, Drawing, PAPER};
use crate::facing::{self, Facing, Headings};
use crate::images::{Picture, Side};
use crate::minecraft::{self, Card, Cast, Export, Kinds, Mob};
use crate::sim::{Looks, Physics, Sim};
use crate::tiles::{self, GridBy, Order, TileOptions};
use crate::video::{self, LiveOptions, LiveSource, LiveStream, PreparedFrame, Started};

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
    Live(LiveStream, PreparedFrame),
    Tiles(tiles::TileSet),
    Mobs(tiles::TileSet, Cast),
}

/// Turns a `slot -> element` map into `element -> slot`.
fn places(slot_to_elem: &[u32]) -> Vec<u32> {
    let mut out = vec![0; slot_to_elem.len()];
    for (slot, &e) in slot_to_elem.iter().enumerate() {
        out[e as usize] = slot as u32;
    }
    out
}

fn chunk<const D: usize>(flat: &[f32]) -> Vec<[f32; D]> {
    flat.as_chunks::<D>().0.to_vec()
}

/// Pictures a folder source holds.
enum Collection {
    Files(Vec<std::path::PathBuf>),
    Mobs(Vec<Mob>),
}

impl Collection {
    fn len(&self) -> usize {
        match self {
            Collection::Files(f) => f.len(),
            Collection::Mobs(m) => m.len(),
        }
    }
}

/// Settings for a goal that keeps changing: it needs an immediate response,
/// not a 500 ms silent anneal or an exact solve.
fn following(params: EngineParams) -> EngineParams {
    EngineParams {
        mode: Mode::Swap,
        anneal: false,
        ..params
    }
}

/// Aspect of a live picture and how to open its stream; `None` for the rest.
fn probe(picture: &Picture) -> Result<Option<(f32, LiveSource, f32)>, String> {
    Ok(match picture {
        Picture::Video(path) => {
            let info = video::probe_video(path)?;
            Some((info.aspect(), LiveSource::File(path.clone()), info.fps))
        }
        Picture::Camera(name) => {
            let aspect = video::probe_camera(name).map_or(video::DEFAULT_CAMERA_ASPECT, |i| i.aspect());
            Some((aspect, LiveSource::Camera(name.clone()), 30.0))
        }
        _ => None,
    })
}

/// A video or webcam standing for A or B.
struct Feed {
    stream: LiveStream,
    opts: LiveOptions,
    /// Paused because nobody needs its frames now.
    held: bool,
    /// The stream being restarted in the background, with the options it gets.
    restarting: Option<(LiveOptions, Receiver<Started>)>,
    /// A failed restart: the error and the options still in effect.
    failure: Option<(String, LiveOptions)>,
}

impl Feed {
    fn new(stream: LiveStream, opts: LiveOptions) -> Self {
        Self {
            stream,
            opts,
            held: false,
            restarting: None,
            failure: None,
        }
    }

    fn update_stream(&self) {
        self.stream.set_paused(self.opts.paused || self.held);
        self.stream.set_mirror(self.opts.mirror);
        self.stream.set_speed(self.opts.speed);
    }

    fn hold(&mut self, held: bool) {
        self.held = held;
        self.update_stream();
    }

    /// Applies loop by restarting the stream in the background; the old
    /// stream keeps playing until the new one delivers its first frame.
    fn set_options(&mut self, opts: LiveOptions) {
        if opts == self.opts {
            return;
        }
        self.opts = opts;
        if self.stream.needs_restart(opts) {
            let pending_differs = self
                .restarting
                .as_ref()
                .is_none_or(|(o, _)| o.looping != opts.looping);
            if pending_differs {
                self.restart();
            }
        } else {
            self.restarting = None;
        }
        self.update_stream();
    }

    fn restart(&mut self) {
        let effective = LiveOptions {
            paused: self.opts.paused || self.held,
            ..self.opts
        };
        self.restarting = Some((self.opts, self.stream.restart(effective)));
    }

    /// Plays from the beginning; a camera just keeps going.
    fn rewind(&mut self) {
        if !self.stream.is_camera() {
            self.restart();
        }
    }

    /// The newest frame since the last call.
    fn poll(&mut self) -> Option<PreparedFrame> {
        if let Some((_, rx)) = &self.restarting {
            match rx.try_recv() {
                Ok(Ok((stream, first))) => {
                    self.restarting = None;
                    self.stream = stream;
                    self.update_stream();
                    return Some(first);
                }
                Ok(Err(e)) => {
                    self.restarting = None;
                    self.opts = self.stream.options_in_effect(self.opts);
                    self.failure = Some((e, self.opts));
                }
                Err(TryRecvError::Empty) => {}
                Err(TryRecvError::Disconnected) => self.restarting = None,
            }
        }
        self.stream.take_latest()
    }
}

/// Longest time spent on handing out the colours of one frame.
const PALETTE_BUDGET: Duration = Duration::from_millis(5);

/// Hands the pixels of a streamed A to the elements. Every pixel goes to
/// exactly one element, the one whose colour it changes least, so what is
/// already built survives the next frame.
struct Palette {
    /// "Slots" are elements, "elements" are pixels of the frame.
    solver: SwapSolver,
    /// Per element: its colour.
    looks: Vec<[f32; 3]>,
    pixel_of: Vec<u32>,
}

impl Palette {
    /// Element `i` starts with pixel `i`.
    fn new(grid: Grid, looks: &[f32]) -> Self {
        let looks = chunk::<3>(looks);
        Self {
            solver: SwapSolver::new(grid, &looks, Target::uniform(looks.clone())),
            pixel_of: (0..grid.len() as u32).collect(),
            looks,
        }
    }

    fn take(&mut self, frame: &[f32]) {
        let started = Instant::now();
        let frame = chunk::<3>(frame);
        self.solver.set_looks(&frame);
        self.solver.retarget(Target::uniform(std::mem::take(&mut self.looks)));
        let colour_only = CostParams {
            distance_weight: 0.0,
            ..Default::default()
        };
        let opts = RoundOpts {
            min_gain: 1e-4,
            ..Default::default()
        };
        while started.elapsed() < PALETTE_BUDGET {
            self.solver.round(colour_only, opts);
        }
        self.solver.ids_into(&mut self.pixel_of);
        self.keep(&frame);
    }

    /// Lets every element keep its pixel through a new frame.
    fn keep(&mut self, frame: &[[f32; 3]]) {
        self.looks = self.pixel_of.iter().map(|&p| frame[p as usize]).collect();
    }

    /// The `slot -> element` map with every element at its pixel's place.
    fn home(&self) -> Vec<u32> {
        let mut out = vec![0; self.pixel_of.len()];
        for (e, &p) in self.pixel_of.iter().enumerate() {
            out[p as usize] = e as u32;
        }
        out
    }
}

/// The user's drawing standing for A or B.
struct Drawn {
    side: Side,
    canvas: Canvas,
    /// Colour weights of the drawn B; unused for a drawn A.
    weight: Vec<f32>,
    /// The solver has not been told about the latest strokes in its target.
    dirty: bool,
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
    /// Per slot: the look of A and of B.
    source_looks: Vec<f32>,
    target_looks: Vec<f32>,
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
    /// Streams behind A and B when they are a video or a webcam.
    source_feed: Option<Feed>,
    target_feed: Option<Feed>,
    /// Colours of a streamed A, and the pixels of its latest frame.
    palette: Option<(Palette, Vec<[u8; 3]>)>,
    /// The mobs when A is made of them.
    cast: Option<Cast>,
    headings: Option<Headings>,
    /// Every kind of mob A could be made of; empty for other sources.
    pub cards: Vec<Card>,
    drawn: Option<Drawn>,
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
            Picture::Mobs(_) => Self::grid_for(aspect, width, minecraft::MAX_SIDE),
            _ if opts.cuts(source) => Self::grid_for(aspect, width, MAX_TILE_SIDE),
            _ => Self::grid_for(aspect, width, MAX_SIDE),
        }
    }

    /// Width / height of the picture a session builds: the target's, or for a
    /// drawing over A that of A.
    pub fn aspect_of(source: &Picture, target: &Picture) -> Result<f32, String> {
        match (source, target) {
            (s, Picture::Drawing(_)) if s.is_collection() => Ok(1.0),
            (_, Picture::Drawing(_)) => source.aspect(),
            _ => target.aspect(),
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
        kinds: &Kinds,
        floor: &Block,
        live_opts: [LiveOptions; 2],
    ) -> Result<Self, String> {
        let source_live = probe(source)?;
        let target_live = probe(target)?;
        let aspect = match (&source_live, &target_live, target) {
            (_, Some((aspect, ..)), _) | (Some((aspect, ..)), _, Picture::Drawing(_)) => *aspect,
            _ => Self::aspect_of(source, target)?,
        };
        let files = match source {
            Picture::Folder(dir) => Some(Collection::Files(tiles::list_images(dir)?)),
            Picture::Mobs(dir) => Some(Collection::Mobs(minecraft::list(dir, opts.shrink)?)),
            _ => None,
        };
        let zones = if files.is_some() || opts.cuts(source) { opts.zones } else { 1 };
        let grid = Self::plan_grid(source, aspect, width, opts, files.as_ref().map_or(0, Collection::len));

        enum TargetInit {
            Static(Vec<[u8; 3]>),
            Live(LiveStream, PreparedFrame),
            Drawn(Canvas),
        }

        let seed = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos() as u64);
        let bare = minecraft::bare_tile(floor, opts);
        let (prepared, target_init) = std::thread::scope(|sc| {
            let tgt = sc.spawn(|| match (&target_live, target) {
                (_, Picture::Drawing(d)) => {
                    Ok(TargetInit::Drawn(d.render(grid.width * zones, grid.height * zones)))
                }
                (Some((_, src, fps)), _) => {
                    LiveStream::start(src.clone(), grid, zones, *fps, importance, live_opts[Side::Target as usize])
                        .map(|(live, first)| TargetInit::Live(live, first))
                }
                (None, _) => target
                    .pixels(grid.width * zones, grid.height * zones)
                    .map(TargetInit::Static),
            });
            let src = match (&files, &source_live) {
                (Some(files), _) => {
                    match files {
                        Collection::Files(files) => {
                            let arrangement = tiles::arrange(files.len(), grid.len(), opts.order, seed);
                            tiles::load(files, &arrangement, opts.tile_px, |p| tiles::load_tile(p, opts.tile_px, opts.zones))
                                .map(Prepared::Tiles)
                        }
                        Collection::Mobs(mobs) => {
                            // Every kind once; the crowd is chosen when B is known.
                            let once: Vec<u32> = (0..mobs.len() as u32).collect();
                            tiles::load(mobs, &once, opts.tile_px, |m| minecraft::load_tile(m, &bare, opts)).and_then(|set| {
                                match set.skipped.first() {
                                    Some(e) => Err(e.clone()),
                                    None => {
                                        let cast = Cast {
                                            mobs: mobs.clone(),
                                            of: Vec::new(),
                                            floor: floor.id.clone(),
                                        };
                                        Ok(Prepared::Mobs(set, cast))
                                    }
                                }
                            })
                        }
                    }
                }
                (None, Some((_, src, fps))) => {
                    LiveStream::start(src.clone(), grid, zones, *fps, 0.0, live_opts[Side::Source as usize])
                        .map(|(stream, first)| Prepared::Live(stream, first))
                }
                (None, None) if opts.cuts(source) => tiles::cut(source, grid, opts).map(Prepared::Tiles),
                (None, None) => source.pixels(grid.width, grid.height).map(Prepared::Pixels),
            };
            (src, tgt.join().expect("target decoding panicked"))
        });
        let (mut prepared, target_init) = (prepared?, target_init?);
        // Which way mobs face in a still B, when its contours decide.
        let mut field = Vec::new();
        // Looks of a still B, as far as A can show it.
        let still = match &target_init {
            TargetInit::Static(rgb) => {
                let mut looks = tiles::slot_looks(grid, zones, &color::to_oklab(rgb));
                if let Prepared::Mobs(set, _) = &prepared {
                    if opts.facing == Facing::Lines {
                        field = facing::contours(grid, &tiles::mean_colours(&looks, zones));
                        looks = facing::turned_target(grid, zones, &looks, &field);
                    }
                    minecraft::through_floor(&mut looks, &minecraft::cover(&set.tiles, &bare, zones), &bare);
                }
                Some(looks)
            }
            _ => None,
        };
        let mut cards = Vec::new();
        let mut headings = None;
        if let Prepared::Mobs(set, cast) = &mut prepared {
            let any_heading = opts.facing == Facing::Random;
            let turned: Vec<Vec<Vec<f32>>> = set
                .tiles
                .par_iter()
                .map(|t| match opts.facing {
                    Facing::Straight | Facing::Lines => vec![t.look.clone()],
                    Facing::Random | Facing::Colour => facing::turned_looks(t, &bare, zones),
                })
                .collect();
            let free: Vec<&[Vec<f32>]> = turned.iter().map(|l| if any_heading { &l[..1] } else { &l[..] }).collect();
            let chosen = kinds.choose(&cast.mobs, &free, still.as_deref())?;
            let of = match &still {
                Some(looks) if opts.suit => minecraft::suit(&turned, &chosen, any_heading, looks, seed),
                _ => {
                    let mut rng = SmallRng::seed_from_u64(seed);
                    tiles::arrange(chosen.len(), grid.len(), Order::Random, seed)
                        .into_iter()
                        .map(|i| (chosen[i as usize], rng.gen_range(0..turned[0].len()) as u8))
                        .collect()
                }
            };
            cast.of = of.iter().map(|m| m.0).collect();
            set.tile_of = cast.of.clone();
            cards = minecraft::cards(cast, &set.tiles, &bare, &chosen, zones);
            set.floor = Some(bare);
            headings = Some(Headings::new(opts.facing, turned, of, seed));
        }
        let (sim, source_looks, skipped) = match &prepared {
            Prepared::Tiles(set) | Prepared::Mobs(set, _) => {
                let looks = match &headings {
                    Some(h) => h.of.iter().flat_map(|&(kind, turn)| h.looks[kind as usize][turn as usize].iter().copied()).collect(),
                    None => set
                        .tile_of
                        .iter()
                        .flat_map(|&t| set.tiles[t as usize].look.iter().copied())
                        .collect(),
                };
                let mut sim = Sim::new(device, queue, format, grid.width, grid.height, Looks::Tiles(set))?;
                if let Some(h) = &headings {
                    sim.turn(&h.start);
                    sim.face(&h.start);
                }
                (sim, looks, set.skipped.len())
            }
            Prepared::Pixels(rgb) => {
                let looks = color::to_oklab(rgb).into_flattened();
                let sim = Sim::new(device, queue, format, grid.width, grid.height, Looks::Colors(rgb))?;
                (sim, looks, 0)
            }
            Prepared::Live(_, first) => {
                let sim = Sim::new(device, queue, format, grid.width, grid.height, Looks::Colors(&first.rgb))?;
                (sim, first.looks.clone(), 0)
            }
        };
        let mut cast = None;
        let (source_feed, palette) = match prepared {
            Prepared::Live(stream, first) => (
                Some(Feed::new(stream, live_opts[Side::Source as usize])),
                Some((Palette::new(grid, &source_looks), first.rgb)),
            ),
            Prepared::Mobs(_, c) => {
                cast = Some(c);
                (None, None)
            }
            _ => (None, None),
        };
        let mut drawn = match source {
            Picture::Drawing(d) => Some(Drawn {
                side: Side::Source,
                canvas: d.render(grid.width, grid.height),
                weight: Vec::new(),
                dirty: false,
            }),
            _ => None,
        };
        let (target_feed, target_looks, weight) = match target_init {
            TargetInit::Static(_) => {
                let looks = still.expect("made for every still target");
                let weight = contrast_weights(grid, &tiles::mean_colours(&looks, zones), importance);
                (None, looks, weight)
            }
            TargetInit::Live(stream, first) => (
                Some(Feed::new(stream, live_opts[Side::Target as usize])),
                first.looks,
                first.weight,
            ),
            TargetInit::Drawn(canvas) => {
                let (looks, weight) = canvas.over(grid, zones, &source_looks);
                drawn = Some(Drawn {
                    side: Side::Target,
                    canvas,
                    weight: weight.clone(),
                    dirty: false,
                });
                (None, looks, weight)
            }
        };
        if let Some(h) = headings.as_mut().filter(|h| h.facing == Facing::Lines) {
            h.field = if field.is_empty() { facing::contours(grid, &tiles::mean_colours(&target_looks, zones)) } else { field };
        }
        let dim = 3 * (zones * zones) as usize;
        let moving = source_feed.is_some()
            || target_feed.is_some()
            || drawn.as_ref().is_some_and(|d| d.side == Side::Target);
        let engine = with_dim!(dim, D => Engine::new(
            grid,
            chunk::<D>(&source_looks),
            Target { lab: chunk::<D>(&target_looks), weight },
            if moving { following(params) } else { params },
        ));
        Ok(Self {
            grid,
            aspect,
            sim,
            engine,
            dim,
            source_looks,
            target_looks,
            heading_to_target: true,
            start_slots: (0..grid.len() as u32).collect(),
            waiting_first_publish: true,
            importance,
            seen_version: 1,
            skipped,
            source_feed,
            target_feed,
            palette,
            cast,
            headings,
            cards,
            drawn,
        })
    }

    /// Floats per look: 3 for pixels, 3 per zone for tiles.
    pub fn dim(&self) -> usize {
        self.dim
    }

    /// The mobs running from A to where the solver wants them now, for the
    /// Minecraft mod; `None` when A is not made of mobs or B is not still.
    pub fn mob_export(&self, physics: Physics, speed: f32) -> Option<Export> {
        if !self.heading_to_target || self.target_feed.is_some() {
            return None;
        }
        let headings = self.headings.as_ref()?;
        let slots = self.engine.read_ids(|ids| ids.to_vec());
        Some(Export {
            grid: self.grid,
            cast: self.cast.clone()?,
            headings: [headings.start.clone(), headings.in_target(&places(&slots), &self.target_looks)],
            slots,
            physics,
            speed,
        })
    }

    pub fn is_live(&self) -> bool {
        self.source_feed.is_some() || self.target_feed.is_some()
    }

    /// Which picture the user's drawing stands for, if any.
    pub fn drawn(&self) -> Option<Side> {
        self.drawn.as_ref().map(|d| d.side)
    }

    /// What the solver builds, B (`to_target`) or A, keeps changing: a stream
    /// is involved, or a drawing in progress.
    fn moving(&self, to_target: bool) -> bool {
        self.source_feed.is_some() || (to_target && (self.target_feed.is_some() || self.drawn() == Some(Side::Target)))
    }

    /// Paints a line on the drawing. Paint on A lands on the elements that are
    /// under the brush now, wherever they came from.
    pub fn paint(&mut self, brush: Brush, from: [f32; 2], to: [f32; 2]) {
        let Some(drawn) = &mut self.drawn else { return };
        let covered = drawn.canvas.segment(brush, from, to);
        drawn.dirty = true;
        if drawn.side == Side::Target {
            if !self.heading_to_target {
                self.head_to(true);
            }
            return;
        }
        let rgb = brush.color.unwrap_or(PAPER);
        let lab = color::srgb8_to_oklab(rgb);
        for &slot in &covered {
            self.source_looks[slot * 3..slot * 3 + 3].copy_from_slice(&lab);
        }
        let hit: Vec<(u32, [u8; 3])> = self
            .engine
            .read_ids(|ids| covered.iter().map(|&slot| (ids[slot], rgb)).collect());
        let changed = self.sim.recolour(hit);
        if !changed.is_empty() {
            self.engine.recolour(changed.into_iter().map(|(id, _)| (id, lab)).collect());
        }
    }

    /// Shows a drawing that changed by more than new strokes. For a drawn A
    /// the elements go back to their places, since paint has moved with them.
    pub fn redraw(&mut self, drawing: &Drawing, params: EngineParams) {
        let Some(drawn) = &mut self.drawn else { return };
        drawn.canvas = drawing.render(drawn.canvas.width(), drawn.canvas.height());
        drawn.dirty = true;
        if drawn.side == Side::Source {
            self.source_looks = color::to_oklab(&drawn.canvas.on_paper()).into_flattened();
            self.restart_from_scratch(params);
        }
    }

    /// Hands strokes to the solver when they are part of what it builds.
    fn send_drawing(&mut self) {
        let zones = self.zones();
        let Some(drawn) = &mut self.drawn else { return };
        if !std::mem::take(&mut drawn.dirty) {
            return;
        }
        if drawn.side == Side::Target {
            (self.target_looks, drawn.weight) = drawn.canvas.over(self.grid, zones, &self.source_looks);
            self.follow_contours();
        }
        if self.heading_to_target == (self.drawn() == Some(Side::Target)) {
            self.retarget_live(self.weight(self.heading_to_target));
        }
    }

    /// Updates the lines mobs face along to a B that has changed.
    fn follow_contours(&mut self) {
        let zones = self.zones();
        if let Some(h) = self.headings.as_mut().filter(|h| h.facing == Facing::Lines) {
            h.field = facing::contours(self.grid, &tiles::mean_colours(&self.target_looks, zones));
        }
    }

    /// Tells the mobs which way to face where the solver wants them now.
    fn face(&mut self) {
        let Some(h) = &self.headings else { return };
        if self.heading_to_target {
            let slot_of = self.engine.read_ids(places);
            self.sim.face(&h.in_target(&slot_of, &self.target_looks));
        } else {
            self.sim.face(&h.start);
        }
    }

    fn zones(&self) -> u32 {
        (self.dim as u32 / 3).isqrt()
    }

    /// Colour weights for building B (`true`) or A.
    fn weight(&self, to_target: bool) -> Vec<f32> {
        match &self.drawn {
            Some(d) if to_target && d.side == Side::Target => d.weight.clone(),
            _ => {
                let looks = if to_target { &self.target_looks } else { &self.source_looks };
                contrast_weights(self.grid, &tiles::mean_colours(looks, self.zones()), self.importance)
            }
        }
    }

    fn feeds(&self) -> impl Iterator<Item = &Feed> {
        self.source_feed.iter().chain(&self.target_feed)
    }

    fn feed_mut(&mut self, side: Side) -> Option<&mut Feed> {
        match side {
            Side::Source => self.source_feed.as_mut(),
            Side::Target => self.target_feed.as_mut(),
        }
    }

    pub fn live_frames(&self) -> u64 {
        self.feeds().map(|f| f.stream.frames()).sum()
    }

    pub fn live_error(&self) -> Option<String> {
        self.feeds().find_map(|f| f.stream.error())
    }

    pub fn set_live_options(&mut self, side: Side, opts: LiveOptions) {
        if let Some(f) = self.feed_mut(side) {
            f.set_options(opts);
        }
    }

    /// A stream restart that failed since the last call: the error and the
    /// options that are still in effect.
    pub fn take_live_failure(&mut self, side: Side) -> Option<(String, LiveOptions)> {
        self.feed_mut(side)?.failure.take()
    }

    /// Recolours the elements with a new frame of A. At home they stand in
    /// their pixels' places and just play the video, nothing left to solve.
    fn take_source_frame(&mut self, frame: PreparedFrame) {
        self.source_looks = frame.looks;
        let Some((palette, rgb)) = &mut self.palette else { return };
        *rgb = frame.rgb;
        if self.heading_to_target {
            palette.take(&self.source_looks);
            self.engine.recolour_live(palette.looks.clone());
        } else {
            palette.keep(&chunk::<3>(&self.source_looks));
        }
        self.sim
            .recolour((0u32..).zip(palette.pixel_of.iter().map(|&p| rgb[p as usize])));
        if let Some(d) = &mut self.drawn {
            // The drawing lies over A, so its unpainted part changed too.
            d.dirty = true;
        }
    }

    fn retarget_live(&self, weight: Vec<f32>) {
        let looks = if self.heading_to_target { &self.target_looks } else { &self.source_looks };
        with_dim!(self.dim, D => self.engine.retarget_live(Target { lab: chunk::<D>(looks), weight }));
    }

    /// Feeds the latest live video/camera frames (if any) into the solver, and
    /// uploads the solver's latest assignment if it changed.
    pub fn sync(&mut self) -> bool {
        if let Some(frame) = self.source_feed.as_mut().and_then(Feed::poll) {
            self.take_source_frame(frame);
        }
        self.send_drawing();
        if let Some(frame) = self.target_feed.as_mut().and_then(Feed::poll) {
            self.target_looks = frame.looks;
            self.follow_contours();
            if self.heading_to_target {
                self.retarget_live(frame.weight);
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
        self.face();
        true
    }

    /// Build B (`true`) or flow back into A (`false`).
    pub fn head_to(&mut self, to_target: bool) {
        if to_target != self.heading_to_target {
            self.start_slots = self.engine.read_ids(places);
        }
        self.heading_to_target = to_target;
        if let Some(f) = &mut self.target_feed {
            f.hold(!to_target);
        }
        self.waiting_first_publish = true;
        self.sim.reset_age();
        let weight = self.weight(to_target);
        if let Some((palette, _)) = &self.palette {
            self.engine.recolour_live(palette.looks.clone());
        }
        if self.moving(to_target) {
            self.retarget_live(weight);
            if let (false, Some((palette, _))) = (to_target, &self.palette) {
                self.engine.place(palette.home());
            }
        } else {
            let looks = if to_target { &self.target_looks } else { &self.source_looks };
            with_dim!(self.dim, D => self.engine.retarget(Target { lab: chunk::<D>(looks), weight }));
        }
    }

    /// Places all particles back at the start of the current transition and
    /// replays the morph smoothly toward the current assignment.
    pub fn replay(&mut self) {
        self.waiting_first_publish = false;
        self.sim.reset_positions(&self.start_slots);
        if let Some(h) = &self.headings {
            if self.heading_to_target {
                self.sim.turn(&h.start);
            } else {
                self.sim.turn(&h.in_target(&self.start_slots, &self.target_looks));
            }
        }
    }

    /// Starts generation over from clean picture A without reloading images
    /// from disk (used when starting a recording in fast swap mode).
    pub fn restart_from_scratch(&mut self, mut params: EngineParams) {
        self.heading_to_target = true;
        self.start_slots = (0..self.grid.len() as u32).collect();
        self.waiting_first_publish = true;
        self.seen_version = 1;
        self.sim.reset_to_identity();
        if let Some(h) = &self.headings {
            self.sim.turn(&h.start);
            self.sim.face(&h.start);
        }
        // Their first frames recolour or retarget the new engine once they arrive.
        for f in self.source_feed.iter_mut().chain(&mut self.target_feed) {
            f.hold(false);
            f.rewind();
        }
        if self.moving(true) {
            params = following(params);
        }
        if let Some(d) = self.drawn.as_ref().filter(|d| d.side == Side::Source) {
            self.sim.recolour((0u32..).zip(d.canvas.on_paper()));
        }
        if let Some((palette, rgb)) = &mut self.palette {
            *palette = Palette::new(self.grid, &self.source_looks);
            self.sim.recolour((0u32..).zip(rgb.iter().copied()));
        }
        let weight = self.weight(true);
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
            if let Some(f) = &self.target_feed {
                f.stream.set_importance(strength);
            }
            if !(self.heading_to_target && self.drawn() == Some(Side::Target)) {
                self.engine.set_weights(self.weight(self.heading_to_target));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sim::{Physics, RenderMode};

    const SIDE: u32 = 64;

    fn session(source: Picture, target: Picture, params: EngineParams) -> Option<Session> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::default());
        let Ok((_, device, queue)) = pollster::block_on(crate::gpu::request_device(&instance, None)) else {
            eprintln!("no GPU, skipped");
            return None;
        };
        let s = Session::new(
            Arc::new(device),
            Arc::new(queue),
            wgpu::TextureFormat::Rgba8Unorm,
            &source,
            &target,
            SIDE,
            params,
            0.5,
            TileOptions::default(),
            &Kinds::default(),
            &Block::white_concrete(),
            [LiveOptions::default(); 2],
        );
        Some(s.unwrap())
    }

    /// Runs the solver and physics for a while and returns the picture.
    fn play(s: &mut Session, frames: u32) -> image::RgbaImage {
        for _ in 0..frames {
            s.sync();
            s.sim.advance(&Physics::live(), 1.0 / 30.0);
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        s.sim.ensure_view(s.grid.width * 4, s.grid.height * 4);
        s.sim.export_picture(RenderMode::Voronoi).unwrap()
    }

    /// Mean colour of a square of the picture, everything in shares of it.
    fn mean_at(img: &image::RgbaImage, at: [f32; 2]) -> [f32; 3] {
        let (w, h) = (img.width() as f32, img.height() as f32);
        let mut sum = [0.0; 4];
        for dy in -5..=5 {
            for dx in -5..=5 {
                let p = img.get_pixel((at[0] * w) as u32 + (dx + 5) as u32, (at[1] * h) as u32 + (dy + 5) as u32);
                (0..3).for_each(|c| sum[c] += p[c] as f32);
                sum[3] += 1.0;
            }
        }
        [0, 1, 2].map(|c| sum[c] / sum[3])
    }

    fn blank() -> Picture {
        Picture::Drawing(Arc::new(Drawing::default()))
    }

    #[test]
    fn pixels_of_a_flow_into_strokes_on_b() {
        let Some(mut s) = session(Picture::Gradient, blank(), EngineParams::default()) else { return };
        assert_eq!(s.drawn(), Some(Side::Target));
        let before = play(&mut s, 20);
        assert_eq!(s.engine.version(), 1, "nothing moves until something is painted");

        // Blue over the yellow part of the gradient.
        let blue = Brush { color: Some([0, 0, 255]), radius: 0.05 };
        s.paint(blue, [0.2, 0.4], [0.2, 0.6]);
        let after = play(&mut s, 150);
        let at = [0.19, 0.5];
        let [r, _, b] = mean_at(&before, at);
        assert!(r > 200.0 && b < 60.0);
        let [r, g, b] = mean_at(&after, at);
        assert!(b > r + 60.0 && b > g + 60.0, "stroke is {r} {g} {b}");
        let colours = s.engine.read_ids(|ids| ids.to_vec());
        let mut sorted = colours.clone();
        sorted.sort_unstable();
        assert!(sorted.into_iter().eq(0..s.grid.len() as u32), "every element is still there once");

        s.redraw(&Drawing::default(), EngineParams::default());
        let undone = play(&mut s, 150);
        let [r, _, b] = mean_at(&undone, at);
        assert!(r > b + 60.0, "yellow should return, got red {r}, blue {b}");
    }

    #[test]
    fn a_playing_video_builds_b_and_comes_back_whole() {
        let path = std::env::temp_dir().join(format!("teekas_pixel_source_{}.mp4", std::process::id()));
        // Greys that slide sideways: every place changes, the palette does not.
        let status = std::process::Command::new("ffmpeg")
            .args(["-y", "-v", "error", "-f", "lavfi", "-i"])
            .arg("color=black:s=128x128:r=30:d=4,format=yuv420p,geq=lum='mod(X*2+N*4,256)':cb=128:cr=128")
            .arg(&path)
            .status()
            .expect("ffmpeg should be installed");
        assert!(status.success());
        let Some(mut s) = session(Picture::Video(path.clone()), Picture::Gradient, EngineParams::default()) else { return };
        // The gradient runs from white at the top to black at the bottom.
        let built = play(&mut s, 200);
        let band = |rows: std::ops::Range<u32>| {
            let count = (rows.len() as u32 * built.width()) as f32;
            rows.flat_map(|y| (0..built.width()).map(move |x| (x, y))).map(|(x, y)| built.get_pixel(x, y)[0] as f32).sum::<f32>() / count
        };
        let (top, bottom) = (band(0..built.height() / 8), band(built.height() * 7 / 8..built.height()));
        assert!(top > bottom + 100.0, "top {top}, bottom {bottom}");

        s.head_to(false);
        play(&mut s, 250);
        let home = s.engine.read_ids(|ids| ids.to_vec());
        assert_eq!(home, s.palette.as_ref().unwrap().0.home());
        // Every column of the video has one brightness.
        let img = play(&mut s, 1);
        let spread = |x: u32| {
            let column: Vec<u8> = (0..img.height()).map(|y| img.get_pixel(x, y)[0]).collect();
            column.iter().max().unwrap() - column.iter().min().unwrap()
        };
        let clean = (0..img.width()).filter(|&x| spread(x) < 40).count();
        assert!(clean as f32 > 0.8 * img.width() as f32, "{clean} clean columns of {}", img.width());
        drop(s);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn paint_on_a_drifts_and_restarts_from_the_drawing() {
        let params = EngineParams { moves_per_sec: 4000.0, ..Default::default() };
        let Some(mut s) = session(blank(), Picture::Builtin, params) else { return };
        assert_eq!(s.drawn(), Some(Side::Source));
        let black = Brush { color: Some([0, 0, 0]), radius: 0.1 };
        let mut drawing = Drawing::default();
        drawing.begin(black, [0.2, 0.5]);
        drawing.extend([0.8, 0.5]);
        s.paint(black, [0.2, 0.5], [0.8, 0.5]);
        let painted = play(&mut s, 1);
        assert!(mean_at(&painted, [0.5, 0.48]).iter().all(|c| *c < 60.0));
        assert!(mean_at(&painted, [0.5, 0.05]).iter().all(|c| *c > 200.0));

        let dark = |img: &image::RgbaImage| img.pixels().filter(|p| p[0] < 128).count() as f32;
        let moved = play(&mut s, 200);
        assert!(s.engine.version() > 1, "paint should have moved");
        assert!((dark(&moved) / dark(&painted) - 1.0).abs() < 0.15, "paint is neither lost nor made");
        assert!(moved != painted);

        s.redraw(&drawing, EngineParams { paused: true, ..params });
        assert_eq!(play(&mut s, 3), painted);
    }
}
