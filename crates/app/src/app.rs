mod panel;

use std::path::{Path, PathBuf};
use std::sync::mpsc::{Receiver, TryRecvError};
use std::sync::Arc;
use std::time::{Duration, Instant};

use teekas_pixel_core::{EngineParams, Mode};
use winit::application::ApplicationHandler;
use winit::event::{ElementState, KeyEvent, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{Key, NamedKey};
use winit::window::Window;

use crate::blocks::{self, Block};
use crate::drawing::{Brush, Drawing};
use crate::images::{output_dir, timestamp, Picture, Side};
use crate::minecraft::{self, Card, Kinds};
use crate::record::Recorder;
use crate::session::Session;
use crate::sim::{Physics, RenderMode};
use crate::tiles::{self, TileOptions};
use crate::video::{self, LiveOptions};

/// Swaps per second a drawing used as A starts with: slow enough to watch it
/// turn into B while still painting.
const DRAWING_SWAPS_PER_SEC: f32 = 500.0;
/// Least gain per swap a streamed A starts with: its colours never stand
/// still, and chasing tiny gains would keep every pixel in the air.
const STREAM_MIN_GAIN: f32 = 0.02;
/// Distance penalty and importance map mobs start with: few of them suit any
/// one place, so the right ones have to come from far away.
const MOB_SOLVE: (f32, f32) = (0.5, 0.0);
/// Side of a block's icon.
const BLOCK_PX: u32 = 16;
const BLOCK_COLUMNS: u32 = 32;
/// Time between frames while nothing on screen changes, input aside.
const IDLE_FRAME: Duration = Duration::from_millis(100);

#[derive(Clone, Copy, PartialEq)]
enum DialogTarget {
    SourceImage,
    SourceFolder,
    TargetImage,
    Video(Side),
    /// The game's jar, for its blocks.
    Jar,
}

/// Everything the side panel edits.
struct Controls {
    ru: bool,
    source: Picture,
    target: Picture,
    width: u32,
    /// Grid width when A is cut into pieces, far fewer than pixels.
    cut_width: u32,
    /// Grid width when A is made of mobs: a block each.
    mob_width: u32,
    /// Fastest run of exported mobs, blocks per second.
    run_speed: f32,
    engine: EngineParams,
    physics: Physics,
    time_scale: f32,
    render: RenderMode,
    physics_paused: bool,
    /// 0 = every pixel's colour matters equally, 1 = full contrast map.
    importance: f32,
    tiles: TileOptions,
    kinds: Kinds,
    /// What mobs stand on.
    floor: Block,
    /// Filter of the block list.
    block_search: String,
    /// Per `Side`.
    live: [LiveOptions; 2],
    color: [u8; 3],
    /// Percent of the picture's long side.
    brush_size: f32,
    eraser: bool,
}

enum Action {
    Rebuild,
    Pick(Side),
    PickFolder,
    PickMobs,
    PickJar,
    ExportMobs,
    PickVideo(Side),
    PickCamera(Side),
    RefreshCameras,
    Set(Side, Picture),
    Fill,
    Undo,
    ClearDrawing,
    HeadTo(bool),
    Replay,
    Finish(bool),
    ResetCamera,
    Save,
    /// Start (`true`) or stop recording the canvas.
    Record(bool),
}

/// The pictures a session was built from, restored when a rebuild fails.
struct Applied {
    source: Picture,
    target: Picture,
    folder_count: usize,
}

type Built = Result<Session, String>;
type Saved = Result<PathBuf, String>;

fn in_background<T: Send + 'static>(job: impl FnOnce() -> T + Send + 'static) -> Receiver<T> {
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let _ = tx.send(job());
    });
    rx
}

/// Writes a file of the output folder in the background.
fn save(name: String, write: impl FnOnce(&Path) -> Result<(), String> + Send + 'static) -> Receiver<Saved> {
    in_background(move || {
        let dir = output_dir();
        let path = dir.join(name);
        std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
        write(&path)?;
        Ok(path)
    })
}

/// Takes the answer of a background job once there is one; an error means the
/// job died without an answer.
fn answer<T>(job: &mut Option<Receiver<T>>) -> Option<Result<T, TryRecvError>> {
    match job.as_ref()?.try_recv() {
        Err(TryRecvError::Empty) => None,
        result => {
            *job = None;
            Some(result)
        }
    }
}

/// Mouse input over the canvas during one frame, in egui points.
#[derive(Default)]
struct CameraInput {
    pan: egui::Vec2,
    zoom: Option<(egui::Vec2, f32)>,
    reset: bool,
    /// Where the brush went, while it is held down.
    brush: Vec<egui::Vec2>,
}

pub struct App {
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    surface: wgpu::Surface<'static>,
    surface_format: wgpu::TextureFormat,
    window: Arc<Window>,
    egui_ctx: egui::Context,
    egui_state: egui_winit::State,
    egui_renderer: egui_wgpu::Renderer,

    c: Controls,
    session: Option<Session>,
    sent_params: EngineParams,
    /// Session being prepared off the UI thread, with the params and
    /// pictures it starts with.
    building: Option<(EngineParams, Applied, Receiver<Built>)>,
    /// Another rebuild was asked for while one was running.
    rebuild_queued: bool,
    /// What the current session shows.
    applied: Option<Applied>,
    dialog: Option<(DialogTarget, Receiver<crate::dialog::Picked>)>,
    /// Distance penalty and importance map from before mobs were chosen.
    before_mobs: Option<(f32, f32)>,
    /// Pictures of the session's mob cards.
    mob_icons: Vec<egui::TextureHandle>,
    /// Blocks to choose the floor from, and their icons in rows of `BLOCK_COLUMNS`.
    blocks: Vec<Block>,
    block_icons: Option<egui::TextureHandle>,
    blocks_rx: Option<Receiver<Result<Vec<Block>, String>>>,
    drawing: Drawing,
    /// End of the stroke being painted.
    pen: Option<[f32; 2]>,
    /// Detected video capture devices, populated in the background.
    cameras: Vec<String>,
    cameras_rx: Option<Receiver<Result<Vec<String>, String>>>,
    /// Pick a camera for this side once `cameras_rx` resolves.
    pick_camera_when_ready: Option<Side>,
    /// Aspect of `c.target`, read once when the picture is chosen; the panel
    /// needs it every frame.
    target_aspect: Option<f32>,
    /// Pictures in the source folder, counted when it is chosen.
    folder_count: usize,
    /// `(elapsed s, share of rows done)` of the running exact solve, for ETA.
    exact_samples: Vec<(f64, f64)>,
    message: Option<(String, bool)>,
    recording: Option<Recorder>,
    /// A stopped recording that ffmpeg is still writing out.
    video_done: Option<Receiver<Saved>>,
    /// A saved picture still being encoded.
    png_done: Option<Receiver<Saved>>,
    /// A mob run still being simulated and written.
    mobs_done: Option<Receiver<Saved>>,
    last_frame: Instant,
    /// When the next frame is due; input asks for one at once.
    next_frame: Instant,
    fps: f32,
}

pub fn run() -> Result<(), String> {
    let event_loop = EventLoop::new().map_err(|e| e.to_string())?;
    let mut handler = Handler { app: None };
    event_loop
        .run_app(&mut handler)
        .map_err(|e| e.to_string())?;
    match handler.app {
        Some(Err(e)) => Err(e),
        _ => Ok(()),
    }
}

struct Handler {
    app: Option<Result<App, String>>,
}

impl ApplicationHandler for Handler {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.app.is_none() {
            let app = App::new(event_loop);
            if app.is_err() {
                event_loop.exit();
            }
            self.app = Some(app);
        }
    }

    fn window_event(
        &mut self,
        event_loop: &ActiveEventLoop,
        _id: winit::window::WindowId,
        event: WindowEvent,
    ) {
        let Some(Ok(app)) = self.app.as_mut() else {
            return;
        };
        let response = app.egui_state.on_window_event(&app.window, &event);
        if !matches!(event, WindowEvent::RedrawRequested) {
            app.next_frame = Instant::now();
        }
        if response.consumed {
            return;
        }
        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Resized(size) => app.configure(size.width, size.height),
            WindowEvent::KeyboardInput {
                event:
                    KeyEvent {
                        logical_key: Key::Named(NamedKey::Space),
                        state: ElementState::Pressed,
                        repeat: false,
                        ..
                    },
                ..
            } => app.c.physics_paused = !app.c.physics_paused,
            WindowEvent::RedrawRequested => app.frame(),
            _ => {}
        }
    }

    fn about_to_wait(&mut self, event_loop: &ActiveEventLoop) {
        let Some(Ok(app)) = &self.app else { return };
        if app.window.is_minimized() == Some(true) {
            // Nothing is presented while minimized, so vsync no longer paces
            // the loop: check back now and then instead of spinning.
            event_loop.set_control_flow(ControlFlow::WaitUntil(Instant::now() + IDLE_FRAME));
        } else if Instant::now() < app.next_frame {
            event_loop.set_control_flow(ControlFlow::WaitUntil(app.next_frame));
        } else {
            event_loop.set_control_flow(ControlFlow::Wait);
            app.window.request_redraw();
        }
    }
}

fn window_icon() -> Option<winit::window::Icon> {
    let img = image::load_from_memory(include_bytes!("../assets/icon.png"))
        .ok()?
        .to_rgba8();
    let (w, h) = img.dimensions();
    winit::window::Icon::from_rgba(img.into_raw(), w, h).ok()
}

impl App {
    fn new(event_loop: &ActiveEventLoop) -> Result<Self, String> {
        let attrs = Window::default_attributes()
            .with_title("TeekasPixel")
            .with_window_icon(window_icon())
            .with_inner_size(winit::dpi::LogicalSize::new(1200.0, 760.0));
        let window = Arc::new(event_loop.create_window(attrs).map_err(|e| e.to_string())?);
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::default());
        let surface = instance
            .create_surface(window.clone())
            .map_err(|e| e.to_string())?;
        let (adapter, device, queue) =
            pollster::block_on(crate::gpu::request_device(&instance, Some(&surface)))?;
        let caps = surface.get_capabilities(&adapter);
        // Colours are stored as sRGB bytes and written as-is, so avoid sRGB targets.
        let surface_format = caps
            .formats
            .iter()
            .copied()
            .find(|f| !f.is_srgb())
            .unwrap_or(caps.formats[0]);

        let egui_ctx = egui::Context::default();
        let egui_state = egui_winit::State::new(
            egui_ctx.clone(),
            egui_ctx.viewport_id(),
            &window,
            None,
            None,
            None,
        );
        let egui_renderer = egui_wgpu::Renderer::new(&device, surface_format, None, 1, false);

        let c = Controls {
            ru: true,
            source: Picture::Gradient,
            target: Picture::Builtin,
            width: 128,
            cut_width: 48,
            mob_width: 64,
            run_speed: minecraft::DEFAULT_RUN_SPEED,
            engine: EngineParams::default(),
            physics: Physics::default(),
            time_scale: 1.0,
            render: RenderMode::Voronoi,
            physics_paused: false,
            importance: 0.5,
            tiles: TileOptions::default(),
            kinds: Kinds::default(),
            floor: Block::white_concrete(),
            block_search: String::new(),
            live: [LiveOptions::default(); 2],
            color: [220, 40, 40],
            brush_size: 6.0,
            eraser: false,
        };
        let mut app = Self {
            device: Arc::new(device),
            queue: Arc::new(queue),
            surface,
            surface_format,
            window,
            egui_ctx,
            egui_state,
            egui_renderer,
            sent_params: c.engine,
            c,
            session: None,
            building: None,
            rebuild_queued: false,
            applied: None,
            dialog: None,
            before_mobs: None,
            mob_icons: Vec::new(),
            blocks: Vec::new(),
            block_icons: None,
            blocks_rx: None,
            drawing: Drawing::default(),
            pen: None,
            cameras: Vec::new(),
            cameras_rx: None,
            pick_camera_when_ready: None,
            target_aspect: None,
            folder_count: 0,
            exact_samples: Vec::new(),
            message: None,
            recording: None,
            video_done: None,
            png_done: None,
            mobs_done: None,
            last_frame: Instant::now(),
            next_frame: Instant::now(),
            fps: 0.0,
        };
        let size = app.window.inner_size();
        app.configure(size.width, size.height);
        app.target_aspect = app.c.target.aspect().ok();
        app.rebuild();
        Ok(app)
    }

    fn configure(&self, width: u32, height: u32) {
        if width == 0 || height == 0 {
            return;
        }
        self.surface.configure(
            &self.device,
            &wgpu::SurfaceConfiguration {
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                format: self.surface_format,
                width,
                height,
                present_mode: wgpu::PresentMode::Fifo,
                desired_maximum_frame_latency: 2,
                alpha_mode: wgpu::CompositeAlphaMode::Auto,
                view_formats: vec![],
            },
        );
    }

    fn t<'a>(&self, en: &'a str, ru: &'a str) -> &'a str {
        tr(self.c.ru, en, ru)
    }

    /// Starts preparing a new session; large grids take seconds to load. The
    /// old one stays on screen meanwhile, its solver paused.
    fn rebuild(&mut self) {
        if self.building.is_some() {
            self.rebuild_queued = true;
            return;
        }
        if self.session.as_ref().is_some_and(Session::is_live) {
            // Its stream may hold the camera the new session opens.
            self.session = None;
        } else if let Some(s) = &self.session {
            s.engine.set_params(EngineParams {
                paused: true,
                ..self.sent_params
            });
        }
        for picture in [&mut self.c.source, &mut self.c.target] {
            if let Picture::Drawing(d) = picture {
                *d = Arc::new(self.drawing.clone());
            }
        }
        let (device, queue, format) = (self.device.clone(), self.queue.clone(), self.surface_format);
        let (source, target) = (self.c.source.clone(), self.c.target.clone());
        let (width, params, importance, opts, live_opts) = (
            self.width(),
            self.c.engine,
            self.c.importance,
            self.c.tiles,
            self.c.live,
        );
        let (kinds, floor) = (self.c.kinds.clone(), self.c.floor.clone());
        let built = in_background(move || {
            Session::new(
                device,
                queue,
                format,
                &source,
                &target,
                width,
                params,
                importance,
                opts,
                &kinds,
                &floor,
                live_opts,
            )
        });
        let applied = Applied {
            source: self.c.source.clone(),
            target: self.c.target.clone(),
            folder_count: self.folder_count,
        };
        self.building = Some((params, applied, built));
    }

    fn scan_cameras(&mut self, pick_when_ready: Option<Side>) {
        self.pick_camera_when_ready = pick_when_ready.or(self.pick_camera_when_ready);
        if self.cameras_rx.is_none() {
            self.cameras_rx = Some(in_background(video::list_cameras));
        }
    }

    /// Reads the blocks of the game in the background; without its jar there
    /// is only concrete.
    fn load_blocks(&mut self, jar: Option<PathBuf>) {
        let Some(jar) = jar else {
            self.set_blocks(vec![Block::white_concrete(), Block::black_concrete()]);
            return;
        };
        self.blocks_rx = Some(in_background(move || blocks::load(&jar)));
    }

    fn poll_blocks(&mut self) {
        let Some(Ok(result)) = answer(&mut self.blocks_rx) else { return };
        match result {
            Ok(blocks) => self.set_blocks(blocks),
            Err(e) => {
                self.message = Some((e, true));
                if self.blocks.is_empty() {
                    self.load_blocks(None);
                }
            }
        }
    }

    fn set_blocks(&mut self, blocks: Vec<Block>) {
        let rows = (blocks.len() as u32).div_ceil(BLOCK_COLUMNS);
        let mut sheet = image::RgbaImage::new(BLOCK_COLUMNS * BLOCK_PX, rows * BLOCK_PX);
        for (i, b) in blocks.iter().enumerate() {
            let icon = image::imageops::resize(&b.top, BLOCK_PX, BLOCK_PX, image::imageops::FilterType::Nearest);
            let (x, y) = (i as u32 % BLOCK_COLUMNS * BLOCK_PX, i as u32 / BLOCK_COLUMNS * BLOCK_PX);
            image::imageops::replace(&mut sheet, &icon, x as i64, y as i64);
        }
        let size = [sheet.width() as usize, sheet.height() as usize];
        let icons = egui::ColorImage::from_rgba_unmultiplied(size, sheet.as_raw());
        self.block_icons = Some(self.egui_ctx.load_texture("blocks", icons, egui::TextureOptions::NEAREST));
        if let Some(b) = blocks.iter().find(|b| b.id == self.c.floor.id) {
            self.c.floor = b.clone();
        }
        self.blocks = blocks;
    }

    fn poll_cameras(&mut self) {
        match answer(&mut self.cameras_rx) {
            None => {}
            Some(Ok(Ok(list))) => {
                self.cameras = list;
                if let Some(side) = self.pick_camera_when_ready.take() {
                    if let Some(camera) = self.free_camera(side) {
                        self.apply(Action::Set(side, camera));
                    } else {
                        self.message = Some((
                            self.t("No webcam found", "Вебкамера не найдена").into(),
                            true,
                        ));
                    }
                }
            }
            Some(Ok(Err(e))) => {
                self.pick_camera_when_ready = None;
                self.message = Some((e, true));
            }
            Some(Err(_)) => self.pick_camera_when_ready = None,
        }
    }

    fn poll_build(&mut self) {
        let Some((_, _, rx)) = &self.building else {
            return;
        };
        let result = match rx.try_recv() {
            Ok(r) => r,
            Err(TryRecvError::Empty) => return,
            Err(TryRecvError::Disconnected) => Err(self.t("Loading failed", "Загрузка не удалась").into()),
        };
        let (params, applied, _) = self.building.take().expect("checked above");
        if std::mem::take(&mut self.rebuild_queued) {
            self.rebuild();
            return;
        }
        match result {
            Ok(mut s) => {
                // Strokes painted while it was loading.
                for picture in [&applied.source, &applied.target] {
                    if matches!(picture, Picture::Drawing(d) if **d != self.drawing) {
                        s.redraw(&self.drawing, params);
                    }
                }
                self.message = (s.skipped > 0).then(|| {
                    let text = tr(self.c.ru, "pictures could not be read and were skipped", "картинок не прочитано, пропущены");
                    (format!("{} {text}", s.skipped), true)
                });
                self.target_aspect = Some(s.aspect);
                let load = |c: &Card| {
                    let size = [c.picture.width() as usize, c.picture.height() as usize];
                    let image = egui::ColorImage::from_rgba_unmultiplied(size, c.picture.as_raw());
                    self.egui_ctx.load_texture(&c.name, image, egui::TextureOptions::LINEAR)
                };
                self.mob_icons = s.cards.iter().map(load).collect();
                self.session = Some(s);
                self.sent_params = params;
                self.applied = Some(applied);
            }
            Err(e) => {
                self.message = Some((e, true));
                // Back to the pictures still on screen.
                if let (Some(s), Some(a)) = (&self.session, &self.applied) {
                    self.c.source = a.source.clone();
                    self.c.target = a.target.clone();
                    self.folder_count = a.folder_count;
                    self.target_aspect = Some(s.aspect);
                    s.engine.set_params(self.sent_params);
                }
            }
        }
    }

    fn apply(&mut self, action: Action) {
        match action {
            Action::Rebuild => self.rebuild(),
            Action::Pick(which) => {
                let (target, title) = match (which, self.c.ru) {
                    (Side::Source, true) => (DialogTarget::SourceImage, "Из чего собирать (A)"),
                    (Side::Source, false) => (DialogTarget::SourceImage, "Pixels to rearrange (A)"),
                    (Side::Target, true) => (DialogTarget::TargetImage, "Что собрать (B)"),
                    (Side::Target, false) => (DialogTarget::TargetImage, "Picture to build (B)"),
                };
                let owner = crate::dialog::window_handle(&self.window);
                self.dialog = Some((target, crate::dialog::open_image(owner, title)));
            }
            Action::PickFolder => {
                let title = if self.c.ru {
                    "Папка с картинками (A)"
                } else {
                    "Folder of pictures (A)"
                };
                let owner = crate::dialog::window_handle(&self.window);
                self.dialog = Some((DialogTarget::SourceFolder, crate::dialog::open_folder(owner, title)));
            }
            Action::PickMobs => {
                if let Some(dir) = minecraft::find_folder() {
                    self.apply(Action::Set(Side::Source, Picture::Mobs(dir)));
                    return;
                }
                let title = if self.c.ru {
                    "Папка экспорта мобов из TeekasFigure (с mob_mapping.json)"
                } else {
                    "TeekasFigure mob export folder (with mob_mapping.json)"
                };
                let owner = crate::dialog::window_handle(&self.window);
                self.dialog = Some((DialogTarget::SourceFolder, crate::dialog::open_folder(owner, title)));
            }
            Action::PickJar => {
                let title = if self.c.ru { "Файл игры 1.21.1.jar" } else { "The game's 1.21.1.jar" };
                let owner = crate::dialog::window_handle(&self.window);
                self.dialog = Some((DialogTarget::Jar, crate::dialog::open_jar(owner, title)));
            }
            Action::ExportMobs => {
                let export = self
                    .session
                    .as_ref()
                    .and_then(|s| s.mob_export(self.c.physics, self.c.run_speed));
                let Some(export) = export else { return };
                let (device, queue) = (self.device.clone(), self.queue.clone());
                let name = format!("teekas_mobs_{}.bin", timestamp());
                self.mobs_done = Some(save(name, move |path| export.write(device, queue, path)));
            }
            Action::PickVideo(side) => {
                let title = match (side, self.c.ru) {
                    (Side::Source, true) => "Видео, из которого собирать (A)",
                    (Side::Source, false) => "Video to rearrange (A)",
                    (Side::Target, true) => "Видео как цель (B)",
                    (Side::Target, false) => "Video as target (B)",
                };
                let owner = crate::dialog::window_handle(&self.window);
                self.dialog = Some((DialogTarget::Video(side), crate::dialog::open_video(owner, title)));
            }
            Action::PickCamera(side) => {
                if let Picture::Camera(_) = self.picture(side) {
                    self.scan_cameras(None);
                } else if let Some(camera) = self.free_camera(side) {
                    self.apply(Action::Set(side, camera));
                } else {
                    self.scan_cameras(Some(side));
                }
            }
            Action::RefreshCameras => {
                self.scan_cameras(None);
            }
            Action::Set(which, picture) => {
                let was_moving = self.moving();
                match which {
                    Side::Source => {
                        let count = match &picture {
                            Picture::Folder(dir) => Some(tiles::list_images(dir).map(|f| f.len())),
                            Picture::Mobs(dir) => Some(minecraft::list(dir, self.c.tiles.shrink).map(|m| m.len())),
                            _ => None,
                        };
                        if let Some(count) = count {
                            match count {
                                Ok(n) => self.folder_count = n,
                                Err(e) => {
                                    self.message = Some((e, true));
                                    return;
                                }
                            }
                        }
                        let rate = &mut self.c.engine.moves_per_sec;
                        if matches!(picture, Picture::Drawing(_)) {
                            if *rate == 0.0 {
                                *rate = DRAWING_SWAPS_PER_SEC;
                            }
                        } else if *rate == DRAWING_SWAPS_PER_SEC {
                            *rate = 0.0;
                        }
                        let (gain, usual) = (&mut self.c.engine.min_gain, EngineParams::default().min_gain);
                        if picture.is_live() {
                            if *gain == usual {
                                *gain = STREAM_MIN_GAIN;
                            }
                        } else if *gain == STREAM_MIN_GAIN {
                            *gain = usual;
                        }
                        let solve = (self.c.engine.cost.distance_weight, self.c.importance);
                        if matches!(picture, Picture::Mobs(_)) {
                            if self.blocks.is_empty() && self.blocks_rx.is_none() {
                                self.load_blocks(blocks::find_jar());
                            }
                            if self.before_mobs.is_none() {
                                self.before_mobs = Some(solve);
                                (self.c.engine.cost.distance_weight, self.c.importance) = MOB_SOLVE;
                            }
                        } else if let Some(before) = self.before_mobs.take() {
                            if solve == MOB_SOLVE {
                                (self.c.engine.cost.distance_weight, self.c.importance) = before;
                            }
                        }
                        self.c.source = picture;
                    }
                    Side::Target => self.c.target = picture,
                }
                // The grid has B's aspect, or A's under a drawn B. That of a
                // stream comes from ffprobe; the build reports it.
                let shape = match self.c.target {
                    Picture::Drawing(_) => &self.c.source,
                    _ => &self.c.target,
                };
                self.target_aspect = if shape.is_live() {
                    None
                } else {
                    Session::aspect_of(&self.c.source, &self.c.target).ok()
                };
                self.c.live[which as usize].paused = false;
                if self.moving() {
                    self.c.engine.mode = Mode::Swap;
                    if !was_moving && self.c.physics == Physics::liquid() {
                        self.c.physics = Physics::live();
                    }
                }
                self.rebuild();
            }
            Action::Fill => {
                self.drawing.fill(self.c.color);
                self.redraw();
            }
            Action::Undo => {
                self.drawing.undo();
                self.redraw();
            }
            Action::ClearDrawing => {
                self.drawing.clear();
                self.redraw();
            }
            Action::HeadTo(target) => {
                if let Some(s) = &mut self.session {
                    s.head_to(target);
                }
            }
            Action::Replay => {
                if let Some(s) = &mut self.session {
                    if s.drawn() == Some(Side::Source) {
                        // Paint landed on elements that had already moved, so
                        // only a new solve can start from the drawing itself.
                        s.restart_from_scratch(self.c.engine);
                        self.sent_params = self.c.engine;
                    } else {
                        s.replay();
                    }
                    self.c.physics_paused = false;
                }
            }
            Action::Finish(on) => {
                if let Some(s) = &self.session {
                    s.engine.finish(on);
                }
            }
            Action::ResetCamera => {
                if let Some(s) = &mut self.session {
                    s.sim.reset_camera();
                }
            }
            Action::Record(true) => {
                let Some(s) = &mut self.session else { return };
                let (rw, rh) = s.sim.video_size();
                let dir = output_dir();
                let path = dir.join(format!("teekas_pixel_{}.mp4", timestamp()));
                let started = std::fs::create_dir_all(&dir)
                    .map_err(|e| e.to_string())
                    .and_then(|_| Recorder::start(&self.device, &path, rw, rh));
                match started {
                    Ok(r) => {
                        self.c.physics_paused = false;
                        match self.c.engine.mode {
                            Mode::Exact if s.drawn() != Some(Side::Source) => s.replay(),
                            _ => {
                                self.c.engine.paused = false;
                                self.sent_params = self.c.engine;
                                s.restart_from_scratch(self.c.engine);
                            }
                        }
                        self.recording = Some(r);
                        self.message = None;
                    }
                    Err(e) => self.message = Some((e, true)),
                }
            }
            Action::Record(false) => self.stop_recording(),
            Action::Save => {
                let Some(img) = self
                    .session
                    .as_mut()
                    .and_then(|s| s.sim.export_picture(self.c.render))
                else {
                    return;
                };
                let name = format!("teekas_pixel_{}.png", timestamp());
                self.png_done = Some(save(name, move |path| img.save(path).map_err(|e| e.to_string())));
            }
        }
    }

    /// Nothing moves or gets computed, so the picture stays as it is.
    fn idle(&self) -> bool {
        let at_rest = |s: &Session| {
            !s.is_live() && (s.sim.is_still() || self.c.physics_paused) && s.engine.status().converged
        };
        self.recording.is_none() && self.building.is_none() && self.session.as_ref().is_none_or(at_rest)
    }

    /// A or B keeps changing, so only the fast mode can follow it.
    fn moving(&self) -> bool {
        self.c.source.is_live() || self.c.target.is_live() || matches!(self.c.target, Picture::Drawing(_))
    }

    fn picture(&self, side: Side) -> &Picture {
        match side {
            Side::Source => &self.c.source,
            Side::Target => &self.c.target,
        }
    }

    /// Grid width for the current kind of elements.
    fn width(&self) -> u32 {
        if self.c.tiles.cuts(&self.c.source) {
            self.c.cut_width
        } else if matches!(self.c.source, Picture::Mobs(_)) {
            self.c.mob_width
        } else {
            self.c.width
        }
    }

    /// First detected camera, preferably one the other side does not use.
    fn free_camera(&self, side: Side) -> Option<Picture> {
        let other = match side {
            Side::Source => &self.c.target,
            Side::Target => &self.c.source,
        };
        let mut all = self.cameras.iter().map(|c| Picture::Camera(c.clone()));
        all.clone().find(|c| c != other).or_else(|| all.next())
    }

    fn brush(&self) -> Brush {
        Brush {
            color: (!self.c.eraser).then_some(self.c.color),
            radius: self.c.brush_size / 200.0,
        }
    }

    /// Shows a drawing changed by something other than a new stroke.
    fn redraw(&mut self) {
        self.pen = None;
        if let Some(s) = &mut self.session {
            s.redraw(&self.drawing, self.c.engine);
            self.sent_params = self.c.engine;
        }
    }

    /// Carries the stroke on through `path`, in shares of the picture.
    fn paint(&mut self, path: Vec<[f32; 2]>) {
        if path.is_empty() {
            self.pen = None;
            return;
        }
        let brush = self.brush();
        for at in path {
            let from = match self.pen {
                Some(from) => {
                    self.drawing.extend(at);
                    from
                }
                None => {
                    self.drawing.begin(brush, at);
                    at
                }
            };
            self.pen = Some(at);
            if let Some(s) = &mut self.session {
                s.paint(brush, from, at);
            }
        }
    }

    /// Lets ffmpeg finish the file in the background.
    fn stop_recording(&mut self) {
        let Some(r) = self.recording.take() else { return };
        if let Some(s) = &mut self.session {
            s.sim.clear_record_view();
        }
        let device = self.device.clone();
        self.video_done = Some(in_background(move || r.finish(&device)));
    }

    fn poll_saved(&mut self) {
        let ru = self.c.ru;
        for (job, done) in [
            (&mut self.video_done, tr(ru, "Video saved:", "Видео сохранено:")),
            (&mut self.png_done, tr(ru, "Saved", "Сохранено:")),
            (&mut self.mobs_done, tr(ru, "Saved", "Сохранено:")),
        ] {
            match answer(job) {
                Some(Ok(Ok(path))) => self.message = Some((format!("{done} {}", path.display()), false)),
                Some(Ok(Err(e))) => self.message = Some((e, true)),
                Some(Err(_)) | None => {}
            }
        }
    }

    fn poll_dialog(&mut self) {
        let Some((target, rx)) = &self.dialog else {
            return;
        };
        let target = *target;
        let picked = rx.try_recv();
        if picked == Err(TryRecvError::Empty) {
            return;
        }
        self.dialog = None;
        match picked {
            Ok(Ok(Some(path))) => {
                let (which, picture) = match target {
                    DialogTarget::Jar => {
                        self.load_blocks(Some(path));
                        return;
                    }
                    DialogTarget::SourceImage => (Side::Source, Picture::File(path)),
                    DialogTarget::SourceFolder => (Side::Source, Picture::from_folder(path)),
                    DialogTarget::Video(side) => (side, Picture::Video(path)),
                    DialogTarget::TargetImage => (Side::Target, Picture::File(path)),
                };
                self.apply(Action::Set(which, picture));
            }
            Ok(Err(e)) => self.message = Some((e, true)),
            Ok(Ok(None)) | Err(_) => {}
        }
    }

    fn frame(&mut self) {
        let size = self.window.inner_size();
        if size.width == 0 || size.height == 0 {
            return;
        }
        let now = Instant::now();
        let dt = now.duration_since(self.last_frame).as_secs_f32();
        self.last_frame = now;
        if dt > 0.0 && dt < IDLE_FRAME.as_secs_f32() {
            self.fps = self.fps * 0.95 + (1.0 / dt) * 0.05;
        }
        self.poll_dialog();
        self.poll_cameras();
        self.poll_blocks();
        self.poll_build();
        self.poll_saved();
        if let Some(r) = &mut self.recording {
            r.collect(&self.device, false);
        }

        let frame = match self.surface.get_current_texture() {
            Ok(f) => f,
            Err(wgpu::SurfaceError::Lost | wgpu::SurfaceError::Outdated) => {
                self.configure(size.width, size.height);
                return;
            }
            Err(e) => {
                log::warn!("surface: {e:?}");
                return;
            }
        };
        let surface_view = frame.texture.create_view(&Default::default());

        let raw_input = self.egui_state.take_egui_input(&self.window);
        let ctx = self.egui_ctx.clone();
        let mut actions = Vec::new();
        let mut canvas = egui::Rect::NOTHING;
        let mut cam = CameraInput::default();
        let drawing = self.session.as_ref().is_some_and(|s| s.drawn().is_some());
        let output = ctx.run(raw_input, |ctx| {
            egui::SidePanel::left("controls")
                .resizable(false)
                .exact_width(370.0)
                .show(ctx, |ui| {
                    egui::ScrollArea::vertical().show(ui, |ui| self.panel(ui, &mut actions));
                });
            egui::CentralPanel::default().frame(egui::Frame::none()).show(ctx, |ui| {
                canvas = ui.max_rect();
                let resp = ui.allocate_rect(canvas, egui::Sense::click_and_drag());
                let panning = if drawing {
                    resp.dragged_by(egui::PointerButton::Secondary) || resp.dragged_by(egui::PointerButton::Middle)
                } else {
                    resp.dragged()
                };
                if drawing {
                    if resp.is_pointer_button_down_on() && ui.input(|i| i.pointer.primary_down()) {
                        if self.pen.is_some() {
                            // Every move since the last frame, so fast curves stay round.
                            ui.input(|i| {
                                cam.brush.extend(i.events.iter().filter_map(|e| match e {
                                    egui::Event::PointerMoved(p) => Some(*p - canvas.min),
                                    _ => None,
                                }))
                            });
                        }
                        cam.brush.extend(resp.interact_pointer_pos().map(|p| p - canvas.min));
                    }
                    if ui.input_mut(|i| i.consume_key(egui::Modifiers::COMMAND, egui::Key::Z)) {
                        actions.push(Action::Undo);
                    }
                } else if resp.double_clicked() {
                    cam.reset = true;
                }
                if panning {
                    cam.pan = resp.drag_delta();
                    ctx.set_cursor_icon(egui::CursorIcon::Grabbing);
                } else if let (true, Some(at), Some(s)) = (drawing, resp.hover_pos(), &self.session) {
                    ctx.set_cursor_icon(egui::CursorIcon::Crosshair);
                    let long = s.grid.width.max(s.grid.height) as f32;
                    let radius = self.brush().radius * long * s.sim.pixels_per_cell() / ctx.pixels_per_point();
                    let painter = ui.painter_at(canvas);
                    painter.circle_stroke(at, radius + 1.0, (1.0, egui::Color32::BLACK));
                    painter.circle_stroke(at, radius, (1.0, egui::Color32::WHITE));
                } else if resp.hovered() {
                    ctx.set_cursor_icon(egui::CursorIcon::Grab);
                }
                if let Some(pos) = resp.hover_pos() {
                    let scroll = ui.input(|i| i.smooth_scroll_delta.y);
                    if scroll != 0.0 {
                        cam.zoom = Some((pos - canvas.min, (scroll * 0.004).exp()));
                    }
                }
            });
        });
        self.egui_state
            .handle_platform_output(&self.window, output.platform_output);
        for a in actions {
            self.apply(a);
        }
        let path = self.session.as_ref().map_or(Vec::new(), |s| {
            let ppp = output.pixels_per_point;
            let size = [s.grid.width as f32, s.grid.height as f32];
            let to_share = |p: &egui::Vec2| {
                let g = s.sim.grid_at([p.x * ppp, p.y * ppp]);
                [g[0] / size[0], g[1] / size[1]]
            };
            cam.brush.iter().map(to_share).collect()
        });
        self.paint(path);
        // Changes that restart the solve wait while a slider is being dragged,
        // or every frame of the drag would start it over.
        let dragging = self.egui_ctx.input(|i| i.pointer.any_down());
        if let Some(s) = &mut self.session {
            let restarts = self.c.engine.cost != self.sent_params.cost;
            if self.building.is_none() && self.c.engine != self.sent_params && !(dragging && restarts) {
                s.engine.set_params(self.c.engine);
                self.sent_params = self.c.engine;
            }
            if !dragging {
                s.set_importance(self.c.importance);
            }
            for side in [Side::Source, Side::Target] {
                let opts = &mut self.c.live[side as usize];
                if let Some((e, kept)) = s.take_live_failure(side) {
                    *opts = kept;
                    self.message = Some((e, true));
                }
                s.set_live_options(side, *opts);
            }
            if let Some(e) = s.live_error() {
                if self.message.as_ref().is_none_or(|(m, _)| m != &e) {
                    self.message = Some((e, true));
                }
            }
        }

        let ppp = output.pixels_per_point;
        let mut encoder = self.device.create_command_encoder(&Default::default());
        let mut viewport = None;
        if let Some(s) = &mut self.session {
            s.sync();
            let step = if self.c.physics_paused {
                0.0
            } else {
                dt.min(1.0 / 30.0) * self.c.time_scale
            };
            s.sim.step(&mut encoder, &self.c.physics, step);
            // Edges rounded and clamped separately: the viewport must stay
            // inside the surface or wgpu rejects the pass.
            let x = (canvas.min.x * ppp).round().max(0.0);
            let y = (canvas.min.y * ppp).round().max(0.0);
            let w = (canvas.max.x * ppp).round().min(size.width as f32) - x;
            let h = (canvas.max.y * ppp).round().min(size.height as f32) - y;
            if w >= 8.0 && h >= 8.0 {
                s.sim.ensure_view(w as u32, h as u32);
                if cam.reset {
                    s.sim.reset_camera();
                }
                s.sim.pan([cam.pan.x * ppp, cam.pan.y * ppp]);
                if let Some((at, factor)) = cam.zoom {
                    s.sim.zoom_at([at.x * ppp, at.y * ppp], factor);
                }
                s.sim.voronoi(&mut encoder);
                s.sim.set_draw([x, y], self.c.render);
                viewport = Some((x, y, w, h));
            }
        }

        let paint_jobs = self.egui_ctx.tessellate(output.shapes, ppp);
        let screen = egui_wgpu::ScreenDescriptor {
            size_in_pixels: [size.width, size.height],
            pixels_per_point: ppp,
        };
        for (id, delta) in &output.textures_delta.set {
            self.egui_renderer
                .update_texture(&self.device, &self.queue, *id, delta);
        }
        self.egui_renderer.update_buffers(
            &self.device,
            &self.queue,
            &mut encoder,
            &paint_jobs,
            &screen,
        );
        {
            let mut pass = encoder
                .begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("frame"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &surface_view,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color {
                                r: 0.012,
                                g: 0.014,
                                b: 0.02,
                                a: 1.0,
                            }),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                })
                .forget_lifetime();
            if let (Some(s), Some((x, y, w, h))) = (&self.session, viewport) {
                pass.set_viewport(x, y, w, h, 0.0, 1.0);
                s.sim.draw(&mut pass);
                pass.set_viewport(0.0, 0.0, size.width as f32, size.height as f32, 0.0, 1.0);
            }
            self.egui_renderer.render(&mut pass, &paint_jobs, &screen);
        }
        let captured = match (&mut self.session, &mut self.recording) {
            (Some(s), Some(r)) if r.has_free_buffer() => {
                s.sim
                    .render_picture_to(&mut encoder, r.texture_view(), r.size(), self.c.render);
                r.capture(&mut encoder)
            }
            _ => false,
        };
        self.queue.submit(Some(encoder.finish()));
        if captured {
            if let Some(r) = &mut self.recording {
                r.submitted();
            }
        }
        frame.present();
        if self.idle() {
            let wanted = output.viewport_output.get(&egui::ViewportId::ROOT).map_or(IDLE_FRAME, |v| v.repaint_delay);
            self.next_frame = now + wanted.min(IDLE_FRAME);
        }
        for id in &output.textures_delta.free {
            self.egui_renderer.free_texture(id);
        }
    }

}

fn tr<'a>(ru: bool, en: &'a str, ru_text: &'a str) -> &'a str {
    if ru {
        ru_text
    } else {
        en
    }
}
