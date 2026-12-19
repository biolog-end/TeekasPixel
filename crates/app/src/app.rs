use std::sync::mpsc::Receiver;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use teekas_pixel_core::{DistanceLaw, EngineParams, Mode};
use winit::application::ApplicationHandler;
use winit::event::{ElementState, KeyEvent, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{Key, NamedKey};
use winit::window::Window;

use crate::images::{output_dir, timestamp, Picture};
use crate::record::Recorder;
use crate::session::{Session, MAX_SIDE};
use crate::sim::{MagnetMode, Physics, RenderMode};
use crate::tiles::{self, GridBy, Order, TileOptions};
use crate::video::{self, LiveOptions};

/// Hungarian time ≈ this · n³ on real pictures, measured on a laptop CPU with
/// AVX2 (96×96: 167 s headless, 264 s with the window running); about 3x
/// slower without AVX2.
const EXACT_SECS_PER_N3: f64 = 3.0e-10;
/// Above this estimate the exact mode shows a warning.
const EXACT_WARN_SECS: f64 = 20.0;

/// `dim`: floats per look, which the inner loop walks over.
fn exact_estimate_secs(n: usize, dim: usize) -> f64 {
    #[cfg(target_arch = "x86_64")]
    let simd = std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma");
    #[cfg(not(target_arch = "x86_64"))]
    let simd = false;
    let look = (dim as f64 + 4.0) / 7.0;
    EXACT_SECS_PER_N3 * (n as f64).powi(3) * look * if simd { 1.0 } else { 3.0 }
}

#[derive(Clone, Copy, PartialEq)]
enum Which {
    Source,
    Target,
}

#[derive(Clone, Copy, PartialEq)]
enum DialogTarget {
    SourceImage,
    SourceFolder,
    TargetImage,
    TargetVideo,
}

/// Everything the side panel edits.
struct Controls {
    ru: bool,
    source: Picture,
    target: Picture,
    width: u32,
    engine: EngineParams,
    physics: Physics,
    time_scale: f32,
    render: RenderMode,
    physics_paused: bool,
    /// 0 = every pixel's colour matters equally, 1 = full contrast map.
    importance: f32,
    tiles: TileOptions,
    live: LiveOptions,
}

enum Action {
    Rebuild,
    Pick(Which),
    PickFolder,
    PickVideo,
    PickCamera,
    RefreshCameras,
    Set(Which, Picture),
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

/// Mouse input over the canvas during one frame, in egui points.
#[derive(Default)]
struct CameraInput {
    pan: egui::Vec2,
    zoom: Option<(egui::Vec2, f32)>,
    reset: bool,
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
    /// Detected video capture devices, populated in the background.
    cameras: Vec<String>,
    cameras_rx: Option<Receiver<Result<Vec<String>, String>>>,
    /// Automatically pick the first camera once `cameras_rx` resolves.
    pick_camera_when_ready: bool,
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
    video_done: Option<Receiver<Result<PathBuf, String>>>,
    /// A saved picture still being encoded.
    png_done: Option<Receiver<Result<PathBuf, String>>>,
    last_frame: Instant,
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
            event_loop.set_control_flow(ControlFlow::WaitUntil(Instant::now() + Duration::from_millis(100)));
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
            engine: EngineParams::default(),
            physics: Physics::default(),
            time_scale: 1.0,
            render: RenderMode::Voronoi,
            physics_paused: false,
            importance: 0.5,
            tiles: TileOptions::default(),
            live: LiveOptions::default(),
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
            cameras: Vec::new(),
            cameras_rx: None,
            pick_camera_when_ready: false,
            target_aspect: None,
            folder_count: 0,
            exact_samples: Vec::new(),
            message: None,
            recording: None,
            video_done: None,
            png_done: None,
            last_frame: Instant::now(),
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
        let (tx, rx) = std::sync::mpsc::channel();
        let (device, queue, format) = (self.device.clone(), self.queue.clone(), self.surface_format);
        let (source, target) = (self.c.source.clone(), self.c.target.clone());
        let (width, params, importance, opts, live_opts) = (
            self.c.width,
            self.c.engine,
            self.c.importance,
            self.c.tiles,
            self.c.live,
        );
        std::thread::spawn(move || {
            let s = Session::new(
                device,
                queue,
                format,
                &source,
                &target,
                width,
                params,
                importance,
                opts,
                live_opts,
            );
            let _ = tx.send(s);
        });
        let applied = Applied {
            source: self.c.source.clone(),
            target: self.c.target.clone(),
            folder_count: self.folder_count,
        };
        self.building = Some((params, applied, rx));
    }

    fn scan_cameras(&mut self, pick_when_ready: bool) {
        self.pick_camera_when_ready |= pick_when_ready;
        if self.cameras_rx.is_some() {
            return;
        }
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let _ = tx.send(video::list_cameras());
        });
        self.cameras_rx = Some(rx);
    }

    fn poll_cameras(&mut self) {
        let Some(rx) = &self.cameras_rx else { return };
        match rx.try_recv() {
            Ok(Ok(list)) => {
                self.cameras_rx = None;
                self.cameras = list;
                let pick = std::mem::take(&mut self.pick_camera_when_ready);
                if pick {
                    if let Some(first) = self.cameras.first().cloned() {
                        self.apply(Action::Set(Which::Target, Picture::Camera(first)));
                    } else {
                        self.message = Some((
                            self.t("No webcam found", "Вебкамера не найдена").into(),
                            true,
                        ));
                    }
                }
            }
            Ok(Err(e)) => {
                self.cameras_rx = None;
                self.pick_camera_when_ready = false;
                self.message = Some((e, true));
            }
            Err(std::sync::mpsc::TryRecvError::Empty) => {}
            Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                self.cameras_rx = None;
                self.pick_camera_when_ready = false;
            }
        }
    }

    fn poll_build(&mut self) {
        let Some((_, _, rx)) = &self.building else {
            return;
        };
        let result = match rx.try_recv() {
            Ok(r) => r,
            Err(std::sync::mpsc::TryRecvError::Empty) => return,
            Err(std::sync::mpsc::TryRecvError::Disconnected) => Err(self.t("Loading failed", "Загрузка не удалась").into()),
        };
        let (params, applied, _) = self.building.take().expect("checked above");
        if std::mem::take(&mut self.rebuild_queued) {
            self.rebuild();
            return;
        }
        match result {
            Ok(s) => {
                self.message = (s.skipped > 0).then(|| {
                    let text = tr(self.c.ru, "pictures could not be read and were skipped", "картинок не прочитано, пропущены");
                    (format!("{} {text}", s.skipped), true)
                });
                self.target_aspect = Some(s.aspect);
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
                    (Which::Source, true) => (DialogTarget::SourceImage, "Из чего собирать (A)"),
                    (Which::Source, false) => (DialogTarget::SourceImage, "Pixels to rearrange (A)"),
                    (Which::Target, true) => (DialogTarget::TargetImage, "Что собрать (B)"),
                    (Which::Target, false) => (DialogTarget::TargetImage, "Picture to build (B)"),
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
            Action::PickVideo => {
                let title = if self.c.ru {
                    "Видео как цель (B)"
                } else {
                    "Video as target (B)"
                };
                let owner = crate::dialog::window_handle(&self.window);
                self.dialog = Some((DialogTarget::TargetVideo, crate::dialog::open_video(owner, title)));
            }
            Action::PickCamera => {
                if let Picture::Camera(_) = &self.c.target {
                    self.scan_cameras(false);
                } else if let Some(first) = self.cameras.first().cloned() {
                    self.apply(Action::Set(Which::Target, Picture::Camera(first)));
                } else {
                    self.scan_cameras(true);
                }
            }
            Action::RefreshCameras => {
                self.scan_cameras(false);
            }
            Action::Set(which, picture) => {
                match which {
                    Which::Source => {
                        if let Picture::Folder(dir) = &picture {
                            match tiles::list_images(dir) {
                                Ok(files) => self.folder_count = files.len(),
                                Err(e) => {
                                    self.message = Some((e, true));
                                    return;
                                }
                            }
                        }
                        self.c.source = picture;
                    }
                    Which::Target => {
                        let was_live = self.c.target.is_live();
                        let now_live = picture.is_live();
                        self.c.target = picture;
                        // A video's aspect comes from ffprobe; the build reports it.
                        self.target_aspect = if now_live { None } else { self.c.target.aspect().ok() };
                        if now_live {
                            self.c.engine.mode = Mode::Swap;
                            self.c.live.paused = false;
                            if !was_live && self.c.physics == Physics::liquid() {
                                self.c.physics = Physics::live();
                            }
                        }
                    }
                }
                self.rebuild();
            }
            Action::HeadTo(target) => {
                if let Some(s) = &mut self.session {
                    s.head_to(target);
                }
            }
            Action::Replay => {
                if let Some(s) = &mut self.session {
                    s.replay();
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
                            Mode::Exact => s.replay(),
                            Mode::Swap => {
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
                let dir = output_dir();
                let path = dir.join(format!("teekas_pixel_{}.png", timestamp()));
                let (tx, rx) = std::sync::mpsc::channel();
                std::thread::spawn(move || {
                    let saved = std::fs::create_dir_all(&dir)
                        .map_err(|e| e.to_string())
                        .and_then(|_| img.save(&path).map_err(|e| e.to_string()))
                        .map(|_| path);
                    let _ = tx.send(saved);
                });
                self.png_done = Some(rx);
            }
        }
    }

    /// Lets ffmpeg finish the file in the background.
    fn stop_recording(&mut self) {
        let Some(r) = self.recording.take() else { return };
        if let Some(s) = &mut self.session {
            s.sim.clear_record_view();
        }
        let (tx, rx) = std::sync::mpsc::channel();
        let device = self.device.clone();
        std::thread::spawn(move || {
            let _ = tx.send(r.finish(&device));
        });
        self.video_done = Some(rx);
    }

    fn poll_video(&mut self) {
        let Some(rx) = &self.video_done else { return };
        if let Ok(result) = rx.try_recv() {
            self.video_done = None;
            self.message = Some(match result {
                Ok(path) => (format!("{} {}", self.t("Video saved:", "Видео сохранено:"), path.display()), false),
                Err(e) => (e, true),
            });
        }
    }

    fn poll_png(&mut self) {
        let Some(rx) = &self.png_done else { return };
        if let Ok(result) = rx.try_recv() {
            self.png_done = None;
            self.message = Some(match result {
                Ok(path) => (format!("{} {}", self.t("Saved", "Сохранено:"), path.display()), false),
                Err(e) => (e, true),
            });
        }
    }

    fn poll_dialog(&mut self) {
        let Some((target, rx)) = &self.dialog else {
            return;
        };
        let target = *target;
        match rx.try_recv() {
            Ok(Ok(Some(path))) => {
                self.dialog = None;
                let (which, picture) = match target {
                    DialogTarget::SourceImage => (Which::Source, Picture::File(path)),
                    DialogTarget::SourceFolder => (Which::Source, Picture::Folder(path)),
                    DialogTarget::TargetVideo => (Which::Target, Picture::Video(path)),
                    DialogTarget::TargetImage => (Which::Target, Picture::File(path)),
                };
                self.apply(Action::Set(which, picture));
            }
            Ok(Ok(None)) => self.dialog = None,
            Ok(Err(e)) => {
                self.dialog = None;
                self.message = Some((e, true));
            }
            Err(_) => {}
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
        if dt > 0.0 {
            self.fps = self.fps * 0.95 + (1.0 / dt) * 0.05;
        }
        self.poll_dialog();
        self.poll_cameras();
        self.poll_build();
        self.poll_video();
        self.poll_png();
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
                if resp.double_clicked() {
                    cam.reset = true;
                }
                if resp.dragged() {
                    cam.pan = resp.drag_delta();
                    ctx.set_cursor_icon(egui::CursorIcon::Grabbing);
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
            if let Some((e, kept)) = s.take_live_failure() {
                self.c.live = kept;
                self.message = Some((e, true));
            }
            s.set_live_options(self.c.live);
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
        for id in &output.textures_delta.free {
            self.egui_renderer.free_texture(id);
        }
    }

    /// Options of a folder source; they apply on the next rebuild.
    fn tile_settings(&mut self, ui: &mut egui::Ui) {
        let ru = self.c.ru;
        let t = &mut self.c.tiles;
        ui.horizontal(|ui| {
            ui.label(tr(ru, "Grid:", "Сетка:"));
            ui.radio_value(&mut t.grid_by, GridBy::Count, tr(ru, "by picture count", "по числу картинок"));
            ui.radio_value(&mut t.grid_by, GridBy::Width, tr(ru, "by width", "по ширине"));
        });
        ui.horizontal(|ui| {
            ui.label(tr(ru, "Order:", "Порядок:"));
            ui.radio_value(&mut t.order, Order::Random, tr(ru, "random", "случайно"));
            ui.radio_value(&mut t.order, Order::Name, tr(ru, "by name", "по имени"));
        })
        .response
        .on_hover_text(tr(
            ru,
            "How pictures lie in A, and which ones are repeated or left out when the grid has more or fewer slots than pictures. By name: the first are repeated, the last left out.",
            "Как картинки лежат в A и какие повторяются или не входят, если мест в сетке больше или меньше, чем картинок. По имени: повторяются первые, не входят последние.",
        ));
        ui.horizontal(|ui| {
            ui.label(tr(ru, "Zones:", "Зоны:"));
            for z in 1..=4 {
                ui.selectable_value(&mut t.zones, z, format!("{z}×{z}"));
            }
        })
        .response
        .on_hover_text(tr(
            ru,
            "A tile and a place in B are compared by the colours of this many zones: 1×1 only by the mean colour, 3×3 also by where the light and dark parts are. More zones: a sharper mosaic, a slower exact solve.",
            "Плитка и место в B сравниваются по цветам стольких зон: 1×1 только по среднему цвету, 3×3 ещё и по тому, где светлые и тёмные части. Больше зон: чётче мозаика, дольше точный расчёт.",
        ));
        ui.horizontal(|ui| {
            ui.label(tr(ru, "Tile:", "Плитка:"));
            for px in [16, 32, 64, 128] {
                ui.selectable_value(&mut t.tile_px, px, format!("{px}"));
            }
            ui.label("px");
        });
        let count = self
            .target_aspect
            .map(|a| Session::plan_grid(&self.c.source, a, self.c.width, *t, self.folder_count).len())
            .map_or(self.folder_count, |slots| slots.min(self.folder_count));
        let mb = tiles::atlas_bytes(count, t.tile_px) as f64 / (1 << 20) as f64;
        ui.label(
            egui::RichText::new(format!(
                "{}: ~{mb:.0} {}",
                tr(ru, "video memory for tiles", "видеопамять под плитки"),
                tr(ru, "MB", "МБ")
            ))
            .weak(),
        );
    }

    fn live_settings(&mut self, ui: &mut egui::Ui, actions: &mut Vec<Action>) {
        let ru = self.c.ru;
        match self.c.target.clone() {
            Picture::Camera(current) => {
                ui.horizontal(|ui| {
                    ui.label(tr(ru, "Device:", "Устройство:"));
                    egui::ComboBox::from_id_salt("camera_device")
                        .selected_text(&current)
                        .width(190.0)
                        .show_ui(ui, |ui| {
                            if self.cameras.is_empty() {
                                let _ = ui.selectable_label(true, &current);
                            } else {
                                for cam in &self.cameras {
                                    if ui.selectable_label(cam == &current, cam).clicked()
                                        && cam != &current
                                    {
                                        actions.push(Action::Set(
                                            Which::Target,
                                            Picture::Camera(cam.clone()),
                                        ));
                                    }
                                }
                            }
                        });
                    if ui
                        .add_enabled(self.cameras_rx.is_none(), egui::Button::new("↻"))
                        .on_hover_text(tr(ru, "Refresh camera list", "Обновить список камер"))
                        .clicked()
                    {
                        actions.push(Action::RefreshCameras);
                    }
                });
                ui.horizontal(|ui| {
                    ui.checkbox(&mut self.c.live.mirror, tr(ru, "mirror", "зеркально"));
                    ui.checkbox(&mut self.c.live.paused, tr(ru, "freeze frame", "стоп-кадр"));
                });
            }
            Picture::Video(_) => {
                ui.horizontal(|ui| {
                    let pause_label = if self.c.live.paused {
                        tr(ru, "▶ Play video", "▶ Играть видео")
                    } else {
                        tr(ru, "⏸ Pause video", "⏸ Пауза видео")
                    };
                    if ui.button(pause_label).clicked() {
                        self.c.live.paused = !self.c.live.paused;
                    }
                    ui.checkbox(&mut self.c.live.looping, tr(ru, "loop", "повтор"));
                });
                ui.add(
                    egui::Slider::new(&mut self.c.live.speed, 0.25..=2.0)
                        .logarithmic(true)
                        .suffix("×")
                        .text(tr(ru, "video speed", "скорость видео")),
                );
            }
            _ => {}
        }
        if self.c.width > 256 {
            ui.label(
                egui::RichText::new(tr(
                    ru,
                    "Tip: width 64–200 tracks live video much more smoothly",
                    "Совет: для плавного живого видео лучше ширина 64–200",
                ))
                .weak(),
            );
        }
    }

    fn panel(&mut self, ui: &mut egui::Ui, actions: &mut Vec<Action>) {
        let ru = self.c.ru;
        ui.spacing_mut().slider_width = 150.0;
        ui.horizontal(|ui| {
            ui.heading("TeekasPixel");
            ui.add_space(12.0);
            ui.selectable_value(&mut self.c.ru, true, "RU");
            ui.selectable_value(&mut self.c.ru, false, "EN");
        });
        ui.label(
            egui::RichText::new(tr(
                ru,
                "Nothing is drawn or erased: the pixels of A only move to build B.",
                "Ничего не рисуется и не стирается: пиксели A только перелетают, собирая B.",
            ))
            .weak(),
        );
        ui.add_space(6.0);

        let busy = self.dialog.is_some();
        egui::CollapsingHeader::new(tr(ru, "Pictures", "Картинки"))
            .default_open(true)
            .show(ui, |ui| {
                for (which, label, current) in [
                    (
                        Which::Source,
                        tr(ru, "From (A):", "Из чего (A):"),
                        self.c.source.clone(),
                    ),
                    (
                        Which::Target,
                        tr(ru, "Into (B):", "Во что (B):"),
                        self.c.target.clone(),
                    ),
                ] {
                    ui.horizontal(|ui| {
                        ui.label(label);
                        ui.strong(current.label(ru));
                    });
                    ui.horizontal_wrapped(|ui| {
                        if ui
                            .add_enabled(!busy, egui::Button::new(tr(ru, "File…", "Файл…")))
                            .clicked()
                        {
                            actions.push(Action::Pick(which));
                        }
                        if which == Which::Target {
                            if ui
                                .add_enabled(!busy, egui::Button::new(tr(ru, "Video…", "Видео…")))
                                .on_hover_text(tr(
                                    ru,
                                    "Stream a video file frame by frame as a live target (needs ffmpeg in PATH)",
                                    "Потоковое видео как живая цель: пиксели перетекают за кадрами (нужен ffmpeg в PATH)",
                                ))
                                .clicked()
                            {
                                actions.push(Action::PickVideo);
                            }
                            let scanning = self.cameras_rx.is_some();
                            if ui
                                .add_enabled(!scanning, egui::Button::new(tr(ru, "Webcam", "Камера")))
                                .on_hover_text(tr(
                                    ru,
                                    "Capture your webcam as a live target (needs ffmpeg in PATH)",
                                    "Вебкамера как живая цель в реальном времени (нужен ffmpeg в PATH)",
                                ))
                                .clicked()
                            {
                                actions.push(Action::PickCamera);
                            }
                            if scanning {
                                ui.spinner();
                            }
                        }
                        if ui.button(tr(ru, "Gradient", "Градиент")).clicked() {
                            actions.push(Action::Set(which, Picture::Gradient));
                        }
                        if ui.button(tr(ru, "Built-in", "Встроенная")).clicked() {
                            actions.push(Action::Set(which, Picture::Builtin));
                        }
                        if which == Which::Source
                            && ui
                                .add_enabled(!busy, egui::Button::new(tr(ru, "Folder…", "Папка…")))
                                .on_hover_text(tr(
                                    ru,
                                    "Every picture in the folder becomes a tile that flies into place",
                                    "Каждая картинка из папки становится плиткой, которая летит на своё место",
                                ))
                                .clicked()
                        {
                            actions.push(Action::PickFolder);
                        }
                    });
                }
                if self.c.target.is_live() {
                    ui.add_space(4.0);
                    self.live_settings(ui, actions);
                }
                let folder = matches!(self.c.source, Picture::Folder(_));
                if folder {
                    ui.add_space(4.0);
                    self.tile_settings(ui);
                }
                ui.add_space(4.0);
                if !folder || self.c.tiles.grid_by == GridBy::Width {
                    let max = if folder { crate::session::MAX_TILE_SIDE } else { MAX_SIDE };
                    ui.add(
                        egui::Slider::new(&mut self.c.width, 8..=max)
                            .logarithmic(true)
                            .text(tr(ru, "grid width", "ширина сетки")),
                    );
                }
                if let Some(g) = self
                    .target_aspect
                    .map(|a| Session::plan_grid(&self.c.source, a, self.c.width, self.c.tiles, self.folder_count))
                {
                    let applied = self.session.as_ref().is_some_and(|s| s.grid == g);
                    ui.label(format!(
                        "{} × {} = {} {}{}",
                        g.width,
                        g.height,
                        g.len(),
                        if folder { tr(ru, "tiles", "плиток") } else { tr(ru, "pixels", "пикселей") },
                        if applied {
                            ""
                        } else {
                            tr(ru, "  (not applied)", "  (не применено)")
                        }
                    ));
                    if folder {
                        let (n, slots) = (self.folder_count, g.len());
                        let note = match slots.cmp(&n) {
                            std::cmp::Ordering::Greater => format!(
                                "{n} {}, {} {}",
                                tr(ru, "pictures", "картинок"),
                                slots - n,
                                tr(ru, "repeated", "повторятся")
                            ),
                            std::cmp::Ordering::Less => format!(
                                "{n} {}, {} {}",
                                tr(ru, "pictures", "картинок"),
                                n - slots,
                                tr(ru, "left out", "не войдут")
                            ),
                            std::cmp::Ordering::Equal => format!("{n} {}", tr(ru, "pictures, each once", "картинок, каждая по разу")),
                        };
                        ui.label(egui::RichText::new(note).weak());
                    }
                }
                ui.horizontal(|ui| {
                    if ui
                        .button(tr(ru, "⟲ Rebuild from scratch", "⟲ Пересобрать заново"))
                        .clicked()
                    {
                        actions.push(Action::Rebuild);
                    }
                    if self.building.is_some() {
                        ui.spinner();
                        ui.label(tr(ru, "loading…", "загрузка…"));
                    }
                });
            });

        let heading_to_target = self.session.as_ref().is_none_or(|s| s.heading_to_target);
        egui::CollapsingHeader::new(tr(ru, "Direction", "Направление"))
            .default_open(true)
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    if ui
                        .selectable_label(
                            heading_to_target,
                            tr(ru, "▶ Build B", "▶ Собрать B"),
                        )
                        .clicked()
                    {
                        actions.push(Action::HeadTo(true));
                    }
                    if ui
                        .selectable_label(
                            !heading_to_target,
                            tr(ru, "◀ Back to A", "◀ Вернуть A"),
                        )
                        .clicked()
                    {
                        actions.push(Action::HeadTo(false));
                    }
                    if ui
                        .add_enabled(
                            self.session.is_some(),
                            egui::Button::new(tr(ru, "⟳ Replay", "⟳ Заново")),
                        )
                        .on_hover_text(tr(
                            ru,
                            "Resets pixels to the start of this transition and plays the morph cleanly toward the current assignment (without re-solving).",
                            "Возвращает пиксели в начало текущего перехода и чисто проигрывает превращение к уже найденному решению (без пересчёта).",
                        ))
                        .clicked()
                    {
                        actions.push(Action::Replay);
                    }
                });
            });

        egui::CollapsingHeader::new(tr(ru, "Assignment", "Кто куда летит")).default_open(true).show(ui, |ui| {
            let n = self.session.as_ref().map_or(0, |s| s.grid.len());
            let dim = self.session.as_ref().map_or(3, Session::dim);
            let live_target = self.c.target.is_live();
            ui.radio_value(&mut self.c.engine.mode, Mode::Swap, tr(ru, "Fast: parallel swaps", "Быстрый: параллельные обмены"));
            ui.add_enabled_ui(!live_target, |ui| {
                ui.radio_value(&mut self.c.engine.mode, Mode::Exact, tr(ru, "Exact: Hungarian method", "Точный: венгерский алгоритм"))
                    .on_disabled_hover_text(tr(
                        ru,
                        "Live video and webcam targets always use fast parallel swaps",
                        "Для живого видео и вебкамеры всегда используется быстрый режим",
                    ));
            });
            let est = exact_estimate_secs(n, dim);
            if !live_target && est > EXACT_WARN_SECS {
                let color = if est > 3600.0 { egui::Color32::from_rgb(240, 110, 110) } else { egui::Color32::from_rgb(235, 190, 90) };
                ui.colored_label(
                    color,
                    format!(
                        "⚠ {} ~{}",
                        tr(ru, "exact solve for this size takes", "точный расчёт для этого размера займёт"),
                        human_duration(est, ru)
                    ),
                )
                .on_hover_text(tr(
                    ru,
                    "Rough estimate for a typical picture; the time grows with the cube of the pixel count. Switching back to the fast mode stops it.",
                    "Грубая оценка для обычной картинки; время растёт как куб числа пикселей. Переключение на быстрый режим прерывает расчёт.",
                ));
            }
            let grid = self.session.as_ref().map(|s| s.grid).or_else(|| {
                self.target_aspect
                    .map(|a| Session::plan_grid(&self.c.source, a, self.c.width, self.c.tiles, self.folder_count))
            });
            let mut relative = self.c.engine.cost.relative;
            if ui
                .checkbox(&mut relative, tr(ru, "scale with the picture", "относительно размера картинки"))
                .on_hover_text(tr(
                    ru,
                    "On: distance penalty and swap radius are measured in parts of the picture, and swaps/s is given as for a 128×128 grid and grows with the pixel count, so all of them act alike at any grid size. Off: in pixels and plain swaps per second. Switching converts the values so nothing changes right now.",
                    "Вкл: штраф за расстояние и радиус обмена считаются в долях картинки, а перестановки/с задаются как для сетки 128×128 и растут с числом пикселей, поэтому всё действует одинаково при любом размере сетки. Выкл: в пикселях и в настоящих перестановках в секунду. При переключении значения пересчитываются, и сейчас ничего не меняется.",
                ))
                .changed()
            {
                let grid = grid.unwrap_or(teekas_pixel_core::Grid::new(128, 128));
                self.c.engine = self.c.engine.with_relative(relative, grid);
            }
            ui.horizontal(|ui| {
                ui.label(tr(ru, "Distance law:", "Штраф пути:"));
                let mut law = self.c.engine.cost.law;
                let changed = ui
                    .radio_value(&mut law, DistanceLaw::Quartic, tr(ru, "d⁴ (local flow)", "d⁴ (поток)"))
                    .on_hover_text(tr(
                        ru,
                        "Quartic (d⁴): short hops are nearly free, while cross-picture flights are heavily penalized — keeps movement local so the image melts in place instead of turning into noise.",
                        "Четвёртая степень (d⁴): короткие сдвиги почти бесплатны, а перелёты через всю картинку сильно штрафуются — пиксели перетекают локально без «песка» в середине перехода.",
                    ))
                    .changed()
                    | ui
                        .radio_value(&mut law, DistanceLaw::Quadratic, tr(ru, "d² (classic)", "d² (обычный)"))
                        .on_hover_text(tr(
                            ru,
                            "Quadratic (d²): classic L2 optimal transport with non-crossing straight paths.",
                            "Квадратичный (d²): классический оптимальный транспорт с непересекающимися траекториями.",
                        ))
                        .changed();
                if changed {
                    self.c.engine.cost = self.c.engine.cost.with_law(law);
                }
            });
            ui.add(
                egui::Slider::new(&mut self.c.engine.cost.distance_weight, 0.0..=100.0)
                    .logarithmic(true)
                    .smallest_positive(0.001)
                    .text(tr(ru, "distance penalty", "штраф за расстояние")),
            )
            .on_hover_text(tr(ru,
                "Higher: pixels prefer short hops to near neighbours. Lower: truer colours, longer flights.",
                "Больше: пиксели меняются с ближайшими соседями. Меньше: точнее цвета, но дальше полёт.",
            ));
            ui.add(
                egui::Slider::new(&mut self.c.importance, 0.0..=1.0).text(tr(ru, "importance map", "карта важности")),
            )
            .on_hover_text(tr(
                ru,
                "Colour accuracy matters more on edges and details, less on flat areas: background pixels stay put, only what forms the new shapes moves.",
                "Точность цвета важнее на контурах и деталях, меньше на ровных участках: фон остаётся на месте, двигается только то, что формирует новые формы.",
            ));
            ui.horizontal(|ui| {
                ui.add(
                    egui::Slider::new(&mut self.c.engine.moves_per_sec, 0.0..=10_000_000.0)
                        .logarithmic(true)
                        .smallest_positive(1.0)
                        .text(tr(ru, "swaps/s", "перестановок/с")),
                )
                .on_hover_text(tr(
                    ru,
                    "Speed limit for a slow, watchable transformation (0 = no limit). The most useful swaps go first. In exact mode the finished solution is applied at this pace. When scaling with the picture: as for a 128×128 grid, more on bigger ones.",
                    "Ограничение скорости для медленного красивого превращения (0 = без ограничения). Самые полезные перестановки идут первыми. В точном режиме готовое решение применяется с этой скоростью. Если «относительно размера»: как для сетки 128×128, на больших больше.",
                ));
                if let (true, Some(g)) = (self.c.engine.cost.relative && self.c.engine.moves_per_sec > 0.0, grid) {
                    ui.label(egui::RichText::new(format!("= {}", human(self.c.engine.swaps_per_sec(g) as f64))).weak());
                }
            });
            if self.c.engine.mode == Mode::Swap {
                ui.horizontal(|ui| {
                    let engine = &mut self.c.engine;
                    let radius = if engine.cost.relative {
                        egui::Slider::new(&mut engine.max_radius, 0.0..=100.0)
                            .logarithmic(true)
                            .smallest_positive(0.1)
                            .suffix(" %")
                    } else {
                        egui::Slider::new(&mut engine.max_radius, 0.0..=MAX_SIDE as f32)
                            .logarithmic(true)
                            .smallest_positive(1.0)
                            .integer()
                    };
                    ui.add(radius.text(tr(ru, "swap radius", "радиус обмена")))
                        .on_hover_text(tr(
                            ru,
                            "Pixels only swap with partners at most this far away (0 = any), so changes spread locally. In percent of the picture's long side, or in pixels when not scaling with the picture.",
                            "Пиксели меняются только с партнёрами не дальше этого расстояния (0 = любое), изменения расходятся локально. В процентах длинной стороны картинки или в пикселях, если не «относительно размера».",
                        ));
                    if let (true, Some(g)) = (self.c.engine.cost.relative && self.c.engine.max_radius > 0.0, grid) {
                        ui.label(egui::RichText::new(format!("= {}", self.c.engine.radius_slots(g))).weak());
                    }
                });
                ui.add(
                    egui::Slider::new(&mut self.c.engine.min_gain, 0.0..=0.5)
                        .logarithmic(true)
                        .smallest_positive(1e-5)
                        .text(tr(ru, "stop threshold", "порог остановки")),
                )
                .on_hover_text(tr(
                    ru,
                    "A swap is only made if it lowers the cost by more than this (0 = keep polishing). Higher stops sooner once only tiny tweaks remain.",
                    "Обмен засчитывается, только если снижает штраф больше чем на это значение (0 = улучшать без остановки). Выше — быстрее останавливается, когда остались только мелкие поправки.",
                ));
                ui.checkbox(&mut self.c.engine.anneal, tr(ru, "annealing (more exact)", "отжиг (точнее)")).on_hover_text(tr(
                    ru,
                    "Each new solve starts by sometimes accepting worse swaps, cooling down. Fixes stray pixels a single swap can't.",
                    "Каждый новый подбор сначала иногда принимает худшие обмены, постепенно остывая. Убирает застрявшие пиксели, которые одним обменом не исправить.",
                ));
            }
            ui.checkbox(&mut self.c.engine.paused, tr(ru, "pause solver", "пауза подбора"));

            if let Some(s) = &self.session {
                let st = s.engine.status();
                ui.horizontal(|ui| {
                    if st.finishing {
                        if ui.button(tr(ru, "▶ Keep going", "▶ Продолжай")).clicked() {
                            actions.push(Action::Finish(false));
                        }
                    } else if ui
                        .button(tr(ru, "⏹ Wrap up", "⏹ Заканчивай"))
                        .on_hover_text(tr(
                            ru,
                            "Swaps must gain more and more to be made: small ones stop first, then all of them, and the pixels settle into a clean picture. A slow exact reveal completes at once.",
                            "Обмены должны давать всё больший выигрыш: сначала прекращаются мелкие, потом все, и пиксели встают в чистую картинку. Медленное открытие точного решения завершается сразу.",
                        ))
                        .clicked()
                    {
                        actions.push(Action::Finish(true));
                    }
                });
                if st.exact_running {
                    let done = s.engine.exact_progress() as f64 / st.exact_total.max(1) as f64;
                    let elapsed = st.exact_started.map_or(0.0, |t| t.elapsed().as_secs_f64());
                    if self.exact_samples.last().is_some_and(|l| l.0 > elapsed) {
                        self.exact_samples.clear();
                    }
                    if self.exact_samples.last().is_none_or(|l| elapsed - l.0 >= 0.25) {
                        self.exact_samples.push((elapsed, done));
                    }
                    let left = match eta_secs(&self.exact_samples) {
                        Some(left) => human_duration(left, ru),
                        None => human_duration((exact_estimate_secs(n, dim) - elapsed).max(0.0), ru),
                    };
                    ui.add(egui::ProgressBar::new(done as f32).text(format!(
                        "{:.1}%  {}  · {} ~{left}",
                        done * 100.0,
                        human_duration(elapsed, ru),
                        tr(ru, "left", "осталось"),
                    )));
                }
                egui::Grid::new("stats").num_columns(2).show(ui, |ui| {
                    ui.label(tr(ru, "total cost", "суммарный штраф"));
                    ui.label(format!("{:.2}", st.cost));
                    ui.end_row();
                    if self.c.engine.mode == Mode::Swap {
                        ui.label(tr(ru, "pairs tested/s", "проверок пар/с"));
                        ui.label(human(st.attempted_per_sec));
                        ui.end_row();
                        ui.label(tr(ru, "swaps made/s", "обменов/с"));
                        ui.label(human(st.accepted_per_sec));
                        ui.end_row();
                    } else if let Some(t) = st.last_exact_secs {
                        ui.label(tr(ru, "last exact solve", "последний расчёт"));
                        ui.label(human_duration(t as f64, ru));
                        ui.end_row();
                    }
                    if st.reveal_left > 0 {
                        ui.label(tr(ru, "swaps left", "осталось перестановок"));
                        ui.label(human(st.reveal_left as f64));
                        ui.end_row();
                    }
                    if s.is_live() {
                        ui.label(tr(ru, "video frames", "кадров видео"));
                        ui.label(format!("{}", s.live_frames()));
                        ui.end_row();
                    }
                    ui.label(tr(ru, "state", "состояние"));
                    ui.label(if st.exact_running {
                        tr(ru, "solving", "считает")
                    } else if st.finishing && !st.converged {
                        tr(ru, "wrapping up", "заканчивает")
                    } else if st.annealing && self.c.engine.mode == Mode::Swap {
                        tr(ru, "annealing", "отжиг")
                    } else if st.converged {
                        tr(ru, "settled", "сошёлся")
                    } else {
                        tr(ru, "improving", "улучшает")
                    });
                    ui.end_row();
                });
            }
        });

        egui::CollapsingHeader::new(tr(ru, "Physics", "Физика"))
            .default_open(true)
            .show(ui, |ui| {
                let p = &mut self.c.physics;
                ui.horizontal(|ui| {
                    ui.label(tr(ru, "Preset:", "Пресет:"));
                    if ui
                        .selectable_label(*p == Physics::liquid(), tr(ru, "Liquid", "Жидкость"))
                        .clicked()
                    {
                        *p = Physics::liquid();
                    }
                    if ui
                        .selectable_label(*p == Physics::classic(), tr(ru, "Classic", "Классика"))
                        .clicked()
                    {
                        *p = Physics::classic();
                    }
                    if ui
                        .selectable_label(*p == Physics::live(), tr(ru, "Live video", "Живое видео"))
                        .clicked()
                    {
                        *p = Physics::live();
                    }
                });
                ui.horizontal(|ui| {
                    ui.label(tr(ru, "Magnet:", "Магнит:"));
                    ui.radio_value(&mut p.magnet, MagnetMode::Melt, tr(ru, "Melt (t³)", "Плавление (t³)"))
                        .on_hover_text(tr(
                            ru,
                            "Starts gentle and ramps up cubically (t³) while pulling farther pixels harder: the picture melts into swirling streams before snapping into B.",
                            "Начинает мягко и нарастает по кубу времени (t³), сильнее тянет дальние пиксели: картинка сначала «плавится» в потоки, а потом резко собирается в B.",
                        ));
                    ui.radio_value(&mut p.magnet, MagnetMode::Linear, tr(ru, "Constant", "Постоянный"))
                        .on_hover_text(tr(
                            ru,
                            "Constant linear spring toward each pixel's target from the very first frame.",
                            "Постоянная линейная пружина к цели каждого пикселя с самого первого кадра.",
                        ));
                });
                if p.magnet == MagnetMode::Melt {
                    ui.add(
                        egui::Slider::new(&mut p.ramp, 0.03..=0.5)
                            .logarithmic(true)
                            .text(tr(ru, "melt ramp", "разгон магнита")),
                    )
                    .on_hover_text(tr(
                        ru,
                        "How quickly the magnet builds up: lower = longer dramatic melt before snapping, higher = faster transition.",
                        "Скорость нарастания магнита: меньше — дольше и плавнее «плавление» перед сборкой, больше — быстрее переход.",
                    ));
                }
                ui.add(
                    egui::Slider::new(&mut p.attraction, 0.1..=50.0)
                        .logarithmic(true)
                        .text(tr(ru, "magnet strength", "сила магнита")),
                );
                ui.add(egui::Slider::new(&mut p.viscosity, 0.0..=30.0).text(tr(
                    ru,
                    "viscosity",
                    "вязкость",
                )));
                ui.add(
                    egui::Slider::new(&mut p.max_speed, 0.02..=3.0)
                        .logarithmic(true)
                        .text(tr(ru, "max speed", "макс. скорость")),
                );
                ui.add(egui::Slider::new(&mut p.repulsion, 0.0..=200.0).text(tr(
                    ru,
                    "personal space",
                    "личное пространство",
                )));
                ui.add(egui::Slider::new(&mut p.radius, 0.1..=1.0).text(tr(
                    ru,
                    "its radius",
                    "его радиус",
                )));
                ui.add(
                    egui::Slider::new(&mut p.alignment, 0.0..=150.0)
                        .logarithmic(true)
                        .smallest_positive(0.5)
                        .text(tr(ru, "flocking", "стайность")),
                );
                ui.add(egui::Slider::new(&mut p.sidestep, 0.0..=1.5).text(tr(
                    ru,
                    "sidestep",
                    "объезд справа",
                )));
                ui.add(egui::Slider::new(&mut p.wall, 0.0..=300.0).text(tr(ru, "walls", "стенки")));
                ui.add(egui::Slider::new(&mut p.jitter, 0.0..=200.0).text(tr(
                    ru,
                    "unstick kick",
                    "пинок слипшихся",
                )));
                ui.add(
                    egui::Slider::new(&mut self.c.time_scale, 0.05..=4.0)
                        .logarithmic(true)
                        .text(tr(ru, "time speed", "скорость времени")),
                );
                ui.horizontal(|ui| {
                    ui.checkbox(
                        &mut self.c.physics_paused,
                        tr(ru, "pause (Space)", "пауза (пробел)"),
                    );
                    if ui.button(tr(ru, "Reset", "Сбросить")).clicked() {
                        self.c.physics = Physics::default();
                        self.c.time_scale = 1.0;
                    }
                });
            });

        egui::CollapsingHeader::new(tr(ru, "View", "Вид"))
            .default_open(true)
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.radio_value(
                        &mut self.c.render,
                        RenderMode::Voronoi,
                        tr(ru, "Voronoi", "Вороной"),
                    );
                    ui.radio_value(
                        &mut self.c.render,
                        RenderMode::Dots,
                        if matches!(self.c.source, Picture::Folder(_)) {
                            tr(ru, "Squares", "Квадраты")
                        } else {
                            tr(ru, "Dots", "Точки")
                        },
                    );
                });
                ui.horizontal(|ui| {
                    if ui
                        .add_enabled(self.png_done.is_none(), egui::Button::new(tr(ru, "Save PNG", "Сохранить PNG")))
                        .clicked()
                    {
                        actions.push(Action::Save);
                    }
                    if ui.button(tr(ru, "Reset camera", "Сбросить камеру")).clicked() {
                        actions.push(Action::ResetCamera);
                    }
                });
                ui.horizontal(|ui| {
                    if let Some(r) = &self.recording {
                        let secs = r.seconds() as u64;
                        let label = format!("⏹ {} {}:{:02}", tr(ru, "Stop", "Стоп"), secs / 60, secs % 60);
                        if ui.button(egui::RichText::new(label).color(egui::Color32::from_rgb(240, 110, 110))).clicked() {
                            actions.push(Action::Record(false));
                        }
                    } else {
                        let ready = self.session.is_some() && self.video_done.is_none() && self.building.is_none();
                        let button = ui
                            .add_enabled(ready, egui::Button::new(tr(ru, "⏺ Record video", "⏺ Записать видео")))
                            .on_hover_text(tr(
                                ru,
                                "Records the generated picture itself (without camera zoom or borders) to an mp4 next to the program through ffmpeg. In exact mode it replays the computed animation; in fast mode it restarts generation from scratch. Stops only when you click Stop. Needs ffmpeg in PATH.",
                                "Записывает саму картинку (без зума камеры и чёрных полей) в mp4 рядом с программой через ffmpeg. В точном режиме заново проигрывает готовое решение, в быстром — начинает генерацию заново. Останавливается только по кнопке «Стоп». Нужен ffmpeg в PATH.",
                            ))
                            .on_disabled_hover_text(if self.video_done.is_some() {
                                tr(ru, "Waiting for the previous video to be written", "Ждёт, пока запишется предыдущее видео")
                            } else {
                                tr(ru, "Waiting for the picture to load", "Ждёт загрузки картинки")
                            });
                        if button.clicked() {
                            actions.push(Action::Record(true));
                        }
                    }
                    if self.video_done.is_some() {
                        ui.spinner();
                        ui.label(tr(ru, "writing video…", "запись видео…"));
                    }
                });
                ui.label(
                    egui::RichText::new(tr(
                        ru,
                        "Wheel: zoom · drag: move · double click: whole picture",
                        "Колесо: приблизить · перетаскивание: сдвиг · двойной клик: вся картинка",
                    ))
                    .weak(),
                );
                ui.label(egui::RichText::new(format!("{:.0} FPS", self.fps)).weak());
            });

        if let Some((msg, error)) = &self.message {
            ui.add_space(6.0);
            let color = if *error {
                egui::Color32::from_rgb(240, 110, 110)
            } else {
                egui::Color32::from_rgb(130, 200, 140)
            };
            ui.colored_label(color, msg);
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

/// Time left in an exact solve. Elapsed time grows like `done^p` with `p`
/// between ~1.5 and ~2.5 depending on the picture, so `p` is fitted from now
/// and the moment half as much time had passed.
fn eta_secs(samples: &[(f64, f64)]) -> Option<f64> {
    let &(t, r) = samples.last()?;
    if r < 0.05 || t < 2.0 {
        return None;
    }
    let &(t0, r0) = samples.get(samples.partition_point(|s| s.0 < t / 2.0))?;
    if r0 <= 0.0 || r0 >= r {
        return None;
    }
    let p = ((t / t0).ln() / (r / r0).ln()).clamp(1.0, 3.0);
    Some(t / r.powf(p) - t)
}

fn human_duration(secs: f64, ru: bool) -> String {
    let units: [(f64, &str, &str); 6] = [
        (365.25 * 86400.0, "years", "лет"),
        (86400.0, "days", "дн"),
        (3600.0, "h", "ч"),
        (60.0, "min", "мин"),
        (1.0, "s", "с"),
        (0.0, "s", "с"),
    ];
    let (size, en, r) = units.iter().copied().find(|(size, ..)| secs >= *size).unwrap_or(units[5]);
    let value = if size > 0.0 { secs / size } else { secs };
    let name = if ru { r } else { en };
    if value >= 100.0 {
        format!("{} {name}", human(value))
    } else if value >= 10.0 || size <= 1.0 {
        format!("{value:.0} {name}")
    } else {
        format!("{value:.1} {name}")
    }
}

fn human(v: f64) -> String {
    if v >= 1e6 {
        format!("{:.1} M", v / 1e6)
    } else if v >= 1e3 {
        format!("{:.1} k", v / 1e3)
    } else {
        format!("{v:.0}")
    }
}
