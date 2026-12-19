//! Streaming video file and webcam targets decoded through ffmpeg.
//!
//! Decoding, resizing and OKLab / importance conversion all happen on a
//! background thread. Only the newest prepared frame is kept in a single-slot
//! mailbox, so latency never builds up even when the solver or UI is slower
//! than the video stream.

use std::io::{BufRead, BufReader, Read};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStderr, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::mpsc;
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use teekas_pixel_core::color;
use teekas_pixel_core::importance::contrast_weights;
use teekas_pixel_core::Grid;

use crate::tiles;

pub const VIDEO_EXTENSIONS: &[&str] = &[
    "mp4", "mkv", "mov", "avi", "webm", "wmv", "m4v", "flv", "ts", "mpg", "mpeg", "gif",
];

/// Default aspect used for webcams when we open them directly without a
/// separate warm-up probe; ffmpeg's crop filter fills any grid cleanly.
pub const DEFAULT_CAMERA_ASPECT: f32 = 16.0 / 9.0;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VideoInfo {
    pub width: u32,
    pub height: u32,
    pub fps: f32,
}

impl VideoInfo {
    pub fn aspect(&self) -> f32 {
        self.width as f32 / self.height.max(1) as f32
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LiveOptions {
    pub paused: bool,
    pub speed: f32,
    pub looping: bool,
    pub mirror: bool,
}

impl Default for LiveOptions {
    fn default() -> Self {
        Self {
            paused: false,
            speed: 1.0,
            looping: true,
            mirror: true,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum LiveSource {
    File(PathBuf),
    Camera(String),
}

/// Ready-to-consume target frame prepared off the UI thread.
pub struct PreparedFrame {
    pub looks: Vec<f32>,
    pub mean: Vec<[f32; 3]>,
    pub weight: Vec<f32>,
}

fn no_window(cmd: &mut Command) {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
    #[cfg(not(windows))]
    let _ = cmd;
}

/// Lists available video capture devices (DirectShow on Windows).
pub fn list_cameras() -> Result<Vec<String>, String> {
    #[cfg(windows)]
    {
        let mut cmd = Command::new("ffmpeg");
        cmd.args(["-hide_banner", "-list_devices", "true", "-f", "dshow", "-i", "dummy"])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::piped());
        no_window(&mut cmd);
        let out = cmd.output().map_err(|e| match e.kind() {
            std::io::ErrorKind::NotFound => {
                "ffmpeg not found: install it and add it to PATH".to_string()
            }
            _ => format!("ffmpeg: {e}"),
        })?;
        let stderr = String::from_utf8_lossy(&out.stderr);
        Ok(parse_dshow_video_devices(&stderr))
    }
    #[cfg(not(windows))]
    {
        Ok(Vec::new())
    }
}

fn parse_dshow_video_devices(stderr: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut in_video_section = false;
    for line in stderr.lines() {
        if !line.contains("[dshow @") {
            continue;
        }
        if line.contains("DirectShow video devices") {
            in_video_section = true;
            continue;
        }
        if line.contains("DirectShow audio devices") {
            in_video_section = false;
            continue;
        }
        if line.contains("Alternative name") {
            continue;
        }
        let is_video = line.trim_end().ends_with("(video)")
            || (in_video_section && !line.trim_end().ends_with("(audio)"));
        if !is_video {
            continue;
        }
        if let Some(start) = line.find('"') {
            if let Some(end) = line[start + 1..].find('"') {
                let name = &line[start + 1..start + 1 + end];
                if !name.is_empty() && !out.iter().any(|existing| existing == name) {
                    out.push(name.to_string());
                }
            }
        }
    }
    out
}

/// Reads video dimensions and frame rate via `ffprobe`, accounting for rotation.
pub fn probe_video(path: &Path) -> Result<VideoInfo, String> {
    let mut cmd = Command::new("ffprobe");
    cmd.arg(path);
    ffprobe(cmd, &path.display().to_string())
}

/// Native frame size of a capture device. Opens the camera for a moment.
pub fn probe_camera(name: &str) -> Result<VideoInfo, String> {
    let mut cmd = Command::new("ffprobe");
    #[cfg(windows)]
    cmd.args(["-f", "dshow", "-i", &format!("video={name}")]);
    #[cfg(target_os = "linux")]
    cmd.args(["-f", "v4l2", "-i", name]);
    #[cfg(target_os = "macos")]
    cmd.args(["-f", "avfoundation", "-i", name]);
    ffprobe(cmd, name)
}

/// Runs `cmd` (ffprobe with its input already set) for the first video stream.
fn ffprobe(mut cmd: Command, what: &str) -> Result<VideoInfo, String> {
    cmd.args([
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=width,height,avg_frame_rate,r_frame_rate",
        "-show_entries",
        "stream_side_data=rotation",
        "-of",
        "default=noprint_wrappers=1",
    ])
    .stdin(Stdio::null())
    .stdout(Stdio::piped())
    .stderr(Stdio::piped());
    no_window(&mut cmd);
    let out = cmd.output().map_err(|e| match e.kind() {
        std::io::ErrorKind::NotFound => {
            "ffprobe not found: install ffmpeg and add it to PATH".to_string()
        }
        _ => format!("ffprobe: {e}"),
    })?;
    if !out.status.success() {
        let err = String::from_utf8_lossy(&out.stderr);
        let msg = err.trim();
        return Err(if msg.is_empty() {
            format!("{what}: could not probe video")
        } else {
            format!("{what}: {msg}")
        });
    }
    let stdout = String::from_utf8_lossy(&out.stdout);
    parse_ffprobe_info(&stdout)
        .ok_or_else(|| format!("{what}: no video stream found"))
}

fn parse_rate(s: &str) -> Option<f32> {
    let s = s.trim();
    if let Some((a, b)) = s.split_once('/') {
        let num: f64 = a.parse().ok()?;
        let den: f64 = b.parse().ok()?;
        if num > 0.0 && den > 0.0 {
            return Some((num / den) as f32);
        }
        return None;
    }
    let v: f32 = s.parse().ok()?;
    (v > 0.0).then_some(v)
}

fn parse_ffprobe_info(stdout: &str) -> Option<VideoInfo> {
    let mut width = None;
    let mut height = None;
    let mut avg_fps = None;
    let mut r_fps = None;
    let mut rotation = 0i32;
    for line in stdout.lines() {
        let Some((k, v)) = line.split_once('=') else {
            continue;
        };
        match k.trim() {
            "width" => width = v.trim().parse::<u32>().ok(),
            "height" => height = v.trim().parse::<u32>().ok(),
            "avg_frame_rate" => avg_fps = parse_rate(v),
            "r_frame_rate" => r_fps = parse_rate(v),
            "rotation" => rotation = v.trim().parse::<f32>().map_or(0, |r| r.round() as i32),
            _ => {}
        }
    }
    let (mut w, mut h) = (width?, height?);
    if w == 0 || h == 0 {
        return None;
    }
    if rotation.rem_euclid(180) == 90 {
        std::mem::swap(&mut w, &mut h);
    }
    let fps = avg_fps.or(r_fps).unwrap_or(30.0).clamp(1.0, 120.0);
    Some(VideoInfo {
        width: w,
        height: h,
        fps,
    })
}

/// Lines of a child's stderr kept for error messages.
const STDERR_TAIL_LINES: usize = 4;

/// Reads a child's stderr on its own thread so a chatty process (or a camera
/// driver logging into it) can never fill the pipe and stall.
pub struct StderrTail {
    lines: Arc<Mutex<std::collections::VecDeque<String>>>,
    handle: JoinHandle<()>,
}

impl StderrTail {
    pub fn spawn(stderr: ChildStderr) -> Self {
        let lines = Arc::new(Mutex::new(std::collections::VecDeque::new()));
        let sink = lines.clone();
        let handle = std::thread::spawn(move || {
            let mut reader = BufReader::new(stderr);
            let mut buf = Vec::new();
            while matches!(reader.read_until(b'\n', &mut buf), Ok(n) if n > 0) {
                let line = String::from_utf8_lossy(&buf).trim().to_string();
                buf.clear();
                if line.is_empty() {
                    continue;
                }
                let mut q = sink.lock().unwrap();
                if q.len() == STDERR_TAIL_LINES {
                    q.pop_front();
                }
                q.push_back(line);
            }
        });
        Self { lines, handle }
    }

    /// Waits for the stream to close and returns its last lines.
    pub fn finish(self) -> String {
        let _ = self.handle.join();
        let lines = self.lines.lock().unwrap();
        lines.iter().cloned().collect::<Vec<_>>().join("\n")
    }
}

/// Result of starting a live stream: the stream and its first frame.
pub type Started = Result<(LiveTarget, PreparedFrame), String>;

struct Shared {
    latest: Mutex<Option<PreparedFrame>>,
    error: Mutex<Option<String>>,
    paused: AtomicBool,
    speed_bits: AtomicU32,
    importance_bits: AtomicU32,
    stop: AtomicBool,
    frames: AtomicU64,
    child: Mutex<Option<Child>>,
}

/// Active background video or webcam stream.
pub struct LiveTarget {
    shared: Arc<Shared>,
    reader: Option<JoinHandle<()>>,
    source: LiveSource,
    grid: Grid,
    zones: u32,
    fps: f32,
    looping: bool,
    mirror: bool,
}

impl LiveTarget {
    /// Spawns ffmpeg and waits for the first decoded frame (up to 10 seconds).
    pub fn start(
        source: LiveSource,
        grid: Grid,
        zones: u32,
        fps: f32,
        importance: f32,
        opts: LiveOptions,
    ) -> Result<(Self, PreparedFrame), String> {
        let (out_w, out_h) = (grid.width * zones, grid.height * zones);
        let is_camera = matches!(source, LiveSource::Camera(_));
        let mut child = spawn_ffmpeg(&source, out_w, out_h, opts.looping, opts.mirror)?;
        let stdout = child.stdout.take().expect("piped stdout");
        let stderr = child.stderr.take().expect("piped stderr");

        let shared = Arc::new(Shared {
            latest: Mutex::new(None),
            error: Mutex::new(None),
            paused: AtomicBool::new(opts.paused),
            speed_bits: AtomicU32::new(opts.speed.clamp(0.1, 4.0).to_bits()),
            importance_bits: AtomicU32::new(importance.clamp(0.0, 1.0).to_bits()),
            stop: AtomicBool::new(false),
            frames: AtomicU64::new(0),
            child: Mutex::new(Some(child)),
        });

        let (first_tx, first_rx) = mpsc::sync_channel::<Result<PreparedFrame, String>>(1);
        let worker_shared = shared.clone();
        let reader = std::thread::Builder::new()
            .name("live-video".into())
            .spawn(move || {
                reader_loop(
                    stdout,
                    stderr,
                    grid,
                    zones,
                    fps.clamp(1.0, 120.0),
                    is_camera,
                    worker_shared,
                    first_tx,
                );
            })
            .map_err(|e| format!("spawn video reader: {e}"))?;

        let target = Self {
            shared,
            reader: Some(reader),
            source,
            grid,
            zones,
            fps,
            looping: opts.looping,
            mirror: opts.mirror,
        };

        match first_rx.recv_timeout(Duration::from_secs(10)) {
            Ok(Ok(first)) => Ok((target, first)),
            Ok(Err(e)) => Err(e),
            Err(mpsc::RecvTimeoutError::Timeout) => {
                Err("timed out waiting for the first video frame".into())
            }
            Err(mpsc::RecvTimeoutError::Disconnected) => {
                Err("video decoder stopped before producing a frame".into())
            }
        }
    }

    pub fn take_latest(&self) -> Option<PreparedFrame> {
        self.shared.latest.lock().unwrap().take()
    }

    pub fn error(&self) -> Option<String> {
        self.shared.error.lock().unwrap().clone()
    }

    pub fn frames(&self) -> u64 {
        self.shared.frames.load(Ordering::Relaxed)
    }

    pub fn is_camera(&self) -> bool {
        matches!(self.source, LiveSource::Camera(_))
    }

    pub fn set_paused(&self, paused: bool) {
        self.shared.paused.store(paused, Ordering::Relaxed);
    }

    pub fn set_speed(&self, speed: f32) {
        self.shared
            .speed_bits
            .store(speed.clamp(0.1, 4.0).to_bits(), Ordering::Relaxed);
    }

    pub fn set_importance(&self, importance: f32) {
        self.shared
            .importance_bits
            .store(importance.clamp(0.0, 1.0).to_bits(), Ordering::Relaxed);
    }

    /// Starts the same stream again from frame 0 with `opts` on a background
    /// thread; ffmpeg can take seconds to deliver the first frame.
    pub fn restart(&self, opts: LiveOptions) -> mpsc::Receiver<Started> {
        let (source, grid, zones, fps) = (self.source.clone(), self.grid, self.zones, self.fps);
        let importance = f32::from_bits(self.shared.importance_bits.load(Ordering::Relaxed));
        let (tx, rx) = mpsc::channel();
        std::thread::spawn(move || {
            let _ = tx.send(Self::start(source, grid, zones, fps, importance, opts));
        });
        rx
    }

    /// `opts` with the settings this stream was actually started with.
    pub fn options_in_effect(&self, opts: LiveOptions) -> LiveOptions {
        LiveOptions {
            looping: self.looping,
            mirror: self.mirror,
            ..opts
        }
    }

    pub fn needs_restart(&self, opts: LiveOptions) -> bool {
        match self.source {
            LiveSource::File(_) => self.looping != opts.looping,
            LiveSource::Camera(_) => self.mirror != opts.mirror,
        }
    }
}

impl Drop for LiveTarget {
    fn drop(&mut self) {
        self.shared.stop.store(true, Ordering::Relaxed);
        if let Some(mut child) = self.shared.child.lock().unwrap().take() {
            let _ = child.kill();
            let _ = child.wait();
        }
        if let Some(h) = self.reader.take() {
            let _ = h.join();
        }
    }
}

fn spawn_ffmpeg(
    source: &LiveSource,
    out_w: u32,
    out_h: u32,
    looping: bool,
    mirror: bool,
) -> Result<Child, String> {
    let mut cmd = Command::new("ffmpeg");
    cmd.args(["-hide_banner", "-loglevel", "error"]);
    let scale_crop = format!(
        "scale={out_w}:{out_h}:force_original_aspect_ratio=increase:flags=fast_bilinear,crop={out_w}:{out_h}"
    );
    match source {
        LiveSource::File(path) => {
            if looping {
                cmd.args(["-stream_loop", "-1"]);
            }
            cmd.arg("-i").arg(path);
            cmd.args(["-vf", &scale_crop]);
        }
        LiveSource::Camera(name) => {
            #[cfg(windows)]
            {
                cmd.args(["-f", "dshow", "-rtbufsize", "64M", "-fflags", "nobuffer", "-flags", "low_delay"]);
                cmd.args(["-i", &format!("video={name}")]);
            }
            #[cfg(target_os = "linux")]
            {
                cmd.args(["-f", "v4l2", "-fflags", "nobuffer", "-flags", "low_delay", "-i", name]);
            }
            #[cfg(target_os = "macos")]
            {
                cmd.args(["-f", "avfoundation", "-fflags", "nobuffer", "-flags", "low_delay", "-i", name]);
            }
            let vf = if mirror {
                format!("hflip,{scale_crop}")
            } else {
                scale_crop
            };
            cmd.args(["-vf", &vf]);
        }
    }
    cmd.args(["-an", "-sn", "-dn", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    no_window(&mut cmd);
    cmd.spawn().map_err(|e| match e.kind() {
        std::io::ErrorKind::NotFound => {
            "ffmpeg not found: install it and add it to PATH".to_string()
        }
        _ => format!("ffmpeg: {e}"),
    })
}

#[allow(clippy::too_many_arguments)]
fn reader_loop(
    mut stdout: std::process::ChildStdout,
    stderr: ChildStderr,
    grid: Grid,
    zones: u32,
    fps: f32,
    is_camera: bool,
    shared: Arc<Shared>,
    first_tx: mpsc::SyncSender<Result<PreparedFrame, String>>,
) {
    let frame_bytes = (grid.width * zones) as usize * (grid.height * zones) as usize * 3;
    let mut raw = vec![0u8; frame_bytes];
    let mut lab_buf: Vec<[f32; 3]> = Vec::with_capacity(frame_bytes / 3);
    let mut first_tx = Some(first_tx);
    let mut next_due = Instant::now();
    let mut stderr = Some(StderrTail::spawn(stderr));

    loop {
        if shared.stop.load(Ordering::Relaxed) {
            break;
        }
        if !is_camera && first_tx.is_none() {
            // Pace video files in real time while reacting quickly to pause /
            // speed changes. Sleeping here also applies natural backpressure
            // through the OS stdout pipe so ffmpeg stays in sync.
            loop {
                if shared.stop.load(Ordering::Relaxed) {
                    return;
                }
                if shared.paused.load(Ordering::Relaxed) {
                    std::thread::sleep(Duration::from_millis(15));
                    next_due = Instant::now();
                    continue;
                }
                let now = Instant::now();
                if now >= next_due {
                    let speed = f32::from_bits(shared.speed_bits.load(Ordering::Relaxed)).clamp(0.1, 4.0);
                    let step = Duration::from_secs_f64(1.0 / (fps as f64 * speed as f64));
                    next_due = (next_due + step).max(now);
                    break;
                }
                let rem = next_due - now;
                std::thread::sleep(rem.min(Duration::from_millis(10)));
            }
        }

        if let Err(e) = stdout.read_exact(&mut raw) {
            if shared.stop.load(Ordering::Relaxed) {
                break;
            }
            let err_text = stderr.take().map(StderrTail::finish).unwrap_or_default();
            let msg = err_text.trim();
            if let Some(tx) = first_tx.take() {
                let err = if msg.is_empty() {
                    format!("video ended or failed: {e}")
                } else {
                    msg.to_string()
                };
                let _ = tx.send(Err(err));
            } else if !msg.is_empty() {
                *shared.error.lock().unwrap() = Some(msg.to_string());
            }
            break;
        }

        // For cameras, keep draining stdout while paused so frames don't queue
        // up in DirectShow buffers, just skip converting and publishing.
        if is_camera && first_tx.is_none() && shared.paused.load(Ordering::Relaxed) {
            continue;
        }

        let importance = f32::from_bits(shared.importance_bits.load(Ordering::Relaxed));
        let frame = prepare_frame(&raw, &mut lab_buf, grid, zones, importance);
        shared.frames.fetch_add(1, Ordering::Relaxed);

        if let Some(tx) = first_tx.take() {
            let _ = tx.send(Ok(frame));
            next_due = Instant::now();
        } else {
            *shared.latest.lock().unwrap() = Some(frame);
        }
    }
}

fn prepare_frame(
    raw: &[u8],
    lab_buf: &mut Vec<[f32; 3]>,
    grid: Grid,
    zones: u32,
    importance: f32,
) -> PreparedFrame {
    color::rgb24_to_oklab_into(raw, lab_buf);
    let (looks, mean) = if zones == 1 {
        (lab_buf.as_flattened().to_vec(), lab_buf.clone())
    } else {
        let looks = tiles::slot_looks(grid, zones, lab_buf);
        let mean = tiles::mean_colours(&looks, zones);
        (looks, mean)
    };
    let weight = contrast_weights(grid, &mean, importance);
    PreparedFrame {
        looks,
        mean,
        weight,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_windows_dshow_video_devices() {
        let sample = r#"
[dshow @ 000001cba9eb1140] "HD Webcam" (video)
[dshow @ 000001cba9eb1140]   Alternative name "@device_pnp_\\?\usb#vid"
I2026-12-06 [INFO] [VCAMDS] ffmpeg.exe
[dshow @ 000001cba9eb1140] "Camera (NVIDIA Broadcast)" (video)
[dshow @ 000001cba9eb1140] "OBS Virtual Camera" (video)
[dshow @ 000001cba9eb1140] "Microphone" (audio)
"#;
        assert_eq!(
            parse_dshow_video_devices(sample),
            vec!["HD Webcam", "Camera (NVIDIA Broadcast)", "OBS Virtual Camera"]
        );
    }

    #[test]
    fn parses_ffprobe_dimensions_fps_and_rotation() {
        let sample = "width=1920\nheight=1080\nr_frame_rate=30000/1001\navg_frame_rate=30000/1001\nrotation=-90\n";
        let info = parse_ffprobe_info(sample).expect("parsed");
        assert_eq!((info.width, info.height), (1080, 1920));
        assert!((info.fps - 29.97).abs() < 0.01);
    }

    /// ffmpeg at debug level writes far more to stderr than a pipe holds; it
    /// would stall while stdout is being read unless stderr is drained.
    #[test]
    fn chatty_stderr_never_stalls_stdout() {
        let mut cmd = Command::new("ffmpeg");
        cmd.args(["-v", "debug", "-f", "lavfi", "-i", "testsrc2=size=64x48:rate=30:duration=2"])
            .args(["-f", "rawvideo", "-pix_fmt", "rgb24", "-"])
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        no_window(&mut cmd);
        let mut child = cmd.spawn().expect("ffmpeg should be installed");
        let tail = StderrTail::spawn(child.stderr.take().unwrap());
        let mut out = Vec::new();
        child.stdout.take().unwrap().read_to_end(&mut out).unwrap();
        assert!(child.wait().unwrap().success());
        assert_eq!(out.len(), 64 * 48 * 3 * 60);
        let text = tail.finish();
        assert!(!text.is_empty() && text.lines().count() <= STDERR_TAIL_LINES, "{text}");
    }

    #[test]
    fn decodes_generated_mp4_stream() {
        let path = std::env::temp_dir().join(format!(
            "teekas_pixel_video_test_{}.mp4",
            std::process::id()
        ));
        let mut gen = Command::new("ffmpeg");
        gen.args([
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=64x48:rate=30:duration=0.4",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
        ])
        .arg(&path);
        no_window(&mut gen);
        let status = gen.status().expect("ffmpeg should be installed");
        assert!(status.success(), "ffmpeg failed to generate test video");

        let info = probe_video(&path).expect("probe video");
        assert_eq!((info.width, info.height), (64, 48));
        assert!((info.fps - 30.0).abs() < 1.0);

        let grid = Grid::new(16, 12);
        let (live, first) = LiveTarget::start(
            LiveSource::File(path.clone()),
            grid,
            1,
            info.fps,
            0.5,
            LiveOptions::default(),
        )
        .expect("start live video");
        assert_eq!(first.looks.len(), grid.len() * 3);
        assert_eq!(first.weight.len(), grid.len());

        let deadline = Instant::now() + Duration::from_secs(3);
        let mut second = None;
        while Instant::now() < deadline {
            if let Some(f) = live.take_latest() {
                second = Some(f);
                break;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        assert!(second.is_some(), "should receive subsequent frames");

        let changed = LiveOptions {
            looping: false,
            ..LiveOptions::default()
        };
        assert!(live.needs_restart(changed));
        let (restarted, first) = live
            .restart(changed)
            .recv_timeout(Duration::from_secs(10))
            .expect("restart answers")
            .expect("restart succeeds");
        assert_eq!(first.looks.len(), grid.len() * 3);
        assert!(!restarted.needs_restart(changed));
        assert_eq!(live.options_in_effect(changed), LiveOptions::default());
        drop(restarted);
        drop(live);
        let _ = std::fs::remove_file(&path);
    }
}
