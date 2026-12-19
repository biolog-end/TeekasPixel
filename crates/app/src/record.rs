//! Video recording: raw frames piped into an ffmpeg process (H.264 mp4).

use std::collections::VecDeque;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{sync_channel, SyncSender};
use std::sync::Arc;
use std::thread::JoinHandle;
use std::time::Instant;

use crate::video::StderrTail;

pub const FPS: f64 = 60.0;
/// Frames queued for the encoder before new ones are dropped.
const QUEUE: usize = 8;

pub struct Video {
    child: Option<Child>,
    tx: Option<SyncSender<(Vec<u8>, u32)>>,
    writer: Option<JoinHandle<std::io::Result<()>>>,
    stderr: Option<StderrTail>,
    pub path: PathBuf,
    pub size: (u32, u32),
    /// Video frames written so far.
    frames: u64,
}

impl Video {
    /// Starts ffmpeg encoding `width × height` frames of `pix_fmt` to `path`.
    pub fn start(path: &Path, width: u32, height: u32, pix_fmt: &str) -> Result<Self, String> {
        let mut cmd = Command::new("ffmpeg");
        cmd.args(["-y", "-hide_banner", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", pix_fmt])
            .args(["-s", &format!("{width}x{height}"), "-framerate", &FPS.to_string(), "-i", "-"])
            // H.264 in yuv420p needs even sides.
            .args(["-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2"])
            .args(["-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p"])
            .args(["-movflags", "+faststart"])
            .arg(path)
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::piped());
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            const CREATE_NO_WINDOW: u32 = 0x0800_0000;
            cmd.creation_flags(CREATE_NO_WINDOW);
        }
        let mut child = cmd.spawn().map_err(|e| match e.kind() {
            std::io::ErrorKind::NotFound => "ffmpeg not found: install it and add it to PATH".to_string(),
            _ => format!("ffmpeg: {e}"),
        })?;
        let mut stdin = child.stdin.take().expect("piped stdin");
        let stderr = StderrTail::spawn(child.stderr.take().expect("piped stderr"));
        let (tx, rx) = sync_channel::<(Vec<u8>, u32)>(QUEUE);
        let writer = std::thread::spawn(move || {
            for (frame, repeat) in rx {
                for _ in 0..repeat {
                    stdin.write_all(&frame)?;
                }
            }
            Ok(())
        });
        Ok(Self {
            child: Some(child),
            tx: Some(tx),
            writer: Some(writer),
            stderr: Some(stderr),
            path: path.to_path_buf(),
            size: (width, height),
            frames: 0,
        })
    }

    /// Adds a frame taken `t` seconds after the start. It fills the video up
    /// to that moment, so playback keeps real time even when rendering is
    /// slower or faster than `FPS`.
    pub fn push_at(&mut self, frame: Vec<u8>, t: f64) {
        let due = (t * FPS).round() as u64 + 1;
        if due > self.frames {
            self.send(frame, (due - self.frames) as u32);
        }
    }

    /// Adds exactly one frame, waiting for the encoder if it lags.
    pub fn push(&mut self, frame: Vec<u8>) {
        if let Some(tx) = &self.tx {
            if tx.send((frame, 1)).is_ok() {
                self.frames += 1;
            }
        }
    }

    fn send(&mut self, frame: Vec<u8>, repeat: u32) {
        debug_assert_eq!(frame.len(), (self.size.0 * self.size.1 * 4) as usize);
        if let Some(tx) = &self.tx {
            // A full queue means the encoder lags: drop the frame rather
            // than stall rendering; later frames cover the gap in time.
            if tx.try_send((frame, repeat)).is_ok() {
                self.frames += repeat as u64;
            }
        }
    }

    /// Closes the stream and waits for ffmpeg to write the file.
    pub fn finish(mut self) -> Result<PathBuf, String> {
        drop(self.tx.take());
        let written = self.writer.take().expect("writer").join().expect("video writer panicked");
        let status = self.child.take().expect("child").wait().map_err(|e| format!("ffmpeg: {e}"))?;
        let err = self.stderr.take().map(StderrTail::finish).unwrap_or_default();
        written.map_err(|e| format!("ffmpeg stopped taking frames: {e}; {err}"))?;
        if !status.success() {
            return Err(format!("ffmpeg failed: {err}"));
        }
        Ok(self.path.clone())
    }
}

/// Copies of the offscreen recording target on their way back from the GPU.
struct Readback {
    buffer: wgpu::Buffer,
    ready: Arc<AtomicBool>,
    /// Seconds after the start when the frame was drawn.
    taken_at: f64,
}

/// Records frames rendered into its own offscreen RGBA texture without stalling
/// rendering: each frame is copied into one of a few buffers and read back once
/// the GPU is done with it.
pub struct Recorder {
    video: Video,
    started: Instant,
    size: (u32, u32),
    texture: wgpu::Texture,
    texture_view: wgpu::TextureView,
    padded_row: u32,
    free: Vec<Readback>,
    /// In flight, oldest first.
    pending: VecDeque<Readback>,
}

const RING: usize = 3;

impl Recorder {
    pub fn start(device: &wgpu::Device, path: &Path, width: u32, height: u32) -> Result<Self, String> {
        let video = Video::start(path, width, height, "rgba")?;
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("recording target"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::COPY_SRC
                | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let texture_view = texture.create_view(&Default::default());
        let padded_row = (width * 4).div_ceil(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT)
            * wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let free = (0..RING)
            .map(|_| Readback {
                buffer: device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("recording readback"),
                    size: padded_row as u64 * height as u64,
                    usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                    mapped_at_creation: false,
                }),
                ready: Arc::new(AtomicBool::new(false)),
                taken_at: 0.0,
            })
            .collect();
        Ok(Self {
            video,
            started: Instant::now(),
            size: (width, height),
            texture,
            texture_view,
            padded_row,
            free,
            pending: VecDeque::new(),
        })
    }

    pub fn size(&self) -> (u32, u32) {
        self.size
    }

    pub fn texture_view(&self) -> &wgpu::TextureView {
        &self.texture_view
    }

    /// True when a readback buffer is available so rendering a frame won't be wasted.
    pub fn has_free_buffer(&self) -> bool {
        !self.free.is_empty()
    }

    /// Queues a copy of the offscreen recording texture. Returns false when
    /// every buffer is still busy (the frame is skipped). Call `submitted`
    /// after the encoder has been submitted.
    pub fn capture(&mut self, encoder: &mut wgpu::CommandEncoder) -> bool {
        let Some(mut rb) = self.free.pop() else { return false };
        let (w, h) = self.size;
        encoder.copy_texture_to_buffer(
            self.texture.as_image_copy(),
            wgpu::ImageCopyBuffer {
                buffer: &rb.buffer,
                layout: wgpu::ImageDataLayout {
                    offset: 0,
                    bytes_per_row: Some(self.padded_row),
                    rows_per_image: Some(h),
                },
            },
            wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
        );
        rb.taken_at = self.started.elapsed().as_secs_f64();
        rb.ready.store(false, Ordering::Release);
        self.pending.push_back(rb);
        true
    }

    /// Starts reading back the copy queued by the last `capture`.
    pub fn submitted(&mut self) {
        if let Some(rb) = self.pending.back() {
            let ready = rb.ready.clone();
            rb.buffer.slice(..).map_async(wgpu::MapMode::Read, move |r| {
                if r.is_ok() {
                    ready.store(true, Ordering::Release);
                }
            });
        }
    }

    /// Hands every finished copy, in order, to the encoder.
    pub fn collect(&mut self, device: &wgpu::Device, wait: bool) {
        device.poll(if wait { wgpu::Maintain::Wait } else { wgpu::Maintain::Poll });
        while self.pending.front().is_some_and(|rb| rb.ready.load(Ordering::Acquire)) {
            let rb = self.pending.pop_front().unwrap();
            let (w, h) = self.size;
            let row = (w * 4) as usize;
            let mut frame = Vec::with_capacity(row * h as usize);
            {
                let data = rb.buffer.slice(..).get_mapped_range();
                for y in 0..h as usize {
                    let at = y * self.padded_row as usize;
                    frame.extend_from_slice(&data[at..at + row]);
                }
            }
            rb.buffer.unmap();
            self.video.push_at(frame, rb.taken_at);
            self.free.push(rb);
        }
    }

    pub fn seconds(&self) -> f64 {
        self.started.elapsed().as_secs_f64()
    }

    /// Writes out the frames still in flight and closes the video.
    pub fn finish(mut self, device: &wgpu::Device) -> Result<PathBuf, String> {
        while !self.pending.is_empty() {
            self.collect(device, true);
        }
        self.video.finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Records frames from the offscreen RGBA target through the readback ring
    /// and decodes the mp4: right size, right colours, real-time length.
    #[test]
    fn records_offscreen_texture() {
        if Command::new("ffmpeg").arg("-version").output().is_err() {
            eprintln!("no ffmpeg, skipped");
            return;
        }
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::default());
        let Ok((_, device, queue)) = pollster::block_on(crate::gpu::request_device(&instance, None)) else {
            eprintln!("no GPU, skipped");
            return;
        };
        let (w, h) = (40u32, 30u32);
        let path = std::env::temp_dir().join(format!("teekas_record_test_{}.mp4", std::process::id()));
        let mut rec = Recorder::start(&device, &path, w, h).unwrap();
        // Left half red, right half blue, as RGBA bytes.
        let pixels: Vec<u8> = (0..w * h)
            .flat_map(|i| if i % w < w / 2 { [255, 0, 0, 255] } else { [0, 0, 255, 255] })
            .collect();
        queue.write_texture(
            rec.texture.as_image_copy(),
            &pixels,
            wgpu::ImageDataLayout { offset: 0, bytes_per_row: Some(w * 4), rows_per_image: Some(h) },
            rec.texture.size(),
        );
        for _ in 0..6 {
            rec.collect(&device, false);
            let mut encoder = device.create_command_encoder(&Default::default());
            assert!(rec.capture(&mut encoder) || rec.free.is_empty());
            queue.submit(Some(encoder.finish()));
            rec.submitted();
            std::thread::sleep(std::time::Duration::from_millis(50));
        }
        let elapsed = rec.seconds();
        rec.finish(&device).unwrap();

        let out = Command::new("ffmpeg")
            .args(["-v", "error", "-i"])
            .arg(&path)
            .args(["-f", "rawvideo", "-pix_fmt", "rgb24", "-"])
            .output()
            .unwrap();
        std::fs::remove_file(&path).ok();
        let frame = (w * h * 3) as usize;
        assert_eq!(out.stdout.len() % frame, 0, "frame size");
        let frames = out.stdout.len() / frame;
        let expected = elapsed * FPS;
        assert!((frames as f64 - expected).abs() < 6.0, "{frames} frames for {elapsed:.2}s");
        let px = |x: usize, y: usize| &out.stdout[(y * w as usize + x) * 3..(y * w as usize + x) * 3 + 3];
        let (red, blue) = (px(8, 15), px(30, 15));
        assert!(red[0] > 200 && red[2] < 60, "{red:?}");
        assert!(blue[2] > 200 && blue[0] < 60, "{blue:?}");
    }
}
