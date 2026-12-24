use std::path::{Path, PathBuf};
use std::sync::Arc;

use image::imageops::FilterType;
use image::{DynamicImage, RgbaImage};

use crate::drawing::Drawing;

pub const EXTENSIONS: &[&str] = &["png", "jpg", "jpeg", "webp", "bmp", "gif"];

const FOLDER_AS_TARGET: &str = "A folder of pictures can only be the source (A)";

const DEFAULT_TARGET: &[u8] = include_bytes!("../assets/default_target.png");

/// Picture A, whose elements move, or picture B, which they build.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Side {
    Source,
    Target,
}

/// Where a picture comes from.
#[derive(Clone, Debug, PartialEq)]
pub enum Picture {
    /// Every hue across, light to dark down.
    Gradient,
    /// The bundled demo picture.
    Builtin,
    File(PathBuf),
    /// Pictures in a folder, each one a tile (source only).
    Folder(PathBuf),
    /// Minecraft mobs exported by TeekasFigure, each one a tile (source only).
    Mobs(PathBuf),
    /// Video file decoded as a live stream.
    Video(PathBuf),
    /// Live webcam device.
    Camera(String),
    /// The user's drawing, as it was when the picture was chosen or rebuilt.
    Drawing(Arc<Drawing>),
}

impl Picture {
    pub fn is_live(&self) -> bool {
        matches!(self, Picture::Video(_) | Picture::Camera(_))
    }

    /// A folder of pictures, or of mobs when it is an export of those.
    pub fn from_folder(dir: PathBuf) -> Self {
        if crate::minecraft::is_mob_folder(&dir) {
            Picture::Mobs(dir)
        } else {
            Picture::Folder(dir)
        }
    }

    /// Many separate pictures, each one an element.
    pub fn is_collection(&self) -> bool {
        matches!(self, Picture::Folder(_) | Picture::Mobs(_))
    }

    /// One picture that never changes, so it can be cut into pieces.
    pub fn is_still(&self) -> bool {
        matches!(self, Picture::Gradient | Picture::Builtin | Picture::File(_))
    }

    pub fn label(&self, ru: bool) -> String {
        match self {
            Picture::Gradient => if ru {
                "Градиент всех цветов"
            } else {
                "All-colour gradient"
            }
            .into(),
            Picture::Builtin => if ru {
                "Встроенная картинка"
            } else {
                "Built-in picture"
            }
            .into(),
            Picture::File(p) => p
                .file_name()
                .map_or_else(|| p.display().to_string(), |n| n.to_string_lossy().into()),
            Picture::Folder(p) => format!(
                "{} {}",
                if ru { "папка" } else { "folder" },
                p.file_name().map_or_else(|| p.display().to_string(), |n| n.to_string_lossy().into())
            ),
            Picture::Mobs(_) => if ru { "мобы Minecraft" } else { "Minecraft mobs" }.into(),
            Picture::Video(p) => format!(
                "{} {}",
                if ru { "видео" } else { "video" },
                p.file_name().map_or_else(|| p.display().to_string(), |n| n.to_string_lossy().into())
            ),
            Picture::Camera(name) => format!(
                "{} {name}",
                if ru { "камера" } else { "camera" },
            ),
            Picture::Drawing(_) => if ru { "твой рисунок" } else { "your drawing" }.into(),
        }
    }

    /// Width / height, used to derive the grid height. Files only have their
    /// header read, not the whole image decoded.
    pub fn aspect(&self) -> Result<f32, String> {
        let (w, h) = match self {
            Picture::Gradient | Picture::Drawing(_) => (1, 1),
            Picture::Builtin => image::load_from_memory(DEFAULT_TARGET)
                .map(|i| (i.width(), i.height()))
                .map_err(|e| e.to_string())?,
            Picture::File(p) => image::image_dimensions(p).map_err(|e| format!("{}: {e}", p.display()))?,
            Picture::Folder(_) | Picture::Mobs(_) => return Err(FOLDER_AS_TARGET.into()),
            Picture::Video(p) => return crate::video::probe_video(p).map(|i| i.aspect()),
            Picture::Camera(_) => return Ok(crate::video::DEFAULT_CAMERA_ASPECT),
        };
        Ok(w as f32 / h.max(1) as f32)
    }

    fn load(&self) -> Result<RgbaImage, String> {
        match self {
            Picture::Gradient | Picture::Drawing(_) | Picture::Video(_) | Picture::Camera(_) => {
                unreachable!("generated or streamed, not loaded")
            }
            Picture::Builtin => image::load_from_memory(DEFAULT_TARGET).map_err(|e| e.to_string()),
            Picture::File(p) => image::open(p).map_err(|e| format!("{}: {e}", p.display())),
            Picture::Folder(_) | Picture::Mobs(_) => Err(FOLDER_AS_TARGET.into()),
        }
        .map(|i| i.to_rgba8())
    }

    /// Exactly `w × h` sRGB pixels: cropped to fill, alpha composited on black.
    pub fn pixels(&self, w: u32, h: u32) -> Result<Vec<[u8; 3]>, String> {
        if *self == Picture::Gradient {
            return Ok(gradient(w, h));
        }
        if let Picture::Drawing(d) = self {
            return Ok(d.render(w, h).on_paper());
        }
        let img = DynamicImage::ImageRgba8(self.load()?)
            .resize_to_fill(w, h, FilterType::Lanczos3)
            .to_rgba8();
        Ok(img
            .pixels()
            .map(|p| {
                let a = p[3] as u32;
                [0, 1, 2].map(|c| ((p[c] as u32 * a + 127) / 255) as u8)
            })
            .collect())
    }
}

fn gradient(w: u32, h: u32) -> Vec<[u8; 3]> {
    let mut out = Vec::with_capacity((w * h) as usize);
    for y in 0..h {
        let l = 0.95 - 0.9 * (y as f32 + 0.5) / h as f32;
        for x in 0..w {
            let hue = (x as f32 + 0.5) / w as f32;
            out.push(hsl(hue, 1.0, l));
        }
    }
    out
}

fn hsl(h: f32, s: f32, l: f32) -> [u8; 3] {
    let c = (1.0 - (2.0 * l - 1.0).abs()) * s;
    let hp = h * 6.0;
    let x = c * (1.0 - (hp % 2.0 - 1.0).abs());
    let (r, g, b) = match hp as u32 {
        0 => (c, x, 0.0),
        1 => (x, c, 0.0),
        2 => (0.0, c, x),
        3 => (0.0, x, c),
        4 => (x, 0.0, c),
        _ => (c, 0.0, x),
    };
    let m = l - c / 2.0;
    [r, g, b].map(|v| ((v + m).clamp(0.0, 1.0) * 255.0).round() as u8)
}

pub fn output_dir() -> PathBuf {
    let base = std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(Path::to_path_buf))
        .unwrap_or_else(|| PathBuf::from("."));
    base.join("output")
}

pub fn timestamp() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}
