//! Pictures as elements: files from a folder or pieces cut from one picture.
//! Each becomes a square tile, described for matching by the OKLab colours of
//! its k×k zones.

use std::borrow::Cow;
use std::path::{Path, PathBuf};

use image::imageops::FilterType;
use image::{DynamicImage, GenericImageView};
use rand::seq::SliceRandom;
use rand::{rngs::SmallRng, SeedableRng};
use rayon::prelude::*;
use teekas_pixel_core::color::srgb8_to_oklab;
use teekas_pixel_core::Grid;

use crate::facing::Facing;
use crate::images::Picture;

/// Longest side of a picture cut into pieces, in pixels.
const MAX_CUT_SIDE: u32 = 4096;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GridBy {
    /// About one slot per picture in the folder.
    Count,
    /// The grid width slider, as for pixels.
    Width,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Order {
    /// Shuffled start; random pictures are repeated or left out.
    Random,
    /// File-name order; the first pictures are repeated, the last left out.
    Name,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TileOptions {
    pub grid_by: GridBy,
    pub order: Order,
    /// Zones per tile side used for matching (1..=4).
    pub zones: u32,
    /// Texture size of one tile, a power of two.
    pub tile_px: u32,
    /// Move square pieces of a still picture instead of single pixels.
    pub cut: bool,
    /// Shrink bigger mobs to one block instead of leaving them out.
    pub shrink: bool,
    /// Choose mobs by what B needs instead of taking every kind equally.
    pub suit: bool,
    pub facing: Facing,
}

impl TileOptions {
    /// Whether `source` is cut into pieces.
    pub fn cuts(&self, source: &Picture) -> bool {
        self.cut && source.is_still()
    }

    /// Texture size of one piece on `grid`: smaller than `tile_px` when the
    /// whole picture would get too large.
    pub fn piece_px(&self, grid: Grid) -> u32 {
        let fits = (MAX_CUT_SIDE / grid.width.max(grid.height)).max(1);
        self.tile_px.min(1 << fits.ilog2())
    }
}

impl Default for TileOptions {
    fn default() -> Self {
        Self {
            grid_by: GridBy::Count,
            order: Order::Random,
            zones: 2,
            tile_px: 32,
            cut: false,
            shrink: true,
            suit: true,
            facing: Facing::Colour,
        }
    }
}

/// Image files directly in `dir`, sorted by name.
pub fn list_images(dir: &Path) -> Result<Vec<PathBuf>, String> {
    let mut files: Vec<PathBuf> = std::fs::read_dir(dir)
        .map_err(|e| format!("{}: {e}", dir.display()))?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| {
            p.is_file()
                && p.extension()
                    .and_then(|e| e.to_str())
                    .is_some_and(|e| crate::images::EXTENSIONS.contains(&e.to_ascii_lowercase().as_str()))
        })
        .collect();
    files.sort_by_key(|p| p.file_name().map(|n| n.to_string_lossy().to_lowercase()));
    if files.is_empty() {
        return Err(format!("{}: no pictures", dir.display()));
    }
    Ok(files)
}

/// Grid of about `count` slots with the target's aspect (width / height).
pub fn grid_for_count(count: usize, aspect: f32, max_side: u32) -> Grid {
    let h = ((count as f32 / aspect).sqrt().round() as u32).clamp(1, max_side);
    let w = ((count as f32 / h as f32).round() as u32).clamp(1, max_side);
    Grid::new(w, h)
}

/// Which picture each slot of A starts with. Every picture is used before any
/// is repeated; extra slots repeat pictures, missing slots leave some out.
pub fn arrange(pictures: usize, slots: usize, order: Order, seed: u64) -> Vec<u32> {
    assert!(pictures > 0);
    let mut rng = SmallRng::seed_from_u64(seed);
    let mut out: Vec<u32> = Vec::with_capacity(slots);
    match order {
        Order::Name => {
            // Copies sit next to their original.
            out.extend((0..slots).map(|i| (i % pictures) as u32));
            out.sort_unstable();
        }
        Order::Random => {
            while out.len() < slots {
                let mut round: Vec<u32> = (0..pictures as u32).collect();
                round.shuffle(&mut rng);
                round.truncate(slots - out.len());
                out.extend(round);
            }
            out.shuffle(&mut rng);
        }
    }
    out
}

/// One picture as a tile: its mip chain (premultiplied RGBA, largest first)
/// and its look.
pub struct Tile {
    pub mips: Vec<Vec<u8>>,
    pub look: Vec<f32>,
}

/// Square-cropped, `px`-sized tile with alpha composited on black.
pub fn load_tile(path: &Path, px: u32, zones: u32) -> Result<Tile, String> {
    let img = image::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let (w, h) = img.dimensions();
    let side = w.min(h);
    let mut img = img.crop_imm((w - side) / 2, (h - side) / 2, side, side);
    if side > 4 * px {
        // Cheap pre-shrink; Lanczos then only works on a small picture.
        img = DynamicImage::ImageRgba8(img.thumbnail(4 * px, 4 * px).to_rgba8());
    }
    let rgba = img.resize_exact(px, px, FilterType::Lanczos3).to_rgba8();
    let base: Vec<u8> = rgba
        .pixels()
        .flat_map(|p| {
            let a = p[3] as u32;
            let c = |v: u8| ((v as u32 * a + 127) / 255) as u8;
            [c(p[0]), c(p[1]), c(p[2]), 255]
        })
        .collect();
    Ok(tile(base, px, zones))
}

/// Tile from its `px × px` opaque RGBA pixels.
pub fn tile(base: Vec<u8>, px: u32, zones: u32) -> Tile {
    let look = zone_look(&base, px, zones);
    let mut mips = vec![base];
    let mut size = px;
    while size > 1 {
        let prev = mips.last().unwrap();
        let half = size / 2;
        let mut next = vec![0u8; (half * half * 4) as usize];
        for y in 0..half {
            for x in 0..half {
                for c in 0..4 {
                    let at = |dx: u32, dy: u32| prev[(((2 * y + dy) * size + 2 * x + dx) * 4 + c) as usize] as u32;
                    next[((y * half + x) * 4 + c) as usize] = ((at(0, 0) + at(1, 0) + at(0, 1) + at(1, 1) + 2) / 4) as u8;
                }
            }
        }
        mips.push(next);
        size = half;
    }
    Tile { mips, look }
}

/// Premultiplied RGBA pixels laid over opaque ones.
pub fn over(rgba: &[u8], floor: &[u8]) -> Vec<u8> {
    rgba.as_chunks::<4>()
        .0
        .iter()
        .zip(floor.as_chunks::<4>().0)
        .flat_map(|(p, f)| {
            let through = 255 - p[3] as u32;
            [0, 1, 2, 3].map(|c| (p[c] as u32 + (f[c] as u32 * through + 127) / 255).min(255) as u8)
        })
        .collect()
}

/// Cuts a still picture into one piece per slot of `grid`, in place.
pub fn cut(picture: &Picture, grid: Grid, opts: TileOptions) -> Result<TileSet, String> {
    let px = opts.piece_px(grid);
    let row = (grid.width * px) as usize;
    let rgb = picture.pixels(grid.width * px, grid.height * px)?;
    let size = px as usize;
    let tiles = (0..grid.len())
        .into_par_iter()
        .map(|slot| {
            let (sx, sy) = (slot % grid.width as usize, slot / grid.width as usize);
            let base = (0..size)
                .flat_map(|y| {
                    let start = (sy * size + y) * row + sx * size;
                    rgb[start..start + size].iter().flat_map(|c| [c[0], c[1], c[2], 255])
                })
                .collect();
            tile(base, px, opts.zones)
        })
        .collect();
    Ok(TileSet {
        px,
        tiles,
        tile_of: (0..grid.len() as u32).collect(),
        floor: None,
        skipped: Vec::new(),
    })
}

/// Mean OKLab colour of each of the `zones × zones` zones of an RGBA tile,
/// row by row, scaled by `1 / zones` so that squared look distances are the
/// mean over the zones (comparable to a single pixel's).
pub fn zone_look(rgba: &[u8], px: u32, zones: u32) -> Vec<f32> {
    let mut sums = vec![[0f32; 3]; (zones * zones) as usize];
    let mut counts = vec![0u32; sums.len()];
    for y in 0..px {
        for x in 0..px {
            let z = (y * zones / px * zones + x * zones / px) as usize;
            let i = ((y * px + x) * 4) as usize;
            let lab = srgb8_to_oklab([rgba[i], rgba[i + 1], rgba[i + 2]]);
            for c in 0..3 {
                sums[z][c] += lab[c];
            }
            counts[z] += 1;
        }
    }
    let scale = 1.0 / zones as f32;
    sums.iter()
        .zip(&counts)
        .flat_map(|(s, &n)| s.map(|v| v / n.max(1) as f32 * scale))
        .collect()
}

/// Looks of a picture cut into a `grid` of slots with `zones × zones` zones
/// each, from its `(grid.width·zones) × (grid.height·zones)` OKLab pixels.
pub fn slot_looks(grid: Grid, zones: u32, lab: &[[f32; 3]]) -> Vec<f32> {
    let (w, z) = (grid.width as usize, zones as usize);
    let row = w * z;
    assert_eq!(lab.len(), grid.len() * z * z);
    let scale = 1.0 / zones as f32;
    let mut out = Vec::with_capacity(grid.len() * z * z * 3);
    for s in 0..grid.len() {
        let (sx, sy) = (s % w, s / w);
        for zy in 0..z {
            for zx in 0..z {
                let p = lab[(sy * z + zy) * row + sx * z + zx];
                out.extend(p.map(|v| v * scale));
            }
        }
    }
    out
}

/// Mean colour of each look (for the importance map), undoing the zone scale.
pub fn mean_colours(looks: &[f32], zones: u32) -> Cow<'_, [[f32; 3]]> {
    if zones == 1 {
        return Cow::Borrowed(looks.as_chunks::<3>().0);
    }
    let per = (zones * zones) as usize;
    looks
        .chunks_exact(per * 3)
        .map(|l| {
            let mut m = [0f32; 3];
            for z in l.chunks_exact(3) {
                for c in 0..3 {
                    m[c] += z[c];
                }
            }
            m.map(|v| v / per as f32 * zones as f32)
        })
        .collect()
}

/// The tiles used by an arrangement, loaded in parallel.
pub struct TileSet {
    pub px: u32,
    pub tiles: Vec<Tile>,
    /// Per element: index into `tiles`.
    pub tile_of: Vec<u32>,
    /// What lies in every slot under the tiles, which then turn as they go.
    pub floor: Option<Tile>,
    /// Pictures that could not be read.
    pub skipped: Vec<String>,
}

/// Loads the pictures `arrangement` uses (each once) and maps elements to them.
pub fn load<T: Sync>(
    files: &[T],
    arrangement: &[u32],
    px: u32,
    load_tile: impl Fn(&T) -> Result<Tile, String> + Sync,
) -> Result<TileSet, String> {
    let mut used: Vec<u32> = arrangement.to_vec();
    used.sort_unstable();
    used.dedup();
    let loaded: Vec<Result<Tile, String>> = used
        .par_iter()
        .map(|&i| load_tile(&files[i as usize]))
        .collect();
    let mut index = vec![u32::MAX; files.len()];
    let mut tiles = Vec::new();
    let mut skipped = Vec::new();
    for (&i, r) in used.iter().zip(loaded) {
        match r {
            Ok(t) => {
                index[i as usize] = tiles.len() as u32;
                tiles.push(t);
            }
            Err(e) => skipped.push(e),
        }
    }
    if tiles.is_empty() {
        return Err(skipped.first().cloned().unwrap_or_else(|| "no pictures".into()));
    }
    // An unreadable picture's slots fall back to readable ones, in turn.
    let mut fallback = 0;
    let tile_of = arrangement
        .iter()
        .map(|&i| {
            let t = index[i as usize];
            if t != u32::MAX {
                t
            } else {
                fallback = (fallback + 1) % tiles.len();
                fallback as u32
            }
        })
        .collect();
    Ok(TileSet {
        px,
        tiles,
        tile_of,
        floor: None,
        skipped,
    })
}

/// Approximate GPU memory of `count` tiles of `px` pixels with mips.
pub fn atlas_bytes(count: usize, px: u32) -> u64 {
    count as u64 * (px * px) as u64 * 4 * 4 / 3
}

#[cfg(test)]
mod tests {
    use super::*;

    fn histogram(a: &[u32], n: usize) -> Vec<usize> {
        let mut h = vec![0; n];
        for &i in a {
            h[i as usize] += 1;
        }
        h
    }

    #[test]
    fn arrangement_repeats_and_drops_evenly() {
        for order in [Order::Random, Order::Name] {
            // More slots: everyone once, extras at most once more.
            let a = arrange(10, 25, order, 1);
            assert_eq!(a.len(), 25);
            assert!(histogram(&a, 10).iter().all(|&c| c == 2 || c == 3));
            // Fewer slots: no picture twice.
            let a = arrange(10, 4, order, 1);
            assert_eq!(a.len(), 4);
            assert!(histogram(&a, 10).iter().all(|&c| c <= 1));
        }
        assert_eq!(arrange(5, 7, Order::Name, 0), vec![0, 0, 1, 1, 2, 3, 4]);
        assert_eq!(arrange(5, 3, Order::Name, 0), vec![0, 1, 2]);
        assert_ne!(arrange(50, 50, Order::Random, 1), (0..50).collect::<Vec<_>>());
    }

    #[test]
    fn grid_by_count_keeps_aspect() {
        let g = grid_for_count(1000, 1.5, 4096);
        assert!((g.len() as i64 - 1000).abs() < 40, "{g:?}");
        assert!((g.width as f32 / g.height as f32 - 1.5).abs() < 0.1, "{g:?}");
        assert_eq!(grid_for_count(1, 1.0, 4096), Grid::new(1, 1));
    }

    #[test]
    fn pieces_put_the_picture_back_together() {
        let grid = Grid::new(6, 4);
        let opts = TileOptions {
            tile_px: 8,
            cut: true,
            ..Default::default()
        };
        let set = cut(&Picture::Gradient, grid, opts).unwrap();
        assert_eq!((set.px, set.tiles.len()), (8, 24));
        let whole = Picture::Gradient.pixels(48, 32).unwrap();
        for (i, c) in whole.iter().enumerate() {
            let (x, y) = (i % 48, i / 48);
            let base = &set.tiles[y / 8 * 6 + x / 8].mips[0];
            let at = (y % 8 * 8 + x % 8) * 4;
            assert_eq!(base[at..at + 3], c[..]);
        }
        // Pieces of a fine grid shrink instead of blowing the picture up.
        assert_eq!(opts.piece_px(Grid::new(1024, 700)), 4);
        assert!(!opts.cuts(&Picture::Camera("cam".into())));
    }

    #[test]
    fn zones_of_a_tile_match_the_same_picture_cut_into_slots() {
        // Left half white, right half black.
        let px = 8;
        let rgba: Vec<u8> = (0..px * px)
            .flat_map(|i| if i % px < px / 2 { [255, 255, 255, 255] } else { [0, 0, 0, 255] })
            .collect();
        let look = zone_look(&rgba, px, 2);
        let lab: Vec<[f32; 3]> = [[255u8; 3], [0; 3], [255; 3], [0; 3]].iter().map(|&c| srgb8_to_oklab(c)).collect();
        let slot = slot_looks(Grid::new(1, 1), 2, &lab);
        for (a, b) in look.iter().zip(&slot) {
            assert!((a - b).abs() < 1e-4, "{look:?} vs {slot:?}");
        }
        let mean = mean_colours(&look, 2)[0];
        assert!((mean[0] - 0.5).abs() < 0.01, "{mean:?}");
    }
}
