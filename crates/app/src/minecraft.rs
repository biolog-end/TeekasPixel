//! Minecraft mobs seen from above as elements, and the file that lets the mod
//! in `minecraft/` play the same transformation with a crowd of real ones.

use std::collections::BTreeSet;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use image::imageops::FilterType;
use image::{DynamicImage, RgbaImage};
use rand::{rngs::SmallRng, seq::SliceRandom, Rng, SeedableRng};
use rayon::prelude::*;
use teekas_pixel_core::Grid;

use crate::blocks::Block;
use crate::facing::{closest, miss};
use crate::sim::{Looks, Physics, Sim};
use crate::tiles::{self, Tile, TileOptions};

/// Written by the TeekasFigure mob exporter next to its pictures.
const MAPPING: &str = "mob_mapping.json";
/// Longest side of the platform, in blocks.
pub const MAX_SIDE: u32 = 128;

/// Blocks per second; about a sprinting player.
pub const DEFAULT_RUN_SPEED: f32 = 6.0;

/// Transparent border the exporter leaves around a mob.
const CAPTURE_MARGIN: f32 = 1.15;
/// Bigger mobs would shrink beyond recognition.
const MAX_SPAN: f32 = 3.0;
/// Shulkers snap to blocks, tropical fish need two dyes picked, withers bring
/// a boss bar.
const EXCLUDED: [&str; 3] = ["minecraft:shulker", "minecraft:tropical_fish", "minecraft:wither"];

#[derive(Clone, Debug, PartialEq)]
pub struct Mob {
    path: PathBuf,
    /// Side of the square its picture shows, in blocks.
    frame: f32,
    entity: String,
    /// Natural look (a cat's breed) and dye; empty for the plain mob.
    look: String,
    dye: String,
    /// Middle of the picture relative to the mob's position, facing north.
    center: [f32; 2],
    /// Lowest point of the model relative to its feet.
    bottom: f32,
}

impl Mob {
    /// Scale that fits the mob into one block; small ones keep their size.
    fn scale(&self) -> f32 {
        (CAPTURE_MARGIN / self.frame).min(1.0)
    }

    /// Unique readable name, like "sheep light blue".
    fn name(&self) -> String {
        let kind = self.entity.trim_start_matches("minecraft:");
        let parts: Vec<&str> = [kind, &self.look, &self.dye].into_iter().filter(|s| !s.is_empty()).collect();
        parts.join(" ").replace('_', " ")
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KindsBy {
    All,
    /// The few kinds that together suit a still B best.
    Best,
    Own,
}

/// The palette: which kinds of mobs may be in the crowd.
#[derive(Clone, Debug)]
pub struct Kinds {
    pub by: KindsBy,
    /// How many kinds `Best` takes.
    pub best: u32,
    /// Names of the mobs picked by hand.
    pub own: BTreeSet<String>,
}

impl Default for Kinds {
    fn default() -> Self {
        Self {
            by: KindsBy::Best,
            best: 16,
            own: BTreeSet::new(),
        }
    }
}

impl Kinds {
    /// Indices of the allowed mobs, given their looks for every heading they
    /// may take. Without a `target` to suit, `Best` allows all.
    pub fn choose(&self, mobs: &[Mob], looks: &[&[Vec<f32>]], target: Option<&[f32]>) -> Result<Vec<u32>, String> {
        let all = 0..mobs.len() as u32;
        let chosen: Vec<u32> = match (self.by, target) {
            (KindsBy::Best, Some(target)) => best_kinds(looks, target, self.best as usize),
            (KindsBy::Own, _) => all.filter(|&i| self.own.contains(&mobs[i as usize].name())).collect(),
            _ => all.collect(),
        };
        if chosen.is_empty() {
            return Err("the mob palette is empty".into());
        }
        Ok(chosen)
    }
}

/// One kind of mob for the palette in the side panel.
pub struct Card {
    pub name: String,
    pub chosen: bool,
    /// How many of them are in the crowd.
    pub count: usize,
    pub picture: image::RgbaImage,
    /// The mean colours it is matched by, row by row.
    pub zones: Vec<[u8; 3]>,
}

/// Longest side of the pictures on cards.
const CARD_PX: u32 = 64;

pub fn cards(cast: &Cast, tiles: &[Tile], bare: &Tile, chosen: &[u32], zones: u32) -> Vec<Card> {
    let square = |tile: &Tile, level: usize| {
        let rgba = tiles::over(&tile.mips[level], &bare.mips[level]);
        let side = (rgba.len() as u32 / 4).isqrt();
        image::RgbaImage::from_raw(side, side, rgba).expect("mips are square")
    };
    let mut cards: Vec<Card> = cast
        .mobs
        .iter()
        .zip(tiles)
        .map(|(mob, tile)| {
            let small = tile.mips.iter().position(|m| m.len() as u32 <= CARD_PX * CARD_PX * 4);
            Card {
                name: mob.name(),
                chosen: false,
                count: 0,
                picture: square(tile, small.expect("mips go down to one pixel")),
                zones: image::imageops::thumbnail(&square(tile, 0), zones, zones)
                    .pixels()
                    .map(|p| [p[0], p[1], p[2]])
                    .collect(),
            }
        })
        .collect();
    chosen.iter().for_each(|&i| cards[i as usize].chosen = true);
    cast.of.iter().for_each(|&i| cards[i as usize].count += 1);
    cards
}

pub fn is_mob_folder(dir: &Path) -> bool {
    dir.join(MAPPING).is_file()
}

/// Where a mob folder is looked for before asking the user.
pub fn find_folder() -> Option<PathBuf> {
    let beside = std::env::current_exe().ok().and_then(|p| p.parent().map(|d| d.join("mobs")));
    [beside, Some(PathBuf::from("test_folders/mobs"))]
        .into_iter()
        .flatten()
        .find(|d| is_mob_folder(d))
}

/// Mobs of an export that suit one block each. Without `shrink`, only those
/// that are no bigger than a block as they are.
pub fn list(dir: &Path, shrink: bool) -> Result<Vec<Mob>, String> {
    let path = dir.join(MAPPING);
    let fail = |e: String| format!("{}: {e}", path.display());
    let text = std::fs::read_to_string(&path).map_err(|e| fail(e.to_string()))?;
    let json: serde_json::Value = serde_json::from_str(&text).map_err(|e| fail(e.to_string()))?;
    let entries = json["entries"].as_array().ok_or_else(|| fail("no \"entries\"".into()))?;
    let mut mobs = Vec::new();
    for e in entries {
        let text = |v: &serde_json::Value| v.as_str().unwrap_or_default().to_string();
        let num = |v: &serde_json::Value| v.as_f64().unwrap_or(0.0) as f32;
        let mob = Mob {
            path: dir.join("raw_shapes").join(text(&e["source_name"])),
            frame: num(&e["reference_size_blocks"][0]),
            entity: text(&e["entity_type"]),
            look: text(&e["variant"]["variant"]),
            dye: text(&e["variant"]["color"]),
            center: [num(&e["capture_center_blocks"][0]), num(&e["capture_center_blocks"][2])],
            bottom: num(&e["min_depth_blocks"]).min(0.0),
        };
        let span = mob.frame / CAPTURE_MARGIN;
        // Seen from above, carpets repeat the sheep's colours 68 times over.
        let carpet = mob.entity == "minecraft:llama" && !mob.dye.is_empty();
        let fits = span > 0.0 && span <= if shrink { MAX_SPAN } else { 1.0 };
        if fits && !carpet && !EXCLUDED.contains(&mob.entity.as_str()) {
            mobs.push(mob);
        }
    }
    if mobs.is_empty() {
        return Err(fail("no mobs of a suitable size".into()));
    }
    Ok(mobs)
}

/// A block of the platform nobody stands on.
pub fn bare_tile(floor: &Block, opts: TileOptions) -> Tile {
    let px = opts.tile_px;
    let filter = if px < floor.top.width() { FilterType::Triangle } else { FilterType::Nearest };
    tiles::tile(image::imageops::resize(&floor.top, px, px, filter).into_raw(), px, opts.zones)
}

/// A mob seen from above as a tile. The pictures have only the mob, the look
/// is that of the whole block it stands on.
pub fn load_tile(mob: &Mob, bare: &Tile, opts: TileOptions) -> Result<Tile, String> {
    let px = opts.tile_px;
    let mut img = image::open(&mob.path)
        .map_err(|e| format!("{}: {e}", mob.path.display()))?
        .to_rgba8();
    // Premultiplied, so transparent pixels leave no fringe.
    for p in img.pixels_mut() {
        let a = p[3] as u32;
        (0..3).for_each(|c| p[c] = ((p[c] as u32 * a + 127) / 255) as u8);
    }
    let side = ((mob.frame * mob.scale() * px as f32).round() as u32).max(1);
    let img = DynamicImage::ImageRgba8(img).resize_exact(side, side, FilterType::Lanczos3).to_rgba8();
    let mut base = RgbaImage::new(px, px);
    let at = (px as i64 - side as i64) / 2;
    image::imageops::replace(&mut base, &img, at, at);
    let look = tiles::zone_look(&tiles::over(&base, &bare.mips[0]), px, opts.zones);
    Ok(Tile {
        look,
        ..tiles::tile(base.into_raw(), px, opts.zones)
    })
}

/// Share of each of the `zones × zones` parts of a block that a well filling
/// mob covers seen from above.
pub fn cover(tiles: &[Tile], bare: &Tile, zones: u32) -> Vec<f32> {
    let floor = bare.mips[0].as_chunks::<4>().0;
    let k = zones as usize;
    let shares: Vec<Vec<f32>> = tiles
        .par_iter()
        .map(|t| {
            let rgba = tiles::over(&t.mips[0], &bare.mips[0]);
            let rgba = rgba.as_chunks::<4>().0;
            let px = rgba.len().isqrt();
            let mut covered = vec![0u32; k * k];
            let mut all = vec![0u32; k * k];
            for (i, p) in rgba.iter().enumerate() {
                let zone = i / px * k / px * k + i % px * k / px;
                all[zone] += 1;
                covered[zone] += (0..3).any(|c| p[c].abs_diff(floor[i][c]) > 12) as u32;
            }
            covered.iter().zip(&all).map(|(&c, &a)| c as f32 / a.max(1) as f32).collect()
        })
        .collect();
    let mean = |v: &[f32]| v.iter().sum::<f32>() / v.len() as f32;
    let mut whole: Vec<f32> = shares.iter().map(|s| mean(s)).collect();
    let usual = mean(&whole).max(1e-3);
    whole.sort_by(f32::total_cmp);
    let good = whole[whole.len() * 3 / 4];
    (0..k * k)
        .map(|z| {
            let here = shares.iter().map(|s| s[z]).sum::<f32>() / shares.len() as f32;
            (here / usual * good).min(1.0)
        })
        .collect()
}

/// What a crowd can show of the slot looks of B: the floor between the mobs
/// tints any colour, so ask for each colour as it looks through that much
/// floor. Asked for plain light blue on black, only white mobs would come
/// close. `cover` is per zone: floor shows mostly at the edges of a block, and
/// ignoring that would favour the fullest mobs whatever their colour.
pub fn through_floor(looks: &mut [f32], cover: &[f32], bare: &Tile) {
    for slot in looks.chunks_exact_mut(bare.look.len()) {
        for (i, (v, floor)) in slot.iter_mut().zip(&bare.look).enumerate() {
            *v = floor + (*v - floor) * cover[i / 3];
        }
    }
}

/// Rounds of trying to replace each picked kind with a better one.
const PALETTE_PASSES: usize = 4;

/// The `count` kinds that together miss `target` least when every place gets
/// the closest of them.
fn best_kinds(looks: &[&[Vec<f32>]], target: &[f32], count: usize) -> Vec<u32> {
    let count = count.clamp(1, looks.len());
    // Per kind: how far it is from each place.
    let misses: Vec<Vec<f32>> = looks
        .par_iter()
        .map(|l| target.chunks_exact(l[0].len()).map(|place| closest(l, place).0).collect())
        .collect();
    // The kind that helps `others` most.
    let next = |others: &[u32]| -> u32 {
        let mut left = vec![f32::MAX; misses[0].len()];
        for &k in others {
            left.iter_mut().zip(&misses[k as usize]).for_each(|(l, m)| *l = l.min(*m));
        }
        (0..looks.len() as u32)
            .into_par_iter()
            .filter(|k| !others.contains(k))
            .map(|k| (misses[k as usize].iter().zip(&left).map(|(a, b)| a.min(*b) as f64).sum::<f64>(), k))
            .min_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)))
            .expect("fewer kinds are picked than there are")
            .1
    };
    let mut picked: Vec<u32> = Vec::with_capacity(count);
    while picked.len() < count {
        picked.push(next(&picked));
    }
    for _ in 0..PALETTE_PASSES {
        let before = picked.clone();
        for i in 0..count {
            let mut others = picked.clone();
            others.remove(i);
            picked[i] = next(&others);
        }
        if picked == before {
            break;
        }
    }
    picked
}

/// How freely `suit` strays from the best mob for a place, in OKLab ΔE².
const VARIETY: f32 = 0.003;

/// Picks a crowd of `kinds` that has the colours `target` needs and scatters
/// it at random: per slot the index of the mob that starts there and its
/// heading, the best one or, if `any_heading`, a random one. Mobs almost as
/// good as the best one get their share too, so flat areas stay lively.
pub fn suit(looks: &[Vec<Vec<f32>>], kinds: &[u32], any_heading: bool, target: &[f32], seed: u64) -> Vec<(u32, u8)> {
    let dim = looks[0][0].len();
    let mut of: Vec<(u32, u8)> = target
        .par_chunks_exact(dim)
        .enumerate()
        .map(|(slot, place)| {
            let mut rng = SmallRng::seed_from_u64(seed ^ slot as u64);
            let given = any_heading.then(|| rng.gen_range(0..looks[0].len()));
            let misses: Vec<(f32, u8)> = kinds
                .iter()
                .map(|&k| match given {
                    Some(t) => (miss(&looks[k as usize][t], place), t as u8),
                    None => closest(&looks[k as usize], place),
                })
                .collect();
            let best = misses.iter().map(|m| m.0).fold(f32::MAX, f32::min);
            let odds: Vec<f32> = misses.iter().map(|m| ((best - m.0) / VARIETY).exp()).collect();
            let mut left = rng.gen::<f32>() * odds.iter().sum::<f32>();
            let pick = odds.iter().position(|o| {
                left -= o;
                left <= 0.0
            });
            let pick = pick.unwrap_or(0);
            (kinds[pick], misses[pick].1)
        })
        .collect();
    of.shuffle(&mut SmallRng::seed_from_u64(seed));
    of
}

/// Who stands where: `mobs[of[e]]` is element `e`, which starts in slot `e`.
#[derive(Clone)]
pub struct Cast {
    pub mobs: Vec<Mob>,
    pub of: Vec<u32>,
    /// `Block::id` of what they stand on.
    pub floor: String,
}

pub struct Export {
    pub grid: Grid,
    pub cast: Cast,
    /// Final `slot -> element` map.
    pub slots: Vec<u32>,
    /// Per element the heading at the start and at the end.
    pub headings: [Vec<f32>; 2],
    pub physics: Physics,
    /// Fastest run, blocks per second.
    pub speed: f32,
}

const VERSION: u8 = 3;
/// Game ticks are 1/20 s; physics steps per tick.
const STEPS: u32 = 3;
/// The run is cut off after this long, in ticks.
const MAX_TICKS: usize = 20 * 90;
/// Ticks to walk the last bit exactly into place.
const SETTLE_TICKS: usize = 10;
/// Close enough to stop simulating, in blocks.
const ARRIVED: f32 = 0.06;
/// Positions are stored in this share of a block.
const UNITS: f32 = 256.0;

impl Export {
    /// Runs the crowd to its places and writes the result.
    pub fn write(&self, device: Arc<wgpu::Device>, queue: Arc<wgpu::Queue>, path: &Path) -> Result<(), String> {
        let frames = self.simulate(device, queue)?;
        let bytes = self.encode(&frames);
        std::fs::write(path, bytes).map_err(|e| format!("{}: {e}", path.display()))
    }

    /// Positions of every element, tick by tick, from its first slot to its last.
    fn simulate(&self, device: Arc<wgpu::Device>, queue: Arc<wgpu::Queue>) -> Result<Vec<Vec<[f32; 2]>>, String> {
        let grid = self.grid;
        let blank = vec![[0u8; 3]; grid.len()];
        let format = wgpu::TextureFormat::Rgba8Unorm;
        let mut sim = Sim::new(device, queue, format, grid.width, grid.height, Looks::Colors(&blank))?;
        let physics = Physics {
            max_speed: self.speed / grid.width.max(grid.height) as f32,
            ..self.physics
        };
        let mut goal = vec![[0.0; 2]; grid.len()];
        for (slot, &e) in self.slots.iter().enumerate() {
            goal[e as usize] = grid.slot_pos(slot);
        }
        let mut frames = vec![(0..grid.len()).map(|s| grid.slot_pos(s)).collect::<Vec<_>>()];
        sim.upload_ids(0, &self.slots);
        while frames.len() < MAX_TICKS {
            for _ in 0..STEPS {
                sim.advance(&physics, 1.0 / (20 * STEPS) as f32);
            }
            let now = sim.positions();
            let far = |(p, g): (&[f32; 2], &[f32; 2])| (p[0] - g[0]).hypot(p[1] - g[1]) > ARRIVED;
            let moving = now.iter().zip(&goal).any(far);
            frames.push(now);
            if !moving {
                break;
            }
        }
        let last = frames[frames.len() - 1].clone();
        for t in 1..=SETTLE_TICKS {
            let k = t as f32 / SETTLE_TICKS as f32;
            let step = |(p, g): (&[f32; 2], &[f32; 2])| [p[0] + (g[0] - p[0]) * k, p[1] + (g[1] - p[1]) * k];
            frames.push(last.iter().zip(&goal).map(step).collect());
        }
        Ok(frames)
    }

    /// Little-endian header, then a zlib stream: each element's mob as `u16`,
    /// all headings at the start and at the end as `u8`, 256 to the circle,
    /// then per tick the moves of all elements since the previous one, first
    /// every x, then every z, as zigzag varints of 1/256 block. Element `i`
    /// starts in the middle of block `i`.
    fn encode(&self, frames: &[Vec<[f32; 2]>]) -> Vec<u8> {
        let mut out = b"TKPX".to_vec();
        out.push(VERSION);
        out.push(self.cast.floor.len() as u8);
        out.extend(self.cast.floor.as_bytes());
        out.extend((self.grid.width as u16).to_le_bytes());
        out.extend((self.grid.height as u16).to_le_bytes());
        out.extend((frames.len() as u32).to_le_bytes());
        out.extend((self.cast.mobs.len() as u16).to_le_bytes());
        for m in &self.cast.mobs {
            for s in [&m.entity, &m.look, &m.dye] {
                out.push(s.len() as u8);
                out.extend(s.as_bytes());
            }
            for v in [m.scale(), m.center[0], m.center[1], m.bottom] {
                out.extend(v.to_le_bytes());
            }
        }
        let mut zip = flate2::write::ZlibEncoder::new(out, flate2::Compression::best());
        let mut body = Vec::new();
        for &m in &self.cast.of {
            body.extend((m as u16).to_le_bytes());
        }
        for h in self.headings.iter().flatten() {
            body.push((h / std::f32::consts::TAU * 256.0).round() as i32 as u8);
        }
        let units = |p: &[f32; 2], axis: usize| (p[axis] * UNITS).round() as i32;
        for pair in frames.windows(2) {
            for axis in 0..2 {
                for (a, b) in pair[0].iter().zip(&pair[1]) {
                    let d = units(b, axis) - units(a, axis);
                    let mut z = ((d << 1) ^ (d >> 31)) as u32;
                    while z >= 0x80 {
                        body.push(z as u8 | 0x80);
                        z >>= 7;
                    }
                    body.push(z as u8);
                }
            }
        }
        zip.write_all(&body).and_then(|_| zip.finish()).expect("writing to memory")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Read;

    fn mob(entity: &str, frame: f32) -> Mob {
        Mob {
            path: PathBuf::new(),
            frame,
            entity: entity.into(),
            look: String::new(),
            dye: "red".into(),
            center: [0.0, -0.25],
            bottom: -0.05,
        }
    }

    /// Per tick everyone's position.
    type Moves = Vec<Vec<[i32; 2]>>;

    /// Reads the file the way the mod does: header fields, then positions.
    fn decode(bytes: &[u8], kinds: usize) -> (Vec<u16>, [Vec<u8>; 2], Moves) {
        assert_eq!(&bytes[..5], [b'T', b'K', b'P', b'X', VERSION]);
        let floor = 6 + bytes[5] as usize;
        assert_eq!(&bytes[6..floor], b"minecraft:hay_block[axis=y]");
        let bytes = &bytes[floor..];
        let short = |at: usize| u16::from_le_bytes([bytes[at], bytes[at + 1]]) as usize;
        let (w, h) = (short(0), short(2));
        let ticks = u32::from_le_bytes(bytes[4..8].try_into().unwrap()) as usize;
        assert_eq!(short(8), kinds);
        let mut at = 10;
        for _ in 0..kinds {
            for _ in 0..3 {
                at += 1 + bytes[at] as usize;
            }
            at += 16;
        }
        let mut body = Vec::new();
        flate2::read::ZlibDecoder::new(&bytes[at..]).read_to_end(&mut body).unwrap();
        let n = w * h;
        let of = body[..n * 2].as_chunks::<2>().0.iter().map(|b| u16::from_le_bytes(*b)).collect();
        let headings = [2, 3].map(|k| body[n * k..n * (k + 1)].to_vec());
        let mut rest = body[n * 4..].iter();
        let mut now: Vec<[i32; 2]> = (0..n).map(|i| [(i % w) as i32 * 256 + 128, (i / w) as i32 * 256 + 128]).collect();
        let mut frames = vec![now.clone()];
        for _ in 1..ticks {
            for axis in 0..2 {
                for p in &mut now {
                    let (mut z, mut shift) = (0u32, 0);
                    loop {
                        let b = *rest.next().unwrap();
                        z |= ((b & 0x7f) as u32) << shift;
                        shift += 7;
                        if b < 0x80 {
                            break;
                        }
                    }
                    p[axis] += (z >> 1) as i32 ^ -((z & 1) as i32);
                }
            }
            frames.push(now.clone());
        }
        assert!(rest.next().is_none());
        (of, headings, frames)
    }

    #[test]
    fn crowd_has_the_colours_the_picture_needs() {
        let tile = |c: u8| tiles::tile([c, c, c, 255].repeat(16), 4, 1);
        let kinds = [tile(0), tile(128), tile(255)].map(|t| vec![t.look]);
        // A quarter white, the rest black.
        let target: Vec<f32> = (0..400).flat_map(|i| kinds[if i < 100 { 2 } else { 0 }][0].clone()).collect();
        let of = suit(&kinds, &[0, 1, 2], false, &target, 7);
        let count = |k: u32| of.iter().filter(|m| m.0 == k).count();
        assert_eq!((count(0), count(1), count(2)), (300, 0, 100));
        assert!(of[..100].contains(&(0, 0)), "the crowd is scattered, not sorted");
        assert!(suit(&kinds, &[1], false, &target, 7).iter().all(|m| m.0 == 1), "only the palette is used");
    }

    #[test]
    fn headings_of_the_crowd_suit_the_picture_or_are_random() {
        // One mob whose two headings look black and white.
        let look = |c: u8| tiles::tile([c, c, c, 255].repeat(16), 4, 1).look;
        let kinds = [vec![look(0), look(255)]];
        let target: Vec<f32> = (0..400).flat_map(|i| kinds[0][(i < 100) as usize].clone()).collect();
        let white = |any| suit(&kinds, &[0], any, &target, 7).iter().filter(|m| m.1 == 1).count();
        assert_eq!(white(false), 100);
        assert!((150..250).contains(&white(true)));
    }

    #[test]
    fn palette_holds_the_kinds_the_picture_needs() {
        let grey = |c: u8| tiles::tile([c, c, c, 255].repeat(16), 4, 1);
        let kinds: Vec<Tile> = [0, 60, 120, 180, 240].map(grey).into();
        let mobs: Vec<Mob> = ["a", "b", "c", "d", "e"].map(|n| mob(n, 1.0)).into();
        let looks: Vec<Vec<Vec<f32>>> = kinds.iter().map(|t| vec![t.look.clone()]).collect();
        let looks: Vec<&[Vec<f32>]> = looks.iter().map(Vec::as_slice).collect();
        let target: Vec<f32> = [2, 238, 240, 1, 120].iter().flat_map(|&c| grey(c).look).collect();
        let pick = |by, best, own: &[&str]| {
            let palette = Kinds { by, best, own: own.iter().map(|s| s.to_string()).collect() };
            palette.choose(&mobs, &looks, Some(&target)).map(|mut v| {
                v.sort_unstable();
                v
            })
        };
        assert_eq!(pick(KindsBy::Best, 3, &[]), Ok(vec![0, 2, 4]));
        assert_eq!(pick(KindsBy::Best, 99, &[]), Ok(vec![0, 1, 2, 3, 4]));
        assert_eq!(pick(KindsBy::All, 3, &[]), Ok(vec![0, 1, 2, 3, 4]));
        assert_eq!(pick(KindsBy::Own, 3, &["b red", "gone"]), Ok(vec![1]));
        assert!(pick(KindsBy::Own, 3, &[]).is_err());
    }

    #[test]
    fn colours_dim_through_the_floor() {
        let flat = |c: [u8; 4], zones| tiles::tile(c.repeat(64), 8, zones);
        let black = [8, 10, 15, 255];
        let floor = flat(black, 1).look;
        // One white slot of 2×2 zones, whose looks are halved.
        let mut looks = flat([255; 4], 2).look;
        through_floor(&mut looks, &[0.5, 0.0, 1.0, 0.5], &flat(black, 2));
        for (zone, wanted) in [(0, (1.0 + floor[0]) / 2.0), (1, floor[0]), (2, 1.0)] {
            assert!((looks[zone * 3] * 2.0 - wanted).abs() < 1e-3);
        }
        // A mob that fills the left half of its block.
        let base = (0..64).flat_map(|i| if i % 8 < 4 { [200, 0, 0, 255] } else { black }).collect();
        let half = [tiles::tile(base, 8, 1)];
        assert_eq!(cover(&half, &flat(black, 1), 1), [0.5]);
        assert_eq!(cover(&half, &flat(black, 2), 2), [1.0, 0.0, 1.0, 0.0]);
    }

    #[test]
    fn mob_stands_on_the_texture_of_the_block() {
        // Half transparent, half solid red, as big as its block.
        let path = std::env::temp_dir().join(format!("teekas_pixel_mob_{}.png", std::process::id()));
        let red = |x, _| if x < 32 { image::Rgba([0, 255, 0, 0]) } else { image::Rgba([200, 0, 0, 255]) };
        RgbaImage::from_fn(64, 64, red).save(&path).unwrap();
        let mut floor = Block::white_concrete();
        floor.top = RgbaImage::from_fn(16, 16, |x, y| image::Rgba([(x * 16) as u8, (y * 16) as u8, 90, 255]));
        let opts = TileOptions { tile_px: 16, ..Default::default() };
        let bare = bare_tile(&floor, opts);
        assert_eq!(&bare.mips[0], floor.top.as_raw());
        let mob = Mob { path: path.clone(), ..mob("a", 1.0) };
        let tile = load_tile(&mob, &bare, opts).unwrap();
        let _ = std::fs::remove_file(&path);
        for (x, y, p) in RgbaImage::from_raw(16, 16, tiles::over(&tile.mips[0], &bare.mips[0])).unwrap().enumerate_pixels() {
            if x < 5 {
                assert_eq!(p, floor.top.get_pixel(x, y), "floor shows without a fringe at {x} {y}");
            } else if x > 10 {
                assert_eq!(p.0, [200, 0, 0, 255], "{x} {y}");
            }
        }
    }

    #[test]
    fn crowd_runs_from_start_to_goal() {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::default());
        let Ok((_, device, queue)) = pollster::block_on(crate::gpu::request_device(&instance, None)) else {
            eprintln!("no GPU, skipped");
            return;
        };
        let grid = Grid::new(24, 16);
        let n = grid.len() as u32;
        // Everyone goes to the mirrored column.
        let slots: Vec<u32> = (0..n).map(|s| s / 24 * 24 + 23 - s % 24).collect();
        let export = Export {
            grid,
            cast: Cast {
                mobs: vec![mob("minecraft:sheep", 1.725), mob("minecraft:slime", 0.5)],
                of: (0..n).map(|e| e % 2).collect(),
                floor: "minecraft:hay_block[axis=y]".into(),
            },
            slots: slots.clone(),
            headings: [vec![-std::f32::consts::FRAC_PI_2; n as usize], (0..n).map(|e| crate::facing::heading((e % 16) as u8)).collect()],
            physics: Physics::liquid(),
            speed: 6.0,
        };
        let frames = export.simulate(Arc::new(device), Arc::new(queue)).unwrap();
        let bytes = export.encode(&frames);
        let (of, [first, last], moves) = decode(&bytes, 2);
        assert!(first.iter().all(|&h| h == 192));
        assert_eq!(last[..17], [0, 16, 32, 48, 64, 80, 96, 112, 128, 144, 160, 176, 192, 208, 224, 240, 0]);
        assert_eq!(of[..4], [0, 1, 0, 1]);
        for (slot, &e) in slots.iter().enumerate() {
            let p = moves.last().unwrap()[e as usize];
            assert_eq!(p, grid.slot_pos(slot).map(|v| (v * 256.0) as i32));
        }
        // 6 blocks/s is 77 units per tick; rounding and the last steps add a little.
        let fastest = moves
            .windows(2)
            .flat_map(|w| w[0].iter().zip(&w[1]).map(|(a, b)| (b[0] - a[0]).abs().max((b[1] - a[1]).abs())))
            .max()
            .unwrap();
        assert!((20..100).contains(&fastest), "{fastest} units per tick");
        assert!((export.cast.mobs[0].scale() - 1.0 / 1.5).abs() < 1e-3);
        assert_eq!(export.cast.mobs[1].scale(), 1.0);
    }
}
