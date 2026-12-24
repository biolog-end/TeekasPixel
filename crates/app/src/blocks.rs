//! Blocks of Minecraft the platform can be made of, read from the game's own
//! jar: every full cube that hides what is below it, as seen from above.

use std::collections::{BTreeMap, HashMap};
use std::fs::File;
use std::io::{BufReader, Read};
use std::path::{Path, PathBuf};

use image::{Rgba, RgbaImage};
use serde_json::Value;
use teekas_pixel_core::color::srgb8_to_oklab;
use zip::ZipArchive;

/// The version the mod is made for; other versions have other blocks.
pub const GAME_VERSION: &str = "1.21.1";
/// Launchers also keep jars without the game's files in them.
const MIN_JAR_BYTES: u64 = 10_000_000;

/// Budding amethyst would grow crystals during the run, the other two hold
/// spinning items and glow at players.
const EXCLUDED: [&str; 3] = ["budding_amethyst", "trial_spawner", "vault"];
/// Cubes put together from single faces.
const FACED: [&str; 3] = ["brown_mushroom_block", "red_mushroom_block", "mushroom_stem"];

/// Temperature and rainfall of plains, which tint grass.
const PLAINS: (f32, f32) = (0.8, 0.4);

/// Below this OKLab chroma a block counts as grey.
const GREY: f32 = 0.03;
/// Hue groups the coloured blocks are sorted into.
const HUES: f32 = 14.0;

#[derive(Clone, Debug, PartialEq)]
pub struct Block {
    /// Block state the way commands write it, like `minecraft:oak_log[axis=y]`.
    pub id: String,
    pub en: String,
    pub ru: String,
    /// Its top, opaque, north up.
    pub top: RgbaImage,
}

impl Block {
    fn plain(id: &str, en: &str, ru: &str, [r, g, b]: [u8; 3]) -> Self {
        Self {
            id: format!("minecraft:{id}"),
            en: en.into(),
            ru: ru.into(),
            top: RgbaImage::from_pixel(1, 1, Rgba([r, g, b, 255])),
        }
    }

    /// Concrete is almost flat, so it needs no game files.
    pub fn white_concrete() -> Self {
        Self::plain("white_concrete", "White Concrete", "Белый бетон", [207, 213, 214])
    }

    pub fn black_concrete() -> Self {
        Self::plain("black_concrete", "Black Concrete", "Чёрный бетон", [8, 10, 15])
    }

    pub fn name(&self, ru: bool) -> &str {
        if ru { &self.ru } else { &self.en }
    }
}

fn game_folder() -> Option<PathBuf> {
    let home = |v: &str| std::env::var_os(v).map(PathBuf::from);
    if cfg!(windows) {
        home("APPDATA").map(|d| d.join(".minecraft"))
    } else if cfg!(target_os = "macos") {
        home("HOME").map(|d| d.join("Library/Application Support/minecraft"))
    } else {
        home("HOME").map(|d| d.join(".minecraft"))
    }
}

/// The game's jar in the standard launcher folder.
pub fn find_jar() -> Option<PathBuf> {
    let versions = game_folder()?.join("versions");
    let mut names: Vec<String> = std::fs::read_dir(&versions)
        .ok()?
        .filter_map(|e| e.ok()?.file_name().into_string().ok())
        .filter(|n| n.split([' ', '-']).any(|part| part == GAME_VERSION))
        .collect();
    names.sort_by_key(|n| n.len());
    names
        .iter()
        .map(|n| versions.join(n).join(format!("{n}.jar")))
        .find(|jar| jar.metadata().is_ok_and(|m| m.len() > MIN_JAR_BYTES))
}

/// All blocks of the game's jar, sorted by colour.
pub fn load(jar: &Path) -> Result<Vec<Block>, String> {
    let fail = |e: String| format!("{}: {e}", jar.display());
    let file = File::open(jar).map_err(|e| fail(e.to_string()))?;
    let zip = ZipArchive::new(BufReader::new(file)).map_err(|e| fail(e.to_string()))?;
    let names: Vec<String> = zip
        .file_names()
        .filter_map(|n| n.strip_prefix("assets/minecraft/blockstates/")?.strip_suffix(".json"))
        .filter(|n| !EXCLUDED.contains(n))
        .map(String::from)
        .collect();
    let mut game = Jar { zip, models: HashMap::new() };
    let en = game.json("lang/en_us.json").unwrap_or_default();
    let ru = russian(jar).unwrap_or_default();
    let mut found = Vec::new();
    for name in names {
        let Some((state, texture, top)) = game.block(&name) else { continue };
        let title = |lang: &Value| lang[format!("block.minecraft.{name}")].as_str().map(String::from);
        let en = title(&en).unwrap_or_else(|| name.replace('_', " "));
        let copy = name.starts_with("waxed_") || name.starts_with("infested_");
        let borrowed = !texture.starts_with(&format!("block/{name}"));
        let block = Block {
            id: format!("minecraft:{name}{state}"),
            ru: title(&ru).unwrap_or_else(|| en.clone()),
            en,
            top,
        };
        found.push(((copy, borrowed, name.len(), name), block));
    }
    // Of blocks that look the same from above the plainest one stays, the one
    // the picture is named after.
    found.sort_by(|a, b| a.0.cmp(&b.0));
    let mut unique = BTreeMap::new();
    for (_, block) in found {
        unique.entry(block.top.as_raw().clone()).or_insert(block);
    }
    if unique.is_empty() {
        return Err(fail("no blocks inside, this is not the game's jar".into()));
    }
    let mut blocks: Vec<Block> = unique.into_values().collect();
    blocks.sort_by_cached_key(|b| shade(&b.top));
    Ok(blocks)
}

/// Greys from light to dark, then hue by hue.
fn shade(top: &RgbaImage) -> (i32, i32) {
    let mut sum = [0.0; 3];
    for p in top.pixels() {
        let lab = srgb8_to_oklab([p[0], p[1], p[2]]);
        (0..3).for_each(|c| sum[c] += lab[c]);
    }
    let [l, a, b] = sum.map(|v| v / top.len() as f32 * 4.0);
    let group = if a.hypot(b) < GREY {
        -1
    } else {
        (b.atan2(a).rem_euclid(std::f32::consts::TAU) / std::f32::consts::TAU * HUES) as i32
    };
    (group, (-l * 1000.0) as i32)
}

/// Russian names: the launcher keeps them outside the jar.
fn russian(jar: &Path) -> Option<Value> {
    let read = |p: PathBuf| serde_json::from_slice::<Value>(&std::fs::read(p).ok()?).ok();
    let version = read(jar.with_extension("json"))?;
    let assets = jar.ancestors().nth(3)?.join("assets");
    let index = read(assets.join("indexes").join(format!("{}.json", version["assetIndex"]["id"].as_str()?)))?;
    let hash = index["objects"]["minecraft/lang/ru_ru.json"]["hash"].as_str()?;
    read(assets.join("objects").join(hash.get(..2)?).join(hash))
}

fn plain(name: &str) -> &str {
    name.trim_start_matches("minecraft:")
}

struct Jar {
    zip: ZipArchive<BufReader<File>>,
    /// Many blocks share their parent models.
    models: HashMap<String, Value>,
}

impl Jar {
    fn bytes(&mut self, path: &str) -> Option<Vec<u8>> {
        let mut out = Vec::new();
        let mut file = self.zip.by_name(&format!("assets/minecraft/{path}")).ok()?;
        file.read_to_end(&mut out).ok()?;
        Some(out)
    }

    fn json(&mut self, path: &str) -> Option<Value> {
        serde_json::from_slice(&self.bytes(path)?).ok()
    }

    /// First frame of a texture.
    fn texture(&mut self, name: &str) -> Option<RgbaImage> {
        let img = image::load_from_memory(&self.bytes(&format!("textures/{name}.png"))?).ok()?.to_rgba8();
        let side = img.width();
        (img.height() >= side).then(|| image::imageops::crop_imm(&img, 0, 0, side, side).to_image())
    }

    fn model(&mut self, name: &str) -> &Value {
        if !self.models.contains_key(name) {
            let model = self.json(&format!("models/{name}.json")).unwrap_or_default();
            self.models.insert(name.into(), model);
        }
        &self.models[name]
    }

    /// Texture on top of a model and whether grass tints it; `None` unless
    /// the model fills the whole block.
    fn top(&mut self, model: &str) -> Option<(String, bool)> {
        let mut textures: HashMap<String, String> = HashMap::new();
        let mut elements = Value::Null;
        let mut next = plain(model).to_string();
        while !next.is_empty() {
            let m = self.model(&next);
            for (key, value) in m["textures"].as_object().into_iter().flatten() {
                textures.entry(key.clone()).or_insert_with(|| value.as_str().unwrap_or_default().into());
            }
            if elements.is_null() {
                elements = m["elements"].clone();
            }
            next = plain(m["parent"].as_str().unwrap_or_default()).to_string();
        }
        let corner = |v: &Value, at: f64| v.as_array().is_some_and(|v| v.iter().all(|c| c.as_f64() == Some(at)));
        let up = elements
            .as_array()?
            .iter()
            .find(|e| corner(&e["from"], 0.0) && corner(&e["to"], 16.0) && e["faces"]["up"].is_object())
            .map(|e| &e["faces"]["up"])?;
        let mut texture = up["texture"].as_str()?;
        while let Some(key) = texture.strip_prefix('#') {
            texture = textures.get(key)?;
        }
        Some((plain(texture).into(), !up["tintindex"].is_null()))
    }

    /// State of a block to place, like `[axis=y]`, name of the texture on top
    /// and how it looks; `None` for anything that is not always an opaque cube.
    fn block(&mut self, name: &str) -> Option<(String, String, RgbaImage)> {
        let (state, texture, tinted) = if FACED.contains(&name) {
            (String::new(), format!("block/{name}"), false)
        } else {
            let states = self.json(&format!("blockstates/{name}.json"))?;
            // Per state: how far from the usual look, properties, top.
            let mut found = Vec::new();
            for (key, models) in states["variants"].as_object()? {
                let model = if models.is_array() { &models[0] } else { models };
                let (texture, tinted) = self.top(model["model"].as_str()?)?;
                if model["x"].is_null() {
                    let odd = (!model["y"].is_null(), !key.contains("axis=y"), key.matches("true").count());
                    found.push((odd, key.clone(), texture, tinted));
                }
            }
            let (_, key, texture, tinted) = found.into_iter().min()?;
            let state = if key.is_empty() { key } else { format!("[{key}]") };
            (state, texture, tinted)
        };
        let mut top = self.texture(&texture)?;
        if top.pixels().any(|p| p[3] < 255) {
            return None;
        }
        if tinted {
            let grass = self.grass()?;
            for p in top.pixels_mut() {
                (0..3).for_each(|c| p[c] = (p[c] as u32 * grass[c] as u32 / 255) as u8);
            }
        }
        Some((state, texture, top))
    }

    fn grass(&mut self) -> Option<Rgba<u8>> {
        let (temperature, rain) = PLAINS;
        let map = self.texture("colormap/grass")?;
        let at = |v: f32| ((1.0 - v) * 255.0) as u32;
        map.get_pixel_checked(at(temperature), at(rain * temperature)).copied()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blocks_of_the_game() {
        let Some(jar) = find_jar() else {
            eprintln!("no Minecraft {GAME_VERSION}, skipped");
            return;
        };
        let blocks = load(&jar).unwrap();
        assert!((300..400).contains(&blocks.len()), "{}", blocks.len());
        let find = |id: &str| blocks.iter().find(|b| b.id == format!("minecraft:{id}"));
        for id in [
            "stone",
            "oak_planks",
            "sandstone",
            "copper_block",
            "white_wool",
            "sand",
            "oak_log[axis=y]",
            "cherry_log[axis=y]",
            "grass_block[snowy=false]",
            "brown_mushroom_block",
            "redstone_lamp[lit=false]",
        ] {
            assert!(find(id).is_some(), "{id}");
        }
        let odd = [
            "_bed", "enchanting", "slab", "stairs", "chest", "carpet", "glass", "leaves", "farmland", "path", "piston",
            "waxed", "infested", "bookshelf", "anvil", "cauldron", "composter", "cake", "door", "fence", "snow[",
        ];
        for b in &blocks {
            assert!(!odd.iter().any(|o| b.id.contains(o)), "{}", b.id);
            assert_eq!(b.top.dimensions(), (16, 16), "{}", b.id);
        }
        // The flat stand-ins are close to the real thing.
        for stand_in in [Block::white_concrete(), Block::black_concrete()] {
            let real = &find(stand_in.id.trim_start_matches("minecraft:")).unwrap().top;
            let c = stand_in.top.get_pixel(0, 0);
            assert!(real.pixels().all(|p| (0..3).all(|i| p[i].abs_diff(c[i]) < 8)), "{}", stand_in.id);
        }
        let grass = find("grass_block[snowy=false]").unwrap().top.get_pixel(3, 3).0;
        assert!(grass[1] > grass[0] && grass[1] > grass[2], "{grass:?}");
    }
}
