//! `teekas-pixel --headless ...`: renders frames to PNG without a window.

use std::sync::Arc;
use std::time::{Duration, Instant};

use teekas_pixel_core::{CostParams, DistanceLaw, EngineParams, Mode};

use crate::blocks::{self, Block};
use crate::facing::Facing;
use crate::images::{output_dir, Picture};
use crate::minecraft::{Kinds, KindsBy, DEFAULT_RUN_SPEED};
use crate::session::Session;
use crate::sim::{Physics, RenderMode};
use crate::tiles::{GridBy, Order, TileOptions};
use crate::video::{LiveOptions, VIDEO_EXTENSIONS};

const USAGE: &str = "usage: teekas-pixel --headless [--source gradient|builtin|PATH|DIR|camera:NAME] [--target builtin|gradient|PATH|camera:NAME]
    [--width 128] [--mode swap|exact] [--distance 18.0] [--quadratic] [--radius 0] [--min-gain 0.001] [--absolute]
    [--importance 0.5] [--limit 0] [--classic|--live] [--ramp 0.22] [--frames 480] [--every 10] [--scale 4]
    [--dots] [--back-at FRAME] [--replay-at FRAME] [--finish-at FRAME] [--video FILE.mp4] [--out DIR]
  a folder as source makes its pictures the tiles, --cut makes them from a still picture:
    [--cut] [--grid-by count|width] [--order random|name] [--zones 2] [--tile 32]
  mobs exported by TeekasFigure as source, saved for the Minecraft mod at the end:
    [--mobs-out FILE.bin] [--run-speed 6] [--floor BLOCK] [--kinds 16|all] [--any-mobs]
    [--facing colour|lines|random|straight]";

fn picture(s: &str) -> Picture {
    match s {
        "gradient" => Picture::Gradient,
        "builtin" => Picture::Builtin,
        p if p.starts_with("camera:") => Picture::Camera(p["camera:".len()..].into()),
        p if std::path::Path::new(p).is_dir() => Picture::from_folder(p.into()),
        p if std::path::Path::new(p)
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| {
                    let low = e.to_ascii_lowercase();
                    low != "gif" && VIDEO_EXTENSIONS.contains(&low.as_str())
                }) =>
        {
            Picture::Video(p.into())
        }
        p => Picture::File(p.into()),
    }
}

/// A block by its id, with or without namespace and state.
fn block(id: &str) -> Result<Block, String> {
    let name = |s: &str| s.trim_start_matches("minecraft:").split('[').next().unwrap_or_default().to_string();
    if let Some(b) = [Block::white_concrete(), Block::black_concrete()].into_iter().find(|b| name(&b.id) == name(id)) {
        return Ok(b);
    }
    let jar = blocks::find_jar().ok_or(format!("Minecraft {} is not installed", blocks::GAME_VERSION))?;
    let found = blocks::load(&jar)?.into_iter().find(|b| name(&b.id) == name(id));
    found.ok_or_else(|| format!("no full block {id} in {}", jar.display()))
}

pub fn run(args: &[String]) -> Result<(), String> {
    let mut source = Picture::Gradient;
    let mut target = Picture::Builtin;
    let mut width = 128u32;
    let mut mode = Mode::Swap;
    let mut distance = CostParams::default().distance_weight;
    let mut law = CostParams::default().law;
    let mut radius = 0.0f32;
    let mut min_gain = EngineParams::default().min_gain;
    let mut relative = true;
    let mut importance = 0.5f32;
    let mut limit = 0.0f32;
    let mut physics = Physics::default();
    let mut frames = 480u32;
    let mut every = 10u32;
    let mut scale = 4u32;
    let mut render = RenderMode::Voronoi;
    let mut back_at = None;
    let mut replay_at = None;
    let mut finish_at = None;
    let mut tiles = TileOptions::default();
    let mut kinds = Kinds::default();
    let mut floor = Block::white_concrete();
    let mut mobs_out: Option<std::path::PathBuf> = None;
    let mut run_speed = DEFAULT_RUN_SPEED;
    let mut video_path: Option<std::path::PathBuf> = None;
    let mut out = output_dir().join(format!("headless_{}", crate::images::timestamp()));

    let mut it = args.iter();
    while let Some(a) = it.next() {
        let mut val = || {
            it.next()
                .cloned()
                .ok_or_else(|| format!("{a} needs a value\n{USAGE}"))
        };
        let num = |v: String| v.parse::<f32>().map_err(|e| format!("{a}: {e}"));
        match a.as_str() {
            "--headless" => {}
            "--source" => source = picture(&val()?),
            "--target" => target = picture(&val()?),
            "--width" => width = num(val()?)? as u32,
            "--mode" => {
                mode = if val()? == "exact" {
                    Mode::Exact
                } else {
                    Mode::Swap
                }
            }
            "--distance" => distance = num(val()?)?,
            "--quadratic" => law = DistanceLaw::Quadratic,
            "--radius" => radius = num(val()?)?,
            "--min-gain" => min_gain = num(val()?)?.max(0.0),
            "--absolute" => relative = false,
            "--importance" => importance = num(val()?)?,
            "--limit" => limit = num(val()?)?,
            "--classic" => physics = Physics::classic(),
            "--live" => physics = Physics::live(),
            "--ramp" => physics.ramp = num(val()?)?,
            "--frames" => frames = num(val()?)? as u32,
            "--every" => every = (num(val()?)? as u32).max(1),
            "--scale" => scale = (num(val()?)? as u32).max(1),
            "--dots" => render = RenderMode::Dots,
            "--back-at" => back_at = Some(num(val()?)? as u32),
            "--replay-at" => replay_at = Some(num(val()?)? as u32),
            "--finish-at" => finish_at = Some(num(val()?)? as u32),
            "--out" => out = val()?.into(),
            "--video" => video_path = Some(val()?.into()),
            "--grid-by" => {
                tiles.grid_by = if val()? == "width" { GridBy::Width } else { GridBy::Count }
            }
            "--order" => tiles.order = if val()? == "name" { Order::Name } else { Order::Random },
            "--cut" => tiles.cut = true,
            "--any-mobs" => tiles.suit = false,
            "--kinds" => match val()?.as_str() {
                "all" => kinds.by = KindsBy::All,
                n => kinds.best = num(n.into())? as u32,
            },
            "--facing" => {
                tiles.facing = match val()?.as_str() {
                    "colour" => Facing::Colour,
                    "lines" => Facing::Lines,
                    "random" => Facing::Random,
                    "straight" => Facing::Straight,
                    other => return Err(format!("unknown facing {other}\n{USAGE}")),
                }
            }
            "--floor" => floor = block(&val()?)?,
            "--mobs-out" => mobs_out = Some(val()?.into()),
            "--run-speed" => run_speed = num(val()?)?,
            "--zones" => tiles.zones = (num(val()?)? as u32).clamp(1, 4),
            "--tile" => tiles.tile_px = (num(val()?)? as u32).clamp(4, 256).next_power_of_two(),
            _ => return Err(format!("unknown argument {a}\n{USAGE}")),
        }
    }

    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::default());
    let (adapter, device, queue) = pollster::block_on(crate::gpu::request_device(&instance, None))?;
    println!("gpu: {}", adapter.get_info().name);
    let (device, queue) = (Arc::new(device), Arc::new(queue));
    let params = EngineParams {
        mode,
        cost: CostParams {
            distance_weight: distance,
            law,
            relative,
        },
        moves_per_sec: limit,
        max_radius: radius,
        min_gain,
        ..Default::default()
    };
    let mut s = Session::new(
        device.clone(),
        queue.clone(),
        wgpu::TextureFormat::Rgba8Unorm,
        &source,
        &target,
        width,
        params,
        importance,
        tiles,
        &kinds,
        &floor,
        [LiveOptions::default(); 2],
    )?;
    std::fs::create_dir_all(&out).map_err(|e| e.to_string())?;
    let (rw, rh) = (s.grid.width * scale, s.grid.height * scale);
    s.sim.ensure_view(rw, rh);
    println!(
        "grid {}x{} ({} elements), render {rw}x{rh}",
        s.grid.width,
        s.grid.height,
        s.grid.len()
    );
    let mut used: Vec<_> = s.cards.iter().filter(|c| c.count > 0).map(|c| (c.count, &c.name)).collect();
    used.sort_unstable_by(|a, b| b.cmp(a));
    for (count, name) in used {
        println!("{count:6} {name}");
    }

    let mut video = match &video_path {
        Some(p) => Some(crate::record::Video::start(p, rw, rh, "rgba")?),
        None => None,
    };
    if s.skipped > 0 {
        println!("{} pictures could not be read and were skipped", s.skipped);
    }
    if mode == Mode::Exact {
        wait_exact(&s, 1);
    }

    let mut gpu_time = Duration::ZERO;
    for f in 0..frames {
        if replay_at == Some(f) {
            s.replay();
            println!("{:5.1}s  replay", f as f32 / 60.0);
        }
        if finish_at == Some(f) {
            s.engine.finish(true);
            println!("{:5.1}s  wrap up", f as f32 / 60.0);
        }
        if f % 60 == 0 && f > 0 {
            let st = s.engine.status();
            println!(
                "{:5.1}s  swaps/s {:>10.0}  cost {:.2}  settled {}",
                f as f32 / 60.0,
                st.accepted_per_sec,
                st.cost,
                st.converged
            );
        }
        if back_at == Some(f) {
            let seen = s.engine.version();
            s.head_to(false);
            if mode == Mode::Exact {
                wait_exact(&s, seen);
            }
        }
        s.sync();
        let mut encoder = device.create_command_encoder(&Default::default());
        s.sim.step(&mut encoder, &physics, 1.0 / 60.0);
        s.sim.voronoi(&mut encoder);
        let t = Instant::now();
        queue.submit(Some(encoder.finish()));
        device.poll(wgpu::Maintain::Wait);
        gpu_time += t.elapsed();
        if f % every == 0 || f + 1 == frames || video.is_some() {
            let img = s.sim.capture(render).ok_or("nothing to capture")?;
            if f % every == 0 || f + 1 == frames {
                img.save(out.join(format!("frame_{f:05}.png")))
                    .map_err(|e| e.to_string())?;
            }
            if let Some(v) = &mut video {
                v.push(img.into_raw());
            }
        }
        // Lets the swap solver progress in real time between frames.
        if mode == Mode::Swap {
            std::thread::sleep(Duration::from_millis(16));
        }
    }
    if let Some(path) = mobs_out {
        let export = s.mob_export(physics, run_speed).ok_or("--mobs-out needs mobs as source")?;
        export.write(device.clone(), queue.clone(), &path)?;
        println!("mobs -> {}", path.display());
    }
    if let Some(v) = video {
        println!("video -> {}", v.finish()?.display());
    }
    let st = s.engine.status();
    println!(
        "done -> {}\nphysics+voronoi {:.2} ms/frame\ncost {:.3}, rounds {}, converged {}, at rest {}",
        out.display(),
        gpu_time.as_secs_f64() * 1000.0 / frames.max(1) as f64,
        st.cost,
        st.rounds,
        st.converged,
        s.sim.is_still()
    );
    Ok(())
}

/// Frames are rendered faster than real time, so wait for the exact solution.
fn wait_exact(s: &Session, seen: u64) {
    let t = Instant::now();
    while s.engine.version() <= seen {
        std::thread::sleep(Duration::from_millis(20));
    }
    println!("exact solve: {:.2}s", t.elapsed().as_secs_f32());
}
