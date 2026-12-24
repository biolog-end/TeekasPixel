use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

use crate::gpu::{self, buffer};
use crate::tiles::{Tile, TileSet};

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Particle {
    pos: [f32; 2],
    /// Velocity as two f16.
    vel: u32,
    /// Element this particle carries.
    id: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct SimUniform {
    grid_w: u32,
    grid_h: u32,
    n: u32,
    frame: u32,
    dt: f32,
    attraction: f32,
    viscosity: f32,
    repulsion: f32,
    radius: f32,
    alignment: f32,
    max_speed: f32,
    wall: f32,
    jitter: f32,
    magnet_mode: u32,
    age: f32,
    ramp: f32,
    sidestep: f32,
    /// 1 when elements turn as they go.
    turning: u32,
    _pad: [f32; 2],
}

/// Buffer pixel of a particle = `pos * scale + off`.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct JfaUniform {
    off: [f32; 2],
    bw: u32,
    bh: u32,
    step: i32,
    n: u32,
    scale: f32,
    _pad: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct DrawUniform {
    origin: [f32; 2],
    off: [f32; 2],
    grid: [f32; 2],
    bw: u32,
    bh: u32,
    mode: u32,
    scale: f32,
    dot_radius: f32,
    margin: f32,
    atlas_size: [f32; 2],
    tile_px: f32,
    atlas_cols: u32,
    /// 1 when elements are tiles from the atlas, 2 when those turn and lie on
    /// a floor.
    tiles: u32,
    max_lod: f32,
    /// The floor's place in the atlas, after all the tiles.
    floor: u32,
    _pad: f32,
}

/// What elements look like.
pub enum Looks<'a> {
    /// One sRGB colour per element.
    Colors(&'a [[u8; 3]]),
    /// One picture per element, from a tile atlas.
    Tiles(&'a TileSet),
}

/// Placement of the tile atlas.
#[derive(Clone, Copy)]
struct Atlas {
    cols: u32,
    tile_px: u32,
    size: [u32; 2],
    levels: u32,
    floor: Option<u32>,
}

/// Values per prefix-sum block (`scan.wgsl`).
const SCAN_BLOCK: u32 = 1024;
const UNIFORM_STRIDE: u64 = 256;
const MAX_JFA_PASSES: u64 = 32;
const WORKGROUP: u32 = 256;
/// Off-screen border of the Voronoi buffer, so cells at the edge of a zoomed
/// view still see their neighbours just outside it.
const MARGIN: u32 = 64;
/// Closest zoom: one grid cell spans at most this many screen pixels.
const MAX_CELL_PX: f32 = 400.0;
/// Jump flooding starts at about this many cells. Particles are conserved and
/// spread one per cell, so no gap is wider; seeds still travel up to twice as
/// far.
const JFA_REACH_CELLS: f32 = 16.0;
/// Bytes per Voronoi buffer pixel: seed index + 1 and its packed position.
const SEED_BYTES: u64 = 8;

/// How the magnet pulls particles toward their assigned slots.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum MagnetMode {
    /// Ramps up cubically over time and scales with distance, so the picture
    /// melts into coherent streams before snapping sharply into B.
    #[default]
    Melt,
    /// Classic constant linear spring from the first frame.
    Linear,
}

/// Particle behaviour, in slot units and seconds.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Physics {
    pub magnet: MagnetMode,
    pub attraction: f32,
    /// Cubic magnet buildup rate (1/s) in `MagnetMode::Melt`.
    pub ramp: f32,
    pub viscosity: f32,
    pub repulsion: f32,
    pub radius: f32,
    pub alignment: f32,
    /// Sideways share of repulsion (helps head-on pairs slide past each other).
    pub sidestep: f32,
    /// Fraction of the picture's long side travelled per second at most.
    pub max_speed: f32,
    pub wall: f32,
    pub jitter: f32,
}

impl Physics {
    /// Viscous liquid: melts smoothly in local streams, then snaps into place.
    pub fn liquid() -> Self {
        Self {
            magnet: MagnetMode::Melt,
            attraction: 6.0,
            ramp: 0.22,
            viscosity: 1.8,
            repulsion: 45.0,
            radius: 0.95,
            alignment: 90.0,
            sidestep: 0.0,
            max_speed: 0.25,
            wall: 120.0,
            jitter: 20.0,
        }
    }

    /// Original constant-spring crowd physics.
    pub fn classic() -> Self {
        Self {
            magnet: MagnetMode::Linear,
            attraction: 6.0,
            ramp: 0.22,
            viscosity: 5.0,
            repulsion: 20.0,
            radius: 0.8,
            alignment: 3.0,
            sidestep: 0.6,
            max_speed: 0.35,
            wall: 60.0,
            jitter: 20.0,
        }
    }

    /// Snappy tracking physics tuned for live video and webcam targets.
    pub fn live() -> Self {
        Self {
            magnet: MagnetMode::Linear,
            attraction: 45.0,
            ramp: 0.22,
            viscosity: 10.0,
            repulsion: 12.0,
            radius: 0.75,
            alignment: 4.0,
            sidestep: 0.5,
            max_speed: 1.5,
            wall: 80.0,
            jitter: 15.0,
        }
    }
}

impl Default for Physics {
    fn default() -> Self {
        Self::liquid()
    }
}

/// What part of the picture is on screen. `zoom` 1 fits the whole picture.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Camera {
    /// Grid point shown at the middle of the view.
    pub center: [f32; 2],
    pub zoom: f32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RenderMode {
    Voronoi,
    Dots,
}

/// Render-resolution resources (rebuilt when the canvas size changes).
struct View {
    /// On-screen size in pixels.
    vw: u32,
    vh: u32,
    /// Voronoi buffer size: the view plus `MARGIN` on every side.
    bw: u32,
    bh: u32,
    seeds: [wgpu::Buffer; 2],
    /// `[particle buffer][direction]`; direction 0 reads seeds[0] → writes seeds[1].
    jfa_groups: [wgpu::BindGroup; 2],
    /// Per seeds buffer.
    draw_groups: [wgpu::BindGroup; 2],
    /// Seeds buffer the last flood pass wrote.
    last: usize,
    /// What the seeds show: scale, offset and `Sim::moves`.
    filled: Option<(f32, [f32; 2], u64)>,
}

/// Steps between looks at whether anything moves: reading back costs about a
/// millisecond.
const PROBE_EVERY: u32 = 16;

/// Finds out from the GPU whether anything still moves, without waiting for
/// it: the answer is a few frames old.
struct Probe {
    /// Set by a step with motion.
    motion: wgpu::Buffer,
    copy: wgpu::Buffer,
    stage: Stage,
    mapped: Arc<AtomicBool>,
    /// Something was changed since `copy` was taken.
    outdated: bool,
}

#[derive(PartialEq)]
enum Stage {
    Free,
    /// The copy is part of a frame that is on its way.
    Copied,
    Mapping,
}

impl Probe {
    fn new(device: &wgpu::Device) -> Self {
        let motion = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST;
        Self {
            motion: buffer(device, "motion", 4, motion),
            copy: buffer(device, "motion copy", 4, wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ),
            stage: Stage::Free,
            mapped: Arc::default(),
            outdated: false,
        }
    }

    /// Takes a copy after a step, unless one is still on its way.
    fn take(&mut self, encoder: &mut wgpu::CommandEncoder) {
        if self.stage == Stage::Free {
            encoder.copy_buffer_to_buffer(&self.motion, 0, &self.copy, 0, 4);
            self.stage = Stage::Copied;
            self.outdated = false;
        }
    }

    /// Call between frames; true once a step without any motion is known.
    fn at_rest(&mut self) -> bool {
        match self.stage {
            Stage::Free => {}
            Stage::Copied => {
                let mapped = self.mapped.clone();
                self.copy.slice(..).map_async(wgpu::MapMode::Read, move |r| mapped.store(r.is_ok(), Ordering::Release));
                self.stage = Stage::Mapping;
            }
            Stage::Mapping if self.mapped.swap(false, Ordering::Acquire) => {
                let moved = self.copy.slice(..).get_mapped_range().iter().any(|&b| b != 0);
                self.copy.unmap();
                self.stage = Stage::Free;
                return !moved && !self.outdated;
            }
            Stage::Mapping => {}
        }
        false
    }
}

/// One level of the multi-block prefix sum: `len` values and their block sums.
struct ScanLevel {
    len: u32,
    group: wgpu::BindGroup,
}

/// Workgroups to dispatch for `total`, split over two dimensions because one
/// may hold at most 65535.
fn split(total: u32) -> (u32, u32) {
    let x = total.clamp(1, 32768);
    (x, total.div_ceil(x))
}

fn pack_color(c: [u8; 3]) -> u32 {
    u32::from_le_bytes([c[0], c[1], c[2], 255])
}

/// 1×1 stand-in bound when elements are plain colours.
fn empty_texture(device: &wgpu::Device) -> wgpu::TextureView {
    device
        .create_texture(&wgpu::TextureDescriptor {
            label: Some("no atlas"),
            size: wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        })
        .create_view(&Default::default())
}

/// Packs the tiles row by row into one mipmapped texture. Tiles are a power
/// of two in size, so every mip level of a tile stays inside its own square.
fn upload_atlas(device: &wgpu::Device, queue: &wgpu::Queue, set: &TileSet) -> Result<(Atlas, wgpu::TextureView), String> {
    let px = set.px;
    let max = device.limits().max_texture_dimension_2d;
    let tiles: Vec<&Tile> = set.tiles.iter().chain(&set.floor).collect();
    let count = tiles.len() as u32;
    let cols = (max / px).min(count).max(1);
    let rows = count.div_ceil(cols);
    if rows * px > max {
        return Err(format!(
            "{count} pictures of {px} px do not fit one GPU texture ({max} px); pick a smaller tile size"
        ));
    }
    let levels = set.tiles[0].mips.len() as u32;
    let size = [cols * px, rows * px];
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("tile atlas"),
        size: wgpu::Extent3d {
            width: size[0],
            height: size[1],
            depth_or_array_layers: 1,
        },
        mip_level_count: levels,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    for level in 0..levels {
        let lp = (px >> level) as usize;
        let row_bytes = cols as usize * lp * 4;
        let mut strip = vec![0u8; row_bytes * lp];
        for r in 0..rows {
            strip.fill(0);
            for c in 0..cols {
                let Some(tile) = tiles.get((r * cols + c) as usize) else { break };
                let src = &tile.mips[level as usize];
                for y in 0..lp {
                    let at = y * row_bytes + c as usize * lp * 4;
                    strip[at..at + lp * 4].copy_from_slice(&src[y * lp * 4..(y + 1) * lp * 4]);
                }
            }
            queue.write_texture(
                wgpu::ImageCopyTexture {
                    texture: &texture,
                    mip_level: level,
                    origin: wgpu::Origin3d {
                        x: 0,
                        y: r * lp as u32,
                        z: 0,
                    },
                    aspect: wgpu::TextureAspect::All,
                },
                &strip,
                wgpu::ImageDataLayout {
                    offset: 0,
                    bytes_per_row: Some(row_bytes as u32),
                    rows_per_image: Some(lp as u32),
                },
                wgpu::Extent3d {
                    width: cols * lp as u32,
                    height: lp as u32,
                    depth_or_array_layers: 1,
                },
            );
        }
    }
    let atlas = Atlas {
        cols,
        tile_px: px,
        size,
        levels,
        floor: set.floor.as_ref().map(|_| count - 1),
    };
    Ok((atlas, texture.create_view(&Default::default())))
}

/// GPU particle system: physics, Voronoi fill and drawing.
pub struct Sim {
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    grid_w: u32,
    grid_h: u32,
    n: u32,
    frame: u32,
    age: f32,
    pending_scatter: bool,
    probe: Probe,
    /// Everyone is in place, so steps change nothing.
    still: bool,
    /// Counts what moved particles, to know when a view is out of date.
    moves: u64,
    /// Of the last step.
    physics: Physics,

    /// Sorted by grid cell after every step.
    particles: wgpu::Buffer,
    colors: wgpu::Buffer,
    /// What `colors` holds.
    packed: Vec<u32>,
    ids: wgpu::Buffer,
    /// Per element where it should face in its slot, then where each faces
    /// now; only for elements that turn.
    headings: wgpu::Buffer,
    cell_start: wgpu::Buffer,
    sim_uniform: wgpu::Buffer,
    sim_group: wgpu::BindGroup,
    scatter: wgpu::ComputePipeline,
    count: wgpu::ComputePipeline,
    reorder: wgpu::ComputePipeline,
    integrate: wgpu::ComputePipeline,
    /// Prefix sum of the cell counts, finest level first.
    scan_levels: Vec<ScanLevel>,
    scan_block: wgpu::ComputePipeline,
    add_offsets: wgpu::ComputePipeline,

    jfa_layout: wgpu::BindGroupLayout,
    jfa_uniform: wgpu::Buffer,
    rec_jfa_uniform: wgpu::Buffer,
    splat: wgpu::ComputePipeline,
    flood: wgpu::ComputePipeline,

    draw_layout: wgpu::BindGroupLayout,
    draw_uniform: wgpu::Buffer,
    rec_draw_uniform: wgpu::Buffer,
    atlas: Option<Atlas>,
    atlas_view: wgpu::TextureView,
    atlas_sampler: wgpu::Sampler,
    draw_surface: wgpu::RenderPipeline,
    draw_rgba: wgpu::RenderPipeline,

    view: Option<View>,
    rec_view: Option<View>,
    camera: Camera,
}

fn storage(binding: u32, read_only: bool, vis: wgpu::ShaderStages) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: vis,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn uniform(
    binding: u32,
    dynamic: bool,
    size: u64,
    vis: wgpu::ShaderStages,
) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: vis,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: dynamic,
            min_binding_size: wgpu::BufferSize::new(size),
        },
        count: None,
    }
}

fn entry(binding: u32, buffer: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry {
        binding,
        resource: buffer.as_entire_binding(),
    }
}

fn compute(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    module: &wgpu::ShaderModule,
    entry_point: &str,
) -> wgpu::ComputePipeline {
    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(entry_point),
        layout: Some(layout),
        module,
        entry_point: Some(entry_point),
        compilation_options: Default::default(),
        cache: None,
    })
}

impl Sim {
    /// Element `i` starts in slot `i`.
    pub fn new(
        device: Arc<wgpu::Device>,
        queue: Arc<wgpu::Queue>,
        surface_format: wgpu::TextureFormat,
        grid_w: u32,
        grid_h: u32,
        looks: Looks,
    ) -> Result<Self, String> {
        let n = grid_w * grid_h;
        let cs = wgpu::ShaderStages::COMPUTE;
        let usage_rw = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST;

        let init: Vec<Particle> = (0..n)
            .map(|i| Particle {
                pos: [(i % grid_w) as f32 + 0.5, (i / grid_w) as f32 + 0.5],
                vel: 0,
                id: i,
            })
            .collect();
        let particles = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("particles"),
            contents: bytemuck::cast_slice(&init),
            usage: usage_rw | wgpu::BufferUsages::COPY_SRC,
        });
        let sorted = buffer(&device, "sorted particles", std::mem::size_of_val(init.as_slice()) as u64, wgpu::BufferUsages::STORAGE);
        // Per element: packed sRGB colour, or the tile's atlas index.
        let (packed, atlas, atlas_view): (Vec<u32>, _, _) = match looks {
            Looks::Colors(colors) => (
                colors.iter().map(|&c| pack_color(c)).collect(),
                None,
                empty_texture(&device),
            ),
            Looks::Tiles(set) => {
                let (atlas, view) = upload_atlas(&device, &queue, set)?;
                (set.tile_of.clone(), Some(atlas), view)
            }
        };
        assert_eq!(packed.len(), n as usize);
        let colors = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("colors"),
            contents: bytemuck::cast_slice(&packed),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });
        let atlas_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("atlas sampler"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let identity: Vec<u32> = (0..n).collect();
        let ids = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("ids"),
            contents: bytemuck::cast_slice(&identity),
            usage: usage_rw,
        });
        let turning = atlas.is_some_and(|a| a.floor.is_some());
        let headings = buffer(&device, "headings", if turning { n as u64 * 8 } else { 4 }, usage_rw);
        let targets = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("targets"),
            contents: bytemuck::cast_slice(&identity),
            usage: usage_rw,
        });
        let cell_start = buffer(&device, "cell start", (n as u64 + 1) * 4, usage_rw | wgpu::BufferUsages::COPY_SRC);
        let rank = buffer(&device, "rank", n as u64 * 4, wgpu::BufferUsages::STORAGE);
        let sim_uniform = buffer(&device, "sim uniform", std::mem::size_of::<SimUniform>() as u64, wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST);

        let sim_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("sim layout"),
            entries: &[
                uniform(0, false, std::mem::size_of::<SimUniform>() as u64, cs),
                storage(1, false, cs),
                storage(2, false, cs),
                storage(3, false, cs),
                storage(4, true, cs),
                storage(5, false, cs),
                storage(6, false, cs),
                storage(7, false, cs),
                storage(8, false, cs),
            ],
        });
        let probe = Probe::new(&device);
        let sim_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("sim group"),
            layout: &sim_layout,
            entries: &[
                entry(0, &sim_uniform),
                entry(1, &particles),
                entry(2, &sorted),
                entry(3, &targets),
                entry(4, &ids),
                entry(5, &cell_start),
                entry(6, &rank),
                entry(7, &headings),
                entry(8, &probe.motion),
            ],
        });
        let sim_module = device.create_shader_module(wgpu::include_wgsl!("shaders/sim.wgsl"));
        let sim_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("sim pipeline layout"),
            bind_group_layouts: &[&sim_layout],
            push_constant_ranges: &[],
        });

        let scan_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("scan layout"),
            entries: &[uniform(0, false, 16, cs), storage(1, false, cs), storage(2, false, cs)],
        });
        // Level k scans `lens[k]` values; its block sums are level k + 1's input.
        let mut lens = vec![n + 1];
        while *lens.last().unwrap() > SCAN_BLOCK {
            lens.push(lens.last().unwrap().div_ceil(SCAN_BLOCK));
        }
        let sums: Vec<wgpu::Buffer> = lens
            .iter()
            .map(|len| {
                buffer(&device, "scan sums", len.div_ceil(SCAN_BLOCK) as u64 * 4, wgpu::BufferUsages::STORAGE)
            })
            .collect();
        let scan_levels = lens
            .iter()
            .enumerate()
            .map(|(k, &len)| {
                let params = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("scan params"),
                    contents: bytemuck::cast_slice(&[len, 0, 0, 0]),
                    usage: wgpu::BufferUsages::UNIFORM,
                });
                let data = if k == 0 { &cell_start } else { &sums[k - 1] };
                let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("scan group"),
                    layout: &scan_layout,
                    entries: &[entry(0, &params), entry(1, data), entry(2, &sums[k])],
                });
                ScanLevel { len, group }
            })
            .collect();
        let scan_module = device.create_shader_module(wgpu::include_wgsl!("shaders/scan.wgsl"));
        let scan_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("scan pipeline layout"),
            bind_group_layouts: &[&scan_layout],
            push_constant_ranges: &[],
        });

        let jfa_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("jfa layout"),
            entries: &[
                uniform(0, true, std::mem::size_of::<JfaUniform>() as u64, cs),
                storage(1, true, cs),
                storage(2, true, cs),
                storage(3, false, cs),
            ],
        });
        let jfa_uniform = buffer(&device, "jfa uniform", UNIFORM_STRIDE * MAX_JFA_PASSES, wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST);
        let rec_jfa_uniform = buffer(&device, "rec jfa uniform", UNIFORM_STRIDE * MAX_JFA_PASSES, wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST);
        let jfa_module = device.create_shader_module(wgpu::include_wgsl!("shaders/jfa.wgsl"));
        let jfa_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("jfa pipeline layout"),
            bind_group_layouts: &[&jfa_layout],
            push_constant_ranges: &[],
        });

        let fs = wgpu::ShaderStages::FRAGMENT;
        let draw_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("draw layout"),
            entries: &[
                uniform(0, false, std::mem::size_of::<DrawUniform>() as u64, fs),
                storage(1, true, fs),
                storage(2, true, fs),
                storage(3, true, fs),
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: fs,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: fs,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                storage(6, true, fs),
            ],
        });
        let draw_uniform = buffer(&device, "draw uniform", std::mem::size_of::<DrawUniform>() as u64, wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST);
        let rec_draw_uniform = buffer(&device, "rec draw uniform", std::mem::size_of::<DrawUniform>() as u64, wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST);
        let draw_module = device.create_shader_module(wgpu::include_wgsl!("shaders/draw.wgsl"));
        let draw_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("draw pipeline layout"),
            bind_group_layouts: &[&draw_layout],
            push_constant_ranges: &[],
        });
        let draw_pipeline = |format: wgpu::TextureFormat| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("draw"),
                layout: Some(&draw_pl),
                vertex: wgpu::VertexState {
                    module: &draw_module,
                    entry_point: Some("vs"),
                    buffers: &[],
                    compilation_options: Default::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &draw_module,
                    entry_point: Some("fs"),
                    targets: &[Some(format.into())],
                    compilation_options: Default::default(),
                }),
                primitive: Default::default(),
                depth_stencil: None,
                multisample: Default::default(),
                multiview: None,
                cache: None,
            })
        };

        Ok(Self {
            scatter: compute(&device, &sim_pl, &sim_module, "scatter"),
            count: compute(&device, &sim_pl, &sim_module, "count"),
            reorder: compute(&device, &sim_pl, &sim_module, "reorder"),
            integrate: compute(&device, &sim_pl, &sim_module, "integrate"),
            scan_block: compute(&device, &scan_pl, &scan_module, "scan_block"),
            add_offsets: compute(&device, &scan_pl, &scan_module, "add_offsets"),
            scan_levels,
            splat: compute(&device, &jfa_pl, &jfa_module, "splat"),
            flood: compute(&device, &jfa_pl, &jfa_module, "flood"),
            draw_surface: draw_pipeline(surface_format),
            draw_rgba: draw_pipeline(wgpu::TextureFormat::Rgba8Unorm),
            device,
            queue,
            grid_w,
            grid_h,
            n,
            frame: 0,
            age: 0.0,
            pending_scatter: false,
            probe,
            still: false,
            moves: 0,
            physics: Physics::default(),
            particles,
            colors,
            packed,
            ids,
            headings,
            cell_start,
            sim_uniform,
            sim_group,
            jfa_layout,
            jfa_uniform,
            rec_jfa_uniform,
            draw_layout,
            draw_uniform,
            rec_draw_uniform,
            atlas,
            atlas_view,
            atlas_sampler,
            view: None,
            rec_view: None,
            camera: Camera {
                center: [grid_w as f32 / 2.0, grid_h as f32 / 2.0],
                zoom: 1.0,
            },
        })
    }

    /// Workgroups covering one invocation per particle.
    fn groups(&self) -> (u32, u32) {
        split(self.n.div_ceil(WORKGROUP))
    }

    /// New `slot -> element` entries from slot `first` on; applied at the
    /// start of the next `step`.
    pub fn upload_ids(&mut self, first: usize, ids: &[u32]) {
        assert!(first + ids.len() <= self.n as usize);
        self.queue
            .write_buffer(&self.ids, first as u64 * 4, bytemuck::cast_slice(ids));
        self.pending_scatter = true;
        self.wake();
    }

    /// Steps count again after a change to where elements belong.
    fn wake(&mut self) {
        self.still = false;
        self.probe.outdated = true;
    }

    /// Every element is in its slot and nothing changes until there is
    /// something new to build.
    pub fn is_still(&self) -> bool {
        self.still
    }

    /// Gives elements new `(element, sRGB)` colours; for plain-colour
    /// elements only. Returns the entries that changed something.
    pub fn recolour(&mut self, colors: impl IntoIterator<Item = (u32, [u8; 3])>) -> Vec<(u32, [u8; 3])> {
        const CHUNK: usize = 4096;
        assert!(self.atlas.is_none(), "tiles have no colour of their own");
        let mut changed = Vec::new();
        let mut dirty = vec![false; self.packed.len().div_ceil(CHUNK)];
        for (id, c) in colors {
            let new = pack_color(c);
            let old = &mut self.packed[id as usize];
            if *old != new {
                *old = new;
                changed.push((id, c));
                dirty[id as usize / CHUNK] = true;
            }
        }
        for c in (0..dirty.len()).filter(|&c| dirty[c]) {
            let range = c * CHUNK..((c + 1) * CHUNK).min(self.packed.len());
            self.queue
                .write_buffer(&self.colors, range.start as u64 * 4, bytemuck::cast_slice(&self.packed[range]));
        }
        changed
    }

    /// Which way each element should face once it is in its slot, in radians
    /// clockwise from up.
    pub fn face(&mut self, headings: &[f32]) {
        self.write_headings(0, headings);
    }

    /// Turns every element at once.
    pub fn turn(&mut self, headings: &[f32]) {
        self.write_headings(self.n as u64, headings);
    }

    fn write_headings(&mut self, first: u64, headings: &[f32]) {
        self.wake();
        assert_eq!(headings.len(), self.n as usize);
        self.queue
            .write_buffer(&self.headings, first * 4, bytemuck::cast_slice(headings));
    }

    fn turning(&self) -> bool {
        self.atlas.is_some_and(|a| a.floor.is_some())
    }

    /// Restarts the melt timer so the magnet ramps up from zero again.
    pub fn reset_age(&mut self) {
        self.age = 0.0;
    }

    /// Places every element `e` at slot `slot_of_elem[e]` with zero velocity
    /// and resets the melt timer, ready for a clean morph playback.
    pub fn reset_positions(&mut self, slot_of_elem: &[u32]) {
        assert_eq!(slot_of_elem.len(), self.n as usize);
        let w = self.grid_w;
        let reset: Vec<Particle> = slot_of_elem
            .iter()
            .enumerate()
            .map(|(id, &slot)| Particle {
                pos: [(slot % w) as f32 + 0.5, (slot / w) as f32 + 0.5],
                vel: 0,
                id: id as u32,
            })
            .collect();
        self.queue
            .write_buffer(&self.particles, 0, bytemuck::cast_slice(&reset));
        self.age = 0.0;
        self.moves += 1;
        self.wake();
    }

    /// Resets particles AND target slots to identity (`element i in slot i`),
    /// ready to start a brand-new solve from picture A.
    pub fn reset_to_identity(&mut self) {
        let identity: Vec<u32> = (0..self.n).collect();
        self.reset_positions(&identity);
        self.upload_ids(0, &identity);
    }

    pub fn step(&mut self, encoder: &mut wgpu::CommandEncoder, physics: &Physics, dt: f32) {
        let long_side = self.grid_w.max(self.grid_h) as f32;
        self.frame = self.frame.wrapping_add(1);
        if dt > 0.0 {
            self.age += dt;
        }
        if *physics != self.physics {
            self.physics = *physics;
            self.wake();
        }
        self.still |= self.probe.at_rest();
        if self.still {
            return;
        }
        let u = SimUniform {
            grid_w: self.grid_w,
            grid_h: self.grid_h,
            n: self.n,
            frame: self.frame,
            dt,
            attraction: physics.attraction,
            viscosity: physics.viscosity,
            repulsion: physics.repulsion,
            radius: physics.radius.clamp(0.05, 1.0),
            alignment: physics.alignment,
            max_speed: physics.max_speed * long_side,
            wall: physics.wall,
            jitter: physics.jitter,
            magnet_mode: match physics.magnet {
                MagnetMode::Melt => 0,
                MagnetMode::Linear => 1,
            },
            age: self.age,
            ramp: physics.ramp.max(0.001),
            sidestep: physics.sidestep,
            turning: self.turning() as u32,
            _pad: [0.0; 2],
        };
        self.queue
            .write_buffer(&self.sim_uniform, 0, bytemuck::bytes_of(&u));

        let (gx, gy) = self.groups();
        if self.pending_scatter {
            self.pending_scatter = false;
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.scatter);
            pass.set_bind_group(0, &self.sim_group, &[]);
            pass.dispatch_workgroups(gx, gy, 1);
        }
        if dt <= 0.0 {
            return;
        }
        self.moves += 1;
        encoder.clear_buffer(&self.cell_start, 0, None);
        if self.frame.is_multiple_of(PROBE_EVERY) {
            encoder.clear_buffer(&self.probe.motion, 0, None);
        }
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_bind_group(0, &self.sim_group, &[]);
        pass.set_pipeline(&self.count);
        pass.dispatch_workgroups(gx, gy, 1);

        pass.set_pipeline(&self.scan_block);
        for level in &self.scan_levels {
            let (x, y) = split(level.len.div_ceil(SCAN_BLOCK));
            pass.set_bind_group(0, &level.group, &[]);
            pass.dispatch_workgroups(x, y, 1);
        }
        pass.set_pipeline(&self.add_offsets);
        for level in self.scan_levels.iter().rev().skip(1) {
            let (x, y) = split(level.len.div_ceil(WORKGROUP));
            pass.set_bind_group(0, &level.group, &[]);
            pass.dispatch_workgroups(x, y, 1);
        }

        pass.set_bind_group(0, &self.sim_group, &[]);
        for pipeline in [&self.reorder, &self.integrate] {
            pass.set_pipeline(pipeline);
            pass.dispatch_workgroups(gx, gy, 1);
        }
        drop(pass);
        if self.frame.is_multiple_of(PROBE_EVERY) {
            self.probe.take(encoder);
        }
    }

    /// Where every element is now, in slots.
    pub fn positions(&self) -> Vec<[f32; 2]> {
        let bytes = self.read_back(&self.particles, self.n as u64 * std::mem::size_of::<Particle>() as u64);
        let mut out = vec![[0.0; 2]; self.n as usize];
        for p in bytemuck::cast_slice::<u8, Particle>(&bytes) {
            out[p.id as usize] = p.pos;
        }
        out
    }

    fn read_back(&self, from: &wgpu::Buffer, size: u64) -> Vec<u8> {
        let readback = buffer(&self.device, "readback", size, wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ);
        let mut encoder = self.device.create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(from, 0, &readback, 0, size);
        self.queue.submit(Some(encoder.finish()));
        let slice = readback.slice(..);
        slice.map_async(wgpu::MapMode::Read, |_| {});
        self.device.poll(wgpu::Maintain::Wait);
        let data = slice.get_mapped_range().to_vec();
        data
    }

    /// One `step` on its own, outside a frame.
    pub fn advance(&mut self, physics: &Physics, dt: f32) {
        let mut encoder = self.device.create_command_encoder(&Default::default());
        self.step(&mut encoder, physics, dt);
        self.queue.submit(Some(encoder.finish()));
    }

    pub fn reset_camera(&mut self) {
        self.camera = Camera {
            center: [self.grid_w as f32 / 2.0, self.grid_h as f32 / 2.0],
            zoom: 1.0,
        };
    }

    /// Screen pixels per grid cell at the current zoom.
    pub fn pixels_per_cell(&self) -> f32 {
        let Some(v) = &self.view else { return 1.0 };
        let fit = (v.vw as f32 / self.grid_w as f32).min(v.vh as f32 / self.grid_h as f32);
        fit * self.camera.zoom
    }

    /// Grid point under `at` (pixels from the view's top-left corner).
    pub fn grid_at(&self, at: [f32; 2]) -> [f32; 2] {
        let Some(v) = &self.view else { return [0.0; 2] };
        let s = self.pixels_per_cell();
        [
            self.camera.center[0] + (at[0] - v.vw as f32 / 2.0) / s,
            self.camera.center[1] + (at[1] - v.vh as f32 / 2.0) / s,
        ]
    }

    /// Zooms by `factor`, keeping the grid point under `at` (pixels from the
    /// view's top-left corner) in place.
    pub fn zoom_at(&mut self, at: [f32; 2], factor: f32) {
        let Some(v) = &self.view else { return };
        let fit = self.pixels_per_cell() / self.camera.zoom;
        let rel = [at[0] - v.vw as f32 / 2.0, at[1] - v.vh as f32 / 2.0];
        let before = self.pixels_per_cell();
        let point = [self.camera.center[0] + rel[0] / before, self.camera.center[1] + rel[1] / before];
        self.camera.zoom = (self.camera.zoom * factor).clamp(1.0, (MAX_CELL_PX / fit).max(1.0));
        let after = self.pixels_per_cell();
        self.camera.center = [point[0] - rel[0] / after, point[1] - rel[1] / after];
        self.clamp_center();
    }

    /// Moves the picture by `delta` screen pixels.
    pub fn pan(&mut self, delta: [f32; 2]) {
        let s = self.pixels_per_cell();
        self.camera.center[0] -= delta[0] / s;
        self.camera.center[1] -= delta[1] / s;
        self.clamp_center();
    }

    fn clamp_center(&mut self) {
        self.camera.center[0] = self.camera.center[0].clamp(0.0, self.grid_w as f32);
        self.camera.center[1] = self.camera.center[1].clamp(0.0, self.grid_h as f32);
    }

    /// `(scale, offset)` mapping grid positions to Voronoi-buffer pixels.
    fn transform(&self, v: &View) -> (f32, [f32; 2]) {
        let scale = self.pixels_per_cell();
        let m = MARGIN as f32;
        let off = [
            v.vw as f32 / 2.0 + m - self.camera.center[0] * scale,
            v.vh as f32 / 2.0 + m - self.camera.center[1] * scale,
        ];
        (scale, off)
    }

    fn make_view(
        &self,
        vw: u32,
        vh: u32,
        jfa_uniform: &wgpu::Buffer,
        draw_uniform: &wgpu::Buffer,
    ) -> View {
        let (bw, bh) = (vw + 2 * MARGIN, vh + 2 * MARGIN);
        let device = &self.device;
        let seeds = [0, 1].map(|_| {
            let usage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST;
            buffer(device, "seeds", bw as u64 * bh as u64 * SEED_BYTES, usage)
        });
        let jfa_group = |dir: usize| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("jfa group"),
                layout: &self.jfa_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer: jfa_uniform,
                            offset: 0,
                            size: wgpu::BufferSize::new(std::mem::size_of::<JfaUniform>() as u64),
                        }),
                    },
                    entry(1, &self.particles),
                    entry(2, &seeds[dir]),
                    entry(3, &seeds[1 - dir]),
                ],
            })
        };
        let jfa_groups = [jfa_group(0), jfa_group(1)];
        let draw_group = |k: usize| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("draw group"),
                layout: &self.draw_layout,
                entries: &[
                    entry(0, draw_uniform),
                    entry(1, &seeds[k]),
                    entry(2, &self.colors),
                    entry(3, &self.particles),
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: wgpu::BindingResource::TextureView(&self.atlas_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: wgpu::BindingResource::Sampler(&self.atlas_sampler),
                    },
                    entry(6, &self.headings),
                ],
            })
        };
        let draw_groups = [draw_group(0), draw_group(1)];
        View {
            vw,
            vh,
            bw,
            bh,
            seeds,
            jfa_groups,
            draw_groups,
            last: 0,
            filled: None,
        }
    }

    /// Resizes the on-screen view to `vw × vh` pixels.
    pub fn ensure_view(&mut self, vw: u32, vh: u32) {
        let (vw, vh) = (vw.clamp(1, 8192), vh.clamp(1, 8192));
        if self.view.as_ref().is_some_and(|v| v.vw == vw && v.vh == vh) {
            return;
        }
        self.view = Some(self.make_view(vw, vh, &self.jfa_uniform, &self.draw_uniform));
    }

    /// Nearest-particle map of the visible area (jump flooding).
    pub fn voronoi(&mut self, encoder: &mut wgpu::CommandEncoder) {
        let Some(v) = &self.view else { return };
        let (scale, off) = self.transform(v);
        let Some(mut v) = self.view.take() else { return };
        self.run_jfa(&mut v, &self.jfa_uniform, encoder, scale, off);
        self.view = Some(v);
    }

    fn run_jfa(
        &self,
        v: &mut View,
        jfa_uniform: &wgpu::Buffer,
        encoder: &mut wgpu::CommandEncoder,
        scale: f32,
        off: [f32; 2],
    ) {
        let shows = Some((scale, off, self.moves));
        if v.filled == shows {
            return;
        }
        v.filled = shows;
        // Entry 0 is the splat, then halving steps and one extra step-1 pass
        // that fixes most of JFA's leftover errors.
        let reach = ((JFA_REACH_CELLS * scale).ceil() as u32).max(1).next_power_of_two();
        let mut step = reach.min(v.bw.max(v.bh).next_power_of_two() / 2).max(1);
        let mut steps = vec![0i32];
        while step >= 1 {
            steps.push(step as i32);
            step /= 2;
        }
        steps.push(1);
        let passes = steps.len() as u32 - 1;
        let mut data = vec![0u8; (UNIFORM_STRIDE * MAX_JFA_PASSES) as usize];
        for (k, &step) in steps.iter().enumerate() {
            let u = JfaUniform {
                off,
                bw: v.bw,
                bh: v.bh,
                step,
                n: self.n,
                scale,
                _pad: 0.0,
            };
            let at = k * UNIFORM_STRIDE as usize;
            data[at..at + std::mem::size_of::<JfaUniform>()].copy_from_slice(bytemuck::bytes_of(&u));
        }
        self.queue.write_buffer(jfa_uniform, 0, &data);

        encoder.clear_buffer(&v.seeds[0], 0, None);
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.splat);
            pass.set_bind_group(0, &v.jfa_groups[1], &[0]);
            pass.dispatch_workgroups(self.groups().0, self.groups().1, 1);
        }
        for k in 0..passes {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.flood);
            let offset = ((k + 1) as u64 * UNIFORM_STRIDE) as u32;
            pass.set_bind_group(0, &v.jfa_groups[(k % 2) as usize], &[offset]);
            pass.dispatch_workgroups(v.bw.div_ceil(16), v.bh.div_ceil(16), 1);
        }
        // Splat writes seeds[0] and every pass flips.
        v.last = (passes % 2) as usize;
    }

    /// `origin`: top-left of the on-screen view in framebuffer pixels.
    pub fn set_draw(&self, origin: [f32; 2], mode: RenderMode) {
        let Some(v) = &self.view else { return };
        let (scale, off) = self.transform(v);
        self.write_draw_uniform(&self.draw_uniform, v, origin, scale, off, mode);
    }

    fn write_draw_uniform(
        &self,
        buf: &wgpu::Buffer,
        v: &View,
        origin: [f32; 2],
        scale: f32,
        off: [f32; 2],
        mode: RenderMode,
    ) {
        let u = DrawUniform {
            origin,
            off,
            grid: [self.grid_w as f32, self.grid_h as f32],
            bw: v.bw,
            bh: v.bh,
            mode: match mode {
                RenderMode::Voronoi => 0,
                RenderMode::Dots => 1,
            },
            scale,
            dot_radius: 0.45,
            margin: MARGIN as f32,
            atlas_size: self.atlas.map_or([1.0; 2], |a| a.size.map(|v| v as f32)),
            tile_px: self.atlas.map_or(1.0, |a| a.tile_px as f32),
            atlas_cols: self.atlas.map_or(1, |a| a.cols),
            tiles: self.atlas.is_some() as u32 + self.turning() as u32,
            max_lod: self.atlas.map_or(0.0, |a| (a.levels - 1) as f32),
            floor: self.atlas.and_then(|a| a.floor).unwrap_or(0),
            _pad: 0.0,
        };
        self.queue.write_buffer(buf, 0, bytemuck::bytes_of(&u));
    }

    /// Even-sided pixel dimensions for real-time video recording of this picture:
    /// scales small grids up to ~1024 px and caps large ones at 1280 px on the
    /// long side so live 60 FPS encoding stays smooth.
    pub fn video_size(&self) -> (u32, u32) {
        const MAX_VIDEO_SIDE: f64 = 1280.0;
        let (gw, gh) = (self.grid_w as f64, self.grid_h as f64);
        let long = self.grid_w.max(self.grid_h);
        let desired_scale = match self.atlas {
            Some(a) => (a.tile_px as f64).min(MAX_VIDEO_SIDE / long as f64),
            None => {
                if long <= 1024 {
                    (1024 / long).max(1) as f64
                } else {
                    MAX_VIDEO_SIDE / long as f64
                }
            }
        };
        let rw = (((gw * desired_scale).round() as u32) & !1).max(2);
        let rh = (((gh * desired_scale).round() as u32) & !1).max(2);
        (rw, rh)
    }

    /// Renders the full generated picture (independent of on-screen camera
    /// zoom/pan and window size) into `target` (`Rgba8Unorm`) inside `encoder`,
    /// using dedicated uniform buffers so it coexists with the screen pass.
    pub fn render_picture_to(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        target: &wgpu::TextureView,
        size: (u32, u32),
        mode: RenderMode,
    ) {
        let (vw, vh) = (size.0.clamp(1, 8192), size.1.clamp(1, 8192));
        if !self.rec_view.as_ref().is_some_and(|v| v.vw == vw && v.vh == vh) {
            self.rec_view = Some(self.make_view(vw, vh, &self.rec_jfa_uniform, &self.rec_draw_uniform));
        }
        let mut v = self.rec_view.take().unwrap();
        let sx = vw as f32 / self.grid_w as f32;
        let sy = vh as f32 / self.grid_h as f32;
        // Same aspect ratio (within even-rounding tolerance): cover to avoid
        // 1px border slivers. Different aspect (picture changed mid-recording):
        // contain so nothing is cropped.
        let short = self.grid_w.min(self.grid_h) as f32;
        let scale = if (sx - sy).abs() / sx.max(sy) < 0.015 || (sx - sy).abs() * short < 2.0 {
            sx.max(sy)
        } else {
            sx.min(sy)
        };
        let m = MARGIN as f32;
        let off = [
            vw as f32 / 2.0 + m - (self.grid_w as f32 / 2.0) * scale,
            vh as f32 / 2.0 + m - (self.grid_h as f32 / 2.0) * scale,
        ];
        self.run_jfa(&mut v, &self.rec_jfa_uniform, encoder, scale, off);
        self.write_draw_uniform(&self.rec_draw_uniform, &v, [0.0, 0.0], scale, off, mode);
        self.paint(encoder, &v, target);
        self.rec_view = Some(v);
    }

    /// Draws a view into a texture of its size.
    fn paint(&self, encoder: &mut wgpu::CommandEncoder, v: &View, target: &wgpu::TextureView) {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("picture pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: target,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
        });
        pass.set_pipeline(&self.draw_rgba);
        pass.set_bind_group(0, &v.draw_groups[v.last], &[]);
        pass.draw(0..3, 0..1);
    }

    /// Drops the offscreen recording buffers once recording has stopped.
    pub fn clear_record_view(&mut self) {
        self.rec_view = None;
    }

    /// Draws into a pass whose viewport was set to the view rectangle.
    pub fn draw(&self, pass: &mut wgpu::RenderPass<'_>) {
        let Some(v) = &self.view else { return };
        pass.set_pipeline(&self.draw_surface);
        pass.set_bind_group(0, &v.draw_groups[v.last], &[]);
        pass.draw(0..3, 0..1);
    }

    /// Renders the current on-screen view off-screen and reads it back.
    pub fn capture(&self, mode: RenderMode) -> Option<image::RgbaImage> {
        let v = self.view.as_ref()?;
        self.set_draw([0.0, 0.0], mode);
        let texture = self.canvas(v.vw, v.vh);
        let mut encoder = self.device.create_command_encoder(&Default::default());
        self.paint(&mut encoder, v, &texture.create_view(&Default::default()));
        self.read_picture(encoder, &texture)
    }

    /// Renders the full generated picture (`[0, grid_w] × [0, grid_h]`) without
    /// camera zoom/pan or letterboxing, at the picture's own aspect ratio.
    pub fn export_picture(&mut self, mode: RenderMode) -> Option<image::RgbaImage> {
        let size = self.export_size();
        let texture = self.canvas(size.0, size.1);
        let mut encoder = self.device.create_command_encoder(&Default::default());
        // A recording that is going on keeps its own view.
        let recording = self.rec_view.take();
        self.render_picture_to(&mut encoder, &texture.create_view(&Default::default()), size, mode);
        self.rec_view = recording;
        self.read_picture(encoder, &texture)
    }

    fn canvas(&self, width: u32, height: u32) -> wgpu::Texture {
        self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("canvas"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        })
    }

    /// Submits `encoder` and waits for what it painted on `texture`.
    fn read_picture(&self, mut encoder: wgpu::CommandEncoder, texture: &wgpu::Texture) -> Option<image::RgbaImage> {
        let (w, h) = (texture.width(), texture.height());
        let readback = gpu::texture_readback(&self.device, w, h);
        gpu::copy_texture(&mut encoder, texture, &readback);
        self.queue.submit(Some(encoder.finish()));
        readback.slice(..).map_async(wgpu::MapMode::Read, |_| {});
        self.device.poll(wgpu::Maintain::Wait);
        image::RgbaImage::from_raw(w, h, gpu::read_pixels(&readback, w))
    }

    /// Output pixel size for `export_picture`: native tile resolution for tile
    /// mosaics, or an exact integer multiple of the grid for pixels (at least
    /// ~1024 px on the long side so Voronoi shapes and dots stay sharp),
    /// clamped to GPU texture and JFA buffer limits.
    fn export_size(&self) -> (u32, u32) {
        let (gw, gh) = (self.grid_w as f64, self.grid_h as f64);
        let long = self.grid_w.max(self.grid_h);
        let desired_scale = match self.atlas {
            Some(a) => a.tile_px as f64,
            None => (1024 / long).max(1) as f64,
        };
        let limits = self.device.limits();
        // JFA packs coordinates in quarter-pixel 16-bit fixed point (max 16383).
        let max_dim = limits
            .max_texture_dimension_2d
            .min(8192)
            .min(16383 - 2 * MARGIN) as f64;
        let max_by_dim = max_dim / long as f64;
        let max_bytes = (limits.max_storage_buffer_binding_size as u64)
            .min(limits.max_buffer_size) as f64;
        // Solve `(gw*s + 2M)*(gh*s + 2M)*SEED_BYTES <= max_bytes` conservatively.
        let m2 = (2 * MARGIN) as f64;
        let area_cap = (max_bytes / SEED_BYTES as f64) * 0.95;
        let mut s = desired_scale.min(max_by_dim);
        if (gw * s + m2) * (gh * s + m2) > area_cap {
            let a = gw * gh;
            let b = m2 * (gw + gh);
            let c = m2 * m2 - area_cap;
            let disc = (b * b - 4.0 * a * c).max(0.0);
            s = s.min(((-b + disc.sqrt()) / (2.0 * a)).max(1.0 / long as f64));
        }
        let rw = ((gw * s).floor() as u32).clamp(1, max_dim as u32);
        let rh = ((gh * s).floor() as u32).clamp(1, max_dim as u32);
        (rw, rh)
    }

}

#[cfg(test)]
mod tests {
    use super::*;

    /// Steps a scrambled grid big enough for a three-level prefix sum and
    /// checks that the per-cell sort keeps every particle exactly once.
    #[test]
    fn sorting_keeps_every_particle_in_cell_order() {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::default());
        let Ok((_, device, queue)) = pollster::block_on(crate::gpu::request_device(&instance, None)) else {
            eprintln!("no GPU, skipped");
            return;
        };
        let (w, h) = (1030u32, 1030u32);
        let n = (w * h) as usize;
        let colors = vec![[0u8; 3]; n];
        let mut sim = Sim::new(
            Arc::new(device),
            Arc::new(queue),
            wgpu::TextureFormat::Rgba8Unorm,
            w,
            h,
            Looks::Colors(&colors),
        )
        .unwrap();
        // Every element heads to a far slot, so particles cross many cells.
        let ids: Vec<u32> = (0..n as u64).map(|s| ((s * 7919 + 13) % n as u64) as u32).collect();
        sim.upload_ids(0, &ids);
        for _ in 0..20 {
            let mut encoder = sim.device.create_command_encoder(&Default::default());
            sim.step(&mut encoder, &Physics::default(), 1.0 / 30.0);
            sim.queue.submit(Some(encoder.finish()));
        }

        let read_particles = |sim: &Sim| -> Vec<Particle> {
            bytemuck::cast_slice(&sim.read_back(&sim.particles, n as u64 * 16)).to_vec()
        };
        let before = read_particles(&sim);
        let moved = before
            .iter()
            .filter(|p| p.pos != [(p.id % w) as f32 + 0.5, (p.id / w) as f32 + 0.5])
            .count();
        assert!(moved > n / 2, "particles did not move");

        // One more sort, with a step too short to move anyone across a cell.
        let mut encoder = sim.device.create_command_encoder(&Default::default());
        sim.step(&mut encoder, &Physics::default(), 1e-9);
        sim.queue.submit(Some(encoder.finish()));
        let after = read_particles(&sim);
        let starts: Vec<u32> = bytemuck::cast_slice(&sim.read_back(&sim.cell_start, (n as u64 + 1) * 4)).to_vec();

        let cell = |pos: [f32; 2]| {
            let cx = pos[0].clamp(0.0, w as f32 - 0.001) as usize;
            let cy = pos[1].clamp(0.0, h as f32 - 0.001) as usize;
            cy * w as usize + cx
        };
        let mut cell_of_elem = vec![usize::MAX; n];
        let mut expected = vec![0u32; n + 1];
        for p in &before {
            cell_of_elem[p.id as usize] = cell(p.pos);
            expected[cell(p.pos) + 1] += 1;
        }
        for c in 0..n {
            expected[c + 1] += expected[c];
        }
        assert!(cell_of_elem.iter().all(|&c| c != usize::MAX), "an element went missing");
        assert_eq!(starts, expected, "cell starts differ from a CPU prefix sum");
        for (i, p) in after.iter().enumerate() {
            let c = cell_of_elem[p.id as usize];
            assert!(
                (expected[c] as usize..expected[c + 1] as usize).contains(&i),
                "element {} at {i} is outside its cell's range",
                p.id
            );
        }
    }

    #[test]
    fn export_picture_ignores_camera_and_letterboxing() {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::default());
        let Ok((_, device, queue)) = pollster::block_on(crate::gpu::request_device(&instance, None)) else {
            eprintln!("no GPU, skipped");
            return;
        };
        // Wide 16:9 picture inside a square viewport, heavily zoomed and panned.
        let (w, h) = (160u32, 90u32);
        let mut colors = vec![[20u8, 220u8, 40u8]; (w * h) as usize];
        // Distinct colours in the four corners so cropping or letterboxing fails loudly.
        colors[0] = [255, 0, 0];
        colors[(w - 1) as usize] = [0, 255, 0];
        colors[((h - 1) * w) as usize] = [0, 0, 255];
        colors[(h * w - 1) as usize] = [255, 255, 0];

        let mut sim = Sim::new(
            Arc::new(device),
            Arc::new(queue),
            wgpu::TextureFormat::Rgba8Unorm,
            w,
            h,
            Looks::Colors(&colors),
        )
        .unwrap();
        sim.ensure_view(400, 400);
        sim.zoom_at([100.0, 100.0], 5.0);
        sim.pan([80.0, -60.0]);
        let saved_cam = sim.camera;

        let img = sim.export_picture(RenderMode::Voronoi).expect("export");
        assert_eq!(sim.camera, saved_cam, "camera must not change");
        assert_eq!(sim.view.as_ref().map(|v| (v.vw, v.vh)), Some((400, 400)));
        // Exact 16:9 aspect ratio (160*6 x 90*6 = 960x540), no letterboxing.
        assert_eq!(img.dimensions(), (960, 540));
        assert_eq!(img.get_pixel(0, 0).0, [255, 0, 0, 255]);
        assert_eq!(img.get_pixel(959, 0).0, [0, 255, 0, 255]);
        assert_eq!(img.get_pixel(0, 539).0, [0, 0, 255, 255]);
        assert_eq!(img.get_pixel(959, 539).0, [255, 255, 0, 255]);
    }

    #[test]
    fn screen_shows_the_picture_and_follows_the_camera() {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::default());
        let Ok((_, device, queue)) = pollster::block_on(crate::gpu::request_device(&instance, None)) else {
            eprintln!("no GPU, skipped");
            return;
        };
        let colors: Vec<[u8; 3]> = (0..16).map(|i| [i * 16, 255 - i * 16, i * 7]).collect();
        let format = wgpu::TextureFormat::Rgba8Unorm;
        let mut sim = Sim::new(Arc::new(device), Arc::new(queue), format, 4, 4, Looks::Colors(&colors)).unwrap();
        sim.ensure_view(200, 200);
        let show = |sim: &mut Sim| {
            let mut encoder = sim.device.create_command_encoder(&Default::default());
            sim.voronoi(&mut encoder);
            sim.queue.submit(Some(encoder.finish()));
            sim.capture(RenderMode::Voronoi).unwrap()
        };
        let centre = |img: &image::RgbaImage, x: u32, y: u32, cell: u32| {
            let p = img.get_pixel(x * cell + cell / 2, y * cell + cell / 2);
            [p[0], p[1], p[2]]
        };
        for _ in 0..2 {
            let whole = show(&mut sim);
            (0..16).for_each(|i| assert_eq!(centre(&whole, i % 4, i / 4, 50), colors[i as usize], "{i}"));
        }
        sim.zoom_at([0.0, 0.0], 2.0);
        let corner = show(&mut sim);
        for (x, y) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
            assert_eq!(centre(&corner, x, y, 100), colors[(y * 4 + x) as usize], "zoomed {x} {y}");
        }
    }

    #[test]
    fn render_picture_to_coexists_with_zoomed_screen_pass() {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::default());
        let Ok((_, device, queue)) = pollster::block_on(crate::gpu::request_device(&instance, None)) else {
            eprintln!("no GPU, skipped");
            return;
        };
        let (device, queue) = (Arc::new(device), Arc::new(queue));
        let (w, h) = (64u32, 36u32);
        let mut colors = vec![[10u8, 10u8, 10u8]; (w * h) as usize];
        colors[0] = [255, 0, 0];
        colors[(w - 1) as usize] = [0, 255, 0];
        colors[((h - 1) * w) as usize] = [0, 0, 255];
        colors[(h * w - 1) as usize] = [255, 255, 0];

        let mut sim = Sim::new(
            device.clone(),
            queue.clone(),
            wgpu::TextureFormat::Rgba8Unorm,
            w,
            h,
            Looks::Colors(&colors),
        )
        .unwrap();
        sim.ensure_view(200, 200);
        sim.zoom_at([50.0, 50.0], 6.0);
        sim.pan([40.0, 40.0]);

        let (rw, rh) = (128u32, 72u32);
        let target = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("test rec"),
            size: wgpu::Extent3d { width: rw, height: rh, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let view = target.create_view(&Default::default());
        let readback = gpu::texture_readback(&device, rw, rh);

        let mut encoder = device.create_command_encoder(&Default::default());
        sim.voronoi(&mut encoder);
        sim.set_draw([0.0, 0.0], RenderMode::Voronoi);
        sim.render_picture_to(&mut encoder, &view, (rw, rh), RenderMode::Voronoi);
        gpu::copy_texture(&mut encoder, &target, &readback);
        queue.submit(Some(encoder.finish()));

        readback.slice(..).map_async(wgpu::MapMode::Read, |_| {});
        device.poll(wgpu::Maintain::Wait);
        let img = image::RgbaImage::from_raw(rw, rh, gpu::read_pixels(&readback, rw)).unwrap();
        let px = |x: u32, y: u32| img.get_pixel(x, y).0;
        assert_eq!(px(0, 0), [255, 0, 0, 255]);
        assert_eq!(px(rw - 1, 0), [0, 255, 0, 255]);
        assert_eq!(px(0, rh - 1), [0, 0, 255, 255]);
        assert_eq!(px(rw - 1, rh - 1), [255, 255, 0, 255]);
    }

    #[test]
    fn crowd_comes_to_rest_and_wakes_up() {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::default());
        let Ok((_, device, queue)) = pollster::block_on(crate::gpu::request_device(&instance, None)) else {
            eprintln!("no GPU, skipped");
            return;
        };
        let (w, h) = (32u32, 20u32);
        let n = w * h;
        let colors = vec![[0u8; 3]; n as usize];
        let format = wgpu::TextureFormat::Rgba8Unorm;
        let mut sim = Sim::new(Arc::new(device), Arc::new(queue), format, w, h, Looks::Colors(&colors)).unwrap();
        let mut physics = Physics::liquid();
        // Steps until it rests; everyone must then be in place.
        let settle = |sim: &mut Sim, physics: &Physics, ids: &[u32]| {
            for _ in 0..3000 {
                sim.advance(physics, 1.0 / 60.0);
                sim.device.poll(wgpu::Maintain::Wait);
                if sim.is_still() {
                    let at = sim.positions();
                    for (slot, &e) in ids.iter().enumerate() {
                        let goal = [(slot as u32 % w) as f32 + 0.5, (slot as u32 / w) as f32 + 0.5];
                        assert!((at[e as usize][0] - goal[0]).hypot(at[e as usize][1] - goal[1]) < 0.01);
                    }
                    return;
                }
            }
            panic!("never came to rest");
        };
        let mirrored: Vec<u32> = (0..n).map(|s| n - 1 - s).collect();
        let identity: Vec<u32> = (0..n).collect();
        sim.upload_ids(0, &mirrored);
        settle(&mut sim, &physics, &mirrored);
        let moves = sim.moves;
        sim.advance(&physics, 1.0 / 60.0);
        assert_eq!(sim.moves, moves, "nothing to do at rest");

        sim.upload_ids(0, &identity);
        assert!(!sim.is_still());
        settle(&mut sim, &physics, &identity);
        sim.reset_positions(&mirrored);
        assert!(!sim.is_still());
        settle(&mut sim, &physics, &identity);
        physics.viscosity += 1.0;
        sim.advance(&physics, 1.0 / 60.0);
        assert!(!sim.is_still(), "new physics may move someone");
    }
}
