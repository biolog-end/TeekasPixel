struct Particle {
    pos: vec2<f32>,
    vel: u32,
    id: u32,
}

struct DrawParams {
    origin: vec2<f32>,
    off: vec2<f32>,
    grid: vec2<f32>,
    bw: u32,
    bh: u32,
    mode: u32,
    scale: f32,
    dot_radius: f32,
    margin: f32,
    atlas_size: vec2<f32>,
    tile_px: f32,
    atlas_cols: u32,
    tiles: u32,
    max_lod: f32,
    _pad: vec2<f32>,
}

@group(0) @binding(0) var<uniform> D: DrawParams;
@group(0) @binding(1) var<storage, read> seeds: array<vec2<u32>>;
// Packed sRGB colour per element, or its tile's index in the atlas.
@group(0) @binding(2) var<storage, read> colors: array<u32>;
@group(0) @binding(3) var<storage, read> particles: array<Particle>;
@group(0) @binding(4) var atlas: texture_2d<f32>;
@group(0) @binding(5) var atlas_sampler: sampler;

const MODE_VORONOI: u32 = 0u;
const BACKGROUND: vec4<f32> = vec4<f32>(0.03, 0.035, 0.05, 1.0);

@vertex
fn vs(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4<f32> {
    let uv = vec2<f32>(f32((vi << 1u) & 2u), f32(vi & 2u));
    return vec4<f32>(uv * 2.0 - 1.0, 0.0, 1.0);
}

@fragment
fn fs(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {
    // Fragment -> Voronoi buffer pixel -> grid position.
    let buf = frag.xy - D.origin + vec2<f32>(D.margin);
    let g = (buf - D.off) / D.scale;
    if (g.x < 0.0 || g.y < 0.0 || g.x > D.grid.x || g.y > D.grid.y) { return BACKGROUND; }
    let px = vec2<u32>(clamp(buf, vec2<f32>(0.0), vec2<f32>(f32(D.bw) - 1.0, f32(D.bh) - 1.0)));
    let s = seeds[px.y * D.bw + px.x].x;
    if (s == 0u) { return BACKGROUND; }
    let me = particles[s - 1u];
    if (D.tiles == 0u) {
        if (D.mode != MODE_VORONOI) {
            let d = me.pos * D.scale + D.off - buf;
            if (length(d) > D.dot_radius * D.scale) { return BACKGROUND; }
        }
        return unpack4x8unorm(colors[me.id]);
    }

    // Tile space of the nearest particle: [0, 1]² is its own square.
    var local = (buf - (me.pos * D.scale + D.off)) / D.scale + vec2<f32>(0.5);
    if (D.mode != MODE_VORONOI && (any(local < vec2<f32>(0.0)) || any(local > vec2<f32>(1.0)))) {
        return BACKGROUND;
    }
    // Explicit LOD: implicit derivatives jump at cell borders.
    let lod = clamp(log2(D.tile_px / D.scale), 0.0, D.max_lod);
    // Half a texel of the coarsest level sampled, so filtering never reads
    // the neighbouring tile.
    let inset = 0.5 / (D.tile_px / exp2(ceil(lod)));
    local = clamp(local, vec2<f32>(inset), vec2<f32>(1.0 - inset));
    let t = colors[me.id];
    let cell = vec2<f32>(f32(t % D.atlas_cols), f32(t / D.atlas_cols));
    let uv = (cell + local) * D.tile_px / D.atlas_size;
    return vec4<f32>(textureSampleLevel(atlas, atlas_sampler, uv, lod).rgb, 1.0);
}
