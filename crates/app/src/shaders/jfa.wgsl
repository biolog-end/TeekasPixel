// Voronoi fill via the jump flooding algorithm. A seed pixel holds
// (particle index + 1, packed buffer position); index 0 means "no seed yet".
// Buffer pixel of a particle = pos * scale + off.

struct Particle {
    pos: vec2<f32>,
    vel: u32,
    id: u32,
}

struct JfaParams {
    off: vec2<f32>,
    bw: u32,
    bh: u32,
    step: i32,
    n: u32,
    scale: f32,
    _pad: f32,
}

@group(0) @binding(0) var<uniform> J: JfaParams;
@group(0) @binding(1) var<storage, read> particles: array<Particle>;
@group(0) @binding(2) var<storage, read> seeds_in: array<vec2<u32>>;
@group(0) @binding(3) var<storage, read_write> seeds_out: array<vec2<u32>>;

// Quarter-pixel fixed point: buffers up to 16383 px wide fit in 16 bits.
const SUBPIXEL: f32 = 4.0;

fn pack_pos(q: vec2<f32>) -> u32 {
    let f = vec2<u32>(q * SUBPIXEL);
    return f.x | (f.y << 16u);
}

fn unpack_pos(v: u32) -> vec2<f32> {
    return vec2<f32>(f32(v & 0xffffu), f32(v >> 16u)) / SUBPIXEL;
}

@compute @workgroup_size(256)
fn splat(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let i = gid.x + gid.y * nwg.x * 256u;
    if (i >= J.n) { return; }
    let q = particles[i].pos * J.scale + J.off;
    // Off-screen particles (zoomed in) have no say in this view.
    if (q.x < 0.0 || q.y < 0.0 || q.x >= f32(J.bw) || q.y >= f32(J.bh)) { return; }
    seeds_out[u32(q.y) * J.bw + u32(q.x)] = vec2<u32>(i + 1u, pack_pos(q));
}

@compute @workgroup_size(16, 16)
fn flood(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= J.bw || gid.y >= J.bh) { return; }
    let here = vec2<f32>(f32(gid.x) + 0.5, f32(gid.y) + 0.5);
    var best = vec2<u32>(0u);
    var best_d = 3.4e38;
    for (var oy = -1; oy <= 1; oy++) {
        for (var ox = -1; ox <= 1; ox++) {
            let q = vec2<i32>(i32(gid.x) + ox * J.step, i32(gid.y) + oy * J.step);
            if (q.x < 0 || q.y < 0 || q.x >= i32(J.bw) || q.y >= i32(J.bh)) { continue; }
            let s = seeds_in[u32(q.y) * J.bw + u32(q.x)];
            if (s.x == 0u) { continue; }
            let d = unpack_pos(s.y) - here;
            let dd = dot(d, d);
            if (dd < best_d) {
                best_d = dd;
                best = s;
            }
        }
    }
    seeds_out[gid.y * J.bw + gid.x] = best;
}
