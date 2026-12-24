// Particles live sorted by grid cell: every step counts them per cell, scans
// the counts into cell starts, moves them into `sorted` and integrates back
// into `particles` at the same index. Neighbours are then contiguous in memory.

struct Particle {
    pos: vec2<f32>,
    // Velocity as two f16.
    vel: u32,
    id: u32,
}

struct SimParams {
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
    turning: u32,
    _pad0: f32,
    _pad1: f32,
}

// Max neighbours looked at per cell; a crowded cell's extra particles are
// not seen for that step.
const CELL_CAP: u32 = 12u;
const MAGNET_MELT: u32 = 0u;
// Slower than this, slots per second, an element counts as standing.
const STANDING: f32 = 0.4;
// Radians per second.
const TURN_RATE: f32 = 10.5;
// Nobody can see an element move that is this close to its slot, in slots, and
// this slow, in slots per second.
const AT_REST: f32 = 0.005;
// Radians it may still have to turn.
const TURNED: f32 = 0.01;
const TAU: f32 = 6.2831853;

@group(0) @binding(0) var<uniform> P: SimParams;
@group(0) @binding(1) var<storage, read_write> particles: array<Particle>;
@group(0) @binding(2) var<storage, read_write> sorted: array<Particle>;
@group(0) @binding(3) var<storage, read_write> targets: array<u32>;
@group(0) @binding(4) var<storage, read> ids: array<u32>;
// Per-cell counts, scanned in place into cell starts; entry n ends the last cell.
@group(0) @binding(5) var<storage, read_write> cell_start: array<atomic<u32>>;
@group(0) @binding(6) var<storage, read_write> rank: array<u32>;

// Per element where it should face in its slot, then where each faces now.
@group(0) @binding(7) var<storage, read_write> headings: array<f32>;

// 1 once any element is not at rest.
@group(0) @binding(8) var<storage, read_write> motion: atomic<u32>;

fn index(gid: vec3<u32>, nwg: vec3<u32>) -> u32 {
    return gid.x + gid.y * nwg.x * 256u;
}

fn cell_of(p: vec2<f32>) -> u32 {
    let cx = u32(clamp(p.x, 0.0, f32(P.grid_w) - 0.001));
    let cy = u32(clamp(p.y, 0.0, f32(P.grid_h) - 0.001));
    return cy * P.grid_w + cx;
}

fn hash(x: u32) -> u32 {
    var v = x * 747796405u + 2891336453u;
    v = ((v >> ((v >> 28u) + 4u)) ^ v) * 277803737u;
    return (v >> 22u) ^ v;
}

// Elements face where they run, and their own way once they are there. Returns
// how far the element still had to turn.
fn turn(id: u32, v: vec2<f32>, dist_goal: f32) -> f32 {
    let now = headings[P.n + id];
    var aim = now;
    if (length(v) > STANDING) {
        aim = atan2(v.x, -v.y);
    } else if (dist_goal < 0.5) {
        aim = headings[id];
    }
    let left = (aim - now) - TAU * round((aim - now) / TAU);
    let most = TURN_RATE * P.dt;
    headings[P.n + id] = now + clamp(left, -most, most);
    return abs(left);
}

// slot -> element map from the solver becomes element -> slot.
@compute @workgroup_size(256)
fn scatter(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let s = index(gid, nwg);
    if (s >= P.n) { return; }
    targets[ids[s]] = s;
}

@compute @workgroup_size(256)
fn count(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let i = index(gid, nwg);
    if (i >= P.n) { return; }
    rank[i] = atomicAdd(&cell_start[cell_of(particles[i].pos)], 1u);
}

@compute @workgroup_size(256)
fn reorder(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let i = index(gid, nwg);
    if (i >= P.n) { return; }
    let me = particles[i];
    sorted[atomicLoad(&cell_start[cell_of(me.pos)]) + rank[i]] = me;
}

@compute @workgroup_size(256)
fn integrate(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let i = index(gid, nwg);
    if (i >= P.n) { return; }
    let me = sorted[i];
    let me_vel = unpack2x16float(me.vel);

    // Magnet: spring towards the assigned slot.
    let t = targets[me.id];
    let goal = vec2<f32>(f32(t % P.grid_w) + 0.5, f32(t / P.grid_w) + 0.5);
    let to_goal = goal - me.pos;
    let dist_goal = length(to_goal);
    let is_melt = P.magnet_mode == MAGNET_MELT;
    var acc = vec2<f32>(0.0);
    var damp_rate = P.viscosity;
    if (is_melt) {
        // "Melt -> snap": magnet ramps up cubically in time and grows with
        // distance, so far pixels pull coherent streams while near ones melt
        // along before snapping sharply into the target grid.
        let x = P.age * P.ramp;
        let factor = min(x * x * x, 64.0);
        let long_side = f32(max(P.grid_w, P.grid_h));
        let frac = dist_goal / long_side + 0.002;
        let k_raw = 600.0 * factor * P.attraction * frac;
        let k_max = 0.35 / max(P.dt * P.dt, 1e-6);
        let k_eff = min(k_raw, k_max);
        acc += to_goal * k_eff;
        // Engage critical damping near home once the spring ramps up, so
        // particles lock into the grid without ringing.
        let settle = 1.0 - smoothstep(0.5, 3.0, dist_goal);
        damp_rate += 2.0 * sqrt(k_eff) * settle;
    } else {
        acc += to_goal * P.attraction;
    }

    // In linear mode, crowd forces fade out near home so neighbours don't jam
    // the last half-cell. In melt mode, radius < 1.0 already zeroes forces at
    // lattice spacing 1.0, so nearby particles stay coupled to passing streams.
    let crowd = select(smoothstep(0.5, 3.0, dist_goal), 1.0, is_melt);
    let rep_crowd = select(crowd, select(1.0, smoothstep(0.1, 0.8, dist_goal), P.radius > 0.96), is_melt);

    // Personal space + flocking over the 3x3 neighbouring cells.
    let cx = i32(clamp(me.pos.x, 0.0, f32(P.grid_w) - 0.001));
    let cy = i32(clamp(me.pos.y, 0.0, f32(P.grid_h) - 0.001));
    let r2 = P.radius * P.radius;
    let align_r2 = select(1.0, r2, is_melt);
    var vsum = vec2<f32>(0.0);
    var wsum = 0.0;
    // Settled particles with no active crowd forces skip the neighbour scan.
    let need_neighbors = (crowd > 0.0) && (P.repulsion > 0.0 || P.alignment > 0.0);
    let last = select(-2, 1, need_neighbors);
    for (var oy = -1; oy <= last; oy++) {
        let ny = cy + oy;
        if (ny < 0 || ny >= i32(P.grid_h)) { continue; }
        for (var ox = -1; ox <= 1; ox++) {
            let nx = cx + ox;
            if (nx < 0 || nx >= i32(P.grid_w)) { continue; }
            let c = u32(ny) * P.grid_w + u32(nx);
            let first = atomicLoad(&cell_start[c]);
            let end = min(atomicLoad(&cell_start[c + 1u]), first + CELL_CAP);
            for (var j = first; j < end; j++) {
                if (j == i) { continue; }
                let other = sorted[j];
                let d = me.pos - other.pos;
                let dist2 = dot(d, d);
                if (dist2 >= align_r2) { continue; }
                if (dist2 < 1e-8) {
                    if (dist2 < r2) {
                        // Exactly overlapping: random kick so they separate.
                        let h = hash(me.id ^ hash(other.id ^ hash(P.frame)));
                        let a = f32(h & 0xffffu) / 65535.0 * 6.2831853;
                        acc += vec2<f32>(cos(a), sin(a)) * P.jitter * max(rep_crowd, 0.1);
                    }
                    continue;
                }
                let dist = sqrt(dist2);
                let align_r = select(1.0, P.radius, is_melt);
                let w = max(1.0 - dist / align_r, 0.0) / max(dist, 0.05);
                vsum += unpack2x16float(other.vel) * w;
                wsum += w;
                if (dist2 < r2) {
                    let push = (d / dist) * (1.0 - dist / P.radius) * P.repulsion * rep_crowd;
                    // Optional sideways share lets head-on pairs slide past each other.
                    acc += push + vec2<f32>(-push.y, push.x) * P.sidestep;
                }
            }
        }
    }

    // Exponential velocity alignment: unconditionally stable even for strong
    // liquid cohesion at large dt.
    var vel_base = me_vel;
    if (wsum > 0.0 && P.alignment > 0.0) {
        let blend = 1.0 - exp(-P.alignment * crowd * P.dt);
        vel_base = mix(me_vel, vsum / wsum, blend);
    }

    // Soft walls push the crowd back inside.
    let w = f32(P.grid_w);
    let h = f32(P.grid_h);
    let m = 0.5;
    if (me.pos.x < m) { acc.x += (m - me.pos.x) * P.wall; }
    if (me.pos.y < m) { acc.y += (m - me.pos.y) * P.wall; }
    if (me.pos.x > w - m) { acc.x -= (me.pos.x - (w - m)) * P.wall; }
    if (me.pos.y > h - m) { acc.y -= (me.pos.y - (h - m)) * P.wall; }

    // Viscosity: exponential damping, so particles settle instead of swinging.
    var v = (vel_base + acc * P.dt) * exp(-damp_rate * P.dt);
    let speed = length(v);
    if (speed > P.max_speed) { v *= P.max_speed / speed; }
    var p = me.pos + v * P.dt;

    // Hard walls: reflect anything that still escapes.
    if (p.x < 0.0) { p.x = -p.x; v.x = abs(v.x); }
    if (p.y < 0.0) { p.y = -p.y; v.y = abs(v.y); }
    if (p.x > w) { p.x = 2.0 * w - p.x; v.x = -abs(v.x); }
    if (p.y > h) { p.y = 2.0 * h - p.y; v.y = -abs(v.y); }
    p = clamp(p, vec2<f32>(0.0), vec2<f32>(w, h));

    particles[i] = Particle(p, pack2x16float(v), me.id);
    var moving = max(length(v), distance(p, goal)) > AT_REST;
    if (P.turning != 0u) { moving = turn(me.id, v, dist_goal) > TURNED || moving; }
    if (moving) { atomicStore(&motion, 1u); }
}
