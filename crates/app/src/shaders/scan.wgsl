// Exclusive prefix sum in blocks of 1024 values. `scan_block` scans each block
// and writes its total to `sums`; once the sums are scanned the same way,
// `add_offsets` adds them back.

struct ScanParams {
    len: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

@group(0) @binding(0) var<uniform> S: ScanParams;
@group(0) @binding(1) var<storage, read_write> data: array<u32>;
@group(0) @binding(2) var<storage, read_write> sums: array<u32>;

const PER_THREAD: u32 = 4u;
const BLOCK: u32 = 1024u;

var<workgroup> partial: array<u32, 256>;

fn block_index(wid: vec3<u32>, nwg: vec3<u32>) -> u32 {
    return wid.x + wid.y * nwg.x;
}

@compute @workgroup_size(256)
fn scan_block(
    @builtin(local_invocation_index) lid: u32,
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let block = block_index(wid, nwg);
    let base = block * BLOCK + lid * PER_THREAD;
    var v: array<u32, 4>;
    var total = 0u;
    for (var k = 0u; k < PER_THREAD; k++) {
        let at = base + k;
        v[k] = total;
        if (at < S.len) { total += data[at]; }
    }
    partial[lid] = total;
    workgroupBarrier();
    // Hillis-Steele inclusive scan of the per-thread totals.
    for (var off = 1u; off < 256u; off <<= 1u) {
        var add = 0u;
        if (lid >= off) { add = partial[lid - off]; }
        workgroupBarrier();
        partial[lid] += add;
        workgroupBarrier();
    }
    let before = partial[lid] - total;
    for (var k = 0u; k < PER_THREAD; k++) {
        let at = base + k;
        if (at < S.len) {
            data[at] = before + v[k];
        }
    }
    if (lid == 255u) {
        sums[block] = partial[255];
    }
}

@compute @workgroup_size(256)
fn add_offsets(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let i = gid.x + gid.y * nwg.x * 256u;
    if (i >= S.len) { return; }
    data[i] += sums[i / BLOCK];
}
