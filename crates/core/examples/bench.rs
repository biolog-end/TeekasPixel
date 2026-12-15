use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::Instant;

use rand::{rngs::SmallRng, Rng, SeedableRng};
use teekas_pixel_core::swap::{RoundOpts, SwapSolver};
use teekas_pixel_core::{hungarian, CostParams, Grid, Target};

fn random_lab(rng: &mut SmallRng, n: usize) -> Vec<[f32; 3]> {
    (0..n).map(|_| [rng.gen(), rng.gen::<f32>() - 0.5, rng.gen::<f32>() - 0.5]).collect()
}

/// Smooth colour field: the hard, tie-heavy case for the Hungarian method.
fn field(grid: Grid, flip: bool) -> Vec<[f32; 3]> {
    (0..grid.len())
        .map(|s| {
            let (x, y) = ((s as u32 % grid.width) as f32, (s as u32 / grid.width) as f32);
            let x = if flip { grid.width as f32 - 1.0 - x } else { x };
            let h = x / grid.width as f32 * std::f32::consts::TAU;
            [y / grid.height as f32, 0.15 * h.cos(), 0.15 * h.sin()]
        })
        .collect()
}

fn main() {
    let mut rng = SmallRng::seed_from_u64(1);
    let p = CostParams::default();
    for side in [32u32, 48, 64] {
        let grid = Grid::new(side, side);
        let (lab, tgt) = (random_lab(&mut rng, grid.len()), random_lab(&mut rng, grid.len()));
        let anc: Vec<_> = (0..grid.len()).map(|s| grid.slot_pos(s)).collect();
        let t = Instant::now();
        let tgt = Target::uniform(tgt);
        hungarian::solve(grid, &lab, &anc, &tgt, p, &AtomicUsize::new(0), &AtomicBool::new(false)).unwrap();
        println!("hungarian random {side}x{side}: {:.2}s", t.elapsed().as_secs_f32());
    }

    // Progress vs. time on a structured problem, to fit the ETA model.
    let grid = Grid::new(64, 64);
    let (lab, tgt) = (field(grid, false), Target::uniform(field(grid, true)));
    let anc: Vec<_> = (0..grid.len()).map(|s| grid.slot_pos(s)).collect();
    let progress = AtomicUsize::new(0);
    let t = Instant::now();
    let done = AtomicBool::new(false);
    std::thread::scope(|scope| {
        scope.spawn(|| {
            while !done.load(Ordering::Relaxed) {
                std::thread::sleep(std::time::Duration::from_millis(250));
                let f = progress.load(Ordering::Relaxed) as f32 / grid.len() as f32;
                println!("  {:5.2}s  rows {:5.1}%", t.elapsed().as_secs_f32(), f * 100.0);
            }
        });
        hungarian::solve(grid, &lab, &anc, &tgt, p, &progress, &AtomicBool::new(false)).unwrap();
        done.store(true, Ordering::Relaxed);
    });
    println!("hungarian field 64x64: {:.2}s", t.elapsed().as_secs_f32());

    let grid = Grid::new(512, 512);
    let (lab, tgt) = (random_lab(&mut rng, grid.len()), random_lab(&mut rng, grid.len()));
    let mut s = SwapSolver::new(grid, &lab, Target::uniform(tgt));
    let t = Instant::now();
    let mut attempted = 0;
    let mut rounds = 0;
    while t.elapsed().as_secs_f32() < 2.0 {
        attempted += s.round(p, RoundOpts::default()).attempted;
        rounds += 1;
    }
    let secs = t.elapsed().as_secs_f64();
    println!(
        "swap 512x512: {:.1}M pairs/s, {:.0} rounds/s",
        attempted as f64 / secs / 1e6,
        rounds as f64 / secs
    );
}
