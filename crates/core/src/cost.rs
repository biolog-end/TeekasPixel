/// Slot grid of the target picture. Slot `s` sits at `(s % width, s / width)`,
/// positions are measured in slots with the slot centre at `+0.5`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Grid {
    pub width: u32,
    pub height: u32,
}

impl Grid {
    pub fn new(width: u32, height: u32) -> Self {
        assert!(width > 0 && height > 0);
        Self { width, height }
    }

    pub fn len(&self) -> usize {
        self.width as usize * self.height as usize
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[inline]
    pub fn slot_pos(&self, slot: usize) -> [f32; 2] {
        let w = self.width as usize;
        [(slot % w) as f32 + 0.5, (slot / w) as f32 + 0.5]
    }
}

/// Side of the square grid on which relative and absolute settings agree.
pub const REFERENCE_SIDE: f32 = 128.0;

/// How travel distance is penalized in the assignment cost.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DistanceLaw {
    /// Quadratic (`d²`): classic L2 optimal transport with non-crossing paths.
    Quadratic,
    /// Quartic (`d⁴`): short hops are nearly free while cross-picture flights
    /// are heavily penalized, so colours flow in local waves instead of noise.
    #[default]
    Quartic,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CostParams {
    /// Weight of the travel term relative to the colour term.
    pub distance_weight: f32,
    /// Shape of the distance penalty (`d²` vs `d⁴`).
    pub law: DistanceLaw,
    /// `true`: distances are measured in picture diagonals, so a weight (and
    /// a swap radius and rate) behaves alike at any resolution. `false`: in
    /// slots, as on a `REFERENCE_SIDE`² grid.
    pub relative: bool,
}

impl Default for CostParams {
    fn default() -> Self {
        Self {
            distance_weight: 18.0,
            law: DistanceLaw::Quartic,
            relative: true,
        }
    }
}

impl CostParams {
    /// Factor applied to squared travel distance in slots.
    pub fn distance_factor(&self, grid: Grid) -> f32 {
        self.distance_weight / Self::diagonal2(grid, self.relative)
    }

    fn diagonal2(grid: Grid, relative: bool) -> f32 {
        let (w, h) = if relative {
            (grid.width as f32, grid.height as f32)
        } else {
            (REFERENCE_SIDE, REFERENCE_SIDE)
        };
        w * w + h * h
    }

    /// The weight that gives the same penalty on `grid` after switching
    /// between relative and absolute distances.
    pub fn weight_when(&self, relative: bool, grid: Grid) -> f32 {
        self.distance_weight * Self::diagonal2(grid, relative) / Self::diagonal2(grid, self.relative)
    }

    /// Switches between `d²` and `d⁴`, converting `distance_weight` so the
    /// penalty matches at a typical local hop (~8% of the picture diagonal).
    pub fn with_law(&self, law: DistanceLaw) -> Self {
        if law == self.law {
            return *self;
        }
        // Match `w_quad * u == (w_quart * u)^2` at `u = 0.006` (d ≈ 0.08 * diag).
        const U_REF: f32 = 0.006;
        let distance_weight = match law {
            DistanceLaw::Quartic => (self.distance_weight / U_REF).sqrt(),
            DistanceLaw::Quadratic => self.distance_weight * self.distance_weight * U_REF,
        };
        Self {
            distance_weight,
            law,
            ..*self
        }
    }
}

/// The picture to build: a look per slot and how much it matters (1.0 =
/// normal; higher = detail worth travelling for, lower = "close enough").
///
/// A look is `D` floats: one OKLab colour for pixels, or the OKLab colours of
/// a tile's zones, flattened and scaled so that the squared distance is the
/// mean over the zones.
#[derive(Clone, Debug, PartialEq)]
pub struct Target<const D: usize = 3> {
    pub lab: Vec<[f32; D]>,
    pub weight: Vec<f32>,
}

impl<const D: usize> Target<D> {
    pub fn uniform(lab: Vec<[f32; D]>) -> Self {
        let weight = vec![1.0; lab.len()];
        Self { lab, weight }
    }

    pub fn len(&self) -> usize {
        self.lab.len()
    }

    pub fn is_empty(&self) -> bool {
        self.lab.is_empty()
    }
}

/// Penalty for putting an element (look `lab`, starting at `anchor`) into a
/// slot (look `slot_lab` with weight `slot_w`, position `slot_pos`). Both
/// terms are normalised (OKLab ΔE², distance² / diagonal²). `QUARTIC = false`
/// gives L2 transport (`s`), `QUARTIC = true` gives `s²` (`∝ d⁴`).
#[inline(always)]
pub fn cost_raw<const D: usize, const QUARTIC: bool>(
    lab: [f32; D],
    anchor: [f32; 2],
    slot_lab: [f32; D],
    slot_w: f32,
    slot_pos: [f32; 2],
    k: f32,
) -> f32 {
    let mut colour = 0.0;
    for d in 0..D {
        let t = lab[d] - slot_lab[d];
        colour += t * t;
    }
    let dx = anchor[0] - slot_pos[0];
    let dy = anchor[1] - slot_pos[1];
    let s = k * (dx * dx + dy * dy);
    let dist = if QUARTIC { s * s } else { s };
    slot_w * colour + dist
}

#[inline(always)]
pub fn cost<const D: usize>(
    lab: [f32; D],
    anchor: [f32; 2],
    slot_lab: [f32; D],
    slot_w: f32,
    slot_pos: [f32; 2],
    k: f32,
    law: DistanceLaw,
) -> f32 {
    match law {
        DistanceLaw::Quadratic => cost_raw::<D, false>(lab, anchor, slot_lab, slot_w, slot_pos, k),
        DistanceLaw::Quartic => cost_raw::<D, true>(lab, anchor, slot_lab, slot_w, slot_pos, k),
    }
}
