//! "Conservation of the picture": no colour is ever created or erased, the
//! elements of one picture are only moved around to form another.

pub mod color;
pub mod cost;
pub mod engine;
pub mod hungarian;
pub mod importance;
pub mod swap;

pub use cost::{CostParams, DistanceLaw, Grid, Target, REFERENCE_SIDE};
pub use engine::{Engine, EngineParams, Mode, Status};
