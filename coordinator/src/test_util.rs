//! Helpers shared by this crate's unit tests.

use std::collections::HashMap;

use candle_core::{Device, Tensor};

use crate::state::WorkerUpdate;

/// Weights with a single parameter "a", holding `value` twice.
pub fn tensor_map(value: f64) -> HashMap<String, Tensor> {
    HashMap::from([(
        "a".to_string(),
        Tensor::new(vec![value, value], &Device::Cpu).unwrap(),
    )])
}

/// A worker's response with `tensor_map(value)` as weights and no metrics.
pub fn worker_update(value: f64) -> WorkerUpdate {
    WorkerUpdate {
        weights: tensor_map(value),
        metrics: None,
    }
}
