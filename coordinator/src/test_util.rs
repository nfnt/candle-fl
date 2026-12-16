//! Helpers shared by this crate's unit tests.

use std::collections::HashMap;

use candle_core::{Device, Tensor};
use uuid::Uuid;

use crate::{
    candlefl::{CoordinatorMessage, coordinator_message::Message},
    state::{RequestId, WorkerUpdate},
};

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

/// The ID for `worker_id`'s response to `message`.
pub fn request_id(message: &CoordinatorMessage, worker_id: Uuid) -> RequestId {
    let (job_id, round_id) = match message.message.as_ref().expect("a message") {
        Message::WeightsRequest(request) => (&request.job_id, &request.round_id),
        Message::FitRequest(request) => (&request.job_id, &request.round_id),
    };
    RequestId {
        job_id: job_id.parse().unwrap(),
        round_id: round_id.parse().unwrap(),
        worker_id,
    }
}
