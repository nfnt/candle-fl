use std::{collections::HashMap, future::Future, net::SocketAddr};

use candle_core::Tensor;
use thiserror::Error as ThisError;
use uuid::Uuid;

pub use fed_avg::FedAvg;
pub use runner::{Failure, RunStream, Runner};

use crate::{
    candlefl,
    state::{FitMetrics, Job},
};

mod fed_avg;
mod runner;

#[derive(Debug, ThisError)]
pub enum Error {
    #[error(transparent)]
    State(#[from] crate::state::Error),
    #[error("a training run is already in progress (job {0})")]
    AlreadyRunning(Uuid),
    #[error("unknown job \"{0}\"")]
    UnknownJob(Uuid),
    #[error("no job is running")]
    NotRunning,
    #[error("stopped because no client was following the job")]
    NotFollowed,
    #[error("no worker returned usable weights")]
    NoResults,
    #[error("tensor operation failed: {0}")]
    Candle(#[from] candle_core::Error),
    #[error("failed to serialize weights: {0}")]
    SafeTensor(#[from] safetensors::SafeTensorError),
    #[error(transparent)]
    Checkpoint(#[from] crate::checkpoint::Error),
}

/// One worker's contribution to a round's aggregate metrics.
#[derive(Clone, Debug)]
pub struct WorkerMetrics {
    pub worker_id: Uuid,
    pub addr: SocketAddr,
    pub metrics: FitMetrics,
}

/// A round's training metrics: a sample-weighted aggregate plus every
/// contributing worker's own numbers.
#[derive(Clone, Debug)]
pub struct RoundMetrics {
    pub loss: f32,
    pub num_examples: u64,
    pub workers: Vec<WorkerMetrics>,
}

impl From<RoundMetrics> for candlefl::RoundMetrics {
    fn from(metrics: RoundMetrics) -> Self {
        Self {
            loss: metrics.loss,
            num_examples: metrics.num_examples,
            workers: metrics
                .workers
                .into_iter()
                .map(|worker| candlefl::WorkerMetrics {
                    worker_id: worker.worker_id.to_string(),
                    address: worker.addr.to_string(),
                    loss: worker.metrics.loss,
                    num_examples: worker.metrics.num_examples,
                })
                .collect(),
        }
    }
}

/// The outcome of one round of training.
#[derive(Debug)]
pub struct RoundResult {
    pub weights: HashMap<String, Tensor>,
    pub metrics: RoundMetrics,
}

/// A federated learning strategy: how the connected workers are used to
/// improve a model's weights in a round of training.
///
/// The `Runner` calls it for each round of a job. A strategy must not keep
/// state between rounds, as that would be lost when a job is resumed after a
/// restart of the coordinator.
pub trait Strategy: Send + Sync + 'static {
    /// Perform one round of training, starting from `weights`.
    ///
    /// `round_id` identifies the round in requests to workers, see
    /// `Job::fit_round`.
    fn round(
        &self,
        job: &Job,
        round_id: Uuid,
        weights: &HashMap<String, Tensor>,
    ) -> impl Future<Output = Result<RoundResult, Error>> + Send;
}
