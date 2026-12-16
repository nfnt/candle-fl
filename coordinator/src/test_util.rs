//! Helpers shared by this crate's unit tests.

use std::{
    collections::HashMap,
    sync::{Arc, Mutex},
};

use candle_core::{Device, Tensor, safetensors::load_buffer};
use tokio::sync::mpsc;
use uuid::Uuid;

use crate::{
    candlefl::{CoordinatorMessage, RoundUpdate, coordinator_message::Message},
    checkpoint::Checkpoint,
    state::{FitMetrics, Job, RequestId, State, WorkerUpdate},
    strategy::{Error, RoundMetrics, RoundResult, Strategy, WorkerMetrics},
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

/// The `value` of a serialized `tensor_map(value)`.
pub fn value_of(weights: &[u8]) -> f64 {
    load_buffer(weights, &Device::Cpu).unwrap()["a"]
        .to_vec1::<f64>()
        .unwrap()[0]
}

/// Connect a worker that responds to every request with
/// `worker_update(value)`. Returns its ID.
pub fn spawn_worker(state: &State, value: f64) -> Uuid {
    let id = Uuid::new_v4();
    let (sender, mut receiver) = mpsc::channel(4);
    state.add_worker(id, "127.0.0.1:1".parse().unwrap(), sender);

    let state = state.clone();
    tokio::spawn(async move {
        while let Some(message) = receiver.recv().await {
            // Fails if the job was cancelled in the meantime.
            let _ = state.set_fit_result(request_id(&message, id), worker_update(value));
        }
    });
    id
}

/// How a round of a `ScriptedStrategy` ends.
pub enum Step {
    /// With `tensor_map(value)` as weights, and `metrics(value)`.
    Return(f64),
    Fail,
    /// As if every worker disconnected.
    Disconnect,
    Panic,
}

/// A strategy whose rounds each wait for the next `Step`, so that a test
/// controls when and how they end.
#[derive(Clone)]
pub struct ScriptedStrategy {
    script: mpsc::UnboundedSender<Step>,
    steps: Arc<tokio::sync::Mutex<mpsc::UnboundedReceiver<Step>>>,
    calls: Arc<Mutex<Vec<(Uuid, f64)>>>,
}

impl Default for ScriptedStrategy {
    fn default() -> Self {
        let (script, steps) = mpsc::unbounded_channel();
        Self {
            script,
            steps: Arc::new(tokio::sync::Mutex::new(steps)),
            calls: Arc::default(),
        }
    }
}

impl ScriptedStrategy {
    pub fn then(&self, steps: impl IntoIterator<Item = Step>) {
        for step in steps {
            self.script.send(step).ok().unwrap();
        }
    }

    /// The round ID and the value of the weights of each round so far.
    pub fn calls(&self) -> Vec<(Uuid, f64)> {
        self.calls.lock().unwrap().clone()
    }

    pub fn metrics(value: f64) -> RoundMetrics {
        #[allow(clippy::cast_possible_truncation)]
        let metrics = FitMetrics {
            loss: value as f32,
            num_examples: 10,
        };
        RoundMetrics {
            loss: metrics.loss,
            num_examples: metrics.num_examples,
            workers: vec![WorkerMetrics {
                worker_id: Uuid::nil(),
                addr: "127.0.0.1:1".parse().unwrap(),
                metrics,
            }],
        }
    }
}

impl Strategy for ScriptedStrategy {
    async fn round(
        &self,
        job: &Job,
        round_id: Uuid,
        weights: &HashMap<String, Tensor>,
    ) -> Result<RoundResult, Error> {
        let value = weights["a"].to_vec1::<f64>()?[0];
        self.calls.lock().unwrap().push((round_id, value));

        match self.steps.lock().await.recv().await.expect("a step") {
            Step::Return(value) => Ok(RoundResult {
                weights: tensor_map(value),
                metrics: Self::metrics(value),
            }),
            Step::Fail => Err(Error::NoResults),
            Step::Disconnect => Err(crate::state::Error::WorkersDisconnected(job.id()).into()),
            Step::Panic => panic!("ScriptedStrategy: intentional test panic"),
        }
    }
}

/// A running job's checkpoint after round 1 of 3, with `tensor_map(1.0)` as
/// weights.
pub fn checkpoint() -> Checkpoint {
    let job_id = Uuid::new_v4();
    Checkpoint {
        job_id,
        num_rounds: 3,
        latest: Arc::new(RoundUpdate {
            job_id: job_id.to_string(),
            round: 1,
            weights: safetensors::serialize(tensor_map(1.0), None).unwrap(),
            metrics: Some(ScriptedStrategy::metrics(1.0).into()),
        }),
        next_round_id: Uuid::new_v4(),
        worker_ids: vec![Uuid::new_v4()],
        end: None,
    }
}
