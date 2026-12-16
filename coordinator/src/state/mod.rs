use std::{
    collections::HashMap,
    net::SocketAddr,
    sync::{Arc, Mutex, MutexGuard},
    time::Duration,
};

use candle_core::Tensor;
use thiserror::Error;
use tokio::sync::{mpsc, oneshot};
use uuid::Uuid;

pub use job::Job;

use crate::{candlefl::CoordinatorMessage, state::worker::Worker};

mod job;
mod worker;

/// Metrics from one worker's local training run, mirroring
/// `candlefl::FitMetrics` on the wire but decoupled from it so the state
/// module doesn't depend on the generated proto types.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FitMetrics {
    pub loss: f32,
    pub num_examples: u64,
}

#[derive(Debug)]
pub struct WorkerUpdate {
    pub weights: HashMap<String, Tensor>,
    /// `None` for a `WeightsResponse`, which involves no training.
    pub metrics: Option<FitMetrics>,
}

#[derive(Debug)]
pub struct WorkerFitResult {
    pub addr: SocketAddr,
    pub weights: HashMap<String, Tensor>,
    pub metrics: Option<FitMetrics>,
}

#[derive(Debug, Error)]
pub enum Error {
    #[error("unknown job \"{0}\"")]
    UnknownJob(Uuid),
    #[error("job \"{0}\" has no connected workers")]
    NoWorkers(Uuid),
    #[error("failed to set result for worker \"{0}\"")]
    ResultNotSet(SocketAddr),
    #[error("unknown completer for worker \"{0}\"")]
    UnknownCompleter(SocketAddr),
    #[error("failed to receive worker response: {0}")]
    Receive(#[from] oneshot::error::RecvError),
    #[error("tensor operation failed: {0}")]
    Candle(#[from] candle_core::Error),
    #[error("worker \"{0}\" is unreachable")]
    WorkerUnreachable(SocketAddr),
    #[error("worker \"{0}\" did not respond before the deadline")]
    Timeout(SocketAddr),
    #[error("worker \"{addr}\" sent an invalid response: {reason}")]
    InvalidResponse { addr: SocketAddr, reason: String },
    #[error("job \"{0}\" failed: every worker disconnected, errored, or timed out")]
    AllWorkersFailed(Uuid),
    #[error("no worker returned usable weights")]
    NoResults,
}

/// The coordinator's shared state: connected workers and running jobs.
///
/// Cheap to clone -- every clone shares the same underlying store. The lock
/// around it is only ever held for synchronous bookkeeping, never across an
/// `await`, so waiting on a slow worker doesn't block other callers.
///
/// Everything is kept in memory: nothing survives a restart, and it can't be
/// shared between multiple instances of the coordinator.
///
/// # Examples
///
/// A worker never needs a real socket to be driven: `add_worker` accepts
/// any `mpsc::Sender`, so a plain channel stands in for one in tests (and
/// in this example).
///
/// ```
/// # #[tokio::main]
/// # async fn main() -> Result<(), Box<dyn std::error::Error>> {
/// use std::collections::HashMap;
///
/// use candle_core::{Device, Tensor};
/// use coordinator::state::{State, WorkerUpdate};
/// use tokio::sync::mpsc;
///
/// let state = State::new();
///
/// let (sender, mut receiver) = mpsc::channel(4);
/// let addr = "127.0.0.1:1".parse().unwrap();
/// state.add_worker(addr, sender);
///
/// let job = state.add_job(uuid::Uuid::new_v4());
///
/// // Answer the coordinator's request for this worker's initial weights.
/// let responder = {
///     let state = state.clone();
///     let job_id = job.id();
///     tokio::spawn(async move {
///         receiver.recv().await.expect("a WeightsRequest");
///         let mut weights = HashMap::new();
///         weights.insert("a".to_string(), Tensor::new(vec![1.0, 1.0], &Device::Cpu)?);
///         let update = WorkerUpdate { weights, metrics: None };
///         state.set_fit_result(job_id, addr, update)
///     })
/// };
///
/// let weights = job.get_weights().await?;
/// responder.await??;
///
/// assert_eq!(weights.get("a").unwrap().to_vec1::<f64>()?, vec![1.0, 1.0]);
/// # Ok(())
/// # }
/// ```
#[derive(Clone)]
pub struct State {
    inner: Arc<Mutex<Inner>>,
    deadline: Option<Duration>,
}

#[derive(Default)]
struct Inner {
    workers: Vec<Worker>,
    jobs: HashMap<Uuid, Arc<Job>>,
}

impl Inner {
    /// Drop any worker whose outbound channel has already closed, so a
    /// worker that disconnected doesn't keep being included in every future
    /// job.
    fn prune_disconnected(&mut self) {
        self.workers.retain(|worker| !worker.sender().is_closed());
    }
}

impl State {
    /// A state with no per-request deadline: the coordinator waits
    /// indefinitely for a worker that is still connected. A disconnected
    /// worker is still detected and does not hang a round; see
    /// `state::job::send_and_await`.
    #[must_use]
    pub fn new() -> Self {
        Self::with_deadline(None)
    }

    /// A state with an optional overall deadline for a single worker
    /// request.
    #[must_use]
    pub fn with_deadline(deadline: Option<Duration>) -> Self {
        Self {
            inner: Arc::default(),
            deadline,
        }
    }

    /// Register a newly connected worker.
    pub fn add_worker(&self, addr: SocketAddr, sender: mpsc::Sender<CoordinatorMessage>) {
        let mut inner = self.lock();
        inner.prune_disconnected();
        inner.workers.push(Worker::new(addr, sender));
    }

    /// Start a new job under `job_id`, snapshotting the currently connected
    /// workers.
    ///
    /// Call `remove_job` once done with it, regardless of whether it
    /// succeeded or failed -- otherwise it leaks for the lifetime of the
    /// coordinator process.
    #[must_use]
    pub fn add_job(&self, job_id: Uuid) -> Arc<Job> {
        let mut inner = self.lock();
        inner.prune_disconnected();
        let job = Arc::new(Job::new(job_id, inner.workers.clone(), self.deadline));
        inner.jobs.insert(job_id, Arc::clone(&job));
        job
    }

    /// Stop tracking a job, so that responses to it are rejected from now on.
    pub fn remove_job(&self, job_id: Uuid) {
        self.lock().jobs.remove(&job_id);
    }

    /// Complete a pending worker request with its response.
    ///
    /// # Errors
    ///
    /// Returns an error if the job is unknown, nothing is pending for
    /// `addr` (e.g. the coordinator already gave up on it), or the pending
    /// request was already completed or dropped.
    pub fn set_fit_result(
        &self,
        job_id: Uuid,
        addr: SocketAddr,
        update: WorkerUpdate,
    ) -> Result<(), Error> {
        self.lock()
            .jobs
            .get(&job_id)
            .ok_or(Error::UnknownJob(job_id))?
            .set_result(addr, update)
    }

    /// Fail a pending worker request because its response was invalid, so
    /// that the job stops waiting for this worker.
    ///
    /// # Errors
    ///
    /// Returns an error under the same conditions as `set_fit_result`.
    pub fn reject_fit_result(
        &self,
        job_id: Uuid,
        addr: SocketAddr,
        reason: String,
    ) -> Result<(), Error> {
        self.lock()
            .jobs
            .get(&job_id)
            .ok_or(Error::UnknownJob(job_id))?
            .reject_result(addr, reason)
    }

    fn lock(&self) -> MutexGuard<'_, Inner> {
        self.inner.lock().expect("state lock")
    }
}

impl Default for State {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use candle_core::Device;
    use tokio::sync::mpsc;

    use super::*;

    fn tensor_map(value: f64) -> HashMap<String, Tensor> {
        let mut map = HashMap::new();
        map.insert(
            "a".to_string(),
            Tensor::new(vec![value, value], &Device::Cpu).unwrap(),
        );
        map
    }

    fn worker_update(value: f64) -> WorkerUpdate {
        WorkerUpdate {
            weights: tensor_map(value),
            metrics: None,
        }
    }

    #[tokio::test]
    async fn set_fit_result_unknown_job_errors() {
        let state = State::new();
        let addr: SocketAddr = "127.0.0.1:1".parse().unwrap();

        let err = state
            .set_fit_result(Uuid::new_v4(), addr, worker_update(1.0))
            .unwrap_err();

        assert!(matches!(err, Error::UnknownJob(_)));
    }

    #[tokio::test]
    async fn set_fit_result_unknown_completer_errors() {
        let state = State::new();
        let addr: SocketAddr = "127.0.0.1:1".parse().unwrap();

        // A job exists, but nothing is pending for this address (no worker
        // was ever asked to respond).
        let job = state.add_job(Uuid::new_v4());

        let err = state
            .set_fit_result(job.id(), addr, worker_update(1.0))
            .unwrap_err();

        assert!(matches!(err, Error::UnknownCompleter(a) if a == addr));
    }

    #[tokio::test]
    async fn remove_job_makes_it_unknown() {
        let state = State::new();
        let job = state.add_job(Uuid::new_v4());

        state.remove_job(job.id());

        let err = state
            .set_fit_result(job.id(), "127.0.0.1:1".parse().unwrap(), worker_update(1.0))
            .unwrap_err();
        assert!(matches!(err, Error::UnknownJob(id) if id == job.id()));
    }

    #[tokio::test]
    async fn get_weights_end_to_end() {
        let state = State::new();

        let (sender, mut receiver) = mpsc::channel(4);
        let addr: SocketAddr = "127.0.0.1:1".parse().unwrap();
        state.add_worker(addr, sender);

        let job = state.add_job(Uuid::new_v4());

        let responder = tokio::spawn({
            let state = state.clone();
            let job_id = job.id();
            async move {
                let message = receiver.recv().await.expect("a WeightsRequest");
                assert!(matches!(
                    message.message,
                    Some(crate::candlefl::coordinator_message::Message::WeightsRequest(_))
                ));
                state
                    .set_fit_result(job_id, addr, worker_update(1.0))
                    .unwrap();
            }
        });

        let weights = tokio::time::timeout(Duration::from_secs(5), job.get_weights())
            .await
            .expect("must not hang")
            .unwrap();
        responder.await.unwrap();

        assert_eq!(
            weights.get("a").unwrap().to_vec1::<f64>().unwrap(),
            vec![1.0, 1.0]
        );
    }

    #[test]
    fn add_worker_prunes_disconnected_workers() {
        let state = State::new();

        let (dead_sender, dead_receiver) = mpsc::channel(1);
        drop(dead_receiver);
        state.add_worker("127.0.0.1:1".parse().unwrap(), dead_sender);

        // Keep the receiver alive: dropping it is what marks a worker as
        // disconnected.
        let (live_sender, _live_receiver) = mpsc::channel(1);
        let live_addr: SocketAddr = "127.0.0.1:2".parse().unwrap();
        state.add_worker(live_addr, live_sender);

        let addrs: Vec<_> = state.lock().workers.iter().map(Worker::addr).collect();
        assert_eq!(addrs, vec![live_addr]);
    }

    #[tokio::test]
    async fn add_job_prunes_disconnected_workers_from_the_snapshot() {
        let state = State::new();

        // A worker that's already disconnected by the time it's added.
        let (dead_sender, dead_receiver) = mpsc::channel::<CoordinatorMessage>(1);
        drop(dead_receiver);
        let dead_addr: SocketAddr = "127.0.0.1:1".parse().unwrap();
        state.add_worker(dead_addr, dead_sender);

        // A live worker, added after the dead one.
        let (live_sender, mut live_receiver) = mpsc::channel(4);
        let live_addr: SocketAddr = "127.0.0.1:2".parse().unwrap();
        state.add_worker(live_addr, live_sender);

        let job = state.add_job(Uuid::new_v4());

        // If the dead worker were still first in the snapshot,
        // 'get_weights' would target it and fail with
        // 'WorkerUnreachable' instead of ever reaching the live one.
        let responder = tokio::spawn({
            let state = state.clone();
            let job_id = job.id();
            async move {
                live_receiver.recv().await.expect("a WeightsRequest");
                state
                    .set_fit_result(job_id, live_addr, worker_update(1.0))
                    .unwrap();
            }
        });

        let weights = tokio::time::timeout(Duration::from_secs(5), job.get_weights())
            .await
            .expect("must not hang")
            .unwrap();
        responder.await.unwrap();

        assert_eq!(
            weights.get("a").unwrap().to_vec1::<f64>().unwrap(),
            vec![1.0, 1.0]
        );
    }
}
