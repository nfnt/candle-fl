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

use crate::{
    candlefl::CoordinatorMessage,
    state::worker::{Worker, Workers},
};

mod job;
mod worker;

/// Metrics from one worker's local training run.
///
/// The validated counterpart of `candlefl::FitMetrics`: `PublisherService`
/// only builds one from a worker's message once it has checked the values.
/// `num_examples` is bounded such that summing it over workers can't overflow.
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

/// One worker's update from a round of training.
#[derive(Debug)]
pub struct WorkerFitResult {
    pub worker_id: Uuid,
    pub addr: SocketAddr,
    pub update: WorkerUpdate,
}

/// Identifies a request to a worker, and so also the response to it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RequestId {
    pub job_id: Uuid,
    pub round_id: Uuid,
    pub worker_id: Uuid,
}

#[derive(Debug, Error)]
pub enum Error {
    #[error("unknown job \"{0}\"")]
    UnknownJob(Uuid),
    #[error("job \"{0}\" has no connected workers")]
    NoWorkers(Uuid),
    #[error("failed to set result for worker \"{0}\"")]
    ResultNotSet(Uuid),
    #[error("unknown completer for worker \"{0}\"")]
    UnknownCompleter(Uuid),
    #[error("worker \"{}\" responded to round \"{}\", which isn't the current one", .0.worker_id, .0.round_id)]
    StaleRound(RequestId),
    #[error("failed to receive worker response: {0}")]
    Receive(#[from] oneshot::error::RecvError),
    #[error("tensor operation failed: {0}")]
    Candle(#[from] candle_core::Error),
    #[error("worker \"{0}\" is unreachable")]
    WorkerUnreachable(Uuid),
    #[error("worker \"{0}\" did not respond before the deadline")]
    Timeout(Uuid),
    #[error("worker \"{worker_id}\" sent an invalid response: {reason}")]
    InvalidResponse { worker_id: Uuid, reason: String },
    #[error("job \"{0}\" failed: every worker errored or timed out")]
    AllWorkersFailed(Uuid),
    #[error("job \"{0}\" lost the connection to its workers")]
    WorkersDisconnected(Uuid),
}

/// The coordinator's shared state: connected workers and running jobs.
///
/// Cheap to clone -- every clone shares the same underlying store. The lock
/// around it is only ever held for synchronous bookkeeping, never across an
/// `await`, so waiting on a slow worker doesn't block other callers.
///
/// This is local to a coordinator process: nothing here survives a restart or
/// can be shared between multiple instances of the coordinator. What a job
/// needs to continue after a restart is kept in a `crate::checkpoint`.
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
/// use coordinator::state::{RequestId, State, WorkerUpdate};
/// use tokio::sync::mpsc;
/// use uuid::Uuid;
///
/// let state = State::new();
///
/// let (sender, mut receiver) = mpsc::channel(4);
/// let addr = "127.0.0.1:1".parse().unwrap();
/// let worker_id = Uuid::new_v4();
/// state.add_worker(worker_id, addr, sender);
///
/// let job = state.add_job(Uuid::new_v4());
/// let round_id = Uuid::new_v4();
///
/// // Answer the coordinator's request for this worker's initial weights.
/// let responder = {
///     let state = state.clone();
///     let request = RequestId { job_id: job.id(), round_id, worker_id };
///     tokio::spawn(async move {
///         receiver.recv().await.expect("a WeightsRequest");
///         let mut weights = HashMap::new();
///         weights.insert("a".to_string(), Tensor::new(vec![1.0, 1.0], &Device::Cpu)?);
///         let update = WorkerUpdate { weights, metrics: None };
///         state.set_fit_result(request, update)
///     })
/// };
///
/// let weights = job.get_weights(round_id).await?;
/// responder.await??;
///
/// assert_eq!(weights.get("a").unwrap().to_vec1::<f64>()?, vec![1.0, 1.0]);
/// # Ok(())
/// # }
/// ```
#[derive(Clone)]
pub struct State {
    workers: Workers,
    jobs: Arc<Mutex<HashMap<Uuid, Arc<Job>>>>,
    deadline: Option<Duration>,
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
            workers: Workers::new(),
            jobs: Arc::default(),
            deadline,
        }
    }

    /// Add a connected worker. If it was connected before, this replaces its
    /// earlier connection.
    pub fn add_worker(&self, id: Uuid, addr: SocketAddr, sender: mpsc::Sender<CoordinatorMessage>) {
        self.workers.add(Worker::new(id, addr, sender));
    }

    /// The IDs of all connected workers.
    #[must_use]
    pub fn worker_ids(&self) -> Vec<Uuid> {
        self.workers.connected().iter().map(Worker::id).collect()
    }

    /// Wait until every worker in `ids` is connected, but at most for
    /// `grace`. After that, wait for as long as no worker is connected at
    /// all.
    pub async fn wait_for_workers(&self, ids: &[Uuid], grace: Duration) {
        self.workers.wait_for(ids, grace).await;
    }

    /// Start a new job under `job_id`. Each of its rounds uses the workers
    /// that are connected when the round starts.
    ///
    /// Call `remove_job` once done with it, regardless of whether it
    /// succeeded or failed -- otherwise it leaks for the lifetime of the
    /// coordinator process.
    #[must_use]
    pub fn add_job(&self, job_id: Uuid) -> Arc<Job> {
        let job = Arc::new(Job::new(job_id, self.workers.clone(), self.deadline));
        self.lock().insert(job_id, Arc::clone(&job));
        job
    }

    /// Stop tracking a job, so that responses to it are rejected from now on.
    pub fn remove_job(&self, job_id: Uuid) {
        self.lock().remove(&job_id);
    }

    /// Complete a pending worker request with its response.
    ///
    /// # Errors
    ///
    /// Returns an error if the job is unknown, nothing is pending for the
    /// worker (e.g. the coordinator already gave up on it), a different
    /// round is pending for it, or the pending request was already dropped.
    pub fn set_fit_result(&self, request: RequestId, update: WorkerUpdate) -> Result<(), Error> {
        self.job(request.job_id)?.set_result(request, update)
    }

    /// Fail a pending worker request because its response was invalid, so
    /// that the job stops waiting for this worker.
    ///
    /// # Errors
    ///
    /// Returns an error under the same conditions as `set_fit_result`.
    pub fn reject_fit_result(&self, request: RequestId, reason: String) -> Result<(), Error> {
        self.job(request.job_id)?.reject_result(request, reason)
    }

    fn job(&self, job_id: Uuid) -> Result<Arc<Job>, Error> {
        self.lock()
            .get(&job_id)
            .cloned()
            .ok_or(Error::UnknownJob(job_id))
    }

    fn lock(&self) -> MutexGuard<'_, HashMap<Uuid, Arc<Job>>> {
        self.jobs.lock().expect("jobs lock")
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

    use tokio::sync::mpsc;

    use super::*;
    use crate::test_util::{request_id, worker_update};

    fn unknown_request(job_id: Uuid) -> RequestId {
        RequestId {
            job_id,
            round_id: Uuid::new_v4(),
            worker_id: Uuid::new_v4(),
        }
    }

    fn add_worker(state: &State, id: Uuid) -> mpsc::Receiver<CoordinatorMessage> {
        let (sender, receiver) = mpsc::channel(4);
        state.add_worker(id, "127.0.0.1:1".parse().unwrap(), sender);
        receiver
    }

    #[test]
    fn set_fit_result_unknown_job_errors() {
        let err = State::new()
            .set_fit_result(unknown_request(Uuid::new_v4()), worker_update(1.0))
            .unwrap_err();

        assert!(matches!(err, Error::UnknownJob(_)));
    }

    #[test]
    fn set_fit_result_unknown_completer_errors() {
        let state = State::new();

        // A job exists, but nothing is pending for this worker.
        let job = state.add_job(Uuid::new_v4());
        let request = unknown_request(job.id());

        let err = state
            .set_fit_result(request, worker_update(1.0))
            .unwrap_err();

        assert!(matches!(err, Error::UnknownCompleter(id) if id == request.worker_id));
    }

    #[test]
    fn remove_job_makes_it_unknown() {
        let state = State::new();
        let job = state.add_job(Uuid::new_v4());

        state.remove_job(job.id());

        let err = state
            .set_fit_result(unknown_request(job.id()), worker_update(1.0))
            .unwrap_err();
        assert!(matches!(err, Error::UnknownJob(id) if id == job.id()));
    }

    #[tokio::test]
    async fn get_weights_end_to_end() {
        let state = State::new();
        let worker_id = Uuid::new_v4();
        let mut receiver = add_worker(&state, worker_id);
        let job = state.add_job(Uuid::new_v4());

        let responder = async {
            let message = receiver.recv().await.expect("a WeightsRequest");
            assert!(matches!(
                message.message,
                Some(crate::candlefl::coordinator_message::Message::WeightsRequest(_))
            ));
            state
                .set_fit_result(request_id(&message, worker_id), worker_update(1.0))
                .unwrap();
        };

        let (weights, ()) = tokio::time::timeout(Duration::from_secs(5), async {
            tokio::join!(job.get_weights(Uuid::new_v4()), responder)
        })
        .await
        .expect("must not hang");

        assert_eq!(
            weights.unwrap()["a"].to_vec1::<f64>().unwrap(),
            vec![1.0, 1.0]
        );
    }

    #[test]
    fn disconnected_workers_are_not_listed() {
        let state = State::new();
        let (dead, live) = (Uuid::new_v4(), Uuid::new_v4());

        drop(add_worker(&state, dead));
        assert!(state.worker_ids().is_empty());

        // Keep the receiver alive: dropping it is what marks a worker as
        // disconnected.
        let _receiver = add_worker(&state, live);
        assert_eq!(state.worker_ids(), vec![live]);
    }

    #[test]
    fn a_reconnecting_worker_replaces_its_earlier_connection() {
        let state = State::new();
        let id = Uuid::new_v4();

        let mut earlier = add_worker(&state, id);
        let _current = add_worker(&state, id);

        assert_eq!(state.worker_ids(), vec![id]);
        // The earlier connection's sender is gone, which ends its stream.
        assert!(matches!(
            earlier.try_recv(),
            Err(mpsc::error::TryRecvError::Disconnected)
        ));
    }

    #[tokio::test(start_paused = true)]
    async fn wait_for_workers_ends_once_all_are_connected() {
        let state = State::new();
        let ids = [Uuid::new_v4(), Uuid::new_v4()];
        let grace = Duration::from_secs(60);
        let start = tokio::time::Instant::now();

        let connect = async {
            let mut receivers = Vec::new();
            for id in ids {
                tokio::time::sleep(Duration::from_secs(1)).await;
                receivers.push(add_worker(&state, id));
            }
            receivers
        };
        tokio::join!(state.wait_for_workers(&ids, grace), connect);

        assert_eq!(start.elapsed(), Duration::from_secs(2));
    }

    #[tokio::test(start_paused = true)]
    async fn wait_for_workers_continues_without_missing_workers() {
        let state = State::new();
        let grace = Duration::from_secs(60);
        let start = tokio::time::Instant::now();

        // With another worker, only wait for the grace period.
        let receiver = add_worker(&state, Uuid::new_v4());
        state.wait_for_workers(&[Uuid::new_v4()], grace).await;
        assert_eq!(start.elapsed(), grace);
        drop(receiver);

        // Without any worker, wait until there is one.
        let connect = async {
            tokio::time::sleep(grace * 3).await;
            add_worker(&state, Uuid::new_v4())
        };
        let missing = [Uuid::new_v4()];
        tokio::join!(state.wait_for_workers(&missing, grace), connect);
        assert_eq!(start.elapsed(), grace * 4);
    }

    #[tokio::test]
    async fn a_job_uses_workers_that_connect_after_it_was_added() {
        let state = State::new();
        let job = state.add_job(Uuid::new_v4());
        let worker_id = Uuid::new_v4();
        let mut receiver = add_worker(&state, worker_id);

        let responder = async {
            let message = receiver.recv().await.expect("a WeightsRequest");
            state
                .set_fit_result(request_id(&message, worker_id), worker_update(1.0))
                .unwrap();
        };

        let (weights, ()) = tokio::time::timeout(Duration::from_secs(5), async {
            tokio::join!(job.get_weights(Uuid::new_v4()), responder)
        })
        .await
        .expect("must not hang");
        assert!(weights.is_ok());
    }
}
