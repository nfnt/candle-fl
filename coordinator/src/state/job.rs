//! Per-job orchestration of worker requests, and how the coordinator
//! notices a worker is no longer there.
//!
//! A round can't just wait forever for every worker: a disconnected or
//! killed worker would otherwise hang the whole job. But a fixed timeout
//! isn't a safe substitute, because training-round duration is genuinely
//! unbounded and unknowable in advance (CPU vs. GPU, dataset size), so any
//! hardcoded deadline is simultaneously too short (kills healthy slow
//! workers) and too long (doesn't actually keep the coordinator
//! responsive). Instead, liveness is bounded, not work:
//!
//! - **Disconnect detection** (primary, no configuration): each per-worker
//!   task races the worker's response against
//!   [`mpsc::Sender::closed`](tokio::sync::mpsc::Sender::closed), which
//!   resolves as soon as tonic drops the subscribe stream -- covering
//!   clean disconnects, crashes, and killed processes immediately.
//! - **Transport keepalive**, configured on the server/client in
//!   `bin/coordinator.rs` / `bin/worker.rs`: pings an idle connection so a
//!   half-open one (frozen host, dropped network) is torn down instead of
//!   looking alive forever. This bounds ping latency, not training time,
//!   so a fixed default is safe regardless of round length.
//! - **An optional overall deadline** (`Option<Duration>`, off by
//!   default), for anyone who explicitly wants a hard cap despite the
//!   above -- see the coordinator's `--worker-deadline-secs` flag.
//!
//! What none of this catches: a worker that's still connected but
//! internally wedged (e.g. stuck mid-epoch). That's indistinguishable from
//! "still training" without a heartbeat in the wire protocol, which is a
//! deliberately out-of-scope follow-up (see `worker::bin::worker`).
//!
//! See [`send_and_await`] for where these race together.
//!
//! A response can still arrive after the coordinator gave up on its worker.
//! Every request carries the ID of its round, so such a response can't be
//! mistaken for one to a later round, see [`Job::set_result`].

use std::{
    collections::{HashMap, hash_map::Entry},
    sync::{Arc, Mutex},
    time::Duration,
};

use candle_core::Tensor;
use tokio::{sync::oneshot, task};
use tracing::{debug, warn};
use uuid::Uuid;

use crate::{
    candlefl::{CoordinatorMessage, FitRequest, WeightsRequest, coordinator_message},
    state::{
        Error, RequestId, WorkerFitResult, WorkerUpdate,
        worker::{Worker, Workers},
    },
};

type Response = Result<WorkerUpdate, Error>;
type FitOutcome = (Worker, Response);

/// In-flight requests, keyed by the worker's ID.
type TaskMap = Arc<Mutex<HashMap<Uuid, Pending>>>;

struct Pending {
    round_id: Uuid,
    sender: oneshot::Sender<Response>,
}

/// One training run, and its requests to the connected workers.
pub struct Job {
    id: Uuid,
    workers: Workers,
    // Maximum time to wait for a single worker request, if any.
    deadline: Option<Duration>,
    // Shared with the
    // spawned request tasks, so that one giving up on its worker can remove
    // its own entry instead of leaving a stale sender behind.
    tasks: TaskMap,
}

impl Job {
    pub(super) fn new(id: Uuid, workers: Workers, deadline: Option<Duration>) -> Self {
        Self {
            id,
            workers,
            deadline,
            tasks: Arc::new(Mutex::new(HashMap::new())),
        }
    }

    #[must_use]
    pub const fn id(&self) -> Uuid {
        self.id
    }

    /// Request the initial weights from a single worker.
    ///
    /// The initial weights can be used to ensure that each worker starts
    /// training with the same weights.
    ///
    /// `round_id` identifies this request, like for `fit_round`.
    ///
    /// # Errors
    ///
    /// Returns an error if the job has no connected workers, or the worker
    /// disconnects, times out, or sends an invalid response.
    pub async fn get_weights(&self, round_id: Uuid) -> Result<HashMap<String, Tensor>, Error> {
        let job_id = self.id;

        let Some(worker) = self.workers.connected().into_iter().next() else {
            return Err(Error::NoWorkers(job_id));
        };

        let message = CoordinatorMessage {
            message: Some(coordinator_message::Message::WeightsRequest(
                WeightsRequest {
                    job_id: job_id.into(),
                    round_id: round_id.into(),
                },
            )),
        };

        let update = self.request(worker, round_id, message).await?;

        Ok(update.weights)
    }

    /// Perform a single round of training on all connected workers.
    ///
    /// Each worker uses the provided weights to train a model and returns
    /// the updated weights. The round succeeds as long as at least one
    /// worker returns updated weights; workers that fail or drop out are
    /// logged and skipped.
    ///
    /// `round_id` must be unique to this round. Reusing it means to repeat
    /// the same round with the same weights, for which a worker may respond
    /// with a result that it already has.
    ///
    /// # Errors
    ///
    /// Returns an error if the job has no connected workers, or every worker
    /// disconnects, errors, or times out during the round. If any of them
    /// disconnected, this is `Error::WorkersDisconnected`: repeating the round
    /// can succeed once they are connected again.
    pub async fn fit_round(
        &self,
        round_id: Uuid,
        weights: &HashMap<String, Tensor>,
    ) -> Result<Vec<WorkerFitResult>, Error> {
        let job_id = self.id;

        let workers = self.workers.connected();
        if workers.is_empty() {
            return Err(Error::NoWorkers(job_id));
        }

        let weights = safetensors::serialize(weights, None)
            .map_err(|e| Error::Candle(candle_core::Error::SafeTensor(e)))?;

        let mut join_set = task::JoinSet::new();

        for worker in workers {
            let message = CoordinatorMessage {
                message: Some(coordinator_message::Message::FitRequest(FitRequest {
                    job_id: job_id.into(),
                    weights: weights.clone(),
                    round_id: round_id.into(),
                })),
            };

            let response = self.request(worker.clone(), round_id, message);
            join_set.spawn(async move { (worker, response.await) });
        }

        collect_fit_results(job_id, join_set).await
    }

    /// Complete a pending request with a worker's response.
    ///
    /// Rejects a response to anything but the request that is currently
    /// pending for the worker, e.g. one that arrives after the coordinator
    /// gave up on the worker and moved on to another round.
    pub(super) fn set_result(&self, request: RequestId, update: WorkerUpdate) -> Result<(), Error> {
        self.complete(request, Ok(update))
    }

    /// Fail a pending request, because the worker's response was invalid.
    ///
    /// The worker is still connected and won't respond again, so without
    /// this the request would stay pending until the deadline, or forever if
    /// there is none.
    pub(super) fn reject_result(&self, request: RequestId, reason: String) -> Result<(), Error> {
        let worker_id = request.worker_id;
        self.complete(request, Err(Error::InvalidResponse { worker_id, reason }))
    }

    fn complete(&self, request: RequestId, response: Response) -> Result<(), Error> {
        let worker_id = request.worker_id;
        let pending = match self.tasks.lock().expect("tasks lock").entry(worker_id) {
            Entry::Vacant(_) => return Err(Error::UnknownCompleter(worker_id)),
            Entry::Occupied(entry) if entry.get().round_id != request.round_id => {
                return Err(Error::StaleRound(request));
            }
            Entry::Occupied(entry) => entry.remove(),
        };
        pending
            .sender
            .send(response)
            .map_err(|_| Error::ResultNotSet(worker_id))
    }

    /// Send a request to `worker`. The returned future waits for the
    /// response; the request is already registered as pending before it is
    /// first polled.
    fn request(
        &self,
        worker: Worker,
        round_id: Uuid,
        message: CoordinatorMessage,
    ) -> impl Future<Output = Response> + Send + use<> {
        let (sender, receiver) = oneshot::channel();
        let earlier = self
            .tasks
            .lock()
            .expect("tasks lock")
            .insert(worker.id(), Pending { round_id, sender });
        if earlier.is_some() {
            warn!(
                job_id = %self.id,
                worker_id = %worker.id(),
                "a request was already pending for this worker; the earlier one will never complete"
            );
        }

        let tasks = Arc::clone(&self.tasks);
        let deadline = self.deadline;
        let job_id = self.id;
        async move { send_and_await(worker, message, receiver, deadline, tasks, job_id).await }
    }
}

/// Send `message` to `worker` and wait for its response, whichever of these
/// happens first:
/// - the worker replies (validly or not, or its sender was dropped),
/// - the worker disconnects, i.e. `worker`'s outbound channel closes, or
/// - `timeout` elapses, if set.
///
/// On any non-success outcome, removes the pending entry from `tasks`, so a
/// late response from this worker surfaces as `Error::UnknownCompleter`.
async fn send_and_await(
    worker: Worker,
    message: CoordinatorMessage,
    mut receiver: oneshot::Receiver<Response>,
    timeout: Option<Duration>,
    tasks: TaskMap,
    job_id: Uuid,
) -> Response {
    let worker_id = worker.id();

    debug!(%job_id, %worker_id, addr = %worker.addr(), "sending message to worker");

    if let Err(error) = worker.sender().send(message).await {
        warn!(%job_id, %worker_id, %error, "failed to send message to worker");
        tasks.lock().expect("tasks lock").remove(&worker_id);
        return Err(Error::WorkerUnreachable(worker_id));
    }

    let result = tokio::select! {
        biased;
        result = &mut receiver => result.map_err(Error::Receive).flatten(),
        () = worker.sender().closed() => Err(Error::WorkerUnreachable(worker_id)),
        () = wait_deadline(timeout) => Err(Error::Timeout(worker_id)),
    };

    if result.is_err() {
        tasks.lock().expect("tasks lock").remove(&worker_id);
    }

    result
}

async fn wait_deadline(timeout: Option<Duration>) {
    match timeout {
        Some(duration) => tokio::time::sleep(duration).await,
        None => std::future::pending().await,
    }
}

/// Drain `join_set`, tolerating individual worker failures -- including a
/// worker task that panicked, which `JoinSet::join_all` would otherwise
/// propagate as a panic here, poisoning the whole round. Succeeds as long
/// as at least one worker returned weights.
async fn collect_fit_results(
    job_id: Uuid,
    mut join_set: task::JoinSet<FitOutcome>,
) -> Result<Vec<WorkerFitResult>, Error> {
    let mut succeeded = Vec::new();
    let mut failed = 0usize;
    let mut disconnected = false;

    while let Some(outcome) = join_set.join_next().await {
        match outcome {
            Ok((worker, Ok(update))) => succeeded.push(WorkerFitResult {
                worker_id: worker.id(),
                addr: worker.addr(),
                update,
            }),
            Ok((worker, Err(error))) => {
                warn!(
                    job_id = %job_id,
                    worker_id = %worker.id(),
                    %error,
                    "worker did not complete the fit round"
                );
                failed += 1;
                disconnected |= matches!(error, Error::WorkerUnreachable(_));
            }
            Err(join_error) => {
                warn!(job_id = %job_id, %join_error, "worker task panicked during fit round");
                failed += 1;
            }
        }
    }

    if succeeded.is_empty() {
        return Err(if disconnected {
            Error::WorkersDisconnected(job_id)
        } else {
            Error::AllWorkersFailed(job_id)
        });
    }
    if failed > 0 {
        warn!(
            job_id = %job_id,
            failed,
            succeeded = succeeded.len(),
            "federated round completed with worker failures"
        );
    }

    Ok(succeeded)
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use tokio::sync::mpsc;

    use super::*;
    use crate::test_util::{request_id, tensor_map, worker_update};

    const SHORT_DEADLINE: Option<Duration> = Some(Duration::from_millis(20));

    /// A worker whose channel is already closed, simulating one that
    /// disconnected before ever being sent a message.
    fn disconnected_worker(addr: &str) -> Worker {
        let (sender, receiver) = mpsc::channel(1);
        drop(receiver);
        Worker::new(Uuid::new_v4(), addr.parse().unwrap(), sender)
    }

    /// A worker paired with the receiving half of its channel, so a test can
    /// observe outbound messages and simulate a live connection.
    fn connected_worker(addr: &str) -> (Worker, mpsc::Receiver<CoordinatorMessage>) {
        let (sender, receiver) = mpsc::channel(4);
        (
            Worker::new(Uuid::new_v4(), addr.parse().unwrap(), sender),
            receiver,
        )
    }

    fn new_job(workers: Vec<Worker>, deadline: Option<Duration>) -> Job {
        let registry = Workers::new();
        for worker in workers {
            registry.add(worker);
        }
        Job::new(Uuid::new_v4(), registry, deadline)
    }

    #[tokio::test]
    async fn get_weights_no_workers_errors_immediately() {
        let job = new_job(vec![], None);
        let job_id = job.id();

        let err = job.get_weights(Uuid::new_v4()).await.unwrap_err();

        assert!(matches!(err, Error::NoWorkers(id) if id == job_id));
    }

    #[tokio::test]
    async fn request_to_a_disconnected_worker_errors_instead_of_hanging() {
        // It isn't listed as connected anymore, but can disconnect right
        // after the job looked up the connected workers.
        let worker = disconnected_worker("127.0.0.1:1");
        let worker_id = worker.id();
        let job = new_job(vec![], None);

        let request = job.request(worker, Uuid::new_v4(), CoordinatorMessage { message: None });
        let result = tokio::time::timeout(Duration::from_secs(5), request)
            .await
            .expect("must not hang");

        assert!(matches!(result, Err(Error::WorkerUnreachable(id)) if id == worker_id));
        assert!(job.tasks.lock().unwrap().is_empty());
    }

    #[tokio::test]
    async fn get_weights_disconnect_after_send_errors_instead_of_hanging() {
        let (worker, mut receiver) = connected_worker("127.0.0.1:1");
        let worker_id = worker.id();
        let job = new_job(vec![worker], None);

        let future = job.get_weights(Uuid::new_v4());

        // Receive the request, confirming the send succeeded, then drop the
        // receiving half to simulate the worker disconnecting before it
        // replies. This exercises the 'closed()' branch specifically,
        // rather than the immediate send failure covered by
        // 'request_to_a_disconnected_worker_errors_instead_of_hanging'.
        let responder = task::spawn(async move {
            receiver.recv().await.expect("a request");
            drop(receiver);
        });

        let result = tokio::time::timeout(Duration::from_secs(5), future)
            .await
            .expect("must not hang");

        responder.await.unwrap();
        assert!(matches!(result, Err(Error::WorkerUnreachable(id)) if id == worker_id));
    }

    #[tokio::test]
    async fn get_weights_success() {
        let (worker, mut receiver) = connected_worker("127.0.0.1:1");
        let worker_id = worker.id();
        let job = Arc::new(new_job(vec![worker], None));

        let future = job.get_weights(Uuid::new_v4());

        let responder_job = Arc::clone(&job);
        let responder = task::spawn(async move {
            let message = receiver.recv().await.expect("a request");
            responder_job
                .set_result(request_id(&message, worker_id), worker_update(1.0))
                .unwrap();
        });

        let result = tokio::time::timeout(Duration::from_secs(5), future)
            .await
            .expect("must not hang")
            .unwrap();

        responder.await.unwrap();
        assert_eq!(
            result.get("a").unwrap().to_vec1::<f64>().unwrap(),
            vec![1.0, 1.0]
        );
    }

    #[tokio::test]
    async fn get_weights_respects_deadline() {
        let (worker, _receiver) = connected_worker("127.0.0.1:1");
        // Keep the receiver alive (so the failure is a deadline, not a
        // disconnect) but never reply.
        let job = new_job(vec![worker], SHORT_DEADLINE);

        let future = job.get_weights(Uuid::new_v4());
        let result = tokio::time::timeout(Duration::from_secs(5), future)
            .await
            .expect("must not hang");

        assert!(matches!(result, Err(Error::Timeout(_))));
    }

    #[tokio::test]
    async fn fit_round_no_workers_errors_immediately() {
        let job = new_job(vec![], None);
        let job_id = job.id();

        let err = job
            .fit_round(Uuid::new_v4(), &tensor_map(1.0))
            .await
            .unwrap_err();

        assert!(matches!(err, Error::NoWorkers(id) if id == job_id));
    }

    #[tokio::test]
    async fn fit_round_all_workers_disconnecting_errors_instead_of_hanging() {
        let (a, mut a_rx) = connected_worker("127.0.0.1:1");
        let (b, mut b_rx) = connected_worker("127.0.0.1:2");
        let job = new_job(vec![a, b], None);

        let disconnect = task::spawn(async move {
            a_rx.recv().await.expect("a request");
            b_rx.recv().await.expect("a request");
        });

        let weights = tensor_map(1.0);
        let future = job.fit_round(Uuid::new_v4(), &weights);
        let result = tokio::time::timeout(Duration::from_secs(5), future)
            .await
            .expect("must not hang");

        disconnect.await.unwrap();
        assert!(matches!(result, Err(Error::WorkersDisconnected(id)) if id == job.id()));
    }

    #[tokio::test]
    async fn fit_round_tolerates_partial_failure() {
        let (good, mut good_rx) = connected_worker("127.0.0.1:1");
        let (bad, mut bad_rx) = connected_worker("127.0.0.1:2");
        let good_id = good.id();

        let job = Arc::new(new_job(vec![good, bad], None));

        let weights = tensor_map(1.0);
        let future = job.fit_round(Uuid::new_v4(), &weights);

        let responder_job = Arc::clone(&job);
        let responder = task::spawn(async move {
            bad_rx.recv().await.expect("a request");
            drop(bad_rx);
            let message = good_rx.recv().await.expect("a request");
            responder_job
                .set_result(request_id(&message, good_id), worker_update(2.0))
                .unwrap();
        });

        let result = tokio::time::timeout(Duration::from_secs(5), future)
            .await
            .expect("must not hang")
            .unwrap();

        responder.await.unwrap();
        assert_eq!(result.len(), 1);
        assert_eq!(result[0].worker_id, good_id);
        assert_eq!(
            result[0]
                .update
                .weights
                .get("a")
                .unwrap()
                .to_vec1::<f64>()
                .unwrap(),
            vec![2.0, 2.0]
        );
    }

    #[tokio::test]
    async fn fit_round_tolerates_a_panicking_worker_task() {
        // A worker task panicking (e.g. a bug in 'send_and_await') must not
        // poison the whole round the way 'JoinSet::join_all' would -- it
        // panics on the caller's task if any spawned task panicked.
        let job_id = Uuid::new_v4();
        let (good, _receiver) = connected_worker("127.0.0.1:1");
        let good_id = good.id();

        let mut join_set: task::JoinSet<FitOutcome> = task::JoinSet::new();
        join_set.spawn(async { panic!("simulated worker task panic") });
        join_set.spawn(async move { (good, Ok(worker_update(3.0))) });

        let result = tokio::time::timeout(
            Duration::from_secs(5),
            collect_fit_results(job_id, join_set),
        )
        .await
        .expect("must not hang")
        .unwrap();

        assert_eq!(result.len(), 1);
        assert_eq!(result[0].worker_id, good_id);
        assert_eq!(
            result[0]
                .update
                .weights
                .get("a")
                .unwrap()
                .to_vec1::<f64>()
                .unwrap(),
            vec![3.0, 3.0]
        );
    }

    #[tokio::test]
    async fn late_response_after_giveup_is_rejected() {
        let (worker, mut receiver) = connected_worker("127.0.0.1:1");
        let worker_id = worker.id();
        let job = new_job(vec![worker], SHORT_DEADLINE);
        let weights = tensor_map(1.0);

        let result = job.fit_round(Uuid::new_v4(), &weights).await;
        assert!(matches!(result, Err(Error::AllWorkersFailed(_))));

        let late = request_id(&receiver.recv().await.unwrap(), worker_id);
        let err = job.set_result(late, worker_update(99.0)).unwrap_err();
        assert!(matches!(err, Error::UnknownCompleter(id) if id == worker_id));

        // The response must not complete the next round either, and leave its
        // request pending.
        let next_round = job.fit_round(Uuid::new_v4(), &weights);
        let responses = async {
            let current = request_id(&receiver.recv().await.unwrap(), worker_id);
            let err = job.set_result(late, worker_update(99.0)).unwrap_err();
            assert!(matches!(err, Error::StaleRound(request) if request == late));
            job.set_result(current, worker_update(2.0)).unwrap();
        };
        let (results, ()) = tokio::join!(next_round, responses);
        assert_eq!(
            results.unwrap()[0].update.weights["a"]
                .to_vec1::<f64>()
                .unwrap(),
            vec![2.0, 2.0]
        );
    }
}
