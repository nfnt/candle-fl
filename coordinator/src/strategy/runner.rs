use std::{
    collections::HashMap,
    pin::Pin,
    sync::{Arc, Mutex, MutexGuard},
    task::{Context, Poll},
    time::Duration,
};

use candle_core::{Device, Tensor, safetensors::load_buffer};
use thiserror::Error as ThisError;
use tokio::{
    sync::broadcast,
    task::{AbortHandle, JoinError},
};
use tokio_stream::{self as stream, Stream, StreamExt, wrappers::BroadcastStream};
use tracing::{info, warn};
use uuid::Uuid;

use crate::{
    candlefl::RoundUpdate,
    checkpoint::{self, Checkpoint, CheckpointStore},
    state::{self, Job, State},
    strategy::{Error, RoundMetrics, RoundResult, Strategy},
};

/// How many rounds a client can fall behind before it starts to miss some.
const UPDATES_CAPACITY: usize = 16;

/// How long writing a checkpoint can delay the training.
const STORE_TIMEOUT: Duration = Duration::from_secs(5);

/// How long to wait before trying to save the end of a job again.
const RETRY_DELAY: Duration = Duration::from_secs(10);

/// Why a job ended before completing all of its rounds.
#[derive(Clone, Debug, PartialEq, Eq, ThisError)]
pub enum Failure {
    #[error("failed to train model: {0}")]
    Failed(String),
    #[error("the job was cancelled")]
    Cancelled,
}

type Update = Result<Arc<RoundUpdate>, Failure>;

/// A stream of a job's completed rounds, ending in an error if the job
/// failed. A client that is too slow to keep up misses rounds, but never the
/// last one.
pub struct RunStream {
    /// Known from the beginning, even before there are any updates.
    pub job_id: Uuid,
    updates: Pin<Box<dyn Stream<Item = Update> + Send>>,
}

impl RunStream {
    fn new(job_id: Uuid, updates: impl Stream<Item = Update> + Send + 'static) -> Self {
        Self {
            job_id,
            updates: Box::pin(updates),
        }
    }
}

impl Stream for RunStream {
    type Item = Update;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Update>> {
        self.updates.as_mut().poll_next(cx)
    }
}

/// The job that is currently running.
struct Run {
    job_id: Uuid,
    /// The job's progress, `None` until it has its initial weights.
    checkpoint: Option<Checkpoint>,
    /// The latest published round. This is behind `checkpoint` while that is
    /// being saved.
    latest: Option<Arc<RoundUpdate>>,
    updates: broadcast::Sender<Update>,
    task: AbortHandle,
}

impl Run {
    /// Stream the latest round, if any, followed by all later ones.
    fn follow(&self) -> RunStream {
        let latest = self.latest.clone().map(Ok);
        let later = BroadcastStream::new(self.updates.subscribe()).filter_map(Result::ok);
        RunStream::new(self.job_id, stream::iter(latest).chain(later))
    }
}

/// Runs at most one job at a time.
///
/// A running job is assumed to occupy every connected worker's resources, so
/// a second `start` while a job is running is rejected outright rather than
/// allowed to run concurrently and interleave training on the same workers.
///
/// With a `CheckpointStore`, a job survives a restart of the coordinator, see
/// `resume`. It then also continues when nobody follows it, as clients lose
/// their connection in a restart. Training has priority over checkpoints: if
/// the store fails, the job continues without it, and a restart loses the
/// rounds since the last successful checkpoint.
///
/// It also waits for its workers if it loses the connection to all of them,
/// while without a store, the job fails.
pub struct Runner<S> {
    strategy: Arc<S>,
    state: State,
    store: Option<Arc<dyn CheckpointStore>>,
    /// See `with_store`.
    grace: Duration,
    /// The final checkpoints of jobs for which saving it failed so far.
    unsaved: Arc<Mutex<HashMap<Uuid, Checkpoint>>>,
    /// `None` means idle. The lock is never held across an `await`.
    current: Arc<Mutex<Option<Run>>>,
}

// Not derived, as that would require 'S: Clone'.
impl<S> Clone for Runner<S> {
    fn clone(&self) -> Self {
        Self {
            strategy: Arc::clone(&self.strategy),
            state: self.state.clone(),
            store: self.store.clone(),
            grace: self.grace,
            unsaved: Arc::clone(&self.unsaved),
            current: Arc::clone(&self.current),
        }
    }
}

impl<S: Strategy> Runner<S> {
    /// A runner that keeps jobs in memory only.
    pub fn new(strategy: S, state: State) -> Self {
        Self {
            strategy: Arc::new(strategy),
            state,
            store: None,
            grace: Duration::ZERO,
            unsaved: Arc::default(),
            current: Arc::default(),
        }
    }

    /// A runner that checkpoints jobs to `store`.
    ///
    /// When a job's workers have to connect again, it waits for up to `grace`
    /// before it continues without the missing ones.
    pub fn with_store(
        strategy: S,
        state: State,
        store: Arc<dyn CheckpointStore>,
        grace: Duration,
    ) -> Self {
        Self {
            store: Some(store),
            grace,
            ..Self::new(strategy, state)
        }
    }

    /// Start a job over `num_rounds`.
    ///
    /// Without a store, the job stops early once nobody follows it anymore.
    /// This is only noticed at the end of a round, so until then, another
    /// `start` is still rejected.
    ///
    /// # Errors
    ///
    /// Returns an error if a job is already running.
    pub fn start(&self, num_rounds: u64) -> Result<RunStream, Error> {
        let job_id = Uuid::new_v4();
        let runner = self.clone();
        let updates = self.launch(job_id, None, async move {
            let job = runner.state.add_job(job_id);

            let weights = job.get_weights(Uuid::new_v4()).await?;
            let checkpoint = Checkpoint {
                job_id,
                num_rounds,
                latest: Arc::new(to_update(job_id, 0, &weights, None)?),
                next_round_id: Uuid::new_v4(),
                worker_ids: runner.state.worker_ids(),
                end: None,
            };
            runner.record(checkpoint.clone()).await;

            runner.run(&job, checkpoint, weights).await
        })?;
        info!(%job_id, num_rounds, "started job");
        Ok(updates)
    }

    /// Resume the job that was running when the coordinator stopped, if any.
    /// Returns its ID.
    ///
    /// The job continues in the background, after waiting for the workers that
    /// it had to connect again. It then repeats the request for the
    /// interrupted round. Workers that finished this round in the meantime
    /// respond with the result that they have.
    ///
    /// # Errors
    ///
    /// Returns an error if the store can't be read, or a job is already
    /// running.
    pub async fn resume(&self) -> Result<Option<Uuid>, Error> {
        let Some(store) = &self.store else {
            return Ok(None);
        };
        let Some(checkpoint) = store.load_active().await? else {
            return Ok(None);
        };

        let job_id = checkpoint.job_id;
        let completed = checkpoint.latest.round;
        let runner = self.clone();
        // Clients can follow it with 'attach'.
        let _updates = self.launch(job_id, Some(checkpoint.clone()), async move {
            let job = runner.state.add_job(job_id);
            let weights = load_buffer(&checkpoint.latest.weights, &Device::Cpu)?;

            if completed < checkpoint.num_rounds {
                info!(%job_id, workers = checkpoint.worker_ids.len(), "waiting for workers");
                runner
                    .state
                    .wait_for_workers(&checkpoint.worker_ids, runner.grace)
                    .await;
            }

            runner.run(&job, checkpoint, weights).await
        })?;
        info!(%job_id, completed, "resumed job");
        Ok(Some(job_id))
    }

    /// Follow a job, beginning with its latest completed round. Without a
    /// `job_id`, this is the running job.
    ///
    /// With a store, this also works for a job that ended, given its ID.
    ///
    /// # Errors
    ///
    /// Returns an error if the job is unknown, no `job_id` is given while no
    /// job is running, or the store can't be read.
    pub async fn attach(&self, job_id: Option<Uuid>) -> Result<RunStream, Error> {
        if let Some(updates) = self.follow_current(job_id) {
            return Ok(updates);
        }
        let job_id = job_id.ok_or(Error::NotRunning)?;

        let unsaved = self.unsaved().get(&job_id).cloned();
        let checkpoint = match (unsaved, &self.store) {
            (Some(checkpoint), _) => Some(checkpoint),
            (None, Some(store)) => store.load(job_id).await?,
            (None, None) => None,
        }
        .ok_or(Error::UnknownJob(job_id))?;

        let failure = match checkpoint.end {
            Some(end) => end.err(),
            // It ended, but the coordinator stopped before that was saved.
            // Meanwhile, another job was started, so it wasn't resumed.
            None => Some(Failure::Failed("the job was interrupted".to_string())),
        };
        let updates = [Ok(checkpoint.latest)].into_iter().chain(failure.map(Err));
        Ok(RunStream::new(job_id, stream::iter(updates)))
    }

    /// Stop a running job, and wait until it has ended. Without a `job_id`,
    /// this is whichever job is running. Returns the job's ID.
    ///
    /// # Errors
    ///
    /// Returns an error if the job isn't running.
    pub async fn cancel(&self, job_id: Option<Uuid>) -> Result<Uuid, Error> {
        let mut updates = self
            .follow_current(job_id)
            .ok_or_else(|| job_id.map_or(Error::NotRunning, Error::UnknownJob))?;
        let job_id = updates.job_id;
        if let Some(run) = self.lock().as_ref().filter(|run| run.job_id == job_id) {
            run.task.abort();
        }
        while updates.next().await.is_some() {}
        Ok(job_id)
    }

    /// Follow the current job, if it has the given ID, if any.
    fn follow_current(&self, job_id: Option<Uuid>) -> Option<RunStream> {
        self.lock()
            .as_ref()
            .filter(|run| job_id.is_none_or(|job_id| run.job_id == job_id))
            .map(Run::follow)
    }

    /// Make `run` the current job's task, unless there already is one.
    fn launch(
        &self,
        job_id: Uuid,
        checkpoint: Option<Checkpoint>,
        run: impl Future<Output = Result<(), Error>> + Send + 'static,
    ) -> Result<RunStream, Error> {
        let mut current = self.lock();
        if let Some(run) = current.as_ref() {
            return Err(Error::AlreadyRunning(run.job_id));
        }

        // This can't publish anything before 'current' is set, as that
        // requires the lock.
        let task = tokio::spawn(run);
        let run = Run {
            job_id,
            latest: checkpoint.as_ref().map(|c| Arc::clone(&c.latest)),
            checkpoint,
            updates: broadcast::Sender::new(UPDATES_CAPACITY),
            task: task.abort_handle(),
        };
        let updates = run.follow();
        *current = Some(run);
        drop(current);

        let runner = self.clone();
        tokio::spawn(async move { runner.finish(job_id, task.await).await });

        Ok(updates)
    }

    /// Perform the remaining rounds after `checkpoint`.
    async fn run(
        &self,
        job: &Job,
        mut checkpoint: Checkpoint,
        mut weights: HashMap<String, Tensor>,
    ) -> Result<(), Error> {
        let job_id = job.id();

        for round in checkpoint.latest.round + 1..=checkpoint.num_rounds {
            if self.store.is_none() && !self.is_followed() {
                return Err(Error::NotFollowed);
            }

            info!(%job_id, "starting round {round}");
            let result = self.round(job, &checkpoint, &weights).await?;
            weights = result.weights;

            checkpoint = Checkpoint {
                latest: Arc::new(to_update(job_id, round, &weights, Some(result.metrics))?),
                next_round_id: Uuid::new_v4(),
                worker_ids: self.state.worker_ids(),
                ..checkpoint
            };
            self.record(checkpoint.clone()).await;
        }

        Ok(())
    }

    /// Perform the next round after `checkpoint`. With a store, repeat it for
    /// as long as it fails because of lost connections.
    async fn round(
        &self,
        job: &Job,
        checkpoint: &Checkpoint,
        weights: &HashMap<String, Tensor>,
    ) -> Result<RoundResult, Error> {
        loop {
            // Repeating it with the same ID lets workers continue with it, or
            // send the result that they have.
            let result = self
                .strategy
                .round(job, checkpoint.next_round_id, weights)
                .await;

            match result {
                Err(Error::State(
                    error @ (state::Error::NoWorkers(_) | state::Error::WorkersDisconnected(_)),
                )) if self.store.is_some() => {
                    warn!(job_id = %job.id(), %error, "waiting for workers to repeat the round");
                    self.state
                        .wait_for_workers(&checkpoint.worker_ids, self.grace)
                        .await;
                }
                result => return result,
            }
        }
    }

    fn is_followed(&self) -> bool {
        self.lock()
            .as_ref()
            .is_some_and(|run| run.updates.receiver_count() > 0)
    }

    /// Save the current job's progress, and send it to everyone following
    /// the job.
    async fn record(&self, checkpoint: Checkpoint) {
        // Before saving it: if the job is cancelled while doing so, 'finish'
        // must not replace it with the previous round.
        if let Some(run) = self.lock().as_mut() {
            run.checkpoint = Some(checkpoint.clone());
        }

        if let Some(store) = &self.store
            && let Err(error) = with_timeout(store.save(&checkpoint)).await
        {
            warn!(
                job_id = %checkpoint.job_id,
                round = checkpoint.latest.round,
                %error,
                "failed to save checkpoint; a restart would lose this round"
            );
        }

        if let Some(run) = self.lock().as_mut() {
            run.latest = Some(Arc::clone(&checkpoint.latest));
            // Fails if nobody is following the job.
            let _ = run.updates.send(Ok(checkpoint.latest));
        }
    }

    /// Clean up after a job, regardless of why its task ended -- including a
    /// panic.
    ///
    /// This is the only place that marks a job as ended in the store. When
    /// the coordinator is stopped, it isn't reached, and the job gets
    /// resumed.
    async fn finish(&self, job_id: Uuid, result: Result<Result<(), Error>, JoinError>) {
        let end = match result {
            Ok(Ok(())) => Ok(()),
            Ok(Err(error)) => Err(Failure::Failed(error.to_string())),
            Err(error) if error.is_cancelled() => Err(Failure::Cancelled),
            Err(error) => Err(Failure::Failed(error.to_string())),
        };
        match &end {
            Ok(()) => info!(%job_id, "finished job"),
            Err(failure) => warn!(%job_id, %failure, "job ended early"),
        }

        self.state.remove_job(job_id);

        let checkpoint = self.lock().as_ref().and_then(|run| run.checkpoint.clone());
        if let (Some(store), Some(checkpoint)) = (&self.store, checkpoint) {
            let end = Some(end.clone());
            self.save_end(Arc::clone(store), Checkpoint { end, ..checkpoint })
                .await;
        }

        // Become idle first: once a client sees the end of its stream, it
        // can start the next job.
        let run = self.lock().take();
        if let (Some(run), Err(failure)) = (run, end) {
            // Nobody might be left to report this to.
            let _ = run.updates.send(Err(failure));
        }
    }

    /// Save the checkpoint of a job that ended. If that fails, keep trying in
    /// the background: otherwise, a restart would resume the job.
    async fn save_end(&self, store: Arc<dyn CheckpointStore>, checkpoint: Checkpoint) {
        let job_id = checkpoint.job_id;
        let Err(error) = with_timeout(store.finish(&checkpoint)).await else {
            return;
        };
        warn!(%job_id, %error, "failed to save the end of the job; trying again in the background");

        self.unsaved().insert(job_id, checkpoint.clone());
        let runner = self.clone();
        tokio::spawn(async move {
            loop {
                tokio::time::sleep(RETRY_DELAY).await;
                if with_timeout(store.finish(&checkpoint)).await.is_ok() {
                    info!(%job_id, "saved the end of the job");
                    runner.unsaved().remove(&job_id);
                    return;
                }
            }
        });
    }

    fn unsaved(&self) -> MutexGuard<'_, HashMap<Uuid, Checkpoint>> {
        self.unsaved.lock().expect("unsaved checkpoints lock")
    }

    fn lock(&self) -> MutexGuard<'_, Option<Run>> {
        self.current.lock().expect("current run lock")
    }
}

async fn with_timeout(
    operation: impl Future<Output = Result<(), checkpoint::Error>>,
) -> Result<(), checkpoint::Error> {
    tokio::time::timeout(STORE_TIMEOUT, operation)
        .await
        .unwrap_or(Err(checkpoint::Error::Timeout))
}

fn to_update(
    job_id: Uuid,
    round: u64,
    weights: &HashMap<String, Tensor>,
    metrics: Option<RoundMetrics>,
) -> Result<RoundUpdate, Error> {
    Ok(RoundUpdate {
        job_id: job_id.to_string(),
        round,
        weights: safetensors::serialize(weights, None)?,
        metrics: metrics.map(Into::into),
    })
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicBool, Ordering};

    use super::*;
    use crate::{
        checkpoint::MemoryStore,
        state::{RequestId, WorkerUpdate},
        test_util::{ScriptedStrategy, Step, checkpoint, spawn_worker, value_of},
    };

    /// A runner with one worker, whose initial weights are
    /// `tensor_map(0.0)`.
    fn runner() -> (Runner<ScriptedStrategy>, ScriptedStrategy, State) {
        let state = State::new();
        spawn_worker(&state, 0.0);
        let strategy = ScriptedStrategy::default();
        (
            Runner::new(strategy.clone(), state.clone()),
            strategy,
            state,
        )
    }

    async fn next(stream: &mut RunStream) -> Option<Update> {
        tokio::time::timeout(Duration::from_secs(5), stream.next())
            .await
            .expect("must not hang")
    }

    async fn collect(mut stream: RunStream) -> Vec<Update> {
        let mut updates = Vec::new();
        while let Some(update) = next(&mut stream).await {
            updates.push(update);
        }
        updates
    }

    fn rounds(updates: &[Update]) -> Vec<u64> {
        updates
            .iter()
            .filter_map(|update| update.as_ref().ok())
            .map(|update| update.round)
            .collect()
    }

    fn job_id(update: &Update) -> Uuid {
        update.as_ref().unwrap().job_id.parse().unwrap()
    }

    #[tokio::test]
    async fn each_round_starts_from_the_previous_round_s_weights() {
        let (runner, strategy, _state) = runner();
        strategy.then([Step::Return(1.0), Step::Return(2.0)]);

        let updates = collect(runner.start(2).unwrap()).await;

        assert_eq!(rounds(&updates), vec![0, 1, 2]);
        let values: Vec<f64> = updates
            .iter()
            .map(|update| value_of(&update.as_ref().unwrap().weights))
            .collect();
        assert_eq!(values, vec![0.0, 1.0, 2.0]);
        assert!(updates[0].as_ref().unwrap().metrics.is_none());
        assert!(updates[1].as_ref().unwrap().metrics.is_some());

        let calls = strategy.calls();
        assert_eq!(calls[0].1, 0.0);
        assert_eq!(calls[1].1, 1.0);
        assert_ne!(calls[0].0, calls[1].0, "every round has its own ID");
    }

    #[tokio::test]
    async fn zero_rounds_only_reports_the_initial_weights() {
        let (runner, strategy, _state) = runner();

        let updates = collect(runner.start(0).unwrap()).await;

        assert_eq!(rounds(&updates), vec![0]);
        assert!(strategy.calls().is_empty());
    }

    #[tokio::test]
    async fn a_second_start_is_rejected_while_a_job_is_running() {
        let (runner, strategy, _state) = runner();

        let mut first = runner.start(1).unwrap();
        let update = next(&mut first).await.unwrap();

        let busy = runner.start(1).err().unwrap();
        assert!(matches!(busy, Error::AlreadyRunning(id) if id == job_id(&update)));

        // Once the stream has ended, the next job can start.
        strategy.then([Step::Return(1.0)]);
        collect(first).await;
        assert!(runner.start(1).is_ok());
    }

    #[tokio::test]
    async fn a_failed_job_streams_every_update_before_its_failure() {
        let (runner, strategy, _state) = runner();
        strategy.then([Step::Return(1.0), Step::Fail]);

        let updates = collect(runner.start(3).unwrap()).await;

        assert_eq!(updates.len(), 3);
        assert_eq!(rounds(&updates), vec![0, 1]);
        assert!(matches!(updates[2], Err(Failure::Failed(_))));
        assert!(runner.start(1).is_ok());
    }

    #[tokio::test]
    async fn a_panic_fails_the_job_and_cleans_up() {
        let (runner, strategy, state) = runner();
        strategy.then([Step::Panic]);

        let updates = collect(runner.start(1).unwrap()).await;

        assert_eq!(updates.len(), 2);
        assert!(matches!(updates[1], Err(Failure::Failed(_))));
        assert!(runner.start(1).is_ok());

        let job_id = job_id(&updates[0]);
        let request = RequestId {
            job_id,
            round_id: Uuid::new_v4(),
            worker_id: Uuid::new_v4(),
        };
        let update = WorkerUpdate {
            weights: HashMap::new(),
            metrics: None,
        };
        let err = state.set_fit_result(request, update).unwrap_err();
        assert!(
            matches!(err, crate::state::Error::UnknownJob(id) if id == job_id),
            "expected the job to have been removed, got {err:?}"
        );
    }

    #[tokio::test]
    async fn a_job_stops_once_nobody_follows_it() {
        let (runner, strategy, _state) = runner();

        let mut stream = runner.start(5).unwrap();
        next(&mut stream).await.unwrap().unwrap();
        drop(stream);
        strategy.then([Step::Return(1.0)]);

        tokio::time::timeout(Duration::from_secs(5), async {
            while runner.start(1).is_err() {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("the job to stop");
        assert_eq!(strategy.calls().len(), 1);
    }

    #[tokio::test]
    async fn attach_begins_with_the_latest_round() {
        let (runner, strategy, _state) = runner();
        strategy.then([Step::Return(1.0)]);

        let mut first = runner.start(2).unwrap();
        next(&mut first).await.unwrap().unwrap();
        let round_1 = next(&mut first).await.unwrap();

        let second = runner.attach(Some(job_id(&round_1))).await.unwrap();
        strategy.then([Step::Return(2.0)]);

        assert_eq!(rounds(&collect(second).await), vec![1, 2]);
        assert_eq!(rounds(&collect(first).await), vec![2]);
    }

    #[tokio::test]
    async fn attach_to_an_unknown_job_errors() {
        let (runner, _strategy, _state) = runner();
        let _running = runner.start(1).unwrap();

        let err = runner.attach(Some(Uuid::new_v4())).await.err().unwrap();

        assert!(matches!(err, Error::UnknownJob(_)));
    }

    #[tokio::test]
    async fn cancel_ends_the_job() {
        let (runner, _strategy, _state) = runner();
        let mut stream = runner.start(1).unwrap();
        let job_id = job_id(&next(&mut stream).await.unwrap());

        tokio::time::timeout(Duration::from_secs(5), runner.cancel(Some(job_id)))
            .await
            .expect("must not hang")
            .unwrap();

        assert_eq!(collect(stream).await, vec![Err(Failure::Cancelled)]);
        assert!(matches!(
            runner.cancel(Some(job_id)).await,
            Err(Error::UnknownJob(_))
        ));
        assert!(runner.start(1).is_ok());
    }

    #[tokio::test]
    async fn a_job_without_weights_can_be_found_and_cancelled() {
        let state = State::new();
        // A worker that never responds.
        let (sender, _receiver) = tokio::sync::mpsc::channel(4);
        state.add_worker(Uuid::new_v4(), "127.0.0.1:1".parse().unwrap(), sender);
        let runner = Runner::new(ScriptedStrategy::default(), state);

        let job_id = runner.start(1).unwrap().job_id;

        let attached = runner.attach(None).await.unwrap();
        assert_eq!(attached.job_id, job_id);
        let cancelled = tokio::time::timeout(Duration::from_secs(5), runner.cancel(None))
            .await
            .expect("must not hang")
            .unwrap();
        assert_eq!(cancelled, job_id);
        assert_eq!(collect(attached).await, vec![Err(Failure::Cancelled)]);
    }

    #[tokio::test]
    async fn without_an_id_a_job_has_to_be_running() {
        let store = MemoryStore::default();
        let (runner, _strategy) = runner_with(store);
        // A job that ended isn't used instead.
        collect(runner.start(0).unwrap()).await;

        assert!(matches!(runner.attach(None).await, Err(Error::NotRunning)));
        assert!(matches!(runner.cancel(None).await, Err(Error::NotRunning)));
    }

    /// Like `runner`, with checkpoints in `store`.
    fn runner_with(store: impl CheckpointStore) -> (Runner<ScriptedStrategy>, ScriptedStrategy) {
        let state = State::new();
        spawn_worker(&state, 0.0);
        let strategy = ScriptedStrategy::default();
        let runner = Runner::with_store(strategy.clone(), state, Arc::new(store), Duration::ZERO);
        (runner, strategy)
    }

    /// Wait until the runner is idle.
    async fn idle<S: Strategy>(runner: &Runner<S>) {
        tokio::time::timeout(Duration::from_secs(5), async {
            while runner.lock().is_some() {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("the job to end");
    }

    #[tokio::test]
    async fn resume_continues_after_the_checkpoint() {
        let store = MemoryStore::default();
        let checkpoint = checkpoint();
        store.save(&checkpoint).await.unwrap();
        let (runner, strategy) = runner_with(store.clone());

        let resumed = runner.resume().await.unwrap();
        assert_eq!(resumed, Some(checkpoint.job_id));
        assert!(matches!(runner.start(1), Err(Error::AlreadyRunning(_))));

        let updates = runner.attach(Some(checkpoint.job_id)).await.unwrap();
        strategy.then([Step::Return(2.0), Step::Return(3.0)]);
        assert_eq!(rounds(&collect(updates).await), vec![1, 2, 3]);

        // The interrupted round has to be requested with its original ID and
        // weights, so that workers can send a result they already have.
        let calls = strategy.calls();
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0], (checkpoint.next_round_id, 1.0));

        assert_eq!(store.load_active().await.unwrap(), None);
        assert_eq!(runner.resume().await.unwrap(), None);
    }

    #[tokio::test]
    async fn resume_after_the_last_round_completes_without_workers() {
        let store = MemoryStore::default();
        let checkpoint = Checkpoint {
            num_rounds: 1,
            ..checkpoint()
        };
        store.save(&checkpoint).await.unwrap();
        let strategy = ScriptedStrategy::default();
        let runner = Runner::with_store(
            strategy,
            State::new(),
            Arc::new(store.clone()),
            Duration::ZERO,
        );

        runner.resume().await.unwrap();
        idle(&runner).await;

        let saved = store.load(checkpoint.job_id).await.unwrap().unwrap();
        assert_eq!(saved.end, Some(Ok(())));
    }

    #[tokio::test]
    async fn every_round_is_saved_before_it_is_published() {
        let store = MemoryStore::default();
        let (runner, strategy) = runner_with(store.clone());

        let mut updates = runner.start(2).unwrap();
        for round in 0..=1 {
            let update = next(&mut updates).await.unwrap().unwrap();
            assert_eq!(update.round, round);
            let saved = store.load_active().await.unwrap().unwrap();
            assert_eq!(saved.latest, update);
            assert_eq!(saved.worker_ids.len(), 1);

            strategy.then([Step::Return(1.0)]);
            while strategy.calls().len() <= usize::try_from(round).unwrap() {
                tokio::task::yield_now().await;
            }
            let calls = strategy.calls();
            if round == 0 {
                assert_eq!(calls[0].0, saved.next_round_id);
            }
        }
    }

    #[tokio::test]
    async fn with_a_store_a_job_continues_when_nobody_follows_it() {
        let store = MemoryStore::default();
        let (runner, strategy) = runner_with(store.clone());

        let mut updates = runner.start(2).unwrap();
        let job_id = job_id(&next(&mut updates).await.unwrap());
        drop(updates);
        strategy.then([Step::Return(1.0), Step::Return(2.0)]);
        idle(&runner).await;

        let updates = collect(runner.attach(Some(job_id)).await.unwrap()).await;
        assert_eq!(rounds(&updates), vec![2]);
        assert_eq!(updates.len(), 1);
    }

    #[tokio::test]
    async fn attach_to_a_stored_job_reports_its_failure() {
        let store = MemoryStore::default();
        let (runner, strategy) = runner_with(store.clone());
        strategy.then([Step::Return(1.0), Step::Panic]);

        let live = collect(runner.start(2).unwrap()).await;
        assert_eq!(store.load_active().await.unwrap(), None);

        let stored = collect(runner.attach(Some(job_id(&live[0]))).await.unwrap()).await;
        assert_eq!(stored.len(), 2);
        assert_eq!(stored, live[1..]);
        assert!(matches!(stored[1], Err(Failure::Failed(_))));
    }

    #[tokio::test]
    async fn a_cancelled_job_is_not_resumed() {
        let store = MemoryStore::default();
        let (runner, _strategy) = runner_with(store.clone());

        let mut updates = runner.start(2).unwrap();
        let job_id = job_id(&next(&mut updates).await.unwrap());
        runner.cancel(Some(job_id)).await.unwrap();

        assert_eq!(store.load_active().await.unwrap(), None);
        let saved = store.load(job_id).await.unwrap().unwrap();
        assert_eq!(saved.end, Some(Err(Failure::Cancelled)));
    }

    /// A store that can be made to fail or hang on every write.
    #[derive(Clone, Default)]
    struct UnreliableStore {
        store: MemoryStore,
        fails: Arc<AtomicBool>,
        hangs: Arc<AtomicBool>,
    }

    impl UnreliableStore {
        async fn check(&self) -> Result<(), checkpoint::Error> {
            if self.hangs.load(Ordering::Relaxed) {
                std::future::pending::<()>().await;
            }
            if self.fails.load(Ordering::Relaxed) {
                return Err(checkpoint::Error::Store("unavailable".into()));
            }
            Ok(())
        }
    }

    #[tonic::async_trait]
    impl CheckpointStore for UnreliableStore {
        async fn save(&self, checkpoint: &Checkpoint) -> Result<(), checkpoint::Error> {
            self.check().await?;
            self.store.save(checkpoint).await
        }

        async fn finish(&self, checkpoint: &Checkpoint) -> Result<(), checkpoint::Error> {
            self.check().await?;
            self.store.finish(checkpoint).await
        }

        async fn load(&self, job_id: Uuid) -> Result<Option<Checkpoint>, checkpoint::Error> {
            self.store.load(job_id).await
        }

        async fn load_active(&self) -> Result<Option<Checkpoint>, checkpoint::Error> {
            self.store.load_active().await
        }
    }

    // With time paused, timeouts and delays elapse immediately.
    #[tokio::test(start_paused = true)]
    async fn a_job_continues_without_its_store() {
        let store = UnreliableStore::default();
        let (runner, strategy) = runner_with(store.clone());

        let mut updates = runner.start(3).unwrap();
        let job_id = job_id(&updates.next().await.unwrap());

        store.fails.store(true, Ordering::Relaxed);
        strategy.then([Step::Return(1.0)]);
        assert_eq!(updates.next().await.unwrap().unwrap().round, 1);
        store.hangs.store(true, Ordering::Relaxed);
        strategy.then([Step::Return(2.0)]);
        assert_eq!(updates.next().await.unwrap().unwrap().round, 2);
        strategy.then([Step::Return(3.0)]);
        assert_eq!(updates.next().await.unwrap().unwrap().round, 3);
        assert!(updates.next().await.is_none());

        let saved = store.load_active().await.unwrap().unwrap();
        assert_eq!(saved.latest.round, 0, "the last successful checkpoint");
        // Attaching returns the actual end of the job nevertheless.
        let updates: Vec<_> = runner.attach(Some(job_id)).await.unwrap().collect().await;
        assert_eq!(updates.len(), 1);
        assert_eq!(rounds(&updates), vec![3]);

        // The end of the job is saved once the store is available again.
        store.hangs.store(false, Ordering::Relaxed);
        store.fails.store(false, Ordering::Relaxed);
        tokio::time::sleep(RETRY_DELAY + STORE_TIMEOUT).await;
        assert_eq!(store.load_active().await.unwrap(), None);
        assert!(runner.unsaved().is_empty());
        let saved = store.load(job_id).await.unwrap().unwrap();
        assert_eq!(saved.latest.round, 3);
        assert_eq!(saved.end, Some(Ok(())));
    }

    #[tokio::test(start_paused = true)]
    async fn cancelling_during_a_save_keeps_the_completed_round() {
        let store = UnreliableStore::default();
        let (runner, strategy) = runner_with(store.clone());
        let mut updates = runner.start(3).unwrap();
        let job_id = job_id(&updates.next().await.unwrap());

        store.hangs.store(true, Ordering::Relaxed);
        strategy.then([Step::Return(1.0)]);
        // Until round 1 is being saved. It isn't published yet.
        let progress = || runner.lock().as_ref()?.checkpoint.clone();
        while progress().unwrap().latest.round == 0 {
            tokio::task::yield_now().await;
        }
        let attached = runner.attach(Some(job_id)).await.unwrap().next().await;
        assert_eq!(attached.unwrap().unwrap().round, 0);

        store.hangs.store(false, Ordering::Relaxed);
        runner.cancel(Some(job_id)).await.unwrap();

        let saved = store.load(job_id).await.unwrap().unwrap();
        assert_eq!(saved.latest.round, 1);
        assert_eq!(saved.end, Some(Err(Failure::Cancelled)));
    }

    #[tokio::test]
    async fn a_job_that_stops_unfollowed_does_not_look_completed() {
        let (runner, _strategy, state) = runner();
        // A run whose task is controlled by this test.
        let checkpoint = checkpoint();
        let job_id = checkpoint.job_id;
        let (stopped_tx, stopped) = tokio::sync::oneshot::channel();
        let (continue_tx, continued) = tokio::sync::oneshot::channel::<()>();
        let updates = runner
            .launch(job_id, Some(checkpoint.clone()), {
                let runner = runner.clone();
                async move {
                    let job = state.add_job(job_id);
                    let result = runner.run(&job, checkpoint, HashMap::new()).await;
                    stopped_tx.send(()).unwrap();
                    continued.await.unwrap();
                    result
                }
            })
            .unwrap();
        drop(updates);
        stopped.await.unwrap();

        // Too late to keep the job running, but before it was cleaned up.
        let late = runner.attach(Some(job_id)).await.unwrap();
        continue_tx.send(()).unwrap();

        let updates = collect(late).await;
        assert_eq!(rounds(&updates), vec![1]);
        assert!(matches!(updates[1], Err(Failure::Failed(_))));
    }

    #[tokio::test]
    async fn a_round_is_repeated_after_losing_every_worker() {
        let store = MemoryStore::default();
        let (runner, strategy) = runner_with(store);
        strategy.then([Step::Disconnect, Step::Return(1.0)]);

        let updates = collect(runner.start(1).unwrap()).await;

        assert_eq!(updates.len(), 2);
        assert_eq!(rounds(&updates), vec![0, 1]);
        let calls = strategy.calls();
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0], calls[1], "the same ID and weights");
    }

    #[tokio::test]
    async fn without_a_store_losing_every_worker_fails_the_job() {
        let (runner, strategy, _state) = runner();
        strategy.then([Step::Disconnect]);

        let updates = collect(runner.start(1).unwrap()).await;

        assert!(matches!(updates[1], Err(Failure::Failed(_))));
    }
}
