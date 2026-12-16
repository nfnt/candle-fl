use std::{
    collections::HashMap,
    pin::Pin,
    sync::{Arc, Mutex, MutexGuard},
    task::{Context, Poll},
};

use candle_core::Tensor;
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
    state::{Job, State},
    strategy::{Error, RoundMetrics, Strategy},
};

/// How many rounds a client can fall behind before it starts to miss some.
const UPDATES_CAPACITY: usize = 16;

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
    latest: Option<Arc<RoundUpdate>>,
    updates: broadcast::Sender<Update>,
    task: AbortHandle,
}

impl Run {
    /// Stream the latest round, if any, followed by all later ones.
    fn follow(&self) -> RunStream {
        let later = BroadcastStream::new(self.updates.subscribe()).filter_map(Result::ok);
        let latest = self.latest.clone().map(Ok);
        RunStream::new(self.job_id, stream::iter(latest).chain(later))
    }
}

/// Runs at most one job at a time.
///
/// A running job is assumed to occupy every connected worker's resources, so
/// a second `start` while a job is running is rejected outright rather than
/// allowed to run concurrently and interleave training on the same workers.
pub struct Runner<S> {
    strategy: Arc<S>,
    state: State,
    /// `None` means idle. The lock is never held across an `await`.
    current: Arc<Mutex<Option<Run>>>,
}

// Not derived, as that would require 'S: Clone'.
impl<S> Clone for Runner<S> {
    fn clone(&self) -> Self {
        Self {
            strategy: Arc::clone(&self.strategy),
            state: self.state.clone(),
            current: Arc::clone(&self.current),
        }
    }
}

impl<S: Strategy> Runner<S> {
    pub fn new(strategy: S, state: State) -> Self {
        Self {
            strategy: Arc::new(strategy),
            state,
            current: Arc::default(),
        }
    }

    /// Start a job over `num_rounds`.
    ///
    /// The job stops early once nobody follows it anymore. This is only
    /// noticed at the end of a round, so until then, another `start` is
    /// still rejected.
    ///
    /// # Errors
    ///
    /// Returns an error if a job is already running.
    pub fn start(&self, num_rounds: u64) -> Result<RunStream, Error> {
        let mut current = self.lock();

        if let Some(run) = current.as_ref() {
            return Err(Error::AlreadyRunning(run.job_id));
        }

        let job_id = Uuid::new_v4();
        info!(%job_id, num_rounds, "starting job");

        // The task can't make progress with its updates before 'current' is
        // set, as that requires the lock.
        let task = tokio::spawn({
            let runner = self.clone();
            async move {
                let job = runner.state.add_job(job_id);
                runner.run(&job, num_rounds).await
            }
        });
        let run = Run {
            job_id,
            latest: None,
            updates: broadcast::Sender::new(UPDATES_CAPACITY),
            task: task.abort_handle(),
        };
        let updates = run.follow();
        *current = Some(run);
        drop(current);

        let runner = self.clone();
        tokio::spawn(async move { runner.finish(job_id, task.await) });

        Ok(updates)
    }

    /// Follow a job, beginning with its latest completed round. Without a
    /// `job_id`, this is the running job.
    ///
    /// # Errors
    ///
    /// Returns an error if the job isn't running.
    pub fn attach(&self, job_id: Option<Uuid>) -> Result<RunStream, Error> {
        self.lock()
            .as_ref()
            .filter(|run| job_id.is_none_or(|job_id| run.job_id == job_id))
            .map(Run::follow)
            .ok_or_else(|| job_id.map_or(Error::NotRunning, Error::UnknownJob))
    }

    /// Stop a running job, and wait until it has ended. Without a `job_id`,
    /// this is whichever job is running. Returns the job's ID.
    ///
    /// # Errors
    ///
    /// Returns an error if the job isn't running.
    pub async fn cancel(&self, job_id: Option<Uuid>) -> Result<Uuid, Error> {
        let mut updates = self.attach(job_id)?;
        let job_id = updates.job_id;
        if let Some(run) = self.lock().as_ref().filter(|run| run.job_id == job_id) {
            run.task.abort();
        }
        while updates.next().await.is_some() {}
        Ok(job_id)
    }

    async fn run(&self, job: &Job, num_rounds: u64) -> Result<(), Error> {
        let mut weights = job.get_weights(Uuid::new_v4()).await?;
        self.publish(to_update(job.id(), 0, &weights, None)?);

        for round in 1..=num_rounds {
            if !self.is_followed() {
                return Err(Error::NotFollowed);
            }

            info!(job_id = %job.id(), "starting round {round}");
            let result = self.strategy.round(job, Uuid::new_v4(), &weights).await?;
            weights = result.weights;
            self.publish(to_update(job.id(), round, &weights, Some(result.metrics))?);
        }

        Ok(())
    }

    fn is_followed(&self) -> bool {
        self.lock()
            .as_ref()
            .is_some_and(|run| run.updates.receiver_count() > 0)
    }

    /// Send an update to everyone following the current job.
    fn publish(&self, update: RoundUpdate) {
        let update = Arc::new(update);
        let mut current = self.lock();
        let run = current.as_mut().expect("a job is running");
        run.latest = Some(Arc::clone(&update));
        // Fails if nobody is following the job.
        let _ = run.updates.send(Ok(update));
    }

    /// Clean up after a job, regardless of why its task ended -- including a
    /// panic.
    fn finish(&self, job_id: Uuid, result: Result<Result<(), Error>, JoinError>) {
        let failure = match result {
            Ok(Ok(())) => None,
            Ok(Err(error)) => Some(Failure::Failed(error.to_string())),
            Err(error) if error.is_cancelled() => Some(Failure::Cancelled),
            Err(error) => Some(Failure::Failed(error.to_string())),
        };
        match &failure {
            None => info!(%job_id, "finished job"),
            Some(failure) => warn!(%job_id, %failure, "job ended early"),
        }

        self.state.remove_job(job_id);

        // Become idle first: once a client sees the end of its stream, it
        // can start the next job.
        let run = self.lock().take();
        if let (Some(run), Some(failure)) = (run, failure) {
            // Nobody might be left to report this to.
            let _ = run.updates.send(Err(failure));
        }
    }

    fn lock(&self) -> MutexGuard<'_, Option<Run>> {
        self.current.lock().expect("current run lock")
    }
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
    use std::time::Duration;

    use super::*;
    use crate::{
        state::{RequestId, WorkerUpdate},
        test_util::{ScriptedStrategy, Step, spawn_worker, value_of},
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

        let second = runner.attach(Some(job_id(&round_1))).unwrap();
        strategy.then([Step::Return(2.0)]);

        assert_eq!(rounds(&collect(second).await), vec![1, 2]);
        assert_eq!(rounds(&collect(first).await), vec![2]);
    }

    #[tokio::test]
    async fn attach_to_an_unknown_job_errors() {
        let (runner, _strategy, _state) = runner();
        let _running = runner.start(1).unwrap();

        let err = runner.attach(Some(Uuid::new_v4())).err().unwrap();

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

        let attached = runner.attach(None).unwrap();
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
        let (runner, _strategy, _state) = runner();
        // A job that ended isn't used instead.
        collect(runner.start(0).unwrap()).await;

        assert!(matches!(runner.attach(None), Err(Error::NotRunning)));
        assert!(matches!(runner.cancel(None).await, Err(Error::NotRunning)));
    }
}
