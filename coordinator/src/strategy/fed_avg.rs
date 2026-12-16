use std::collections::HashMap;

use candle_core::Tensor;
use tokio::sync::mpsc;
use tracing::{info, warn};
use uuid::Uuid;

use crate::{
    state::{Error as StateError, Job, WorkerFitResult},
    strategy::{Error, RoundMetrics, RoundUpdate, Strategy, WorkerMetrics},
};

/// [FederatedAveraging](https://arxiv.org/abs/1602.05629)
#[derive(Default)]
pub struct FedAvg;

impl FedAvg {
    #[must_use]
    pub const fn new() -> Self {
        Self
    }
}

impl Strategy for FedAvg {
    /// Fit model weights using federated averaging by training on data
    /// provided by connected workers, reporting each round's aggregate on
    /// `updates` as it completes.
    ///
    /// # Examples
    ///
    /// `num_rounds = 0` skips straight to reporting the initial weights
    /// fetched from the first connected worker -- useful here to show the
    /// full flow without a fake worker also having to answer `FitRequest`s.
    ///
    /// ```
    /// # #[tokio::main]
    /// # async fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// use std::collections::HashMap;
    ///
    /// use candle_core::{Device, Tensor};
    /// use coordinator::{
    ///     candlefl::coordinator_message,
    ///     state::{State, WorkerUpdate},
    ///     strategy::{FedAvg, Strategy},
    /// };
    /// use tokio::sync::mpsc;
    ///
    /// let state = State::new();
    ///
    /// let (sender, mut receiver) = mpsc::channel(4);
    /// let addr = "127.0.0.1:1".parse().unwrap();
    /// state.add_worker(addr, sender);
    ///
    /// // In a real coordinator, 'Runner' creates and removes the job around
    /// // a strategy's 'fit' call; here there's no 'Runner' involved, so the
    /// // example does that itself.
    /// let job = state.add_job(uuid::Uuid::new_v4());
    ///
    /// let responder = {
    ///     let state = state.clone();
    ///     let job_id = job.id();
    ///     tokio::spawn(async move {
    ///         let message = receiver.recv().await.expect("a WeightsRequest");
    ///         assert!(matches!(
    ///             message.message,
    ///             Some(coordinator_message::Message::WeightsRequest(_))
    ///         ));
    ///         let mut weights = HashMap::new();
    ///         weights.insert("a".to_string(), Tensor::new(vec![1.0, 1.0], &Device::Cpu)?);
    ///         let update = WorkerUpdate { weights, metrics: None };
    ///         state.set_fit_result(job_id, addr, update)
    ///     })
    /// };
    ///
    /// let strategy = FedAvg::new();
    /// let (updates_tx, mut updates_rx) = mpsc::channel(4);
    /// strategy.fit(&job, 0, updates_tx).await?;
    /// responder.await??;
    ///
    /// let update = updates_rx.recv().await.expect("the round 0 update");
    /// assert_eq!(update.round, 0);
    /// assert_eq!(update.weights.get("a").unwrap().to_vec1::<f64>()?, vec![1.0, 1.0]);
    ///
    /// state.remove_job(job.id());
    /// # Ok(())
    /// # }
    /// ```
    async fn fit(
        &self,
        job: &Job,
        num_rounds: u64,
        updates: mpsc::Sender<RoundUpdate>,
    ) -> Result<(), Error> {
        Ok(run_rounds(job, num_rounds, updates).await?)
    }
}

/// Send `weights` for `round` on `updates`, logging (rather than erroring)
/// if the receiver has hung up -- the caller (e.g. a disconnected gRPC
/// client) is simply no longer listening, which is not itself a failure of
/// the training run. Returns whether the update was actually delivered, so
/// callers can stop early once nobody is listening.
async fn send_update(
    updates: &mpsc::Sender<RoundUpdate>,
    job_id: Uuid,
    round: u64,
    weights: HashMap<String, Tensor>,
    metrics: Option<RoundMetrics>,
) -> bool {
    let delivered = updates
        .send(RoundUpdate {
            job_id,
            round,
            weights,
            metrics,
        })
        .await
        .is_ok();

    if !delivered {
        info!(job_id = %job_id, round, "no one is listening for round updates anymore; stopping early");
    }

    delivered
}

async fn run_rounds(
    job: &Job,
    num_rounds: u64,
    updates: mpsc::Sender<RoundUpdate>,
) -> Result<(), StateError> {
    let mut weights = job.get_weights().await?;

    if num_rounds == 0 {
        // No training happened, so there's nothing to report metrics on.
        send_update(&updates, job.id(), 0, weights, None).await;
        return Ok(());
    }

    for round in 1..=num_rounds {
        info!(job_id = %job.id(), "starting round {round}");
        let mut results = job.fit_round(&weights).await?;
        skip_mismatched(job.id(), &weights, &mut results);

        let metrics = round_metrics(&results);
        weights = average_weights(job.id(), &results)?;

        if !send_update(&updates, job.id(), round, weights.clone(), Some(metrics)).await {
            break;
        }
    }

    Ok(())
}

/// Drop the results that don't have the same parameters as `expected`, the
/// weights that the workers started this round from. Those can't be averaged
/// with the others.
fn skip_mismatched(
    job_id: Uuid,
    expected: &HashMap<String, Tensor>,
    results: &mut Vec<WorkerFitResult>,
) {
    results.retain(|result| {
        let matches = same_parameters(expected, &result.weights);
        if !matches {
            warn!(
                job_id = %job_id,
                addr = %result.addr,
                "worker returned different parameters than it was sent; skipping its result"
            );
        }
        matches
    });
}

/// Whether both sets of weights have the same parameter names, with the same
/// shape and data type each.
fn same_parameters(a: &HashMap<String, Tensor>, b: &HashMap<String, Tensor>) -> bool {
    // With equal lengths, finding every name means the sets match.
    a.len() == b.len()
        && a.iter().all(|(name, a)| {
            b.get(name)
                .is_some_and(|b| a.shape() == b.shape() && a.dtype() == b.dtype())
        })
}

/// Build this round's `RoundMetrics` from its raw per-worker results: one
/// `WorkerMetrics` entry for each worker that reported metrics (a worker can
/// fail to), and a sample-weighted mean loss across those.
fn round_metrics(results: &[WorkerFitResult]) -> RoundMetrics {
    let workers: Vec<WorkerMetrics> = results
        .iter()
        .filter_map(|result| {
            result.metrics.map(|metrics| WorkerMetrics {
                addr: result.addr,
                loss: metrics.loss,
                num_examples: metrics.num_examples,
            })
        })
        .collect();

    let counts: Vec<u64> = workers.iter().map(|w| w.num_examples).collect();
    let loss: f64 = workers
        .iter()
        .zip(shares(&counts))
        .map(|(worker, share)| f64::from(worker.loss) * share)
        .sum();

    RoundMetrics {
        #[allow(clippy::cast_possible_truncation)]
        loss: loss as f32,
        num_examples: counts.iter().sum(),
        workers,
    }
}

/// Average the workers' weights, each weighted by its reported sample count.
///
/// Falls back to an unweighted mean if any worker didn't report metrics:
/// mixing real sample counts with a stand-in for a missing one would
/// silently distort the average rather than just degrade it.
///
/// All results must have the same parameters, see `skip_mismatched`.
fn average_weights(
    job_id: Uuid,
    results: &[WorkerFitResult],
) -> Result<HashMap<String, Tensor>, StateError> {
    let counts = results
        .iter()
        .map(|result| result.metrics.map(|metrics| metrics.num_examples))
        .collect::<Option<Vec<u64>>>()
        .unwrap_or_else(|| {
            warn!(
                job_id = %job_id,
                "not every worker reported training metrics this round; falling back to an unweighted average"
            );
            vec![1; results.len()]
        });

    let mut contributions = results.iter().zip(shares(&counts));

    let (first, share) = contributions.next().ok_or(StateError::NoResults)?;
    let mut average = first
        .weights
        .iter()
        .map(|(name, tensor)| Ok((name.clone(), (tensor * share)?)))
        .collect::<Result<HashMap<_, _>, StateError>>()?;

    for (result, share) in contributions {
        for (name, sum) in &mut average {
            *sum = (&*sum + (&result.weights[name] * share)?)?;
        }
    }

    Ok(average)
}

/// Each sample count's fraction of the total, or equal fractions if there
/// are no samples at all.
// Sample and worker counts are far below f64's 52-bit mantissa.
#[allow(clippy::cast_precision_loss)]
fn shares(counts: &[u64]) -> Vec<f64> {
    let total: f64 = counts.iter().map(|&count| count as f64).sum();

    if total > 0.0 {
        counts.iter().map(|&count| count as f64 / total).collect()
    } else {
        vec![1.0 / counts.len() as f64; counts.len()]
    }
}

#[cfg(test)]
mod tests {
    use std::{net::SocketAddr, time::Duration};

    use candle_core::{DType, Device};
    use tokio::sync::mpsc;
    use uuid::Uuid;

    use super::*;
    use crate::{
        candlefl::{CoordinatorMessage, coordinator_message::Message},
        state::{FitMetrics, State, WorkerFitResult, WorkerUpdate},
    };

    fn worker_fit_result(addr: &str, value: f64, metrics: Option<FitMetrics>) -> WorkerFitResult {
        WorkerFitResult {
            addr: addr.parse().unwrap(),
            weights: tensor_map(value),
            metrics,
        }
    }

    /// A result without metrics, holding exactly the given parameters.
    fn result_with(addr: &str, weights: Vec<(&str, Tensor)>) -> WorkerFitResult {
        WorkerFitResult {
            addr: addr.parse().unwrap(),
            weights: weights
                .into_iter()
                .map(|(name, tensor)| (name.to_string(), tensor))
                .collect(),
            metrics: None,
        }
    }

    fn samples(num_examples: u64) -> Option<FitMetrics> {
        Some(FitMetrics {
            loss: 0.1,
            num_examples,
        })
    }

    fn tensor(values: Vec<f64>) -> Tensor {
        Tensor::new(values, &Device::Cpu).unwrap()
    }

    /// The average of `results`' "a" parameter.
    fn average_of_a(results: &[WorkerFitResult]) -> Vec<f64> {
        average_weights(Uuid::new_v4(), results).unwrap()["a"]
            .to_vec1()
            .unwrap()
    }

    #[test]
    fn average_weights_of_a_single_worker_is_the_identity() {
        let results = [worker_fit_result("127.0.0.1:1", 3.0, samples(7))];

        assert_eq!(average_of_a(&results), vec![3.0, 3.0]);
    }

    #[test]
    fn average_weights_averages_every_parameter() {
        let matrix = |rows: Vec<Vec<f64>>| Tensor::new(rows, &Device::Cpu).unwrap();
        let results = [
            result_with(
                "127.0.0.1:1",
                vec![
                    ("a", matrix(vec![vec![1.0, 2.0], vec![2.0, 1.0]])),
                    ("b", tensor(vec![4.0])),
                ],
            ),
            result_with(
                "127.0.0.1:2",
                vec![
                    ("a", matrix(vec![vec![2.0, 1.0], vec![1.0, 2.0]])),
                    ("b", tensor(vec![8.0])),
                ],
            ),
        ];

        let average = average_weights(Uuid::new_v4(), &results).unwrap();

        assert_eq!(average.len(), 2);
        assert_eq!(
            average["a"].to_vec2::<f64>().unwrap(),
            vec![vec![1.5, 1.5], vec![1.5, 1.5]]
        );
        assert_eq!(average["b"].to_vec1::<f64>().unwrap(), vec![6.0]);
    }

    #[test]
    fn average_weights_is_sample_weighted() {
        let results = [
            worker_fit_result("127.0.0.1:1", 1.0, samples(10)),
            worker_fit_result("127.0.0.1:2", 2.0, samples(30)),
        ];

        // (1.0 * 10 + 2.0 * 30) / 40 = 1.75, not the unweighted 1.5.
        assert_eq!(average_of_a(&results), vec![1.75, 1.75]);
    }

    #[test]
    fn average_weights_ignores_a_worker_without_samples() {
        let results = [
            worker_fit_result("127.0.0.1:1", 1.0, samples(10)),
            worker_fit_result("127.0.0.1:2", 2.0, samples(0)),
        ];

        assert_eq!(average_of_a(&results), vec![1.0, 1.0]);
    }

    #[test]
    fn average_weights_is_unweighted_when_metrics_are_missing() {
        let results = [
            worker_fit_result("127.0.0.1:1", 1.0, samples(10)),
            worker_fit_result("127.0.0.1:2", 2.0, None),
        ];

        assert_eq!(average_of_a(&results), vec![1.5, 1.5]);
    }

    #[test]
    fn average_weights_is_unweighted_when_total_examples_is_zero() {
        let results = [
            worker_fit_result("127.0.0.1:1", 1.0, samples(0)),
            worker_fit_result("127.0.0.1:2", 2.0, samples(0)),
        ];

        assert_eq!(average_of_a(&results), vec![1.5, 1.5]);
    }

    #[test]
    fn average_weights_empty_input_errors() {
        let err = average_weights(Uuid::new_v4(), &[]).unwrap_err();

        assert!(matches!(err, StateError::NoResults));
    }

    #[test]
    fn skip_mismatched_keeps_only_results_with_the_expected_parameters() {
        let expected = || vec![("a", tensor(vec![1.0])), ("b", tensor(vec![1.0]))];
        let missing = vec![("a", tensor(vec![1.0]))];
        let renamed = vec![("a", tensor(vec![1.0])), ("c", tensor(vec![1.0]))];
        let mut extra = expected();
        extra.push(("c", tensor(vec![1.0])));
        let reshaped = vec![("a", tensor(vec![1.0])), ("b", tensor(vec![1.0, 1.0]))];
        let single = Tensor::new(vec![1.0f32], &Device::Cpu).unwrap();
        let retyped = vec![("a", tensor(vec![1.0])), ("b", single)];

        let sent = result_with("127.0.0.1:1", expected()).weights;
        for mismatched in [missing, renamed, extra, reshaped, retyped] {
            // The mismatched result comes first: which worker finishes first
            // must not matter.
            let mut results = vec![
                result_with("127.0.0.1:1", mismatched),
                result_with("127.0.0.1:2", expected()),
            ];

            skip_mismatched(Uuid::new_v4(), &sent, &mut results);

            assert_eq!(results.len(), 1);
            assert_eq!(results[0].addr, "127.0.0.1:2".parse().unwrap());
        }
    }

    #[test]
    fn average_weights_preserves_dtype() {
        let single = || Tensor::new(vec![1.0f32, 1.0], &Device::Cpu).unwrap();
        let results = [
            result_with("127.0.0.1:1", vec![("a", single())]),
            result_with("127.0.0.1:2", vec![("a", single())]),
        ];

        let average = average_weights(Uuid::new_v4(), &results).unwrap();

        assert_eq!(average["a"].dtype(), DType::F32);
    }

    #[test]
    fn round_metrics_is_sample_weighted_and_lists_every_reporting_worker() {
        let addr_a: SocketAddr = "127.0.0.1:1".parse().unwrap();
        let addr_b: SocketAddr = "127.0.0.1:2".parse().unwrap();
        let results = vec![
            worker_fit_result(
                "127.0.0.1:1",
                1.0,
                Some(FitMetrics {
                    loss: 1.0,
                    num_examples: 10,
                }),
            ),
            worker_fit_result(
                "127.0.0.1:2",
                2.0,
                Some(FitMetrics {
                    loss: 3.0,
                    num_examples: 30,
                }),
            ),
        ];

        let metrics = round_metrics(&results);

        // (1.0 * 10 + 3.0 * 30) / 40 = 2.5, not the unweighted 2.0.
        assert_eq!(metrics.loss, 2.5);
        assert_eq!(metrics.num_examples, 40);
        assert_eq!(metrics.workers.len(), 2);
        assert_eq!(metrics.workers[0].addr, addr_a);
        assert_eq!(metrics.workers[1].addr, addr_b);
    }

    #[test]
    fn round_metrics_omits_workers_that_reported_no_metrics() {
        let reporting: SocketAddr = "127.0.0.1:1".parse().unwrap();
        let results = vec![
            worker_fit_result(
                "127.0.0.1:1",
                1.0,
                Some(FitMetrics {
                    loss: 1.0,
                    num_examples: 10,
                }),
            ),
            worker_fit_result("127.0.0.1:2", 2.0, None),
        ];

        let metrics = round_metrics(&results);

        assert_eq!(metrics.workers.len(), 1);
        assert_eq!(metrics.workers[0].addr, reporting);
        assert_eq!(metrics.loss, 1.0);
        assert_eq!(metrics.num_examples, 10);
    }

    #[test]
    fn round_metrics_falls_back_to_a_plain_mean_when_total_examples_is_zero() {
        let results = vec![
            worker_fit_result(
                "127.0.0.1:1",
                1.0,
                Some(FitMetrics {
                    loss: 1.0,
                    num_examples: 0,
                }),
            ),
            worker_fit_result(
                "127.0.0.1:2",
                2.0,
                Some(FitMetrics {
                    loss: 3.0,
                    num_examples: 0,
                }),
            ),
        ];

        let metrics = round_metrics(&results);

        assert_eq!(metrics.loss, 2.0);
        assert_eq!(metrics.num_examples, 0);
    }

    #[test]
    fn round_metrics_without_any_reported_metrics_is_zero() {
        let metrics = round_metrics(&[worker_fit_result("127.0.0.1:1", 1.0, None)]);

        assert_eq!(metrics.loss, 0.0);
        assert_eq!(metrics.num_examples, 0);
        assert!(metrics.workers.is_empty());
    }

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

    fn worker_update_with_metrics(value: f64, loss: f32, num_examples: u64) -> WorkerUpdate {
        WorkerUpdate {
            weights: tensor_map(value),
            metrics: Some(FitMetrics { loss, num_examples }),
        }
    }

    fn job_id_of(message: &CoordinatorMessage) -> Uuid {
        match &message.message {
            Some(Message::WeightsRequest(req)) => Uuid::parse_str(&req.job_id).unwrap(),
            Some(Message::FitRequest(req)) => Uuid::parse_str(&req.job_id).unwrap(),
            None => panic!("empty coordinator message"),
        }
    }

    #[tokio::test]
    async fn fit_no_workers_errors() {
        let state = State::new();
        let job = state.add_job(Uuid::new_v4());
        let strategy = FedAvg::new();
        let (updates_tx, _updates_rx) = mpsc::channel(4);

        let err = strategy.fit(&job, 1, updates_tx).await.unwrap_err();

        assert!(matches!(err, Error::State(StateError::NoWorkers(_))));
    }

    #[tokio::test]
    async fn fit_zero_rounds_reports_initial_weights_unchanged() {
        let state = State::new();
        let (sender, mut receiver) = mpsc::channel(4);
        let addr: SocketAddr = "127.0.0.1:1".parse().unwrap();
        state.add_worker(addr, sender);

        let job = state.add_job(Uuid::new_v4());
        let job_id = job.id();

        let responder_state = state.clone();
        let responder = tokio::spawn(async move {
            let message = receiver.recv().await.expect("a WeightsRequest");
            assert_eq!(job_id_of(&message), job_id);
            responder_state
                .set_fit_result(job_id, addr, worker_update(1.0))
                .unwrap();
        });

        let strategy = FedAvg::new();
        let (updates_tx, mut updates_rx) = mpsc::channel(4);
        tokio::time::timeout(Duration::from_secs(5), strategy.fit(&job, 0, updates_tx))
            .await
            .expect("must not hang")
            .unwrap();
        responder.await.unwrap();

        let update = updates_rx.recv().await.expect("a round 0 update");
        assert_eq!(update.round, 0);
        assert_eq!(
            update.weights.get("a").unwrap().to_vec1::<f64>().unwrap(),
            vec![1.0, 1.0]
        );
        // No training happened for the round-0 update.
        assert!(update.metrics.is_none());
        assert!(updates_rx.recv().await.is_none(), "only one update");
    }

    #[tokio::test]
    async fn fit_two_rounds_averages_across_rounds() {
        let state = State::new();
        let (sender, mut receiver) = mpsc::channel(4);
        let addr: SocketAddr = "127.0.0.1:1".parse().unwrap();
        state.add_worker(addr, sender);

        let job = state.add_job(Uuid::new_v4());
        let job_id = job.id();

        let responder_state = state.clone();
        let responder = tokio::spawn(async move {
            // 1 WeightsRequest + 2 FitRequests, one worker each time. The
            // WeightsRequest's metrics are ignored (there's no training
            // behind it); the FitRequests' are what round 1 and 2's
            // metrics come from.
            for _ in 0..3 {
                let message = receiver.recv().await.expect("a request");
                assert_eq!(job_id_of(&message), job_id);
                responder_state
                    .set_fit_result(job_id, addr, worker_update_with_metrics(2.0, 0.5, 100))
                    .unwrap();
            }
        });

        let strategy = FedAvg::new();
        let (updates_tx, mut updates_rx) = mpsc::channel(4);
        tokio::time::timeout(Duration::from_secs(5), strategy.fit(&job, 2, updates_tx))
            .await
            .expect("must not hang")
            .unwrap();
        responder.await.unwrap();

        // A single worker: averaging is the identity, each round, and the
        // round's aggregate metrics are exactly that worker's own.
        let first = updates_rx.recv().await.expect("round 1 update");
        assert_eq!(first.round, 1);
        assert_eq!(
            first.weights.get("a").unwrap().to_vec1::<f64>().unwrap(),
            vec![2.0, 2.0]
        );
        let first_metrics = first.metrics.as_ref().expect("round 1 has metrics");
        assert_eq!(first_metrics.loss, 0.5);
        assert_eq!(first_metrics.num_examples, 100);
        assert_eq!(first_metrics.workers.len(), 1);
        assert_eq!(first_metrics.workers[0].loss, 0.5);
        assert_eq!(first_metrics.workers[0].num_examples, 100);
        assert_eq!(first_metrics.workers[0].addr, addr);

        let second = updates_rx.recv().await.expect("round 2 update");
        assert_eq!(second.round, 2);
        assert_eq!(second.job_id, first.job_id);
        assert_eq!(
            second.weights.get("a").unwrap().to_vec1::<f64>().unwrap(),
            vec![2.0, 2.0]
        );
        // Every round is labeled with the same worker address.
        assert_eq!(second.metrics.unwrap().workers[0].addr, addr);

        assert!(updates_rx.recv().await.is_none(), "only two updates");
    }

    #[tokio::test]
    async fn fit_stops_early_once_the_receiver_is_dropped() {
        let state = State::new();
        let (sender, mut receiver) = mpsc::channel(4);
        let addr: SocketAddr = "127.0.0.1:1".parse().unwrap();
        state.add_worker(addr, sender);

        let job = state.add_job(Uuid::new_v4());
        let job_id = job.id();

        let (updates_tx, updates_rx) = mpsc::channel(4);

        let responder_state = state.clone();
        let responder = tokio::spawn(async move {
            // Answer the initial WeightsRequest, then drop the updates
            // receiver *before* round 1's FitRequest is even answered, so
            // by the time the strategy tries to send round 1's update the
            // channel is deterministically already closed -- no race with
            // the strategy's own send. If the strategy didn't stop early,
            // it would go on to send a second FitRequest for round 2, which
            // nothing here ever answers, and the test would time out
            // instead of passing.
            let message = receiver.recv().await.expect("a WeightsRequest");
            assert_eq!(job_id_of(&message), job_id);
            responder_state
                .set_fit_result(job_id, addr, worker_update(1.0))
                .unwrap();

            drop(updates_rx);

            let message = receiver.recv().await.expect("round 1's FitRequest");
            assert_eq!(job_id_of(&message), job_id);
            responder_state
                .set_fit_result(job_id, addr, worker_update(1.0))
                .unwrap();
        });

        let strategy = FedAvg::new();

        // Ending early because nobody is listening is not itself a failure.
        tokio::time::timeout(Duration::from_secs(5), strategy.fit(&job, 5, updates_tx))
            .await
            .expect("must not hang")
            .unwrap();
        responder.await.unwrap();
    }

    /// Run one round with a worker for each of `updates`. The first one also
    /// provides the initial weights, `tensor_map(1.0)`.
    async fn fit_one_round(updates: Vec<WorkerUpdate>) -> Result<RoundUpdate, Error> {
        let state = State::new();
        let mut workers = Vec::new();
        for (port, update) in (1..).zip(updates) {
            let addr = SocketAddr::from(([127, 0, 0, 1], port));
            let (sender, receiver) = mpsc::channel(4);
            state.add_worker(addr, sender);
            workers.push((addr, receiver, update));
        }
        let job = state.add_job(Uuid::new_v4());
        let job_id = job.id();

        let responder = tokio::spawn(async move {
            let (addr, receiver, _) = &mut workers[0];
            receiver.recv().await.expect("a WeightsRequest");
            state
                .set_fit_result(job_id, *addr, worker_update(1.0))
                .unwrap();

            // Keep the receivers, so that no worker counts as disconnected.
            let mut receivers = Vec::new();
            for (addr, mut receiver, update) in workers {
                receiver.recv().await.expect("a FitRequest");
                state.set_fit_result(job_id, addr, update).unwrap();
                receivers.push(receiver);
            }
            receivers
        });

        let (updates_tx, mut updates_rx) = mpsc::channel(4);
        let result = tokio::time::timeout(
            Duration::from_secs(5),
            FedAvg::new().fit(&job, 1, updates_tx),
        )
        .await
        .expect("must not hang");
        responder.await.unwrap();

        result.map(|()| updates_rx.try_recv().expect("a round 1 update"))
    }

    fn mismatched_update() -> WorkerUpdate {
        WorkerUpdate {
            weights: HashMap::from([("other".to_string(), tensor(vec![9.0]))]),
            metrics: samples(90),
        }
    }

    #[tokio::test]
    async fn fit_skips_a_mismatched_worker() {
        let update = fit_one_round(vec![
            mismatched_update(),
            worker_update_with_metrics(2.0, 0.5, 10),
        ])
        .await
        .unwrap();

        assert_eq!(update.weights.len(), 1);
        assert_eq!(
            update.weights["a"].to_vec1::<f64>().unwrap(),
            vec![2.0, 2.0]
        );
        // The skipped worker doesn't count towards the metrics either.
        let metrics = update.metrics.unwrap();
        assert_eq!(metrics.num_examples, 10);
        assert_eq!(metrics.workers.len(), 1);
    }

    #[tokio::test]
    async fn fit_errors_if_every_worker_is_mismatched() {
        let err = fit_one_round(vec![mismatched_update()]).await.unwrap_err();

        assert!(matches!(err, Error::State(StateError::NoResults)));
    }
}
