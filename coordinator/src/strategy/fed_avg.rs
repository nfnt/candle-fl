use std::collections::HashMap;

use candle_core::Tensor;
use tracing::warn;
use uuid::Uuid;

use crate::{
    state::{Job, WorkerFitResult},
    strategy::{Error, RoundMetrics, RoundResult, Strategy, WorkerMetrics},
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
    /// Train on all connected workers, each starting from `weights`, and
    /// average the weights that they return.
    async fn round(
        &self,
        job: &Job,
        round_id: Uuid,
        weights: &HashMap<String, Tensor>,
    ) -> Result<RoundResult, Error> {
        let mut results = job.fit_round(round_id, weights).await?;
        skip_mismatched(job.id(), weights, &mut results);

        Ok(RoundResult {
            metrics: round_metrics(&results),
            weights: average_weights(job.id(), &results)?,
        })
    }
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
        let matches = same_parameters(expected, &result.update.weights);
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
            result.update.metrics.map(|metrics| WorkerMetrics {
                worker_id: result.worker_id,
                addr: result.addr,
                metrics,
            })
        })
        .collect();

    let counts: Vec<u64> = workers.iter().map(|w| w.metrics.num_examples).collect();
    let loss: f64 = workers
        .iter()
        .zip(shares(&counts))
        .map(|(worker, share)| f64::from(worker.metrics.loss) * share)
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
) -> Result<HashMap<String, Tensor>, Error> {
    let counts = results
        .iter()
        .map(|result| result.update.metrics.map(|metrics| metrics.num_examples))
        .collect::<Option<Vec<u64>>>()
        .unwrap_or_else(|| {
            warn!(
                job_id = %job_id,
                "not every worker reported training metrics this round; falling back to an unweighted average"
            );
            vec![1; results.len()]
        });

    let mut contributions = results.iter().zip(shares(&counts));

    let (first, share) = contributions.next().ok_or(Error::NoResults)?;
    let mut average = first
        .update
        .weights
        .iter()
        .map(|(name, tensor)| Ok((name.clone(), (tensor * share)?)))
        .collect::<Result<HashMap<_, _>, Error>>()?;

    for (result, share) in contributions {
        for (name, sum) in &mut average {
            *sum = (&*sum + (&result.update.weights[name] * share)?)?;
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
        state::{FitMetrics, State, WorkerFitResult, WorkerUpdate},
        test_util::{request_id, tensor_map},
    };

    fn worker_fit_result(addr: &str, value: f64, metrics: Option<FitMetrics>) -> WorkerFitResult {
        WorkerFitResult {
            worker_id: Uuid::new_v4(),
            addr: addr.parse().unwrap(),
            update: WorkerUpdate {
                weights: tensor_map(value),
                metrics,
            },
        }
    }

    /// A result without metrics, holding exactly the given parameters.
    fn result_with(addr: &str, weights: Vec<(&str, Tensor)>) -> WorkerFitResult {
        WorkerFitResult {
            worker_id: Uuid::new_v4(),
            addr: addr.parse().unwrap(),
            update: WorkerUpdate {
                weights: weights
                    .into_iter()
                    .map(|(name, tensor)| (name.to_string(), tensor))
                    .collect(),
                metrics: None,
            },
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

        assert!(matches!(err, Error::NoResults));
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

        let sent = result_with("127.0.0.1:1", expected()).update.weights;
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

    fn worker_update_with_metrics(value: f64, loss: f32, num_examples: u64) -> WorkerUpdate {
        WorkerUpdate {
            weights: tensor_map(value),
            metrics: Some(FitMetrics { loss, num_examples }),
        }
    }

    #[tokio::test]
    async fn round_without_workers_errors() {
        let job = State::new().add_job(Uuid::new_v4());

        let err = FedAvg::new()
            .round(&job, Uuid::new_v4(), &tensor_map(1.0))
            .await
            .unwrap_err();

        assert!(matches!(
            err,
            Error::State(crate::state::Error::NoWorkers(_))
        ));
    }

    /// Run one round, starting from `tensor_map(1.0)`, with a worker for each
    /// of `updates`.
    async fn round_with(updates: Vec<WorkerUpdate>) -> Result<RoundResult, Error> {
        let state = State::new();
        let mut workers = Vec::new();
        for update in updates {
            let id = Uuid::new_v4();
            let (sender, receiver) = mpsc::channel(4);
            state.add_worker(id, "127.0.0.1:1".parse().unwrap(), sender);
            workers.push((id, receiver, update));
        }
        let job = state.add_job(Uuid::new_v4());

        let responses = async {
            // Keep the receivers, so that no worker counts as disconnected.
            let mut receivers = Vec::new();
            for (id, mut receiver, update) in workers {
                let message = receiver.recv().await.expect("a FitRequest");
                state
                    .set_fit_result(request_id(&message, id), update)
                    .unwrap();
                receivers.push(receiver);
            }
            receivers
        };

        let weights = tensor_map(1.0);
        let (result, _) = tokio::time::timeout(Duration::from_secs(5), async {
            tokio::join!(FedAvg.round(&job, Uuid::new_v4(), &weights), responses)
        })
        .await
        .expect("must not hang");
        result
    }

    fn mismatched_update() -> WorkerUpdate {
        WorkerUpdate {
            weights: HashMap::from([("other".to_string(), tensor(vec![9.0]))]),
            metrics: samples(90),
        }
    }

    #[tokio::test]
    async fn round_skips_a_mismatched_worker() {
        let result = round_with(vec![
            mismatched_update(),
            worker_update_with_metrics(2.0, 0.5, 10),
        ])
        .await
        .unwrap();

        assert_eq!(result.weights.len(), 1);
        assert_eq!(
            result.weights["a"].to_vec1::<f64>().unwrap(),
            vec![2.0, 2.0]
        );
        // The skipped worker doesn't count towards the metrics either.
        assert_eq!(result.metrics.num_examples, 10);
        assert_eq!(result.metrics.workers.len(), 1);
    }

    #[tokio::test]
    async fn round_errors_if_every_worker_is_mismatched() {
        let err = round_with(vec![mismatched_update()]).await.unwrap_err();

        assert!(matches!(err, Error::NoResults));
    }
}
