use std::collections::HashMap;

use candle_core::{DType, Device, Tensor, safetensors::load_buffer};
use tonic::{Request, Response, Status};
use tracing::{debug, warn};

use crate::{
    candlefl::{self, WorkerMessage, publisher_server::Publisher, worker_message},
    service::parse_id,
    state::{FitMetrics, RequestId, State, WorkerUpdate},
};

/// The most examples a worker can plausibly train on in one round.
///
/// Far above any real dataset, while small enough that summing the counts of
/// any number of workers can't overflow a `u64`.
const MAX_NUM_EXAMPLES: u64 = u32::MAX as u64;

pub struct PublisherService {
    state: State,
}

impl PublisherService {
    #[must_use]
    pub const fn new(state: State) -> Self {
        Self { state }
    }
}

#[tonic::async_trait]
impl Publisher for PublisherService {
    async fn publish(&self, request: Request<WorkerMessage>) -> Result<Response<()>, Status> {
        let Some(message) = request.into_inner().message else {
            return Ok(Response::new(()));
        };

        // Both responses carry a job's weights; only a 'FitResponse' has
        // metrics, as there's no training behind a 'WeightsResponse'.
        let (kind, job_id, round_id, worker_id, weights, metrics) = match message {
            worker_message::Message::WeightsResponse(response) => (
                "WeightsResponse",
                response.job_id,
                response.round_id,
                response.worker_id,
                response.weights,
                None,
            ),
            worker_message::Message::FitResponse(response) => (
                "FitResponse",
                response.job_id,
                response.round_id,
                response.worker_id,
                response.weights,
                response.metrics,
            ),
        };
        debug!(worker_id, job_id, round_id, "received {kind}");

        let request = RequestId {
            job_id: parse_id("job", &job_id)?,
            round_id: parse_id("round", &round_id)?,
            worker_id: parse_id("worker", &worker_id)?,
        };
        let update = match to_worker_update(&weights, metrics) {
            Ok(update) => update,
            Err(status) => {
                // The worker won't respond again, so don't leave the job
                // waiting for it.
                let reason = status.message().to_string();
                if let Err(error) = self.state.reject_fit_result(request, reason) {
                    warn!(?request, %error, "invalid {kind} doesn't belong to a request");
                }
                return Err(status);
            }
        };

        self.state
            .set_fit_result(request, update)
            .map_err(|e| Status::from_error(Box::new(e)))?;

        Ok(Response::new(()))
    }
}

/// Validate and convert a response's weights and metrics.
fn to_worker_update(
    weights: &[u8],
    metrics: Option<candlefl::FitMetrics>,
) -> Result<WorkerUpdate, Status> {
    let weights = deserialize(weights)
        .map_err(|e| Status::invalid_argument(format!("invalid weights: {e}")))?;

    for (name, tensor) in &weights {
        let finite = is_finite(tensor)
            .map_err(|e| Status::invalid_argument(format!("invalid weights: {e}")))?;
        if !finite {
            return Err(Status::invalid_argument(format!(
                "invalid weights: parameter \"{name}\" has non-finite values"
            )));
        }
    }

    Ok(WorkerUpdate {
        weights,
        metrics: to_fit_metrics(metrics)?,
    })
}

/// Whether `tensor` is free of `NaN`s and infinities, which would otherwise
/// spread to the average of all workers.
fn is_finite(tensor: &Tensor) -> Result<bool, candle_core::Error> {
    if !tensor.dtype().is_float() {
        return Ok(true);
    }
    let values = tensor
        .flatten_all()?
        .to_dtype(DType::F64)?
        .to_vec1::<f64>()?;
    Ok(values.iter().all(|value| value.is_finite()))
}

fn deserialize(data: &[u8]) -> Result<HashMap<String, Tensor>, candle_core::Error> {
    load_buffer(data, &Device::Cpu)
}

/// Validate and convert a `FitResponse`'s wire metrics.
///
/// This is untrusted network input, and a `NaN` loss in particular would
/// silently poison every average it's folded into downstream.
fn to_fit_metrics(metrics: Option<candlefl::FitMetrics>) -> Result<Option<FitMetrics>, Status> {
    let Some(metrics) = metrics else {
        return Ok(None);
    };

    if !metrics.loss.is_finite() || metrics.loss < 0.0 {
        return Err(Status::invalid_argument(format!(
            "invalid loss {}: must be finite and non-negative",
            metrics.loss
        )));
    }

    if metrics.num_examples > MAX_NUM_EXAMPLES {
        return Err(Status::invalid_argument(format!(
            "invalid number of examples {}: must be at most {MAX_NUM_EXAMPLES}",
            metrics.num_examples
        )));
    }

    Ok(Some(FitMetrics {
        loss: metrics.loss,
        num_examples: metrics.num_examples,
    }))
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use tokio::sync::mpsc;
    use uuid::Uuid;

    use super::*;
    use crate::{
        candlefl::FitResponse,
        test_util::{request_id, tensor_map},
    };

    fn fit_response(
        request: RequestId,
        weights: Vec<u8>,
        metrics: Option<candlefl::FitMetrics>,
    ) -> Request<WorkerMessage> {
        Request::new(WorkerMessage {
            message: Some(worker_message::Message::FitResponse(FitResponse {
                job_id: request.job_id.to_string(),
                round_id: request.round_id.to_string(),
                worker_id: request.worker_id.to_string(),
                weights,
                metrics,
            })),
        })
    }

    fn random_request() -> RequestId {
        RequestId {
            job_id: Uuid::new_v4(),
            round_id: Uuid::new_v4(),
            worker_id: Uuid::new_v4(),
        }
    }

    fn serialized(value: f64) -> Vec<u8> {
        safetensors::serialize(&tensor_map(value), None).unwrap()
    }

    #[test]
    fn deserialize_round_trips_with_serialize() {
        let weights = tensor_map(1.0);
        let bytes = safetensors::serialize(&weights, None).unwrap();

        let result = deserialize(&bytes).unwrap();

        assert_eq!(
            result.get("a").unwrap().to_vec1::<f64>().unwrap(),
            vec![1.0, 1.0]
        );
    }

    #[test]
    fn deserialize_rejects_malformed_buffer() {
        let err = deserialize(b"not a safetensors buffer").unwrap_err();

        assert!(matches!(err, candle_core::Error::SafeTensor(_)));
    }

    #[tokio::test]
    async fn publish_invalid_ids_are_invalid_arguments() {
        let service = PublisherService::new(State::new());

        for invalid in ["job_id", "round_id", "worker_id"] {
            let mut request = fit_response(random_request(), serialized(1.0), None);
            let Some(worker_message::Message::FitResponse(response)) =
                &mut request.get_mut().message
            else {
                unreachable!();
            };
            match invalid {
                "job_id" => response.job_id = "not-a-uuid".to_string(),
                "round_id" => response.round_id = "not-a-uuid".to_string(),
                _ => response.worker_id.clear(),
            }

            let status = service.publish(request).await.unwrap_err();

            assert_eq!(status.code(), tonic::Code::InvalidArgument, "{invalid}");
        }
    }

    #[tokio::test]
    async fn publish_invalid_weights_is_invalid_argument() {
        let service = PublisherService::new(State::new());
        let request = fit_response(random_request(), b"not safetensors".to_vec(), None);

        let status = service.publish(request).await.unwrap_err();

        assert_eq!(status.code(), tonic::Code::InvalidArgument);
    }

    #[tokio::test]
    async fn publish_unknown_job_surfaces_as_status() {
        let service = PublisherService::new(State::new());
        let request = fit_response(random_request(), serialized(1.0), None);

        let status = service.publish(request).await.unwrap_err();

        assert!(status.message().contains("unknown job"));
    }

    #[tokio::test]
    async fn publish_nan_loss_is_invalid_argument() {
        let service = PublisherService::new(State::new());
        let request = fit_response(
            random_request(),
            serialized(1.0),
            Some(candlefl::FitMetrics {
                loss: f32::NAN,
                num_examples: 1,
            }),
        );

        let status = service.publish(request).await.unwrap_err();

        assert_eq!(status.code(), tonic::Code::InvalidArgument);
    }

    #[tokio::test]
    async fn publish_negative_loss_is_invalid_argument() {
        let service = PublisherService::new(State::new());
        let request = fit_response(
            random_request(),
            serialized(1.0),
            Some(candlefl::FitMetrics {
                loss: -1.0,
                num_examples: 1,
            }),
        );

        let status = service.publish(request).await.unwrap_err();

        assert_eq!(status.code(), tonic::Code::InvalidArgument);
    }

    #[test]
    fn is_finite_detects_nan_and_infinity() {
        let check = |values: Vec<f32>| is_finite(&Tensor::new(values, &Device::Cpu).unwrap());

        assert!(check(vec![1.0, f32::MAX, f32::MIN]).unwrap());
        assert!(!check(vec![1.0, f32::NAN]).unwrap());
        assert!(!check(vec![f32::INFINITY, 1.0]).unwrap());
        assert!(!check(vec![f32::NEG_INFINITY, f32::INFINITY]).unwrap());
    }

    #[test]
    fn to_fit_metrics_limits_num_examples() {
        let convert = |num_examples| {
            to_fit_metrics(Some(candlefl::FitMetrics {
                loss: 1.0,
                num_examples,
            }))
        };

        assert!(convert(MAX_NUM_EXAMPLES).is_ok());
        for num_examples in [MAX_NUM_EXAMPLES + 1, u64::MAX] {
            let status = convert(num_examples).unwrap_err();
            assert_eq!(status.code(), tonic::Code::InvalidArgument);
        }
    }

    #[tokio::test]
    async fn publish_invalid_response_fails_only_that_worker() {
        let state = State::new();
        let mut workers = Vec::new();
        for value in [f64::NAN, 2.0] {
            let id = Uuid::new_v4();
            let (sender, receiver) = mpsc::channel(1);
            state.add_worker(id, "127.0.0.1:1".parse().unwrap(), sender);
            workers.push((id, receiver, value));
        }
        let valid_id = workers[1].0;
        let job = state.add_job(Uuid::new_v4());
        let service = PublisherService::new(state);

        let responses = async {
            for (id, receiver, value) in &mut workers {
                let message = receiver.recv().await.expect("a FitRequest");
                let request = request_id(&message, *id);
                let result = service
                    .publish(fit_response(request, serialized(*value), None))
                    .await;
                assert_eq!(result.is_ok(), value.is_finite());
            }
        };

        // Both workers stay connected and there is no deadline, so the round
        // only completes if the invalid response ends the wait for its worker.
        let weights = tensor_map(1.0);
        let (results, ()) = tokio::time::timeout(Duration::from_secs(5), async {
            tokio::join!(job.fit_round(Uuid::new_v4(), &weights), responses)
        })
        .await
        .expect("must not hang");

        let results = results.unwrap();
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].worker_id, valid_id);
    }
}
