use std::sync::{
    Arc, Mutex,
    atomic::{AtomicBool, Ordering},
};

use candle_core::{Device, Error as CandleError};
use candle_nn::VarMap;
use safetensors::{SafeTensorError, SafeTensors};
use thiserror::Error;
use tokio::task;
use tracing::debug;
use uuid::Uuid;

use crate::{
    candlefl::{
        self, FitRequest, FitResponse, WeightsRequest, WeightsResponse, WorkerMessage,
        worker_message,
    },
    ml::Trainer,
};

#[derive(Debug, Error)]
pub enum Error {
    #[error("tensor operation failed: {0}")]
    Candle(#[from] CandleError),
    #[error("failed to (de)serialize weights: {0}")]
    SafeTensor(#[from] SafeTensorError),
    #[error("the model's parameter lock was poisoned")]
    LockPoisoned,
    #[error("the task panicked: {0}")]
    Task(#[from] task::JoinError),
}

/// Handles a coordinator's requests, keeping the result of the latest
/// `FitRequest`.
///
/// A coordinator that restarts sends the request for its current round again.
/// The result might have been finished in the meantime, with no coordinator
/// running to receive it, or be lost with the previous coordinator. Because
/// it is kept here, it can be sent again instead of repeating the training.
#[derive(Clone)]
pub struct Handler<T> {
    trainer: T,
    dev: Device,
    worker_id: Uuid,
    latest: Arc<Mutex<Option<Fit>>>,
    /// Held while training, so that only one training uses the device.
    training: Arc<tokio::sync::Mutex<()>>,
}

struct Fit {
    round_id: String,
    /// `None` while training is still in progress.
    result: Option<WorkerMessage>,
    /// Set when another round replaces this one.
    stop: Arc<AtomicBool>,
}

impl<T: Trainer + Clone> Handler<T> {
    pub fn new(trainer: T, dev: Device, worker_id: Uuid) -> Self {
        Self {
            trainer,
            dev,
            worker_id,
            latest: Arc::default(),
            training: Arc::default(),
        }
    }

    /// Build the response for a `WeightsRequest`, see
    /// `handle_weights_request`.
    ///
    /// # Errors
    ///
    /// Returns an error if building the response fails.
    pub async fn weights(&self, request: WeightsRequest) -> Result<WorkerMessage, Error> {
        handle_weights_request(
            self.trainer.clone(),
            self.dev.clone(),
            self.worker_id,
            request,
        )
        .await
    }

    /// Build the response for a `FitRequest`, see `handle_fit_request`.
    ///
    /// If the same request was handled before, this returns the kept result.
    /// Returns `None` if there is nothing to respond with: either the same
    /// request is still being handled and will be responded to by that call,
    /// or a request for another round arrived in the meantime. The latter
    /// stops the training for this one.
    ///
    /// # Errors
    ///
    /// Returns an error if building the response fails. The same request can
    /// then be tried again.
    ///
    /// # Panics
    ///
    /// Panics if the lock around the latest result is poisoned.
    pub async fn fit(&self, request: FitRequest) -> Result<Option<WorkerMessage>, Error> {
        let round_id = request.round_id.clone();
        let stop = Arc::new(AtomicBool::new(false));

        {
            let mut latest = self.latest.lock().expect("latest lock");
            if let Some(fit) = latest.as_ref().filter(|fit| fit.round_id == round_id) {
                debug!(round_id, "received the same FitRequest again");
                return Ok(fit.result.clone());
            }
            let replaced = latest.replace(Fit {
                round_id: round_id.clone(),
                result: None,
                stop: Arc::clone(&stop),
            });
            if let Some(replaced) = replaced {
                replaced.stop.store(true, Ordering::Relaxed);
            }
        }

        // Wait for a replaced training to stop.
        let training = self.training.lock().await;
        if stop.load(Ordering::Relaxed) {
            return Ok(None);
        }

        let result = handle_fit_request(
            self.trainer.clone(),
            self.dev.clone(),
            self.worker_id,
            request,
            stop,
        )
        .await;
        drop(training);

        let mut latest = self.latest.lock().expect("latest lock");
        let Some(fit) = latest.as_mut().filter(|fit| fit.round_id == round_id) else {
            debug!(round_id, "another round was started; dropping the result");
            return Ok(None);
        };
        match result {
            Ok(message) => {
                fit.result = Some(message.clone());
                Ok(Some(message))
            }
            Err(e) => {
                *latest = None;
                Err(e)
            }
        }
    }
}

/// Build the `WeightsResponse` for a `WeightsRequest`: a freshly
/// initialized model's weights, serialized.
///
/// Offloads model construction to a blocking-pool thread, since it isn't
/// async-aware work.
///
/// # Errors
///
/// Returns an error if `trainer` fails to build the model or the
/// resulting weights fail to serialize, or the blocking task panics.
async fn handle_weights_request<T: Trainer>(
    trainer: T,
    dev: Device,
    worker_id: Uuid,
    request: WeightsRequest,
) -> Result<WorkerMessage, Error> {
    let WeightsRequest { job_id, round_id } = request;
    debug!(job_id, round_id, "handling WeightsRequest");

    let varmap = task::spawn_blocking(move || trainer.prepare_weights(&dev)).await??;

    let weights = serialize(&varmap)?;

    Ok(WorkerMessage {
        message: Some(worker_message::Message::WeightsResponse(WeightsResponse {
            job_id,
            weights,
            round_id,
            worker_id: worker_id.into(),
        })),
    })
}

/// Build the `FitResponse` for a `FitRequest`: train on local data starting
/// from its weights, then serialize the result.
///
/// Offloads training to a blocking-pool thread, since it isn't async-aware
/// work.
///
/// # Errors
///
/// Returns an error if the weights fail to deserialize, `trainer` fails to
/// train, the resulting weights fail to serialize, or the blocking task
/// panics.
async fn handle_fit_request<T: Trainer>(
    trainer: T,
    dev: Device,
    worker_id: Uuid,
    request: FitRequest,
    stop: Arc<AtomicBool>,
) -> Result<WorkerMessage, Error> {
    let FitRequest {
        job_id,
        round_id,
        weights,
    } = request;
    debug!(job_id, round_id, "handling FitRequest");

    let (varmap, metrics) = task::spawn_blocking(move || {
        let weights = deserialize(&weights)?;
        trainer.train(&weights, &dev, &stop)
    })
    .await??;

    let weights = serialize(&varmap)?;

    Ok(WorkerMessage {
        message: Some(worker_message::Message::FitResponse(FitResponse {
            job_id,
            weights,
            metrics: Some(candlefl::FitMetrics {
                loss: metrics.loss,
                num_examples: metrics.num_examples,
            }),
            round_id,
            worker_id: worker_id.into(),
        })),
    })
}

/// Serialize a model's current parameters as safetensors bytes.
///
/// # Errors
///
/// Returns an error if the model's parameter lock is poisoned or the
/// tensors fail to serialize.
pub fn serialize(varmap: &VarMap) -> Result<Vec<u8>, Error> {
    // Collect into owned tensors and drop the lock before the
    // (comparatively slow) serialization step, rather than holding it for
    // the duration.
    let data: Vec<(String, candle_core::Tensor)> = {
        let tensor_data = varmap.data().lock().map_err(|_| Error::LockPoisoned)?;
        tensor_data
            .iter()
            .map(|(k, v)| (k.clone(), v.as_tensor().clone()))
            .collect()
    };

    Ok(safetensors::serialize(data, None)?)
}

/// Deserialize safetensors bytes received from the coordinator.
///
/// # Errors
///
/// Returns an error if `data` isn't a valid safetensors buffer.
pub fn deserialize(data: &[u8]) -> Result<SafeTensors<'_>, SafeTensorError> {
    SafeTensors::deserialize(data)
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use candle_core::{Tensor, Var, safetensors::Load};
    use tokio::sync::mpsc;

    use super::*;
    use crate::ml::FitMetrics;

    const WORKER_ID: Uuid = Uuid::from_u128(1);

    /// A fixed, recognizable metrics value `StubTrainer::train` returns, so
    /// tests can assert it made it all the way into the `FitResponse`.
    const STUB_METRICS: FitMetrics = FitMetrics {
        loss: 0.5,
        num_examples: 42,
    };

    fn varmap_with(name: &str, values: Vec<f32>) -> VarMap {
        let varmap = VarMap::new();
        let mut data = varmap.data().lock().unwrap();
        data.insert(
            name.to_string(),
            Var::from_tensor(&Tensor::new(values, &Device::Cpu).unwrap()).unwrap(),
        );
        drop(data);
        varmap
    }

    fn weights_request(job_id: &str) -> WeightsRequest {
        WeightsRequest {
            job_id: job_id.to_string(),
            round_id: "round".to_string(),
        }
    }

    fn fit_request(job_id: &str, weights: Vec<u8>) -> FitRequest {
        FitRequest {
            job_id: job_id.to_string(),
            weights,
            round_id: "round".to_string(),
        }
    }

    /// A trainer that doesn't touch the network or a real dataset: it
    /// returns a fixed model for `WeightsRequest`s, and for `FitRequest`s
    /// echoes back each incoming tensor doubled, so a test can tell the
    /// two request kinds apart by their result.
    #[derive(Clone, Copy)]
    struct StubTrainer;

    impl Trainer for StubTrainer {
        fn prepare_weights(&self, _dev: &Device) -> Result<VarMap, CandleError> {
            Ok(varmap_with("a", vec![1.0, 1.0]))
        }

        fn train(
            &self,
            weights: &SafeTensors,
            dev: &Device,
            _stop: &AtomicBool,
        ) -> Result<(VarMap, FitMetrics), CandleError> {
            let varmap = VarMap::new();
            let mut data = varmap.data().lock().unwrap();
            for name in weights.names() {
                let tensor = weights.tensor(name)?.load(dev)?;
                let doubled = (&tensor + &tensor)?;
                data.insert(name.to_string(), Var::from_tensor(&doubled)?);
            }
            drop(data);
            Ok((varmap, STUB_METRICS))
        }
    }

    #[derive(Clone, Copy)]
    struct FailingTrainer;

    impl Trainer for FailingTrainer {
        fn prepare_weights(&self, _dev: &Device) -> Result<VarMap, CandleError> {
            Err(CandleError::Msg("prepare_weights failed".to_string()))
        }

        fn train(
            &self,
            _weights: &SafeTensors,
            _dev: &Device,
            _stop: &AtomicBool,
        ) -> Result<(VarMap, FitMetrics), CandleError> {
            Err(CandleError::Msg("train failed".to_string()))
        }
    }

    #[test]
    fn serialize_deserialize_round_trip() {
        let varmap = varmap_with("a", vec![1.0, 2.0]);

        let bytes = serialize(&varmap).unwrap();
        let deserialized = deserialize(&bytes).unwrap();

        let tensor = deserialized
            .tensor("a")
            .unwrap()
            .load(&Device::Cpu)
            .unwrap();
        assert_eq!(tensor.to_vec1::<f32>().unwrap(), vec![1.0, 2.0]);
    }

    #[test]
    fn deserialize_rejects_malformed_bytes() {
        assert!(deserialize(b"not a safetensors buffer").is_err());
    }

    #[tokio::test]
    async fn handle_weights_request_echoes_the_ids_and_the_trainer_s_weights() {
        let message = handle_weights_request(
            StubTrainer,
            Device::Cpu,
            WORKER_ID,
            weights_request("job-1"),
        )
        .await
        .unwrap();

        let Some(worker_message::Message::WeightsResponse(resp)) = message.message else {
            panic!("expected a WeightsResponse variant, got {message:?}");
        };
        assert_eq!(resp.job_id, "job-1");
        assert_eq!(resp.round_id, "round");
        assert_eq!(resp.worker_id, WORKER_ID.to_string());

        let tensors = deserialize(&resp.weights).unwrap();
        let tensor = tensors.tensor("a").unwrap().load(&Device::Cpu).unwrap();
        assert_eq!(tensor.to_vec1::<f32>().unwrap(), vec![1.0, 1.0]);
    }

    #[tokio::test]
    async fn handle_fit_request_echoes_the_ids_and_the_trainer_s_output() {
        let incoming = serialize(&varmap_with("a", vec![1.0, 1.0])).unwrap();

        let message = handle_fit_request(
            StubTrainer,
            Device::Cpu,
            WORKER_ID,
            fit_request("job-2", incoming),
            Arc::default(),
        )
        .await
        .unwrap();

        let Some(worker_message::Message::FitResponse(resp)) = message.message else {
            panic!("expected a FitResponse variant, got {message:?}");
        };
        assert_eq!(resp.job_id, "job-2");
        assert_eq!(resp.round_id, "round");
        assert_eq!(resp.worker_id, WORKER_ID.to_string());

        let tensors = deserialize(&resp.weights).unwrap();
        let tensor = tensors.tensor("a").unwrap().load(&Device::Cpu).unwrap();
        // StubTrainer::train doubles each incoming tensor.
        assert_eq!(tensor.to_vec1::<f32>().unwrap(), vec![2.0, 2.0]);

        let metrics = resp.metrics.expect("a FitResponse always carries metrics");
        assert_eq!(metrics.loss, STUB_METRICS.loss);
        assert_eq!(metrics.num_examples, STUB_METRICS.num_examples);
    }

    #[tokio::test]
    async fn handle_weights_request_propagates_trainer_errors() {
        let err = handle_weights_request(
            FailingTrainer,
            Device::Cpu,
            WORKER_ID,
            weights_request("job-3"),
        )
        .await
        .unwrap_err();

        assert!(matches!(err, Error::Candle(_)));
    }

    #[tokio::test]
    async fn handle_fit_request_propagates_trainer_errors() {
        let incoming = serialize(&VarMap::new()).unwrap();

        let err = handle_fit_request(
            FailingTrainer,
            Device::Cpu,
            WORKER_ID,
            fit_request("job-4", incoming),
            Arc::default(),
        )
        .await
        .unwrap_err();

        assert!(matches!(err, Error::Candle(_)));
    }

    #[tokio::test]
    async fn handle_fit_request_rejects_malformed_incoming_weights() {
        let err = handle_fit_request(
            StubTrainer,
            Device::Cpu,
            WORKER_ID,
            fit_request("job-5", b"not safetensors".to_vec()),
            Arc::default(),
        )
        .await
        .unwrap_err();

        // Deserializing inside 'train' goes through 'candle_core::Error's
        // own 'SafeTensorError' conversion before reaching this crate's
        // 'Error', so it surfaces as 'Candle', not 'SafeTensor' -- the
        // latter is only for a failure in this crate's own (de)serialize.
        assert!(matches!(err, Error::Candle(_)));
    }
    /// A trainer whose training runs each take their next result from a
    /// channel, so that a test controls when and how they end.
    #[derive(Clone)]
    struct GatedTrainer {
        started: mpsc::UnboundedSender<()>,
        results: Arc<Mutex<std::sync::mpsc::Receiver<bool>>>,
    }

    impl Trainer for GatedTrainer {
        fn prepare_weights(&self, _dev: &Device) -> Result<VarMap, CandleError> {
            unimplemented!()
        }

        fn train(
            &self,
            _weights: &SafeTensors,
            _dev: &Device,
            stop: &AtomicBool,
        ) -> Result<(VarMap, FitMetrics), CandleError> {
            self.started.send(()).unwrap();
            let results = self.results.lock().unwrap();
            loop {
                if stop.load(Ordering::Relaxed) {
                    return Err(CandleError::Msg("stopped".to_string()));
                }
                match results.recv_timeout(Duration::from_millis(1)) {
                    Ok(true) => return Ok((varmap_with("a", vec![1.0]), STUB_METRICS)),
                    Ok(false) => return Err(CandleError::Msg("train failed".to_string())),
                    Err(_) => {}
                }
            }
        }
    }

    fn gated_handler() -> (
        Handler<GatedTrainer>,
        mpsc::UnboundedReceiver<()>,
        std::sync::mpsc::Sender<bool>,
    ) {
        let (started, started_rx) = mpsc::unbounded_channel();
        let (results_tx, results) = std::sync::mpsc::channel();
        let trainer = GatedTrainer {
            started,
            results: Arc::new(Mutex::new(results)),
        };
        let handler = Handler::new(trainer, Device::Cpu, WORKER_ID);
        (handler, started_rx, results_tx)
    }

    fn round(round_id: &str) -> FitRequest {
        FitRequest {
            job_id: "job".to_string(),
            weights: serialize(&varmap_with("a", vec![1.0])).unwrap(),
            round_id: round_id.to_string(),
        }
    }

    #[tokio::test]
    async fn a_finished_round_is_not_trained_again() {
        let (handler, mut started, results) = gated_handler();

        results.send(true).unwrap();
        let first = handler.fit(round("1")).await.unwrap();
        assert!(first.is_some());

        let again = handler.fit(round("1")).await.unwrap();

        assert_eq!(again, first);
        started.try_recv().unwrap();
        assert!(started.try_recv().is_err(), "must only train once");
    }

    #[tokio::test]
    async fn a_round_in_progress_is_not_trained_again() {
        let (handler, mut started, results) = gated_handler();

        let training = task::spawn({
            let handler = handler.clone();
            async move { handler.fit(round("1")).await }
        });
        started.recv().await.unwrap();

        assert!(handler.fit(round("1")).await.unwrap().is_none());

        results.send(true).unwrap();
        assert!(training.await.unwrap().unwrap().is_some());
        assert!(started.try_recv().is_err(), "must only train once");
    }

    #[tokio::test]
    async fn a_replaced_training_stops_before_the_next_one_starts() {
        let (handler, mut started, results) = gated_handler();

        let replaced = task::spawn({
            let handler = handler.clone();
            async move { handler.fit(round("1")).await }
        });
        started.recv().await.unwrap();
        let current = task::spawn({
            let handler = handler.clone();
            async move { handler.fit(round("2")).await }
        });

        // No result was sent, so it can only end by being stopped. Failing is
        // expected then, and not reported.
        assert!(replaced.await.unwrap().unwrap().is_none());

        started.recv().await.unwrap();
        results.send(true).unwrap();
        let current = current.await.unwrap().unwrap();
        assert!(current.is_some());
        assert_eq!(handler.fit(round("2")).await.unwrap(), current);
    }

    #[tokio::test]
    async fn a_failed_round_can_be_trained_again() {
        let (handler, _started, results) = gated_handler();

        results.send(false).unwrap();
        assert!(handler.fit(round("1")).await.is_err());

        results.send(true).unwrap();
        assert!(handler.fit(round("1")).await.unwrap().is_some());
    }
}
