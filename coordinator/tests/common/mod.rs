//! Test harness for end-to-end tests: a real coordinator gRPC server on an
//! ephemeral local port, plus a fake worker that speaks the same protocol
//! as `worker::bin::worker` without any of the ML machinery (no `LeNet`, no
//! `FashionMNIST` download), so tests run in milliseconds.

use std::{
    net::SocketAddr,
    sync::{Arc, Mutex},
    time::Duration,
};

use candle_core::{Device, Tensor};
use coordinator::{
    candlefl::{
        FitMetrics, FitRequest, FitResponse, SubscribeRequest, WeightsRequest, WeightsResponse,
        WorkerMessage, command_server::CommandServer, coordinator_message,
        publisher_client::PublisherClient, publisher_server::PublisherServer,
        subscriber_client::SubscriberClient, subscriber_server::SubscriberServer, worker_message,
    },
    checkpoint::MemoryStore,
    service::{CommandService, PublisherService, SubscriberService},
    state::State,
    strategy::{FedAvg, Runner},
};
use tokio::{
    net::TcpListener,
    runtime::{Builder, Runtime},
    sync::{Notify, Semaphore, mpsc},
    task::JoinHandle,
};
use tokio_stream::wrappers::TcpListenerStream;
use tonic::transport::{Channel, Server};
use uuid::Uuid;

/// A coordinator running the real `Command`/`Publisher`/`Subscriber`
/// services on a real (loopback) socket, so tests exercise the full gRPC
/// protocol instead of calling `State`/`Job` directly in-process.
pub struct TestCoordinator {
    pub addr: SocketAddr,
    /// Separate from the test's runtime, so that dropping the coordinator
    /// ends everything that belongs to it at once, like killing its process:
    /// connections and the running job, too.
    runtime: Option<Runtime>,
}

impl TestCoordinator {
    pub async fn start() -> Self {
        Self::run("127.0.0.1:0".parse().unwrap(), None).await
    }

    /// Start a coordinator with checkpoints in `store`.
    pub async fn start_with_store(store: &MemoryStore) -> Self {
        Self::run("127.0.0.1:0".parse().unwrap(), Some(store.clone())).await
    }

    /// Start a coordinator in place of one that was dropped.
    pub async fn restart(addr: SocketAddr, store: &MemoryStore) -> Self {
        Self::run(addr, Some(store.clone())).await
    }

    async fn run(addr: SocketAddr, store: Option<MemoryStore>) -> Self {
        let runtime = Builder::new_multi_thread()
            .worker_threads(2)
            .enable_all()
            .build()
            .expect("a runtime");

        let addr = runtime
            .spawn(async move {
                let listener = TcpListener::bind(addr).await.expect("bind the address");
                let addr = listener.local_addr().expect("a local address");

                let state = State::new();
                let runner = match store {
                    Some(store) => {
                        let grace = Duration::from_secs(10);
                        Runner::with_store(FedAvg::new(), state.clone(), Arc::new(store), grace)
                    }
                    None => Runner::new(FedAvg::new(), state.clone()),
                };
                runner.resume().await.expect("the store to be readable");

                let server = Server::builder()
                    .add_service(CommandServer::new(CommandService::new(runner)))
                    .add_service(PublisherServer::new(PublisherService::new(state.clone())))
                    .add_service(SubscriberServer::new(SubscriberService::new(state)))
                    .serve_with_incoming(TcpListenerStream::new(listener));
                tokio::spawn(async move {
                    server.await.expect("the server doesn't fail to run");
                });
                addr
            })
            .await
            .expect("the coordinator to start");

        Self {
            addr,
            runtime: Some(runtime),
        }
    }
}

impl Drop for TestCoordinator {
    fn drop(&mut self) {
        if let Some(runtime) = self.runtime.take() {
            // Wait until the listener is closed, otherwise `restart` might not
            // be able to bind its address again. A runtime can't be dropped
            // in an async context, so this needs another thread.
            let _ = std::thread::spawn(move || drop(runtime)).join();
        }
    }
}

/// Like `worker::bin::worker`, a worker that connects again when it loses its
/// connection, and keeps the result of its latest round. A test controls when
/// each training ends.
pub struct PersistentWorker {
    /// Receives the round ID of each training that starts.
    pub started: mpsc::UnboundedReceiver<String>,
    /// Each permit finishes one training.
    pub finish: Arc<Semaphore>,
    /// Receives the round ID of each training that ends.
    pub finished: mpsc::UnboundedReceiver<String>,
    /// Makes the worker lose its connection, and connect again.
    pub disconnect: Arc<Notify>,
    task: JoinHandle<()>,
}

impl Drop for PersistentWorker {
    fn drop(&mut self) {
        self.task.abort();
    }
}

impl PersistentWorker {
    /// Connect a worker that responds with a fixed tensor value under key
    /// "a". Returns once it is subscribed.
    pub async fn connect(addr: SocketAddr, value: f64) -> Self {
        let channel = Channel::builder(format!("http://{addr}").parse().unwrap())
            .connect()
            .await
            .expect("connect to the test coordinator");

        let worker_id = Uuid::new_v4().to_string();
        let (started_tx, started) = mpsc::unbounded_channel();
        let (finished_tx, finished) = mpsc::unbounded_channel();
        let (subscribed_tx, mut subscribed) = mpsc::unbounded_channel();
        let finish = Arc::new(Semaphore::new(0));
        let disconnect = Arc::new(Notify::new());

        let task = tokio::spawn({
            let finish = Arc::clone(&finish);
            let disconnect = Arc::clone(&disconnect);
            async move {
                // The latest round and, once it is finished, its result.
                let latest = Arc::new(Mutex::new((String::new(), None)));
                loop {
                    tokio::time::sleep(Duration::from_millis(10)).await;
                    let request = SubscribeRequest {
                        worker_id: worker_id.clone(),
                    };
                    let Ok(stream) = SubscriberClient::new(channel.clone())
                        .subscribe(request)
                        .await
                    else {
                        continue;
                    };
                    let mut stream = stream.into_inner();
                    let _ = subscribed_tx.send(());

                    while let Ok(Some(message)) = tokio::select! {
                        message = stream.message() => message,
                        () = disconnect.notified() => Ok(None),
                    } {
                        let weights = safetensors::serialize(fixed_weights(value), None).unwrap();
                        let mut publisher = PublisherClient::new(channel.clone());
                        match message.message.expect("a message") {
                            coordinator_message::Message::WeightsRequest(request) => {
                                let response =
                                    weights_response(request, worker_id.clone(), weights);
                                let _ = publisher.publish(response).await;
                            }
                            coordinator_message::Message::FitRequest(request) => {
                                let round_id = request.round_id.clone();
                                let known = {
                                    let mut latest = latest.lock().unwrap();
                                    if latest.0 == round_id {
                                        Some(latest.1.clone())
                                    } else {
                                        *latest = (round_id.clone(), None);
                                        None
                                    }
                                };
                                match known {
                                    Some(Some(response)) => {
                                        let _ = publisher.publish(response).await;
                                        continue;
                                    }
                                    Some(None) => continue,
                                    None => {}
                                }

                                let response =
                                    fit_response(request, worker_id.clone(), weights, None);
                                let _ = started_tx.send(round_id.clone());
                                let finish = Arc::clone(&finish);
                                let finished_tx = finished_tx.clone();
                                let latest = Arc::clone(&latest);
                                tokio::spawn(async move {
                                    finish.acquire().await.unwrap().forget();
                                    latest.lock().unwrap().1 = Some(response.clone());
                                    let _ = publisher.publish(response).await;
                                    let _ = finished_tx.send(round_id);
                                });
                            }
                        }
                    }
                }
            }
        });
        subscribed.recv().await.expect("the worker to subscribe");

        Self {
            started,
            finish,
            finished,
            disconnect,
            task,
        }
    }
}

fn weights_response(request: WeightsRequest, worker_id: String, weights: Vec<u8>) -> WorkerMessage {
    WorkerMessage {
        message: Some(worker_message::Message::WeightsResponse(WeightsResponse {
            job_id: request.job_id,
            round_id: request.round_id,
            worker_id,
            weights,
        })),
    }
}

fn fit_response(
    request: FitRequest,
    worker_id: String,
    weights: Vec<u8>,
    metrics: Option<FitMetrics>,
) -> WorkerMessage {
    WorkerMessage {
        message: Some(worker_message::Message::FitResponse(FitResponse {
            job_id: request.job_id,
            round_id: request.round_id,
            worker_id,
            weights,
            metrics,
        })),
    }
}

/// A fake worker: connects to a `TestCoordinator`, subscribes, and reacts
/// to whatever it's asked for according to `Behavior`.
pub struct FakeWorker {
    // Kept alive for the worker's lifetime; dropping it detaches the task
    // (it keeps running until the test's runtime is torn down), which is
    // fine for these short-lived tests.
    #[allow(dead_code)]
    task: JoinHandle<()>,
}

#[derive(Clone, Copy)]
enum Behavior {
    /// Reply to every request with a fixed tensor value under key "a", and
    /// a `FitResponse` includes `metrics` iff this is `Some`.
    Respond {
        value: f64,
        metrics: Option<(f32, u64)>,
    },
    /// Drop the connection instead of replying to the first request
    /// received, simulating a worker that dies mid-round.
    DisconnectOnFirstRequest,
}

impl FakeWorker {
    /// Connect and reply to every request with a fixed tensor value and no
    /// training metrics.
    pub async fn connect(addr: SocketAddr, value: f64) -> Self {
        Self::run(
            addr,
            Behavior::Respond {
                value,
                metrics: None,
            },
        )
        .await
    }

    /// Connect and reply to every `FitRequest` with a fixed tensor value
    /// and metrics of `(loss, num_examples)`, so a test can drive workers
    /// with unequal shards.
    pub async fn connect_with_metrics(
        addr: SocketAddr,
        value: f64,
        loss: f32,
        num_examples: u64,
    ) -> Self {
        Self::run(
            addr,
            Behavior::Respond {
                value,
                metrics: Some((loss, num_examples)),
            },
        )
        .await
    }

    /// Connect, but disconnect instead of replying to the first request --
    /// simulates a worker that dies partway through a round.
    pub async fn connect_and_disconnect_on_first_request(addr: SocketAddr) -> Self {
        Self::run(addr, Behavior::DisconnectOnFirstRequest).await
    }

    async fn run(addr: SocketAddr, behavior: Behavior) -> Self {
        let channel = Channel::builder(format!("http://{addr}").parse().unwrap())
            .connect()
            .await
            .expect("connect to the test coordinator");

        let worker_id = Uuid::new_v4().to_string();
        let mut stream = SubscriberClient::new(channel.clone())
            .subscribe(SubscribeRequest {
                worker_id: worker_id.clone(),
            })
            .await
            .expect("subscribe")
            .into_inner();

        let task = tokio::spawn(async move {
            while let Ok(Some(message)) = stream.message().await {
                let Some(message) = message.message else {
                    continue;
                };

                if matches!(behavior, Behavior::DisconnectOnFirstRequest) {
                    // Dropping the stream and channel closes the
                    // connection, which is what the coordinator's
                    // disconnect detection watches for.
                    return;
                }

                let Behavior::Respond { value, metrics } = behavior else {
                    unreachable!("handled above");
                };
                let weights = fixed_weights(value);
                let bytes = safetensors::serialize(&weights, None).unwrap();

                let response = match message {
                    coordinator_message::Message::WeightsRequest(request) => {
                        weights_response(request, worker_id.clone(), bytes)
                    }
                    coordinator_message::Message::FitRequest(request) => fit_response(
                        request,
                        worker_id.clone(),
                        bytes,
                        metrics.map(|(loss, num_examples)| FitMetrics { loss, num_examples }),
                    ),
                };

                let _ = PublisherClient::new(channel.clone())
                    .publish(response)
                    .await;
            }
        });

        Self { task }
    }
}

fn fixed_weights(value: f64) -> std::collections::HashMap<String, Tensor> {
    let mut map = std::collections::HashMap::new();
    map.insert(
        "a".to_string(),
        Tensor::new(vec![value, value], &Device::Cpu).unwrap(),
    );
    map
}
