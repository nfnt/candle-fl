use std::time::Duration;

use clap::Parser;
use tokio::task;
use tonic::{
    Status, Streaming,
    transport::{Channel, Uri},
};
use tracing::{info, warn};
use uuid::Uuid;
use worker::{
    candlefl::{
        CoordinatorMessage, SubscribeRequest, WorkerMessage, coordinator_message,
        publisher_client::PublisherClient, subscriber_client::SubscriberClient,
    },
    handler::Handler,
    ml::FashionMnistTrainer,
    select_device,
};

const MIN_RECONNECT_DELAY: Duration = Duration::from_secs(1);
// Well below the time that a restarted coordinator waits for its workers.
const MAX_RECONNECT_DELAY: Duration = Duration::from_secs(10);

#[derive(Parser)]
#[command(version)]
struct Args {
    #[arg(long, default_value_t = String::from("[::1]:50051"))]
    addr: String,
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    tracing_subscriber::fmt::init();

    let args = Args::parse();

    let uri: Uri = format!("http://{}", args.addr).parse()?;

    let channel = Channel::builder(uri.clone())
        .user_agent(format!("candle-fl-worker/{}", env!("CARGO_PKG_VERSION")))?
        // Matches the coordinator's 'http2_keepalive_interval'/'_timeout':
        // ping a connection that's been idle (e.g. waiting for the next
        // training round) so a half-open connection is detected and torn
        // down rather than looking alive forever.
        .http2_keep_alive_interval(Duration::from_secs(30))
        .keep_alive_timeout(Duration::from_secs(20))
        .keep_alive_while_idle(true)
        .connect_timeout(Duration::from_secs(10))
        .connect()
        .await?;
    info!(%uri, "connected to coordinator");

    // A restarted worker has no result to send again, so there's no need to
    // recognize it as the same worker.
    let worker_id = Uuid::new_v4();
    let handler = Handler::new(FashionMnistTrainer, select_device()?, worker_id);

    let mut delay = MIN_RECONNECT_DELAY;
    loop {
        match subscribe(&channel, worker_id).await {
            Ok(stream) => {
                info!(%worker_id, "subscribed to coordinator");
                delay = MIN_RECONNECT_DELAY;
                let status = handle_messages(stream, &channel, &handler).await;
                warn!(reason = status.message(), "lost connection to coordinator");
            }
            Err(status) => {
                warn!(
                    reason = status.message(),
                    "failed to subscribe to coordinator"
                );
            }
        }

        tokio::time::sleep(delay).await;
        delay = (delay * 2).min(MAX_RECONNECT_DELAY);
    }
}

async fn subscribe(
    channel: &Channel,
    worker_id: Uuid,
) -> Result<Streaming<CoordinatorMessage>, Status> {
    let request = SubscribeRequest {
        worker_id: worker_id.into(),
    };
    let response = SubscriberClient::new(channel.clone())
        .subscribe(request)
        .await?;
    Ok(response.into_inner())
}

/// Handle the coordinator's messages until the connection is lost, returning
/// the reason.
///
/// Training continues in the background when that happens: the coordinator
/// requests the same round again if it still needs the result, see `Handler`.
///
/// A known gap is that a worker that's still connected but internally wedged
/// (e.g. stuck in a training step) is indistinguishable to the coordinator
/// from one that's just slow -- there's no heartbeat in the protocol. See the
/// doc comment on `coordinator::state::job` for what disconnects the
/// coordinator *does* detect, and why a fixed timeout isn't a safe substitute.
async fn handle_messages(
    mut stream: Streaming<CoordinatorMessage>,
    channel: &Channel,
    handler: &Handler<FashionMnistTrainer>,
) -> Status {
    loop {
        let message = match stream.message().await {
            Ok(Some(message)) => message.message,
            Ok(None) => return Status::unavailable("the coordinator closed the stream"),
            Err(status) => return status,
        };
        let Some(message) = message else {
            continue;
        };

        let channel = channel.clone();
        let handler = handler.clone();

        match message {
            coordinator_message::Message::WeightsRequest(request) => {
                let job_id = request.job_id.clone();
                info!(job_id, "received WeightsRequest");

                task::spawn(async move {
                    match handler.weights(request).await {
                        Ok(message) => send(channel, message, &job_id, "WeightsResponse").await,
                        Err(e) => warn!(job_id, "failed to prepare model: {e}"),
                    }
                });
            }
            coordinator_message::Message::FitRequest(request) => {
                let job_id = request.job_id.clone();
                info!(job_id, "received FitRequest");

                task::spawn(async move {
                    match handler.fit(request).await {
                        Ok(Some(message)) => send(channel, message, &job_id, "FitResponse").await,
                        Ok(None) => {}
                        Err(e) => warn!(job_id, "failed to train model: {e}"),
                    }
                });
            }
        }
    }
}

async fn send(channel: Channel, message: WorkerMessage, job_id: &str, kind: &str) {
    match PublisherClient::new(channel).publish(message).await {
        Ok(_) => info!(%job_id, "sent {}", kind),
        Err(status) => warn!(%job_id, "failed to send {}: {}", kind, status),
    }
}
