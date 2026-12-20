use clap::Parser;
use tokio_stream::StreamExt;
use tonic::transport::{Channel, Uri};
use tracing::info;
use worker::candlefl::{
    AttachRequest, CancelRequest, RoundUpdate, TrainRequest, command_client::CommandClient,
    train_response::Update,
};

#[derive(Parser)]
#[command(version)]
struct Args {
    #[arg(long, default_value_t = String::from("[::1]:50051"))]
    addr: String,

    /// Number of rounds to train for
    #[arg(required_unless_present_any = ["attach", "cancel"])]
    rounds: Option<u64>,

    /// Follow an existing job instead of starting one. Without an ID, follow
    /// the running job
    #[arg(long, value_name = "JOB_ID", conflicts_with = "rounds")]
    attach: Option<Option<String>>,

    /// Cancel the running job instead of starting one. With an ID, only if it
    /// is that job
    #[arg(long, value_name = "JOB_ID", conflicts_with_all = ["rounds", "attach"])]
    cancel: Option<Option<String>>,
}

/// Simple command to request the coordinator to start a federated learning training run.
#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    tracing_subscriber::fmt::init();

    let args = Args::parse();

    let uri: Uri = format!("http://{}", args.addr).parse()?;

    let channel = Channel::builder(uri.clone())
        .user_agent(format!("candle-fl-command/{}", env!("CARGO_PKG_VERSION")))?
        .connect()
        .await?;
    let mut client = CommandClient::new(channel);

    info!(%uri, "connected to coordinator");

    let mut response_stream = if let Some(job_id) = args.cancel {
        let response = client.cancel(CancelRequest { job_id }).await?;
        info!(job_id = response.into_inner().job_id, "cancelled job");
        return Ok(());
    } else if let Some(job_id) = args.attach {
        client.attach(AttachRequest { job_id }).await?
    } else {
        let rounds = args.rounds.expect("required without the other options");
        client.train(TrainRequest { rounds }).await?
    }
    .into_inner();

    while let Some(response) = response_stream.next().await {
        match response?.update {
            // Sent first, so that the job can be found again if this command
            // is stopped at any point.
            Some(Update::JobId(job_id)) => info!(job_id, "following job"),
            Some(Update::Round(round)) => log_round(&round),
            None => {}
        }
    }

    info!(%uri, "training completed");

    Ok(())
}

fn log_round(round: &RoundUpdate) {
    let Some(metrics) = &round.metrics else {
        info!(job_id = %round.job_id, "received initial weights");
        return;
    };

    // A variable-length list doesn't fit structured fields; fold it into
    // one, so a round still logs exactly once.
    let workers = metrics
        .workers
        .iter()
        .map(|w| {
            format!(
                "{}(loss={}, num_examples={})",
                w.address, w.loss, w.num_examples
            )
        })
        .collect::<Vec<_>>()
        .join(", ");

    info!(
        job_id = %round.job_id,
        loss = metrics.loss,
        num_examples = metrics.num_examples,
        workers = %workers,
        "training round {} completed", round.round
    );
}
