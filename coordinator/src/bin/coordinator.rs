use std::{net::SocketAddr, time::Duration};

use clap::Parser;
use coordinator::{
    candlefl::{
        command_server::CommandServer, publisher_server::PublisherServer,
        subscriber_server::SubscriberServer,
    },
    service::{CommandService, PublisherService, SubscriberService},
    state::State,
    strategy::{FedAvg, Runner},
};
use tonic::transport::Server;
use tonic_health::server::health_reporter;
use tracing::info;

#[derive(Parser)]
#[command(version)]
struct Args {
    #[arg(long, default_value_t = String::from("[::1]:50051"))]
    addr: String,

    /// Maximum time to wait for a single worker response before giving up
    /// on it. Unset by default: the coordinator otherwise waits
    /// indefinitely for a worker that is still connected, since training
    /// round durations vary too widely (CPU vs. GPU, dataset size) to have
    /// a safe default. A disconnected worker is detected and does not hang
    /// a round regardless of this setting.
    #[arg(long)]
    worker_deadline_secs: Option<u64>,

    /// Checkpoint jobs to the Redis server (version 6 or newer) at this URL,
    /// and resume an interrupted job on startup. Without it, jobs are only
    /// kept in memory.
    #[cfg(feature = "redis")]
    #[arg(long, env = "REDIS_URL", hide_env_values = true)]
    redis_url: Option<String>,

    /// How long a job waits for its workers to connect again before it
    /// continues without the missing ones, after a restart or after losing
    /// the connection to all of them.
    #[cfg(feature = "redis")]
    #[arg(long, default_value_t = 60)]
    resume_grace_secs: u64,
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    tracing_subscriber::fmt::init();

    let args = Args::parse();

    let addr: SocketAddr = args.addr.parse()?;
    let deadline = args.worker_deadline_secs.map(Duration::from_secs);

    let state = State::with_deadline(deadline);

    // This has to happen before clients can connect, so that none of them can
    // start another job first.
    #[cfg(feature = "redis")]
    let runner = match &args.redis_url {
        Some(url) => {
            let grace = Duration::from_secs(args.resume_grace_secs);
            checkpointing_runner(url, grace, state.clone()).await?
        }
        None => Runner::new(FedAvg::new(), state.clone()),
    };
    #[cfg(not(feature = "redis"))]
    let runner = Runner::new(FedAvg::new(), state.clone());

    let command_service = CommandService::new(runner);
    let publisher_service = PublisherService::new(state.clone());
    let subscriber_service = SubscriberService::new(state.clone());

    let (health_reporter, health_service) = health_reporter();
    health_reporter
        .set_serving::<CommandServer<CommandService<FedAvg>>>()
        .await;
    health_reporter
        .set_serving::<PublisherServer<PublisherService>>()
        .await;
    health_reporter
        .set_serving::<SubscriberServer<SubscriberService>>()
        .await;

    info!(%addr, "coordinator started");

    Server::builder()
        // Ping idle connections so a half-open one (frozen host, dropped
        // network) is torn down instead of leaving a worker looking
        // "connected" forever. This bounds ping latency, not training
        // time, so it's safe regardless of how long a round takes -- see
        // 'coordinator::state::job' for how that distinction matters.
        .http2_keepalive_interval(Some(Duration::from_secs(30)))
        .http2_keepalive_timeout(Some(Duration::from_secs(20)))
        .add_service(health_service)
        .add_service(CommandServer::new(command_service))
        .add_service(PublisherServer::new(publisher_service))
        .add_service(SubscriberServer::new(subscriber_service))
        .serve(addr)
        .await?;

    Ok(())
}

/// A runner that checkpoints to Redis, with the interrupted job resumed.
#[cfg(feature = "redis")]
async fn checkpointing_runner(
    url: &str,
    grace: Duration,
    state: State,
) -> Result<Runner<FedAvg>, Box<dyn std::error::Error>> {
    use std::sync::Arc;

    use coordinator::{
        checkpoint::{Error as CheckpointError, RedisStore},
        strategy::Error,
    };

    let store = RedisStore::connect(url).await?;
    info!("connected to Redis");

    let runner = Runner::with_store(FedAvg::new(), state, Arc::new(store), grace);
    match runner.resume().await {
        Ok(_) => {}
        // Trying again wouldn't help, so don't let this prevent new jobs.
        Err(Error::Checkpoint(error @ CheckpointError::Invalid(_))) => {
            tracing::error!(%error, "can't resume the interrupted job");
        }
        Err(error) => return Err(error.into()),
    }
    Ok(runner)
}
