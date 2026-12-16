use std::pin::Pin;

use tokio::sync::mpsc;
use tokio_stream::{Stream, StreamExt, wrappers::ReceiverStream};
use tonic::{Request, Response, Status};
use tracing::info;

use crate::{
    candlefl::{CoordinatorMessage, SubscribeRequest, subscriber_server::Subscriber},
    service::parse_id,
    state::State,
};

pub struct SubscriberService {
    state: State,
}

impl SubscriberService {
    #[must_use]
    pub const fn new(state: State) -> Self {
        Self { state }
    }
}

#[tonic::async_trait]
impl Subscriber for SubscriberService {
    type SubscribeStream = Pin<Box<dyn Stream<Item = Result<CoordinatorMessage, Status>> + Send>>;

    async fn subscribe(
        &self,
        request: Request<SubscribeRequest>,
    ) -> Result<Response<Self::SubscribeStream>, Status> {
        let addr = request
            .remote_addr()
            .ok_or_else(|| Status::internal("missing remote address"))?;

        let worker_id = parse_id("worker", &request.get_ref().worker_id)?;

        info!(%worker_id, %addr, "worker subscribing");

        let (sender, receiver) = mpsc::channel(32);

        self.state.add_worker(worker_id, addr, sender);

        Ok(Response::new(
            Box::pin(ReceiverStream::new(receiver).map(Ok)) as Self::SubscribeStream,
        ))
    }
}
