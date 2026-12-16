mod command;
mod publisher;
mod subscriber;

pub use command::CommandService;
pub use publisher::PublisherService;
pub use subscriber::SubscriberService;

/// Parse the ID of a `kind` (e.g. "job") in a request.
// Every service method's error is a 'Status', regardless of its size.
#[allow(clippy::result_large_err)]
fn parse_id(kind: &str, id: &str) -> Result<uuid::Uuid, tonic::Status> {
    id.parse()
        .map_err(|_| tonic::Status::invalid_argument(format!("invalid {kind} ID \"{id}\"")))
}
