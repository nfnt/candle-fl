//! Checkpoints of a job's progress, so that it can be resumed after a restart
//! of the coordinator.
//!
//! A checkpoint is written after every round. It contains that round's
//! weights and the ID of the *next* round, which has a purpose: when the next
//! round is interrupted, the resumed job requests it under the same ID, and
//! workers respond with the result that they might already have. If the
//! checkpoint couldn't be written, the resumed job repeats earlier rounds
//! under new IDs, and results from before the restart don't get mixed into
//! those.
//!
//! Everything else is local to a coordinator process, see `crate::state`.

use std::{
    collections::HashMap,
    sync::{Arc, Mutex, MutexGuard},
};

use prost::Message;
use thiserror::Error;
use uuid::Uuid;

use crate::{candlefl::RoundUpdate, strategy::Failure};

#[cfg(feature = "redis")]
pub use self::redis::RedisStore;

#[cfg(feature = "redis")]
mod redis;

/// Increased on incompatible changes to `Encoded`.
const VERSION: u32 = 1;

#[derive(Debug, Error)]
pub enum Error {
    #[error("the checkpoint store failed: {0}")]
    Store(#[source] Box<dyn std::error::Error + Send + Sync>),
    #[error("the checkpoint store didn't respond in time")]
    Timeout,
    #[error("invalid checkpoint: {0}")]
    Invalid(String),
}

/// A job's progress after its latest completed round.
#[derive(Clone, Debug, PartialEq)]
pub struct Checkpoint {
    pub job_id: Uuid,
    pub num_rounds: u64,
    /// The latest completed round.
    pub latest: Arc<RoundUpdate>,
    pub next_round_id: Uuid,
    /// The workers that were connected when this was created.
    pub worker_ids: Vec<Uuid>,
    /// How the job ended, or `None` if it didn't yet.
    pub end: Option<Result<(), Failure>>,
}

/// Where checkpoints are kept.
#[tonic::async_trait]
pub trait CheckpointStore: Send + Sync + 'static {
    /// Save the progress of a running job, and make it the active job.
    ///
    /// A save can still take effect after its future was dropped. It must then
    /// not replace a later round, or the final state of a job that ended.
    async fn save(&self, checkpoint: &Checkpoint) -> Result<(), Error>;

    /// Save the final state of a job that ended. If it is the active job,
    /// there is none afterwards.
    async fn finish(&self, checkpoint: &Checkpoint) -> Result<(), Error>;

    async fn load(&self, job_id: Uuid) -> Result<Option<Checkpoint>, Error>;

    /// Load the job that has to be resumed after a restart, if any.
    async fn load_active(&self) -> Result<Option<Checkpoint>, Error>;
}

/// Keeps encoded checkpoints in memory. They don't survive a restart of the
/// process, so this is only useful to test what happens around one.
#[derive(Clone, Default)]
pub struct MemoryStore(Arc<Mutex<MemoryStoreInner>>);

#[derive(Default)]
struct MemoryStoreInner {
    jobs: HashMap<Uuid, Vec<u8>>,
    active: Option<Uuid>,
}

impl MemoryStore {
    fn lock(&self) -> MutexGuard<'_, MemoryStoreInner> {
        self.0.lock().expect("store lock")
    }
}

#[tonic::async_trait]
impl CheckpointStore for MemoryStore {
    async fn save(&self, checkpoint: &Checkpoint) -> Result<(), Error> {
        let mut inner = self.lock();
        inner.jobs.insert(checkpoint.job_id, checkpoint.encode());
        inner.active = Some(checkpoint.job_id);
        Ok(())
    }

    async fn finish(&self, checkpoint: &Checkpoint) -> Result<(), Error> {
        let mut inner = self.lock();
        inner.jobs.insert(checkpoint.job_id, checkpoint.encode());
        inner.active = inner.active.filter(|id| *id != checkpoint.job_id);
        Ok(())
    }

    async fn load(&self, job_id: Uuid) -> Result<Option<Checkpoint>, Error> {
        let inner = self.lock();
        inner
            .jobs
            .get(&job_id)
            .map(|data| Checkpoint::decode(data))
            .transpose()
    }

    async fn load_active(&self) -> Result<Option<Checkpoint>, Error> {
        let active = self.lock().active;
        match active {
            Some(job_id) => self.load(job_id).await,
            None => Ok(None),
        }
    }
}

/// The stored form of a `Checkpoint`.
#[derive(Clone, PartialEq, Message)]
struct Encoded {
    #[prost(uint32, tag = "1")]
    version: u32,
    #[prost(uint64, tag = "2")]
    num_rounds: u64,
    /// Also contains the job's ID.
    #[prost(message, optional, tag = "3")]
    latest: Option<RoundUpdate>,
    #[prost(string, tag = "4")]
    next_round_id: String,
    #[prost(string, repeated, tag = "5")]
    worker_ids: Vec<String>,
    #[prost(enumeration = "Status", tag = "6")]
    status: i32,
    /// Only used with `Status::Failed`.
    #[prost(string, tag = "7")]
    error: String,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, prost::Enumeration)]
#[repr(i32)]
enum Status {
    Running = 0,
    Completed = 1,
    Failed = 2,
    Cancelled = 3,
}

impl Checkpoint {
    fn encode(&self) -> Vec<u8> {
        let (status, error) = match &self.end {
            None => (Status::Running, String::new()),
            Some(Ok(())) => (Status::Completed, String::new()),
            Some(Err(Failure::Failed(error))) => (Status::Failed, error.clone()),
            Some(Err(Failure::Cancelled)) => (Status::Cancelled, String::new()),
        };
        Encoded {
            version: VERSION,
            num_rounds: self.num_rounds,
            latest: Some(RoundUpdate::clone(&self.latest)),
            next_round_id: self.next_round_id.to_string(),
            worker_ids: self.worker_ids.iter().map(Uuid::to_string).collect(),
            status: status.into(),
            error,
        }
        .encode_to_vec()
    }

    fn decode(data: &[u8]) -> Result<Self, Error> {
        let encoded = Encoded::decode(data).map_err(|e| Error::Invalid(e.to_string()))?;
        if encoded.version != VERSION {
            let version = encoded.version;
            return Err(Error::Invalid(format!("unsupported version {version}")));
        }

        let end = match encoded.status() {
            Status::Running => None,
            Status::Completed => Some(Ok(())),
            Status::Failed => Some(Err(Failure::Failed(encoded.error))),
            Status::Cancelled => Some(Err(Failure::Cancelled)),
        };
        let latest = encoded
            .latest
            .ok_or_else(|| Error::Invalid("missing weights".to_string()))?;
        let parse = |id: &str| {
            id.parse::<Uuid>()
                .map_err(|_| Error::Invalid(format!("invalid ID \"{id}\"")))
        };

        Ok(Self {
            job_id: parse(&latest.job_id)?,
            num_rounds: encoded.num_rounds,
            latest: Arc::new(latest),
            next_round_id: parse(&encoded.next_round_id)?,
            worker_ids: encoded
                .worker_ids
                .iter()
                .map(|id| parse(id))
                .collect::<Result<_, _>>()?,
            end,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_util::checkpoint;

    #[test]
    fn decode_round_trips_with_encode() {
        for end in [
            None,
            Some(Ok(())),
            Some(Err(Failure::Failed("reason".to_string()))),
            Some(Err(Failure::Cancelled)),
        ] {
            let checkpoint = Checkpoint {
                end,
                ..checkpoint()
            };

            let decoded = Checkpoint::decode(&checkpoint.encode()).unwrap();

            assert_eq!(decoded, checkpoint);
        }
    }

    #[test]
    fn decode_rejects_invalid_data() {
        let other_version = Encoded {
            version: VERSION + 1,
            ..Encoded::decode(checkpoint().encode().as_slice()).unwrap()
        };

        for data in [
            b"garbage".to_vec(),
            Vec::new(),
            other_version.encode_to_vec(),
        ] {
            let result = Checkpoint::decode(&data);
            assert!(matches!(result, Err(Error::Invalid(_))));
        }
    }
}
