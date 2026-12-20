use std::time::Duration;

use redis::{
    AsyncCommands, AsyncConnectionConfig, Client, IntoConnectionInfo, ProtocolVersion, RedisError,
    Script, aio::MultiplexedConnection,
};
use uuid::Uuid;

use crate::checkpoint::{Checkpoint, CheckpointStore, Error};

/// How long a checkpoint is kept after it was last written. This is how long
/// a finished job's weights are available, but also limits for how long the
/// coordinator can be down and still resume a job.
const EXPIRY: Duration = Duration::from_secs(7 * 24 * 60 * 60);

const CONNECTION_TIMEOUT: Duration = Duration::from_secs(5);

/// A response can take some time, because a request contains a whole model.
const RESPONSE_TIMEOUT: Duration = Duration::from_secs(5);

/// Writes a running job's checkpoint and makes it the active job, unless the
/// job has ended or a later round is already saved. This can be executed late:
/// when a save is cancelled or times out, its request might already be sent,
/// and later requests use other connections.
const SAVE: &str = r"
if redis.call('HEXISTS', KEYS[1], 'ended') == 1 then
    return
end
local round = redis.call('HGET', KEYS[1], 'round')
if round and tonumber(round) > tonumber(ARGV[4]) then
    return
end
redis.call('HSET', KEYS[1], 'data', ARGV[1], 'round', ARGV[4])
redis.call('EXPIRE', KEYS[1], ARGV[2])
redis.call('SET', KEYS[2], ARGV[3], 'EX', ARGV[2])
";

/// Writes a job's final checkpoint, and clears the active job only if it is
/// still this one. This can be executed late, when another job is already
/// running.
const FINISH: &str = r"
redis.call('HSET', KEYS[1], 'data', ARGV[1], 'ended', 1)
redis.call('EXPIRE', KEYS[1], ARGV[2])
if redis.call('GET', KEYS[2]) == ARGV[3] then
    redis.call('DEL', KEYS[2])
end
";

/// Keeps checkpoints in Redis, which has to support RESP3 (version 6 or
/// newer).
///
/// Every operation uses a new connection. They are far apart, usually by a
/// whole round of training, so a connection could silently break in between.
///
/// Only one coordinator at a time can use a Redis database: on startup, each
/// would resume the same job.
pub struct RedisStore {
    client: Client,
    prefix: String,
}

impl RedisStore {
    /// Connect to the Redis server at `url`.
    ///
    /// A `rediss://` URL uses TLS. The server's certificate has to be trusted
    /// by the operating system, or by the file in `SSL_CERT_FILE`.
    ///
    /// # Errors
    ///
    /// Returns an error if the URL is invalid, the server can't be reached,
    /// or it doesn't support RESP3.
    pub async fn connect(url: &str) -> Result<Self, Error> {
        Self::connect_with_prefix(url, "candlefl".to_string()).await
    }

    async fn connect_with_prefix(url: &str, prefix: String) -> Result<Self, Error> {
        // The 'redis' crate doesn't choose a provider, and would panic without
        // one. Fails if there already is one, which is just as good.
        let _ = rustls::crypto::aws_lc_rs::default_provider().install_default();

        let info = url.into_connection_info()?;
        let settings = info
            .redis_settings()
            .clone()
            .set_protocol(ProtocolVersion::RESP3);
        let client = Client::open(info.set_redis_settings(settings))?;

        let store = Self { client, prefix };
        // Fail early if the server isn't usable.
        store.connection().await?;
        Ok(store)
    }

    async fn connection(&self) -> Result<MultiplexedConnection, RedisError> {
        let config = AsyncConnectionConfig::new()
            .set_connection_timeout(Some(CONNECTION_TIMEOUT))
            .set_response_timeout(Some(RESPONSE_TIMEOUT));
        self.client
            .get_multiplexed_async_connection_with_config(&config)
            .await
    }

    fn job_key(&self, job_id: Uuid) -> String {
        format!("{}:job:{job_id}", self.prefix)
    }

    fn active_key(&self) -> String {
        format!("{}:active", self.prefix)
    }
}

#[tonic::async_trait]
impl CheckpointStore for RedisStore {
    async fn save(&self, checkpoint: &Checkpoint) -> Result<(), Error> {
        let () = Script::new(SAVE)
            .key(self.job_key(checkpoint.job_id))
            .key(self.active_key())
            .arg(checkpoint.encode())
            .arg(EXPIRY.as_secs())
            .arg(checkpoint.job_id.to_string())
            .arg(checkpoint.latest.round)
            .invoke_async(&mut self.connection().await?)
            .await?;
        Ok(())
    }

    async fn finish(&self, checkpoint: &Checkpoint) -> Result<(), Error> {
        let () = Script::new(FINISH)
            .key(self.job_key(checkpoint.job_id))
            .key(self.active_key())
            .arg(checkpoint.encode())
            .arg(EXPIRY.as_secs())
            .arg(checkpoint.job_id.to_string())
            .invoke_async(&mut self.connection().await?)
            .await?;
        Ok(())
    }

    async fn load(&self, job_id: Uuid) -> Result<Option<Checkpoint>, Error> {
        let data: Option<Vec<u8>> = self
            .connection()
            .await?
            .hget(self.job_key(job_id), "data")
            .await?;
        data.map(|data| Checkpoint::decode(&data)).transpose()
    }

    async fn load_active(&self) -> Result<Option<Checkpoint>, Error> {
        let active: Option<String> = self.connection().await?.get(self.active_key()).await?;
        let Some(job_id) = active else {
            return Ok(None);
        };
        let job_id = job_id
            .parse()
            .map_err(|_| Error::Invalid(format!("invalid ID \"{job_id}\"")))?;
        self.load(job_id).await
    }
}

impl From<RedisError> for Error {
    fn from(error: RedisError) -> Self {
        if error.is_timeout() {
            Self::Timeout
        } else {
            Self::Store(Box::new(error))
        }
    }
}

/// Most of these need a Redis server at `REDIS_URL`, by default on localhost.
/// Run them with `cargo test -p coordinator -- --ignored`.
#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::{candlefl::RoundUpdate, strategy::Failure, test_util::checkpoint};

    /// A store with a random prefix, so that tests don't interfere with each
    /// other or an actual coordinator.
    async fn store() -> RedisStore {
        let url =
            std::env::var("REDIS_URL").unwrap_or_else(|_| "redis://127.0.0.1:6379".to_string());
        RedisStore::connect_with_prefix(&url, format!("candlefl-test:{}", Uuid::new_v4()))
            .await
            .expect("a Redis server")
    }

    async fn remove(store: &RedisStore, checkpoints: &[&Checkpoint]) {
        let mut keys = vec![store.active_key()];
        keys.extend(checkpoints.iter().map(|c| store.job_key(c.job_id)));
        let () = store.connection().await.unwrap().del(keys).await.unwrap();
    }

    #[tokio::test]
    async fn a_failed_tls_handshake_is_an_error() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("rediss://{}", listener.local_addr().unwrap());
        let server = tokio::spawn(async move {
            while let Ok((connection, _)) = listener.accept().await {
                drop(connection);
            }
        });

        let result = RedisStore::connect(&url).await;

        server.abort();
        assert!(matches!(result, Err(Error::Store(_))));
    }

    #[tokio::test]
    #[ignore = "needs Redis"]
    async fn connects_with_resp3() {
        let store = store().await;

        let info: String = redis::cmd("CLIENT")
            .arg("INFO")
            .query_async(&mut store.connection().await.unwrap())
            .await
            .unwrap();

        assert!(info.contains("resp=3"), "{info}");
    }

    #[tokio::test]
    #[ignore = "needs Redis"]
    async fn save_makes_a_job_active_until_it_is_finished() {
        let store = store().await;
        let running = checkpoint();
        let finished = Checkpoint {
            end: Some(Ok(())),
            ..running.clone()
        };
        assert_eq!(store.load_active().await.unwrap(), None);
        assert_eq!(store.load(running.job_id).await.unwrap(), None);

        store.save(&running).await.unwrap();
        assert_eq!(store.load_active().await.unwrap(), Some(running.clone()));

        store.finish(&finished).await.unwrap();
        assert_eq!(store.load_active().await.unwrap(), None);
        assert_eq!(store.load(running.job_id).await.unwrap(), Some(finished));

        remove(&store, &[&running]).await;
    }

    #[tokio::test]
    #[ignore = "needs Redis"]
    async fn finish_does_not_clear_a_newer_active_job() {
        let store = store().await;
        let (older, newer) = (checkpoint(), checkpoint());

        store.save(&older).await.unwrap();
        store.save(&newer).await.unwrap();
        store.finish(&older).await.unwrap();

        assert_eq!(store.load_active().await.unwrap(), Some(newer.clone()));

        remove(&store, &[&older, &newer]).await;
    }

    #[tokio::test]
    #[ignore = "needs Redis"]
    async fn a_late_save_does_not_revive_a_finished_job() {
        let store = store().await;
        let running = checkpoint();
        let cancelled = Checkpoint {
            end: Some(Err(Failure::Cancelled)),
            ..running.clone()
        };

        store.finish(&cancelled).await.unwrap();
        store.save(&running).await.unwrap();

        assert_eq!(store.load_active().await.unwrap(), None);
        assert_eq!(store.load(running.job_id).await.unwrap(), Some(cancelled));

        remove(&store, &[&running]).await;
    }

    #[tokio::test]
    #[ignore = "needs Redis"]
    async fn a_late_save_does_not_replace_a_later_round() {
        let store = store().await;
        let earlier = checkpoint();
        let later = Checkpoint {
            latest: Arc::new(RoundUpdate {
                round: earlier.latest.round + 1,
                ..RoundUpdate::clone(&earlier.latest)
            }),
            ..earlier.clone()
        };

        store.save(&earlier).await.unwrap();
        store.save(&later).await.unwrap();
        store.save(&earlier).await.unwrap();

        assert_eq!(store.load_active().await.unwrap(), Some(later));

        remove(&store, &[&earlier]).await;
    }

    #[tokio::test]
    #[ignore = "needs Redis"]
    async fn checkpoints_expire() {
        let store = store().await;
        let checkpoint = checkpoint();
        let expiry = async |key: String| -> i64 {
            store.connection().await.unwrap().ttl(key).await.unwrap()
        };

        store.save(&checkpoint).await.unwrap();
        assert!(expiry(store.active_key()).await > 0);
        assert!(expiry(store.job_key(checkpoint.job_id)).await > 0);

        store.finish(&checkpoint).await.unwrap();
        assert!(expiry(store.job_key(checkpoint.job_id)).await > 0);

        remove(&store, &[&checkpoint]).await;
    }
}
