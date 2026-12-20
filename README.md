# Federated Learning with Candle

This is a proof-of-concept of federated learning using the
[Candle](https://github.com/huggingface/candle) framework with Rust.
It implements the [FedAvg](https://arxiv.org/abs/1602.05629) algorithm for
horizontal federated learning with data provided by workers.

Multiple workers connect to a coordinator, which orchestrates them to train a
model on their local data. The focus of this code is on the distributed system
needed for federated learning, not on the machine learning model. As such, the
model is the classic [LeNet](https://ieeexplore.ieee.org/document/726791) CNN
and each worker trains on the same
[FashionMNIST](https://github.com/zalandoresearch/fashion-mnist) dataset.

## Architecture

The components communicate using [gRPC](https://grpc.io/) in a client-server
model.

### Coordinator

A coordinator manages the training process.
It provides a publish-subscribe service for workers to connect to, send
training requests, and receive training results. These results are then
aggregated by the coordinator.

### Worker

Workers have access to their local training data. They connect to a coordinator
and wait for training requests. When they receive a training request, they train
a model on their local data and send the trained model back to the coordinator.

## Usage

Ensure that you have `protoc` installed and in `$PATH`.
Start the coordinator with `cargo run -r --bin coordinator` then connect one
or more workers with `cargo run -r --bin worker`. With the workers connected,
start a training run with `cargo run -r --bin start_training 10`. This will
train the model for 10 rounds. For example:

```shell
$ cargo run -r --bin coordinator &
$ cargo run -r --bin worker &
$ cargo run -r --bin worker &
$ cargo run -r --bin start_training 10
```

The coordinator waits indefinitely for a still-connected worker to respond
by default -- round durations vary too widely (CPU vs. GPU, dataset size)
for a safe default deadline. Pass `--worker-deadline-secs <N>` to the
coordinator to opt into a hard per-request cap instead; disconnected
workers are detected and don't hang a round regardless of this setting.

Follow the running job with `start_training --attach`, or stop it with
`start_training --cancel`. Both also accept a job ID, to select a specific job.
Set `RUST_LOG=info` to log the job ID when a run starts, along with the progress
of each component.
A worker that loses its connection to the coordinator connects again.

### Checkpoints

By default, a coordinator only keeps jobs in memory. They are lost when it
stops, and a job ends when no client follows it anymore.

With `--redis-url <URL>` (or the `REDIS_URL` environment variable), the
coordinator saves a checkpoint to [Redis](https://redis.io/) after every
round. Redis 6 or newer is required. For example:

```shell
$ docker run -d -p 127.0.0.1:6379:6379 redis
$ cargo run -r --bin coordinator -- --redis-url redis://127.0.0.1:6379
```

- A job continues without a client. Use `--attach` to follow it, or
  `--attach <job-id>` to get the result of a job that ended.
- A restarted coordinator resumes the job that was running. It waits for that
  job's workers to connect again, but continues without the missing ones after
  `--resume-grace-secs` (60 by default), as long as there is any worker.
- If a running job loses the connection to all of its workers, it waits for them
  in the same way. Without Redis, the job fails.
- The interrupted round isn't trained again by workers that finished it in the
  meantime: they keep their latest result and send it again.
- If Redis becomes unavailable, training continues. A restart then loses the
  rounds since the last successful checkpoint. On startup, however, the
  coordinator exits if it can't connect.
- Checkpoints expire 7 days after they were last written. A job can't be
  resumed after that.

Use a `rediss://` URL to connect with TLS. The server's certificate has to be
trusted by the operating system. For a private certificate authority, set
`SSL_CERT_FILE` to its certificate.

Redis support is the `redis` feature of the `coordinator` crate, which is
enabled by default. Build with `--no-default-features` to leave it out.

## Development

Ensure that you have `protoc` installed and in `$PATH` (needed by both crates'
`build.rs` to compile the protos in `api/proto/`).

```shell
$ cargo fmt --all --check                               # formatting
$ cargo clippy --workspace --all-targets -- -D warnings # lints
$ cargo test --workspace --all-targets                  # unit + integration tests
$ cargo test --workspace --doc                          # doc tests
$ cargo test -p coordinator -- --ignored                # Redis tests, need a server at $REDIS_URL
```

### Known limitations

- Only one coordinator at a time can use a Redis database. Nothing enforces
  this, and each one would resume the same job. Stop a coordinator before
  starting its replacement.
- A job that is interrupted before it has its initial weights isn't resumed.
- Workers aren't authenticated: any client can respond with another worker's
  ID.
- Connections to Redis can't use client certificates.
- A worker that's still connected but internally wedged (e.g. stuck
  mid-epoch) is indistinguishable from one that's simply still training.
  See the module doc on `coordinator::state::job` for what the coordinator
  *does* detect (disconnects, half-open connections) and why a fixed timeout
  isn't used as a substitute.
