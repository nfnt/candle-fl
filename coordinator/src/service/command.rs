use std::{pin::Pin, sync::Arc};

use tokio_stream::{self as stream, Stream, StreamExt};
use tonic::{Request, Response, Status};
use uuid::Uuid;

use crate::{
    candlefl::{
        AttachRequest, CancelRequest, CancelResponse, TrainRequest, TrainResponse,
        command_server::Command, train_response::Update,
    },
    service::parse_id,
    strategy::{Error, Failure, RunStream, Runner, Strategy},
};

pub struct CommandService<S> {
    runner: Runner<S>,
}

impl<S: Strategy> CommandService<S> {
    pub const fn new(runner: Runner<S>) -> Self {
        Self { runner }
    }
}

type TrainResponseStream = Pin<Box<dyn Stream<Item = Result<TrainResponse, Status>> + Send>>;

#[tonic::async_trait]
impl<S: Strategy> Command for CommandService<S> {
    type TrainStream = TrainResponseStream;
    type AttachStream = TrainResponseStream;

    async fn train(
        &self,
        request: Request<TrainRequest>,
    ) -> Result<Response<TrainResponseStream>, Status> {
        let updates = self
            .runner
            .start(request.into_inner().rounds)
            .map_err(to_status)?;
        Ok(Response::new(to_responses(updates)))
    }

    async fn attach(
        &self,
        request: Request<AttachRequest>,
    ) -> Result<Response<TrainResponseStream>, Status> {
        let job_id = parse_job_id(request.get_ref().job_id.as_deref())?;
        let updates = self.runner.attach(job_id).await.map_err(to_status)?;
        Ok(Response::new(to_responses(updates)))
    }

    async fn cancel(
        &self,
        request: Request<CancelRequest>,
    ) -> Result<Response<CancelResponse>, Status> {
        let job_id = parse_job_id(request.get_ref().job_id.as_deref())?;
        let job_id = self.runner.cancel(job_id).await.map_err(to_status)?;
        Ok(Response::new(CancelResponse {
            job_id: job_id.to_string(),
        }))
    }
}

#[allow(clippy::result_large_err)]
fn parse_job_id(id: Option<&str>) -> Result<Option<Uuid>, Status> {
    id.map(|id| parse_id("job", id)).transpose()
}

fn to_responses(updates: RunStream) -> TrainResponseStream {
    let job_id = Update::JobId(updates.job_id.to_string());
    let rounds = updates.map(|update| match update {
        Ok(update) => Ok(Update::Round(Arc::unwrap_or_clone(update))),
        Err(failure @ Failure::Failed(_)) => Err(Status::internal(failure.to_string())),
        Err(failure @ Failure::Cancelled) => Err(Status::cancelled(failure.to_string())),
    });
    let responses = stream::once(Ok(job_id)).chain(rounds).map(|update| {
        update.map(|update| TrainResponse {
            update: Some(update),
        })
    });
    Box::pin(responses)
}

// Used with 'map_err', which passes the error by value.
#[allow(clippy::needless_pass_by_value)]
fn to_status(error: Error) -> Status {
    let message = error.to_string();
    match error {
        Error::AlreadyRunning(_) => Status::failed_precondition(message),
        Error::UnknownJob(_) | Error::NotRunning => Status::not_found(message),
        _ => Status::internal(message),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        state::State,
        test_util::{ScriptedStrategy, Step, spawn_worker, value_of},
    };

    fn service() -> (CommandService<ScriptedStrategy>, ScriptedStrategy) {
        let state = State::new();
        spawn_worker(&state, 0.0);
        let strategy = ScriptedStrategy::default();
        let service = CommandService::new(Runner::new(strategy.clone(), state));
        (service, strategy)
    }

    async fn train(service: &CommandService<ScriptedStrategy>, rounds: u64) -> TrainResponseStream {
        service
            .train(Request::new(TrainRequest { rounds }))
            .await
            .unwrap()
            .into_inner()
    }

    async fn next_job_id(responses: &mut TrainResponseStream) -> String {
        match responses.next().await.unwrap().unwrap().update {
            Some(Update::JobId(job_id)) => job_id,
            other => panic!("expected the job's ID, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn train_streams_rounds_before_reporting_a_failure() {
        let (service, strategy) = service();
        strategy.then([Step::Return(1.0), Step::Fail]);

        let mut responses = train(&service, 2).await;

        let job_id = next_job_id(&mut responses).await;
        let responses: Vec<_> = responses.collect().await;
        assert_eq!(responses.len(), 3);
        let rounds: Vec<_> = responses[..2]
            .iter()
            .map(|response| match &response.as_ref().unwrap().update {
                Some(Update::Round(round)) => round,
                other => panic!("expected a round, got {other:?}"),
            })
            .collect();
        for (update, round) in rounds.iter().zip([0u32, 1]) {
            assert_eq!(update.job_id, job_id);
            assert_eq!(update.round, u64::from(round));
            assert_eq!(value_of(&update.weights), f64::from(round));
        }
        assert_eq!(
            rounds[1].metrics,
            Some(ScriptedStrategy::metrics(1.0).into())
        );
        assert_eq!(
            responses[2].as_ref().unwrap_err().code(),
            tonic::Code::Internal
        );
    }

    #[tokio::test]
    async fn errors_map_to_their_status_codes() {
        let (service, _strategy) = service();
        let mut first = train(&service, 1).await;
        let job_id = next_job_id(&mut first).await;

        let second = service
            .train(Request::new(TrainRequest { rounds: 1 }))
            .await;
        assert_eq!(
            second.err().unwrap().code(),
            tonic::Code::FailedPrecondition
        );

        let attach = async |job_id: &str| {
            let job_id = Some(job_id.to_string());
            let response = service.attach(Request::new(AttachRequest { job_id })).await;
            response.err().map(|status| status.code())
        };
        assert_eq!(attach(&job_id).await, None);
        assert_eq!(
            attach("not-a-uuid").await,
            Some(tonic::Code::InvalidArgument)
        );
        assert_eq!(
            attach(&Uuid::new_v4().to_string()).await,
            Some(tonic::Code::NotFound)
        );

        let cancel = async || {
            let response = service.cancel(Request::new(CancelRequest { job_id: None }));
            response.await.map(|response| response.into_inner().job_id)
        };
        assert_eq!(cancel().await.unwrap(), job_id);
        let end = first.filter_map(Result::err).next().await.unwrap();
        assert_eq!(end.code(), tonic::Code::Cancelled);
        assert_eq!(cancel().await.unwrap_err().code(), tonic::Code::NotFound);
    }
}
