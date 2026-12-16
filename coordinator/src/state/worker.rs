use std::{net::SocketAddr, sync::Arc};

use tokio::sync::{mpsc, watch};
use uuid::Uuid;

use crate::candlefl::CoordinatorMessage;

#[derive(Clone)]
pub struct Worker {
    id: Uuid,
    addr: SocketAddr,
    sender: mpsc::Sender<CoordinatorMessage>,
}

impl Worker {
    pub const fn new(id: Uuid, addr: SocketAddr, sender: mpsc::Sender<CoordinatorMessage>) -> Self {
        Self { id, addr, sender }
    }

    pub const fn id(&self) -> Uuid {
        self.id
    }

    pub const fn addr(&self) -> SocketAddr {
        self.addr
    }

    pub const fn sender(&self) -> &mpsc::Sender<CoordinatorMessage> {
        &self.sender
    }
}

/// The connected workers, in the order they connected. Clones share the same
/// underlying list.
#[derive(Clone)]
pub struct Workers(Arc<watch::Sender<Vec<Worker>>>);

impl Workers {
    pub fn new() -> Self {
        Self(Arc::new(watch::Sender::new(Vec::new())))
    }

    /// Add a worker, replacing its earlier connection if it has one, and
    /// drop any worker that disconnected.
    pub fn add(&self, worker: Worker) {
        self.0.send_modify(|workers| {
            workers.retain(|other| other.id != worker.id && !other.sender.is_closed());
            workers.push(worker);
        });
    }

    pub fn connected(&self) -> Vec<Worker> {
        self.0
            .borrow()
            .iter()
            .filter(|worker| !worker.sender.is_closed())
            .cloned()
            .collect()
    }
}
