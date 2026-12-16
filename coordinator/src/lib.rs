pub mod candlefl {
    tonic::include_proto!("candlefl.v1");
}
pub mod checkpoint;
pub mod service;
pub mod state;
pub mod strategy;
#[cfg(test)]
mod test_util;
