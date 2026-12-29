//! Immutable temporal descriptor ABI from Linux nr_runtime.cpp's constructor
//! (mochizuki0323, MIT; LICENSE-MIT). Kept independent of Vulkan allocation so
//! the ORIGINAL constructor can validate it in the CPU recording oracle.
use crate::frame_owner::History;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Resource {
    Activations,
    Weights,
    Noise,
    Input,
    Output,
    PreParams,
    Params,
    Flow,
    HistoryRead(usize),
    HistoryWrite(usize),
    Depth,
}
pub(crate) struct Temporal {
    pub pre: Vec<Resource>,
    pub post: Vec<Resource>,
    pub pre_module: &'static str,
    pub post_module: &'static str,
    pub push_bytes: u32,
}
impl Temporal {
    pub fn new(parity: usize, precision: History, nohi: bool) -> Self {
        use Resource::{
            Activations as A, Depth as D, Flow as F, HistoryRead as H, HistoryWrite as O, Input as I, Noise as N, Output, Params as P, PreParams as Q,
            Weights as W,
        };
        Self {
            pre: vec![A, A, W, W, W, N, Q, I, F, H(parity), D],
            post: vec![A, A, W, W, W, P, Output, O(parity ^ 1), I, F, H(parity)],
            pre_module: if nohi { "temporal_pre_fp32nh" } else { "temporal_pre_fp32" },
            post_module: match precision {
                History::Float16 => "temporal_post_fp32h16",
                History::Float32 => "temporal_post_fp32",
            },
            push_bytes: 128,
        }
    }
}
