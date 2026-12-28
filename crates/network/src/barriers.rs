//! Shipped Context barrier masks and Graph::record fill order (MIT).
//! Safe records become Vulkan barriers only at the existing command border.
use ash::vk;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Barrier {
    Compute,
    Transfer,
    BeforeTransferWrite,
}
impl Barrier {
    pub fn masks(self) -> [u64; 4] {
        let compute = vk::PipelineStageFlags2::COMPUTE_SHADER;
        let transfer = vk::PipelineStageFlags2::TRANSFER;
        let read = vk::AccessFlags2::SHADER_STORAGE_READ;
        let write = vk::AccessFlags2::SHADER_STORAGE_WRITE;
        let tr = vk::AccessFlags2::TRANSFER_READ;
        let tw = vk::AccessFlags2::TRANSFER_WRITE;
        let (source_stage, source_access, target_stage, target_access) = match self {
            Self::Compute => (compute, write, compute, read | write),
            Self::Transfer => (compute | transfer, write | tw, compute | transfer, read | write | tr | tw),
            Self::BeforeTransferWrite => (compute | transfer, write | tw, transfer, tw),
        };
        [source_stage.as_raw(), source_access.as_raw(), target_stage.as_raw(), target_access.as_raw()]
    }
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Event {
    Barrier([u64; 4]),
    Fill { buffer_bytes: u64, offset: u64, size: u64, value: u32 },
    Launch(usize),
}
/// A planning/warm-up primary and both frame secondaries have the same graph
/// schedule; the secondaries additionally order their external reads and writes.
pub fn recording(launch_range: std::ops::Range<usize>, secondary: bool) -> Vec<Event> {
    let mut events = Vec::new();
    if secondary {
        events.push(Event::Barrier(Barrier::Compute.masks()));
    }
    events.push(Event::Barrier(Barrier::BeforeTransferWrite.masks()));
    events.push(Event::Fill { buffer_bytes: 96 * 6144, offset: 0, size: vk::WHOLE_SIZE, value: 0 });
    events.push(Event::Barrier(Barrier::Transfer.masks()));
    for index in launch_range {
        events.push(Event::Launch(index));
        events.push(Event::Barrier(Barrier::Compute.masks()));
    }
    if secondary {
        events.push(Event::Barrier(Barrier::Compute.masks()));
    }
    events
}
