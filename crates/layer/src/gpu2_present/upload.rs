//! One replaceable upload ahead of the network. The standard mutex/condition-variable handoff
//! owns exactly two device-local buffers: the current frame and one candidate, never a FIFO.
use super::*;
use crate::gpu2_copy::{Buffer, Queue};

#[derive(Clone, Copy)]
pub(super) struct Loaded {
    pub frame: Frame,
    pub id: usize,
    pub buffer: vk::Buffer,
    pub ready: vk::Semaphore,
}

struct State {
    free: Vec<usize>,
    ready: Option<Loaded>,
    waiting: bool,
    refresh: bool,
    stopped: bool,
    enabled: bool,
    error: Option<vk::Result>,
}

struct Control {
    state: Mutex<State>,
    wake: Condvar,
}

struct Resources {
    device: ash::Device,
    queue: Queue,
    pool: vk::CommandPool,
    buffers: Vec<Buffer>,
    cmds: Vec<vk::CommandBuffer>,
    fences: Vec<vk::Fence>,
    ready: Vec<vk::Semaphore>,
    unconsumed: [AtomicBool; 2],
    submitted: [AtomicBool; 2],
    reader_cmd: vk::CommandBuffer,
    readers: Mutex<Vec<vk::Fence>>,
}

impl Resources {
    unsafe fn new(second: &Second, queue: Queue, bytes: u64, reader_cmd: vk::CommandBuffer) -> ash::prelude::VkResult<Self> {
        let d = &second.device;
        unsafe {
            let pool = d.create_command_pool(
                &vk::CommandPoolCreateInfo::default().queue_family_index(queue.family).flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                None,
            )?;
            let mut resources = Self {
                device: d.clone(),
                queue,
                pool,
                buffers: Vec::new(),
                cmds: Vec::new(),
                fences: Vec::new(),
                ready: Vec::new(),
                unconsumed: std::array::from_fn(|_| AtomicBool::new(false)),
                submitted: std::array::from_fn(|_| AtomicBool::new(false)),
                reader_cmd,
                readers: Mutex::new(Vec::new()),
            };
            resources.cmds = crate::loader_data::allocate_commands(d, &vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(2))?;
            for _ in 0..2 {
                resources.buffers.push(Buffer::new(d, &second.instance, second.physical, bytes, &[queue.family, second.family])?);
                resources.fences.push(d.create_fence(&Default::default(), None)?);
                resources.ready.push(d.create_semaphore(&Default::default(), None)?);
            }
            Ok(resources)
        }
    }
}

impl Drop for Resources {
    fn drop(&mut self) {
        unsafe {
            let mut pending: Vec<_> = self.fences.iter().enumerate().filter(|(i, _)| self.submitted[*i].load(Ordering::Acquire)).map(|(_, f)| *f).collect();
            pending.extend(self.readers.lock().unwrap_or_else(std::sync::PoisonError::into_inner).iter().copied());
            if !pending.is_empty() && self.device.wait_for_fences(&pending, true, crate::FENCE_WAIT_TIMEOUT.as_nanos() as u64).is_err() {
                crate::log!("[present2] upload still pending: its resources remain until device destruction");
                return;
            }
            if self.reader_cmd != vk::CommandBuffer::null() && self.device.reset_command_buffer(self.reader_cmd, vk::CommandBufferResetFlags::empty()).is_err()
            {
                crate::log!("[present2] upload reader recording could not reset: resources remain until device destruction");
                return;
            }
            self.device.destroy_command_pool(self.pool, None);
            for semaphore in &self.ready {
                self.device.destroy_semaphore(*semaphore, None);
            }
            for fence in &self.fences {
                self.device.destroy_fence(*fence, None);
            }
            for buffer in &self.buffers {
                buffer.destroy(&self.device);
            }
        }
    }
}

pub(super) struct Worker {
    control: Arc<Control>,
    resources: Arc<Resources>,
    ring: Arc<Ring>,
    thread: Option<std::thread::JoinHandle<()>>,
    game: ash::Device,
    fences: Vec<vk::Fence>,
}

impl Worker {
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn new(
        second: &Second,
        ring: &Arc<Ring>,
        shared: &Arc<Shared>,
        sources: &[(usize, vk::Fence)],
        stages: &[Stage],
        bytes: u64,
        game: &ash::Device,
        reader_cmd: vk::CommandBuffer,
    ) -> Result<Option<Self>, String> {
        let Some(queue) = second.upload else { return Ok(None) };
        let resources = Arc::new(unsafe { Resources::new(second, queue, bytes, reader_cmd) }.map_err(|e| format!("upload lookahead resources ({e:?})"))?);
        let control = Arc::new(Control {
            state: Mutex::new(State { free: vec![1, 0], ready: None, waiting: false, refresh: false, stopped: false, enabled: false, error: None }),
            wake: Condvar::new(),
        });
        let (r, c, ring_worker, shared, game_worker) = (resources.clone(), control.clone(), ring.clone(), shared.clone(), game.clone());
        let stages: Vec<_> = stages.iter().map(|s| (s.buffer, s.ptr as usize)).collect();
        let fences = sources.iter().map(|source| source.1).collect();
        let sources = sources.to_vec();
        let thread = std::thread::Builder::new()
            .name("nf-upload2".into())
            .spawn(move || {
                let result = unsafe { run(&r, &c, &ring_worker, &shared, &game_worker, &sources, &stages, bytes) };
                let mut state = c.state.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                if let Err(e) = result {
                    state.error = Some(e);
                }
                state.stopped = true;
                c.wake.notify_all();
            })
            .map_err(|e| format!("upload worker ({e})"))?;
        Ok(Some(Self { control, resources, ring: ring.clone(), thread: Some(thread), game: game.clone(), fences }))
    }

    #[cfg(test)]
    pub fn wait_candidate(&self, number: u64) {
        let deadline = Instant::now() + Duration::from_secs(5);
        let mut state = self.control.state.lock().unwrap();
        loop {
            assert!(Instant::now() < deadline && state.error.is_none(), "candidate {number} missing");
            if state.ready.is_some_and(|loaded| loaded.frame.number == number) {
                return;
            }
            state = self.control.wake.wait_timeout(state, Duration::from_millis(10)).unwrap().0;
        }
    }

    pub fn take(&self) -> ash::prelude::VkResult<Option<Loaded>> {
        let mut state = self.control.state.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        // At most one upload after demand: do not chase a continuously arriving producer.
        let mut accept_current = state.waiting || state.ready.is_none() || state.refresh;
        loop {
            if let Some(e) = state.error {
                return Err(e);
            }
            if state.stopped || self.ring.lock().closed {
                return Ok(None);
            }
            if let Some(frame) = state.ready.filter(|_| !state.refresh) {
                if frame.frame.seq < self.ring.lock().taken {
                    // A newer source was already selected (possibly dropped while the viewer
                    // held its pool). Never deliver a late upload that would put time back.
                    state.ready = None;
                    self.ring.done(frame.frame.slot, false);
                    self.resources.unconsumed[frame.id].store(true, Ordering::Release);
                    state.free.push(frame.id);
                    accept_current = true;
                    self.control.wake.notify_all();
                    continue;
                }
                let mut newer = false;
                if !accept_current {
                    let ring = self.ring.lock();
                    for (k, slot) in ring.slots.iter().enumerate() {
                        if matches!(slot, SlotState::Ready(f) if f.seq > frame.frame.seq) && unsafe { self.game.get_fence_status(self.fences[k]) }? {
                            newer = true;
                            break;
                        }
                    }
                }
                if newer {
                    state.refresh = true;
                    accept_current = true;
                    self.control.wake.notify_all();
                } else {
                    state.ready = None;
                    state.waiting = false;
                    self.control.wake.notify_all();
                    return Ok(Some(frame));
                }
            }
            state.waiting = true;
            let (next, timeout) = self.control.wake.wait_timeout(state, Duration::from_millis(10)).unwrap_or_else(std::sync::PoisonError::into_inner);
            state = next;
            if timeout.timed_out() && state.ready.is_none() {
                return Ok(None);
            }
        }
    }

    pub fn enable(&self, enabled: bool) {
        let mut state = self.control.state.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        state.enabled = enabled;
        if !enabled {
            if let Some(loaded) = state.ready.take() {
                self.ring.done(loaded.frame.slot, false);
                self.resources.unconsumed[loaded.id].store(true, Ordering::Release);
                state.free.push(loaded.id);
            }
        }
        self.control.wake.notify_all();
    }

    /// The graphics queue has finished reading this buffer. Release before calling the network,
    /// so the worker can replace the other candidate throughout that network evaluation.
    pub fn quarantine(&self, fence: vk::Fence) {
        self.resources.readers.lock().unwrap_or_else(std::sync::PoisonError::into_inner).push(fence);
    }

    pub fn release(&self, id: usize, consumed: bool) {
        let mut state = self.control.state.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        self.resources.unconsumed[id].store(!consumed, Ordering::Release);
        state.free.push(id);
        self.control.wake.notify_all();
    }
}

impl Drop for Worker {
    fn drop(&mut self) {
        self.control.state.lock().unwrap_or_else(std::sync::PoisonError::into_inner).stopped = true;
        self.control.wake.notify_all();
        self.ring.wake.notify_all();
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
        if let Some(loaded) = self.control.state.lock().unwrap_or_else(std::sync::PoisonError::into_inner).ready.take() {
            self.ring.done(loaded.frame.slot, false);
        }
        // resources drop after the thread has ended and every current graphics copy was waited for.
    }
}

#[allow(clippy::too_many_arguments)]
unsafe fn run(
    r: &Resources,
    c: &Control,
    ring: &Ring,
    shared: &Shared,
    game: &ash::Device,
    sources: &[(usize, vk::Fence)],
    stages: &[(vk::Buffer, usize)],
    bytes: u64,
) -> ash::prelude::VkResult<()> {
    let mut pending_since = None;
    loop {
        {
            let mut state = c.state.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            while !state.stopped
                && (!state.enabled || (state.waiting && state.ready.is_some() && !state.refresh) || (state.ready.is_none() && state.free.is_empty()))
            {
                // A viewer pause is not time spent waiting for a GPU copy. The presenter
                // may have dropped that old source and selected a different one meanwhile.
                pending_since = None;
                state = c.wake.wait(state).unwrap_or_else(std::sync::PoisonError::into_inner);
            }
            if state.stopped {
                return Ok(());
            }
        }
        // Ready remains available to take() during this bounded wait. Only a NEW finished source
        // may replace it; a demand for the ready frame never waits for the game's next present.
        let frame = match ring.take(Duration::from_millis(100), |k| unsafe { game.get_fence_status(sources[k].1) })? {
            Take::Closed => return Ok(()),
            Take::Idle => {
                ring.wait_copies(|slots| {
                    if slots.is_empty() {
                        pending_since = None;
                        return Ok(());
                    }
                    let since = *pending_since.get_or_insert_with(Instant::now);
                    if since.elapsed() >= crate::FENCE_WAIT_TIMEOUT {
                        return Err(vk::Result::TIMEOUT);
                    }
                    let fences: Vec<_> = slots.iter().map(|&k| sources[k].1).collect();
                    match unsafe { game.wait_for_fences(&fences, false, 10_000_000) } {
                        Ok(()) | Err(vk::Result::TIMEOUT) => Ok(()),
                        result => result,
                    }
                })?;
                continue;
            }
            Take::Frame(frame) => frame,
        };
        pending_since = None;
        let id = {
            let mut state = c.state.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            if state.stopped {
                ring.done(frame.slot, false);
                return Ok(());
            }
            if !state.enabled {
                ring.done(frame.slot, false);
                continue;
            }
            if state.waiting && state.ready.is_some() && !state.refresh {
                ring.done(frame.slot, false);
                continue;
            }
            match state.ready.take() {
                Some(old) => {
                    ring.done(old.frame.slot, false);
                    r.unconsumed[old.id].store(true, Ordering::Release);
                    old.id
                }
                None => match state.free.pop() {
                    Some(id) => id,
                    None => {
                        ring.done(frame.slot, false);
                        continue;
                    }
                },
            }
        };
        let t = Instant::now();
        let k = frame.slot;
        let uploaded = unsafe {
            (|| {
                let d = &r.device;
                if sources[k].0 != stages[k].1 {
                    std::ptr::copy_nonoverlapping(sources[k].0 as *const u8, stages[k].1 as *mut u8, bytes as usize);
                }
                let cmd = r.cmds[id];
                d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT))?;
                d.cmd_copy_buffer(cmd, stages[k].0, r.buffers[id].buffer, &[vk::BufferCopy::default().size(bytes)]);
                d.end_command_buffer(cmd)?;
                r.submitted[id].store(false, Ordering::Release);
                d.reset_fences(&[r.fences[id]])?;
                {
                    let _queue = r.queue.lock.guard();
                    // Replacing a candidate consumes its previous ready signal before signalling it again.
                    let waits = if r.unconsumed[id].swap(false, Ordering::AcqRel) { vec![r.ready[id]] } else { Vec::new() };
                    let masks = vec![vk::PipelineStageFlags::TRANSFER; waits.len()];
                    let cmds = [cmd];
                    let signals = [r.ready[id]];
                    d.queue_submit(
                        r.queue.queue,
                        &[vk::SubmitInfo::default().wait_semaphores(&waits).wait_dst_stage_mask(&masks).command_buffers(&cmds).signal_semaphores(&signals)],
                        r.fences[id],
                    )?;
                }
                r.submitted[id].store(true, Ordering::Release);
                crate::note_fence_wait(
                    d.handle(),
                    d.wait_for_fences(&[r.fences[id]], true, crate::FENCE_WAIT_TIMEOUT.as_nanos() as u64),
                    "present2 prefetched upload",
                )
            })()
        };
        if let Err(e) = uploaded {
            ring.done(k, false);
            return Err(e);
        }
        shared.copy_us.fetch_add(t.elapsed().as_micros() as u64, Ordering::Relaxed);
        shared.copies.fetch_add(1, Ordering::Relaxed);
        let mut state = c.state.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        if state.enabled && !state.stopped {
            state.refresh = false;
            state.ready = Some(Loaded { frame, id, buffer: r.buffers[id].buffer, ready: r.ready[id] });
        } else {
            ring.done(frame.slot, false);
            r.unconsumed[id].store(true, Ordering::Release);
            state.free.push(id);
        }
        c.wake.notify_all();
    }
}
