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
            let lost = if pending.is_empty() {
                false
            } else {
                match self.device.wait_for_fences(&pending, true, crate::FENCE_WAIT_TIMEOUT.as_nanos() as u64) {
                    Ok(()) => false,
                    Err(vk::Result::ERROR_DEVICE_LOST) => true,
                    Err(_) => {
                        crate::log!("[present2] upload still pending: its resources remain until device destruction");
                        return;
                    }
                }
            };
            // Device loss terminates the reader too. Its pool is freed by SecondSide immediately
            // after this worker; resetting a command buffer on a lost device is unnecessary.
            if !lost && self.reader_cmd != vk::CommandBuffer::null() {
                match self.device.reset_command_buffer(self.reader_cmd, vk::CommandBufferResetFlags::empty()) {
                    Ok(()) | Err(vk::Result::ERROR_DEVICE_LOST) => {}
                    Err(_) => {
                        crate::log!("[present2] upload reader recording could not reset: resources remain until device destruction");
                        return;
                    }
                }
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
                    // Includes source-fence queries/waits, not just the upload submit/wait.
                    // Publish under the same lock take() uses before waking a closed-ring reader.
                    ring_worker.close();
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
        let deadline = Instant::now() + Duration::from_millis(10);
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
            // A newer Ready source can be reclaimed by the game before run() selects it.
            // Keep pumping the session even if that replacement never arrives. Use a deadline
            // so notifications cannot extend the presenter's wait indefinitely either.
            let left = deadline.saturating_duration_since(Instant::now());
            if left.is_zero() {
                return Ok(None);
            }
            state = self.control.wake.wait_timeout(state, left).unwrap_or_else(std::sync::PoisonError::into_inner).0;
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

    /// Join before deciding whether a closed ring means retirement. The presenter may have
    /// disabled uploads and be reading the ring directly when the last upload fails.
    pub fn finish(&mut self) -> Option<vk::Result> {
        self.control.state.lock().unwrap_or_else(std::sync::PoisonError::into_inner).stopped = true;
        self.control.wake.notify_all();
        self.ring.wake.notify_all();
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
        if let Some(loaded) = self.control.state.lock().unwrap_or_else(std::sync::PoisonError::into_inner).ready.take() {
            self.ring.done(loaded.frame.slot, false);
        }
        self.control.state.lock().unwrap_or_else(std::sync::PoisonError::into_inner).error
    }
}

impl Drop for Worker {
    fn drop(&mut self) {
        let _ = self.finish();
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
            // A timed-out upload may still read the host stage. Stop producer claims BEFORE
            // releasing its Showing slot, rather than waiting for take() to report the error.
            // Publish the error first: take() must report failure, not mistake this close for
            // ordinary retirement and leave the game on an apparently healthy swapchain.
            c.state.lock().unwrap_or_else(std::sync::PoisonError::into_inner).error = Some(e);
            ring.close();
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

#[cfg(test)]
mod tests {
    use super::super::tests::Rig;
    use super::*;

    // Reproduce the close/publication interleaving deterministically. The presenter's
    // selected take path sees a closed ring while the worker has not yet stored its
    // final result. Joining at the common loop exit must still report that result.
    fn closed_upload(enabled: bool, error: Option<vk::Result>) {
        let Some(rig) = Rig::build(false, false, true) else { return };
        let second = &rig.second;
        let queue = Queue { family: second.family, queue: second.queue, lock: crate::shared_queue::SharedQueue::new(second.family, 0) };
        let ring = Arc::new(Ring::new(0));
        let shared = Shared::new();
        let control = Arc::new(Control {
            state: Mutex::new(State { free: vec![1, 0], ready: None, waiting: false, refresh: false, stopped: false, enabled, error: None }),
            wake: Condvar::new(),
        });
        let resources = Arc::new(unsafe { Resources::new(second, queue, 4096, vk::CommandBuffer::null()) }.unwrap());
        let (closed, observed) = std::sync::mpsc::channel();
        let (publish, proceed) = std::sync::mpsc::channel();
        let (worker_ring, worker_control) = (ring.clone(), control.clone());
        let thread = std::thread::spawn(move || {
            worker_ring.close();
            closed.send(()).unwrap();
            proceed.recv_timeout(Duration::from_secs(5)).unwrap();
            let mut state = worker_control.state.lock().unwrap();
            state.error = error;
            state.stopped = true;
            worker_control.wake.notify_all();
        });
        let mut uploader = Some(Worker { control, resources, ring: ring.clone(), thread: Some(thread), game: second.device.clone(), fences: Vec::new() });
        observed.recv_timeout(Duration::from_secs(5)).unwrap();
        // These are the two closed-ring exits in present_loop, before final publication.
        if enabled {
            assert!(uploader.as_ref().unwrap().take().unwrap().is_none());
            assert!(ring.lock().closed);
        } else {
            assert_eq!(ring.take(Duration::ZERO, |_| panic!("closed ring queries no fences")), Ok(Take::Closed));
        }
        publish.send(()).unwrap();
        super::super::finish_upload(&mut uploader, &shared, second);
        drop(uploader);
        match error {
            Some(e) => {
                assert_eq!(second.failed().as_deref(), Some(format!("uploading the next frame failed ({e:?})").as_str()));
                assert_eq!(shared.status(), vk::Result::ERROR_OUT_OF_DATE_KHR, "the game must recreate its virtual swapchain");
            }
            None => {
                assert!(second.failed().is_none(), "ordinary retirement must not latch a failure");
                assert_eq!(shared.status(), vk::Result::SUCCESS);
            }
        }
    }

    #[test]
    fn bridge_closed_upload_reports_failure_with_worker_enabled() {
        closed_upload(true, Some(vk::Result::ERROR_DEVICE_LOST));
    }

    #[test]
    fn bridge_closed_upload_reports_failure_with_worker_disabled() {
        closed_upload(false, Some(vk::Result::TIMEOUT));
    }

    #[test]
    fn bridge_closed_upload_normal_retire_reports_no_failure() {
        for enabled in [false, true] {
            closed_upload(enabled, None);
        }
    }

    #[test]
    fn bridge_refresh_returns_when_the_newer_source_is_abandoned() {
        let Some(rig) = Rig::build(false, false, true) else { return };
        let second = &rig.second;
        let queue = Queue { family: second.family, queue: second.queue, lock: crate::shared_queue::SharedQueue::new(second.family, 0) };
        let ring = Arc::new(Ring::new(0));
        let k = ring.claim(|_| true).unwrap();
        ring.filled(k, 1);
        let Take::Frame(frame) = ring.take(Duration::ZERO, |_| Ok(true)).unwrap() else { panic!("finished frame") };
        let newer = ring.claim(|_| true).unwrap();
        ring.filled(newer, 2);
        unsafe {
            let fence = second.device.create_fence(&vk::FenceCreateInfo::default().flags(vk::FenceCreateFlags::SIGNALED), None).unwrap();
            let resources = Arc::new(Resources::new(second, queue, 4096, vk::CommandBuffer::null()).unwrap());
            let control = Arc::new(Control {
                state: Mutex::new(State {
                    free: vec![1],
                    ready: Some(Loaded { frame, id: 0, buffer: resources.buffers[0].buffer, ready: resources.ready[0] }),
                    waiting: false,
                    refresh: false,
                    stopped: false,
                    enabled: true,
                    error: None,
                }),
                wake: Condvar::new(),
            });
            // No upload thread: rendezvous immediately after take requests its replacement,
            // then perform exactly the producer's claim/abandon before any ring.take can run.
            let worker =
                Worker { control: control.clone(), resources, ring: ring.clone(), thread: None, game: second.device.clone(), fences: vec![fence; SLOTS] };
            let (done, returned) = std::sync::mpsc::channel();
            let closed = std::thread::scope(|scope| {
                let watchdog = scope.spawn(move || {
                    let mut state = control.state.lock().unwrap();
                    while !state.refresh {
                        state = control.wake.wait(state).unwrap();
                    }
                    assert_eq!(ring.claim(|slot| slot == newer), Some(newer));
                    ring.abandon(newer);
                    drop(state);
                    if returned.recv_timeout(Duration::from_secs(5)).is_err() {
                        ring.close(); // Bound a regression's hang, then allow normal teardown.
                        true
                    } else {
                        false
                    }
                });
                assert!(worker.take().unwrap().is_none());
                let _ = done.send(());
                watchdog.join().unwrap()
            });
            let retained = worker.control.state.lock().unwrap().ready.is_some();
            drop(worker);
            second.device.destroy_fence(fence, None);
            assert!(!closed, "take must yield to the session pump without another finished frame");
            assert!(retained, "the current candidate remains owned until replacement or shutdown");
        }
    }

    #[test]
    fn bridge_failed_upload_closes_the_source_ring_before_releasing_its_slot() {
        unsafe extern "system" fn wait(_: vk::Device, _: u32, _: *const vk::Fence, _: vk::Bool32, _: u64) -> vk::Result {
            vk::Result::TIMEOUT
        }
        let Some(rig) = Rig::build(false, false, true) else { return };
        let second = &rig.second;
        let queue = Queue { family: second.family, queue: second.queue, lock: crate::shared_queue::SharedQueue::new(second.family, 0) };
        let ring = Ring::new(0);
        let k = ring.claim(|_| true).unwrap();
        ring.filled(k, 1);
        let control = Control {
            state: Mutex::new(State { free: vec![1, 0], ready: None, waiting: false, refresh: false, stopped: false, enabled: true, error: None }),
            wake: Condvar::new(),
        };
        unsafe {
            let stage = Stage::new(&second.device, &second.instance, second.physical, 4096, vk::BufferUsageFlags::TRANSFER_SRC, false).unwrap();
            std::ptr::write_bytes(stage.ptr, 57, 4096);
            let fence = second.device.create_fence(&vk::FenceCreateInfo::default().flags(vk::FenceCreateFlags::SIGNALED), None).unwrap();
            let sources = vec![(stage.ptr as usize, fence); SLOTS];
            let stages = vec![(stage.buffer, stage.ptr as usize); SLOTS];
            let mut r = Resources::new(second, queue, 4096, vk::CommandBuffer::null()).unwrap();
            r.device = ash::Device::load_with(
                |name| {
                    if name == c"vkWaitForFences" {
                        wait as *const () as _
                    } else {
                        second.instance.get_device_proc_addr(second.device.handle(), name.as_ptr()).map_or(std::ptr::null(), |f| f as *const () as _)
                    }
                },
                second.device.handle(),
            );
            let result = run(&r, &control, &ring, &Shared::new(), &second.device, &sources, &stages, 4096);
            let reusable = ring.claim(|slot| slot == k);
            // Drain the actual short upload before destroying its real source and resources.
            second.device.queue_wait_idle(second.queue).unwrap();
            r.device = second.device.clone();
            drop(r);
            stage.destroy(&second.device);
            second.device.destroy_fence(fence, None);
            assert_eq!(result, Err(vk::Result::TIMEOUT));
            assert_eq!(control.state.lock().unwrap().error, Some(vk::Result::TIMEOUT), "failure published before closing the ring");
            assert_eq!(reusable, None, "a timed-out upload's host source cannot be rewritten");
        }
    }

    #[test]
    fn bridge_upload_destroys_resources_after_device_loss() {
        thread_local! {
            static FNS: std::cell::RefCell<Option<ash::DeviceFnV1_0>> = const { std::cell::RefCell::new(None) };
            static DESTROYED: std::cell::Cell<[usize; 5]> = const { std::cell::Cell::new([0; 5]) };
            static LOST_WAIT: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
            static RESETS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
        }
        fn count(i: usize) {
            DESTROYED.with(|n| {
                let mut v = n.get();
                v[i] += 1;
                n.set(v);
            });
        }
        unsafe extern "system" fn wait(_: vk::Device, _: u32, _: *const vk::Fence, _: vk::Bool32, _: u64) -> vk::Result {
            if LOST_WAIT.get() {
                vk::Result::ERROR_DEVICE_LOST
            } else {
                vk::Result::SUCCESS
            }
        }
        unsafe extern "system" fn reset(_: vk::CommandBuffer, _: vk::CommandBufferResetFlags) -> vk::Result {
            RESETS.set(RESETS.get() + 1);
            vk::Result::ERROR_DEVICE_LOST
        }
        unsafe extern "system" fn pool(d: vk::Device, h: vk::CommandPool, a: *const vk::AllocationCallbacks) {
            count(0);
            unsafe { FNS.with_borrow(|f| f.as_ref().unwrap().destroy_command_pool)(d, h, a) };
        }
        unsafe extern "system" fn semaphore(d: vk::Device, h: vk::Semaphore, a: *const vk::AllocationCallbacks) {
            count(1);
            unsafe { FNS.with_borrow(|f| f.as_ref().unwrap().destroy_semaphore)(d, h, a) };
        }
        unsafe extern "system" fn fence(d: vk::Device, h: vk::Fence, a: *const vk::AllocationCallbacks) {
            count(2);
            unsafe { FNS.with_borrow(|f| f.as_ref().unwrap().destroy_fence)(d, h, a) };
        }
        unsafe extern "system" fn buffer(d: vk::Device, h: vk::Buffer, a: *const vk::AllocationCallbacks) {
            count(3);
            unsafe { FNS.with_borrow(|f| f.as_ref().unwrap().destroy_buffer)(d, h, a) };
        }
        unsafe extern "system" fn memory(d: vk::Device, h: vk::DeviceMemory, a: *const vk::AllocationCallbacks) {
            count(4);
            unsafe { FNS.with_borrow(|f| f.as_ref().unwrap().free_memory)(d, h, a) };
        }
        let Some(rig) = Rig::build(false, false, true) else { return };
        let second = &rig.second;
        FNS.set(Some(second.device.fp_v1_0().clone()));
        let queue = Queue { family: second.family, queue: second.queue, lock: crate::shared_queue::SharedQueue::new(second.family, 0) };
        unsafe {
            let overrides = [
                (c"vkWaitForFences", wait as *const () as *const std::ffi::c_void),
                (c"vkResetCommandBuffer", reset as *const () as _),
                (c"vkDestroyCommandPool", pool as *const () as _),
                (c"vkDestroySemaphore", semaphore as *const () as _),
                (c"vkDestroyFence", fence as *const () as _),
                (c"vkDestroyBuffer", buffer as *const () as _),
                (c"vkFreeMemory", memory as *const () as _),
            ];
            let device = ash::Device::load_with(
                |name| {
                    overrides.iter().find(|(n, _)| *n == name).map_or_else(
                        || second.instance.get_device_proc_addr(second.device.handle(), name.as_ptr()).map_or(std::ptr::null(), |f| f as *const () as _),
                        |(_, f)| *f,
                    )
                },
                second.device.handle(),
            );
            for lost_wait in [true, false] {
                let mut r = Resources::new(second, queue, 4096, vk::CommandBuffer::null()).unwrap();
                // A real idle device: injecting loss does not leave actual pending driver work.
                r.submitted[0].store(true, Ordering::Release);
                r.reader_cmd = r.cmds[0];
                r.device = device.clone();
                DESTROYED.set([0; 5]);
                RESETS.set(0);
                LOST_WAIT.set(lost_wait);
                drop(r);
                let counts = DESTROYED.get();
                assert_eq!(counts, [1, 2, 2, 2, 2], "all owned Vulkan allocations freed (wait loss={lost_wait})");
                assert_eq!(RESETS.get(), usize::from(!lost_wait), "skip reset once loss is known");
            }
        }
    }
}
