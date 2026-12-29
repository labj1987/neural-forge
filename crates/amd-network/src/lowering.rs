//! Initial dispatch lowering of Linux nr_graph.cpp (mochizuki0323, MIT).
//! This is the native host-boundary, pinned RDNA 4 configuration. Persistent
//! merging, tile-counter linking and runtime image retargeting follow this
//! stage; its output alone must never be recorded as a complete frame.
use crate::{
    geometry::{self as g, Family, Geometry, Key, Shape},
    materialize::{Layer, Weights},
    plan::{Plan, Step},
    push,
};
use bytemuck::Pod;
use std::collections::BTreeMap;

#[derive(Clone, Debug)]
pub struct Dispatch {
    pub step: usize,
    /// Inclusive positions in Plan::steps; merged runs span all their layers.
    pub span: [usize; 2],
    pub kernel: String,
    pub grid: [u32; 3],
    pub push: Vec<u32>,
}
impl Dispatch {
    fn new<T: Pod>(step: usize, kernel: impl Into<String>, grid: [u32; 3], push: &T) -> Self {
        Self { step, span: [step, step], kernel: kernel.into(), grid, push: bytemuck::cast_slice(std::slice::from_ref(push)).to_vec() }
    }
    pub(crate) fn read<T: Pod>(&self) -> T {
        bytemuck::pod_read_unaligned(&bytemuck::cast_slice(&self.push)[..std::mem::size_of::<T>()])
    }
    pub(crate) fn set<T: Pod>(&mut self, push: &T) {
        self.push = bytemuck::cast_slice(std::slice::from_ref(push)).to_vec();
    }
}

/// Persistent runs after folding their DS-last or UPS-first dispatches. Counter
/// links/epoch records and the optimized block routes must still be applied.
pub struct Merged {
    pub dispatches: Vec<Dispatch>,
    pub activation_bytes: u64,
    pub epoch_word: Option<u32>,
    pub error_bytes: Vec<u32>,
}
impl Merged {
    /// Append persistent layer/dependency records after the immutable weights.
    /// `activation_bytes` is the proposed base arena size, before sync regions.
    pub fn new(initial: &Initial, weights: &mut Weights, activation_bytes: u64) -> Result<Self, String> {
        use crate::persistent::{Fold, Queue, Record};
        let input = &initial.dispatches;
        let mut out: Vec<Dispatch> = Vec::new();
        let (mut total, mut epoch, mut errors) = (activation_bytes, None, Vec::new());
        let mut i = 0;
        while i < input.len() {
            let c = match input[i].kernel.as_str() {
                "fswin64" => 64,
                "fswin128" => 128,
                "fswin256" => 256,
                _ => 0,
            };
            if c == 0 || input[i].push.len() != 20 {
                out.push(input[i].clone());
                i += 1;
                continue;
            }
            let first: push::Swin = input[i].read();
            let mut j = i;
            while j + 1 < input.len() && input[j + 1].kernel == input[i].kernel && input[j + 1].push.len() == 20 {
                let (next, prev) = (input[j + 1].read::<push::Swin>(), input[j].read::<push::Swin>());
                if next.tiles_x != first.tiles_x || next.tiles_y != first.tiles_y || next.x_off != prev.o_off {
                    break;
                }
                j += 1;
            }
            let short = j == i;
            let ds = j + 1 < input.len() && input[j + 1].kernel == format!("fswindsp{c}") && input[j + 1].push.len() == 31 && {
                let next = input[j + 1].read::<push::Swin>();
                next.tiles_x == first.tiles_x && next.tiles_y == first.tiles_y && next.x_off == input[j].read::<push::Swin>().o_off
            };
            if ds {
                j += 1;
            }
            let up = !ds
                && out.last().is_some_and(|d| {
                    d.kernel == format!("fswinfusedup{c}") && d.push.len() == 31 && {
                        let prev = d.read::<push::Swin>();
                        prev.tiles_x == first.tiles_x && prev.tiles_y == first.tiles_y && prev.o_off == first.x_off
                    }
                });
            if short && !ds && !up {
                out.push(input[i].clone());
                i += 1;
                continue;
            }
            let previous = if up { out.pop() } else { None };
            let layers: Vec<_> = previous.iter().chain(input[i..=j].iter()).collect();
            let mut records = Vec::with_capacity(layers.len());
            let mut masks = Vec::with_capacity(layers.len());
            for layer in &layers {
                records.push(Record::new(layer.push[..20].try_into().map_err(|_| "AMD persistent body missing")?, [layer.grid[0], layer.grid[1]])?);
                masks.push(match &weights.layers[layer.step] {
                    Layer::Swin(w) => w.nohi,
                    _ => return Err("AMD persistent layer has no Swin weights".into()),
                });
            }
            let fold = if ds {
                Fold::Down
            } else if up {
                Fold::Up
            } else {
                Fold::None
            };
            let queue = Queue::new(records, c, fold, &masks)?;
            let mut table = push::Persist {
                layers_off: put_words(&mut weights.blob, &queue.record_words)?,
                n_layers: layers.len() as u32,
                spin_limit: 4194304,
                total_windows: queue.total_windows,
                ..Default::default()
            };
            if ds {
                table.ds_off = put_words(&mut weights.blob, &input[j].push[20..])?;
            }
            if let Some(previous) = &previous {
                table.ds_off = put_words(&mut weights.blob, &previous.push[20..])?;
            }
            table.df_off = put_words(&mut weights.blob, &queue.table)?;
            table.df_n0 = queue.initial_count;
            total = total.checked_add(255).ok_or("AMD sync arena overflow")? / 256 * 256;
            table.sync_off = (total / 4).try_into().map_err(|_| "AMD sync offset exceeds u32")?;
            if c == 256 && epoch.is_none() {
                epoch = Some(table.sync_off.checked_add(2).ok_or("AMD epoch offset overflow")?);
            }
            total = total.checked_add(queue.sync_bytes).ok_or("AMD sync arena overflow")?;
            errors.push(table.sync_off.checked_add(3).and_then(|n| n.checked_mul(4)).ok_or("AMD persistent error offset overflow")?);
            let name = if ds {
                format!("fswinpds{c}")
            } else if up {
                format!("fswinpup{c}")
            } else {
                format!("fswinp{c}")
            };
            let mut dispatch = Dispatch::new(input[i].step, name, [queue.workgroups, 1, 1], &table);
            dispatch.span = [layers.iter().map(|l| l.span[0]).min().unwrap(), layers.iter().map(|l| l.span[1]).max().unwrap()];
            out.push(dispatch);
            i = j + 1;
        }
        Ok(Self { dispatches: out, activation_bytes: total, epoch_word: epoch, error_bytes: errors })
    }
}
pub(crate) fn put_words(blob: &mut crate::blob::Blob, words: &[u32]) -> Result<u32, String> {
    let bytes: Vec<_> = words.iter().flat_map(|v| v.to_le_bytes()).collect();
    (blob.append(&bytes, 16)? / 4).try_into().map_err(|_| "AMD persistent weight offset exceeds u32".into())
}

/// The complete unmerged schedule and the *recorded* accesses that the arena
/// probe consumes. Keys include dead views: their aliases are assigned later.
pub struct Initial {
    pub dispatches: Vec<Dispatch>,
    pub used: BTreeMap<Key, [usize; 2]>,
    pub dead: BTreeMap<Key, usize>,
    pub overread: BTreeMap<Key, u64>,
    /// One seed-zero noise table, in its separate buffer from u32 index 4.
    pub noise: push::Noise,
}
struct Offsets<'a> {
    values: &'a BTreeMap<Key, u64>,
    used: BTreeMap<Key, [usize; 2]>,
    step: usize,
}
impl Offsets<'_> {
    fn get(&mut self, k: Key) -> Result<u32, String> {
        self.used
            .entry(k)
            .and_modify(|v| {
                v[0] = v[0].min(self.step);
                v[1] = v[1].max(self.step);
            })
            .or_insert([self.step, self.step]);
        self.values.get(&k).copied().unwrap_or(0).try_into().map_err(|_| "AMD activation offset exceeds u32".into())
    }
}
impl Initial {
    /// Build with immutable weights and a proposed arena layout. A first probe
    /// uses Geometry::plain_offsets; the final build uses its packed layout.
    pub fn new(plan: &Plan, geometry: &Geometry, weights: &Weights, offsets: &BTreeMap<Key, u64>, source: [u32; 2]) -> Result<Self, String> {
        if weights.layers.len() != plan.steps.len() || source.contains(&0) || source.iter().any(|&n| n > 16384) {
            return Err("AMD lowering plan, weights or source extent mismatch".into());
        }
        let mut v = Offsets { values: offsets, used: BTreeMap::new(), step: 0 };
        let mut out: Vec<Dispatch> = Vec::new();
        let mut dead = BTreeMap::new();
        let mut overread = geometry.overread.clone();
        let mut noise = push::Noise::default();
        let last_vit = |s: &Step| s.block == geometry.vit_last && s.layer == geometry.vit_last_layer;
        let at = |b, l| plan.steps.iter().position(|s| s.block == b && s.layer == l).ok_or("AMD lowering predecessor missing");
        for (i, (s, weight)) in plan.steps.iter().zip(&weights.layers).enumerate() {
            v.step = i;
            let sh = Shape::of(s)?;
            let pre = s.kind == "CCTinlayoutFusedPreBlockSwin1H";
            let post = s.kind == "CCTinlayoutFusedPostBlockSwin1H";
            let [h, w] = s.extent;
            let id = g::key(s.block, s.layer);
            let src = geometry.source(s);
            let m = u32::try_from(s.tokens).map_err(|_| "AMD token count exceeds u32")?;
            match weight {
                Layer::Swin(weights) => {
                    let c = if pre || post { 32 } else { s.channels as u32 };
                    let ups = sh.family == Family::Up || post;
                    let mut p = weights.body;
                    p.x_off = v.get(if ups || pre { g::up(s.block) } else { src })?;
                    p.o_off = v.get(if sh.family == Family::Down || pre { g::skip(s.block) } else { id })?;
                    p.tiles_x = (w * if ups { 2 } else { 1 }) / 4;
                    p.tiles_y = (h * if ups { 2 } else { 1 }) / 4;
                    if sh.family == Family::Up {
                        let [oh, ow] = geometry.up_extent(plan, s)?;
                        p.tiles_x = ow / 4;
                        p.tiles_y = oh / 4;
                    }
                    p.shift = if s.shift[0] == 100 { i32::from(s.shifted != 0) } else { s.shift[0] };
                    p.shift_y = if s.shift[1] == 100 { p.shift } else { s.shift[1] };
                    if pre || sh.family == Family::Down {
                        p.pool_off = v.get(if pre { id } else { g::pool(s.block) })?;
                        p.pool_tiles_x = if pre { w / 2 / 4 } else { w.div_ceil(2).div_ceil(4) };
                        p.pool_tiles_y = p.tiles_y.div_ceil(2);
                    }
                    if pre {
                        // Record accesses even for eliminated image/pool passes:
                        // this is the original arena-probe contract.
                        v.get(g::up(s.block))?;
                        noise = push::Noise { off: 4, width: s.grid[0] * 8, height: s.grid[1] * 8, seed: 0, noise: 1. };
                        let image = push::PreImage {
                            lift: weights.lift.ok_or("AMD pre lift missing")?,
                            source_w: source[0],
                            source_h: source[1],
                            style: 0.,
                            tone: 1.,
                            structure: 1.,
                            skin: 1.,
                            other: 1.,
                            noise: 1.,
                            constant: 1.,
                            noise_off: 4,
                            seed: 0,
                        };
                        out.push(Dispatch::new(i, "fswinimagepreds32", s.grid, &push::FusedPre { body: p, image }));
                        dead.insert(g::up(s.block), i);
                        v.get(g::skip(s.block))?;
                        v.get(id)?;
                    } else if post {
                        let mut u = push::Up {
                            p_off: v.get(src)?,
                            s_off: v.get(g::skip(if s.inputs[1] >= 0 { s.inputs[1] } else { s.block }))?,
                            o_off: v.get(g::up(s.block))?,
                            g_off: weights.gain.ok_or("AMD post gains missing")?,
                            tiles_x: 2 * w / 4,
                            tiles_y: 2 * h / 4,
                            itiles_x: w / 4,
                            itiles_y: h / 4,
                            mode: 6,
                            ..Default::default()
                        };
                        let prev = &plan.steps[at(s.inputs[0], geometry.last_layer[&s.inputs[0]])?];
                        let view = push::UpView {
                            x_off: v.get(src)?,
                            o_off: v.get(g::pool(s.block))?,
                            m: w * h,
                            c: 32,
                            w: prev.extent[1],
                            h: prev.extent[0],
                            rw: w,
                            rh: h,
                        };
                        if view.w == view.rw && view.h == view.rh && view.w.is_multiple_of(4) && view.h.is_multiple_of(4) {
                            dead.insert(g::pool(s.block), i);
                        } else {
                            out.push(Dispatch::new(i, "upsview", [(view.m * (view.c / 16)).div_ceil(64), 1, 1], &view));
                            u.p_off = view.o_off;
                        }
                        v.get(id)?; // eliminated image-output pass
                        dead.insert(g::up(s.block), i);
                        dead.insert(id, i);
                        let off = weights.output.ok_or("AMD output projection missing")?;
                        if off > 0x0fffffff {
                            return Err("AMD output projection exceeds 28-bit tail".into());
                        }
                        out.push(Dispatch::new(
                            i,
                            "fswinimagepost32",
                            s.grid,
                            &push::FusedPost { body: p, up: u, tail: push::ImageTail { w_off: off, intensity: 1. } },
                        ));
                    } else if sh.family == Family::Up {
                        let identity = w.is_multiple_of(4) && h.is_multiple_of(4) && m == w * h;
                        let view_needed = c >= 64 && !identity;
                        if view_needed {
                            let view = push::UpView { x_off: v.get(src)?, o_off: v.get(g::up(s.block))?, m, c: 2 * c, w, h, ..Default::default() };
                            let producer = if w.is_multiple_of(4) && h.is_multiple_of(4) && m >= w * h {
                                out.iter().rposition(|d| {
                                    if matches!(d.kernel.as_str(), "gemmproj" | "gemmprojc") && d.push.len() == 21 {
                                        let p: push::Gemm = d.read();
                                        p.o_off == view.x_off && p.m == w * h
                                    } else if d.kernel == format!("fswin{}", 2 * c) && d.push.len() == 20 {
                                        d.read::<push::Swin>().o_off == view.x_off
                                    } else {
                                        false
                                    }
                                })
                            } else {
                                None
                            };
                            if let Some(j) = producer {
                                if out[j].kernel.starts_with("gemm") {
                                    let mut q: push::Gemm = out[j].read();
                                    q.o_off = view.o_off;
                                    out[j].set(&q);
                                } else {
                                    let mut q: push::Swin = out[j].read();
                                    q.o_off = view.o_off;
                                    out[j].set(&q);
                                }
                                let k = g::up(s.block);
                                let size = geometry.sizes.get(&k).copied().unwrap_or(0).max(u64::from(m) * u64::from(2 * c));
                                overread.entry(k).and_modify(|n| *n = (*n).max(size)).or_insert(size);
                            } else {
                                out.push(Dispatch::new(i, "upsview", [(m * (2 * c / 16)).div_ceil(64), 1, 1], &view));
                            }
                        }
                        let x = v.get(if view_needed { g::up(s.block) } else { src })?;
                        v.get(g::pool(s.block))?; // fused projection's discarded output
                        dead.insert(g::pool(s.block), i);
                        if !view_needed {
                            dead.insert(g::up(s.block), i);
                        }
                        v.get(g::pool(s.block))?;
                        let u = push::Up {
                            p_off: x,
                            s_off: v.get(g::skip(if s.inputs[1] >= 0 { s.inputs[1] } else { s.block }))?,
                            o_off: v.get(g::up(s.block))?,
                            g_off: weights.gain.ok_or("AMD upsample gain missing")?,
                            tiles_x: p.tiles_x,
                            tiles_y: p.tiles_y,
                            itiles_x: w / 4,
                            itiles_y: h / 4,
                            stiles_x: plan.steps.iter().find(|e| e.block == s.inputs[1]).ok_or("AMD skip extent missing")?.extent[1] / 4,
                            ..Default::default()
                        };
                        out.push(Dispatch::new(
                            i,
                            format!("fswinfusedup{c}"),
                            s.grid,
                            &push::FusedUp { body: p, up: u, weights: weights.resample.ok_or("AMD upsample projection missing")? },
                        ));
                    } else if sh.family == Family::Down {
                        v.get(g::skip(s.block))?;
                        v.get(g::pool(s.block))?; // eliminated pool
                        v.get(g::pool(s.block))?;
                        let rows = h.div_ceil(2).div_ceil(4) * 4;
                        let crow = w.div_ceil(2).div_ceil(4) * 4;
                        let projection = push::DownProjection {
                            w_off: weights.resample.ok_or("AMD downsample projection missing")?,
                            o_off: v.get(id)?,
                            otx: crow / 4,
                            raster: if c == 32 { w / 2 } else { crow },
                            crow,
                            rows,
                            mode: 0,
                            writer_rows: if c == 32 { h / 2 } else { 0 },
                            n: 2 * c,
                            clear_x: if c == 32 { 0 } else { w.div_ceil(2) },
                            clear_y: if c == 32 { 0 } else { h.div_ceil(2) },
                        };
                        if p.pool_tiles_x != projection.otx {
                            return Err("AMD fused downsample grid mismatch".into());
                        }
                        dead.insert(g::pool(s.block), i);
                        out.push(Dispatch::new(i, format!("fswindsp{c}"), s.grid, &push::FusedDown { body: p, projection }));
                    } else {
                        out.push(Dispatch::new(i, format!("fswin{c}"), s.grid, &p));
                    }
                }
                Layer::Ffwd(weights) => {
                    let mut p = *weights;
                    p.x_off = v.get(src)?;
                    p.o_off = v.get(id)?;
                    p.m = w / 4 * (h / 4) * 16;
                    p.c = 512;
                    let wide = p.m >= 2560;
                    let units = (p.m / 16).div_ceil(if wide { 2 } else { 1 });
                    out.push(Dispatch::new(i, if wide { "ffwd3w" } else { "ffwd3" }, [8 * units.div_ceil(4), 1, 1], &p));
                }
                Layer::Attention(weights) => {
                    let mut p = *weights;
                    p.x_off = v.get(src)?;
                    p.o_off = v.get(id)?;
                    p.c = 512;
                    p.wins_x = s.grid[0];
                    p.tiles_x = w / 4;
                    p.tiles_y = h / 4;
                    p.shift = if s.shift[0] == 100 { i32::from(s.shifted != 0) } else { s.shift[0] };
                    p.shift_y = if s.shift[1] == 100 { p.shift } else { s.shift[1] };
                    out.push(Dispatch::new(i, "attn", [s.grid[0], s.grid[1], 16], &p));
                }
                Layer::VitAttention(weights) => {
                    let mut p = *weights;
                    p.x_off = v.get(src)?;
                    p.o_off = v.get(id)?;
                    p.tokens = w * h;
                    p.mode = 4 | ((geometry.vit_tail / 16) << 20);
                    let tokens = if geometry.vit_tail != 0 { geometry.vit_tail } else { p.tokens };
                    out.push(Dispatch::new(i, "vitattn", [tokens.div_ceil(32), 32, 1], &p));
                }
                Layer::Gemm(weights) => {
                    if sh.family == Family::Decoder {
                        let mut p = *weights;
                        p.r_off = v.get(g::skip(if s.inputs[1] >= 0 { s.inputs[1] } else { s.block }))?;
                        p.x_off = v.get(src)?;
                        v.get(id)?;
                        let prev = &plan.steps[at(s.inputs[0], 4)?];
                        p.m = prev.extent[0] * prev.extent[1];
                        p.n = sh.n;
                        p.k = sh.k;
                        p.w = h;
                        p.o_off = v.get(g::pool(s.block))? / 2;
                        dead.insert(g::skip(if s.inputs[1] >= 0 { s.inputs[1] } else { s.block }), i);
                        out.push(Dispatch::new(i, "gemmvqkvs", [p.m.div_ceil(32), p.n / 128, 1], &p));
                        let u = push::DecoderUp {
                            src: p.o_off,
                            skip: v.get(g::key(s.inputs[1], 3))?,
                            dst: v.get(id)?,
                            gain_off: p.g_off,
                            iw: prev.extent[1],
                            ow: w,
                            oh: h,
                        };
                        let units = if w.is_multiple_of(4) && h.is_multiple_of(4) { w * h / 16 * 1024 } else { w * h * 512 };
                        out.push(Dispatch::new(i, "decups", [units.div_ceil(64), 1, 1], &u));
                        continue;
                    }
                    let vit = s.kind.starts_with("CCVit1D");
                    if s.block == geometry.vit_first && s.layer == 0 {
                        let producer = if w.is_multiple_of(4) && h.is_multiple_of(4) {
                            out.iter().rposition(|d| {
                                d.kernel == "gemmnores"
                                    && plan.steps[d.step].kind == "CCSplitSwin16HFinalHead"
                                    && plan.steps[d.step].block == geometry.vit_first - 1
                            })
                        } else {
                            None
                        };
                        if let Some(j) = producer {
                            let mut q: push::Gemm = out[j].read();
                            v.step = out[j].step;
                            q.p_off = v.get(g::up(geometry.vit_first))?;
                            v.step = i;
                            q.w = w;
                            q.rows = h;
                            out[j].set(&q);
                        } else {
                            let r = push::Repack {
                                src: v.get(geometry.block_output(geometry.vit_first - 1))?,
                                dst: v.get(g::up(geometry.vit_first))?,
                                w,
                                h,
                                c: 1024,
                                inverse: 0,
                            };
                            out.push(Dispatch::new(i, "repack", [(w * h * 64).div_ceil(64), 1, 1], &r));
                        }
                    }
                    let mut p = *weights;
                    if sh.residual {
                        p.r_off = v.get(geometry.residual(plan, s)?)?;
                    }
                    p.x_off = v.get(src)?;
                    p.o_off = v.get(id)?;
                    p.m = if s.kind.starts_with("CCSplitSwin16H") {
                        w / 4 * (h / 4) * 16
                    } else if vit && geometry.vit_tail != 0 {
                        geometry.vit_tail
                    } else {
                        m
                    };
                    p.n = sh.n;
                    p.k = sh.k;
                    p.w = h;
                    let wide = sh.wide && !sh.residual;
                    let proj = !wide && sh.residual && !sh.activation && s.kind != "CCSplitSwin16HProjPool";
                    let projw = proj && p.m >= 768 && (s.kind == "CCVit1DFfnContract" || (s.kind == "CCVit1DProjection" && !last_vit(s)));
                    let qkvs = wide && s.kind == "CCVit1DQKV" && p.m <= 768;
                    let mt = if qkvs {
                        32
                    } else if wide || projw {
                        64
                    } else if proj {
                        32
                    } else {
                        64
                    };
                    let nt = if qkvs {
                        384
                    } else if wide {
                        256
                    } else {
                        128
                    };
                    if !p.n.is_multiple_of(nt) {
                        return Err("AMD GEMM shape does not divide its tile".into());
                    }
                    let mut kernel = if sh.activation {
                        "gemmvact"
                    } else if sh.residual {
                        if projw {
                            "gemmprojw"
                        } else if s.kind.starts_with("CCSplitSwin16H") {
                            "gemmprojc"
                        } else {
                            "gemmproj"
                        }
                    } else {
                        "gemmnores"
                    };
                    if s.kind == "CCSplitSwin16HProjPool" {
                        kernel = "gemmpool";
                        p.p_off = v.get(g::pool(s.block))?;
                        p.w = w;
                        p.rows = h;
                    }
                    if s.kind == "CCVit1DFfnContract" || (s.kind == "CCVit1DProjection" && p.m < 768) || (s.kind == "CCVit1DFfnExpand" && p.m <= 1024) {
                        p.remap = 2;
                    }
                    if s.kind == "CCVit1DQKV" {
                        v.get(g::pool(s.block))?; // separate FP16 path's output
                        p.o_off = v.get(id)?;
                        kernel = if p.m <= 768 { "gemmvqkvnorms" } else { "gemmvqkvnorm" };
                        out.push(Dispatch::new(i, kernel, [p.m.div_ceil(mt), p.n / nt, 1], &p));
                        continue;
                    }
                    let fold = last_vit(s) && kernel == "gemmproj" && w.is_multiple_of(4) && h.is_multiple_of(4);
                    if fold {
                        p.o_off = v.get(g::up(geometry.vit_last))?;
                        p.w = w;
                        p.rows = h;
                        kernel = "gemmprojt";
                    }
                    out.push(Dispatch::new(i, kernel, [p.m.div_ceil(mt), p.n / nt, 1], &p));
                    if last_vit(s) && !fold {
                        let r = push::Repack { src: v.get(id)?, dst: v.get(g::up(geometry.vit_last))?, w, h, c: 1024, inverse: 1 };
                        out.push(Dispatch::new(i, "repack", [w * h, 1, 1], &r));
                    }
                }
            }
        }
        Ok(Self { dispatches: out, used: v.used, dead, overread, noise })
    }
}
