//! Graph::allocate and shipped activation bindings, ported from OpenDLSS-NR
//! nr_graph.cpp (MIT; LICENSE-MIT). IDs survive buffer rebinding. Unused
//! allocations stay in source order because arena placement has stable ties.
use super::{arena::Lifetime, geometry::Geometry, launch_args::Arguments, layout::Topology};

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Id(pub usize);
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Format {
    E4,
    F16,
    F32,
}
impl Format {
    fn bytes(self) -> u64 {
        match self {
            Self::E4 => 1,
            Self::F16 => 2,
            Self::F32 => 4,
        }
    }
}
#[derive(Clone, Debug)]
pub struct Tensor {
    pub label: String,
    pub rows: u32,
    pub channels: u32,
    pub format: Format,
    pub lifetime: Option<Lifetime>,
}
impl Tensor {
    pub fn bytes(&self) -> u64 {
        u64::from(self.rows.next_multiple_of(64)) * u64::from(self.channels) * self.format.bytes()
    }
}
#[derive(Clone, Debug, Default)]
pub struct Bindings {
    /// ABI field name and the activation that supplies its address. Includes
    /// fallback pointers even when that kernel variant never dereferences them.
    pub fields: Vec<(&'static str, Id)>,
    /// Address queries made before this launch. A reused scalar in a later
    /// reduce's ABI does not extend the original activation's lifetime.
    pub uses: Vec<Id>,
}
#[derive(Clone, Debug)]
pub struct Plan {
    pub tensors: Vec<Tensor>,
    pub launches: Vec<Bindings>,
    pub input: Id,
    pub head: Id,
    /// Diagnostic copies at the dispatch that publishes each tensor. Deferred
    /// projections are materialized by the following expert FFN when enabled.
    pub captures: Vec<Boundary>,
}
#[derive(Clone, Debug)]
pub struct Boundary {
    pub name: String,
    pub source: Id,
    pub after: usize,
    pub materialize: bool,
}
#[derive(Clone, Copy)]
struct Temps {
    narrow: Id,
    quantized: Id,
    alternate: Option<Id>,
    attended: Id,
}
#[derive(Clone, Copy)]
struct Split {
    branch: Id,
    layer0: Id,
    residual: Id,
    attended: Id,
}
struct Builder<'a> {
    fused_c256: bool,
    plan: Plan,
    schedule: &'a [super::launch_args::Launch],
    pending: Option<(Id, Id)>,
    deferred_capture: Option<usize>,
}
impl Builder<'_> {
    fn capture(&mut self, name: impl Into<String>, source: Id) {
        let deferred = self.pending.is_some();
        let name = name.into();
        // C++ exposes a map: its fixed pooled-4-5 name occurs twice in the
        // small graph and the later publication replaces the earlier one.
        if let Some(previous) = self.plan.captures.iter().position(|c| c.name == name) {
            self.plan.captures.remove(previous);
        }
        self.plan.captures.push(Boundary { name, source, after: self.plan.launches.len() - 1, materialize: deferred });
        if deferred {
            self.deferred_capture = Some(self.plan.captures.len() - 1);
        }
    }
    fn allocate(&mut self, label: impl Into<String>, rows: u32, channels: u32, format: Format) -> Id {
        let label = label.into();
        assert!(!self.plan.tensors.iter().any(|t| t.label == label), "duplicate activation {label}");
        let id = Id(self.plan.tensors.len());
        self.plan.tensors.push(Tensor { label, rows, channels, format, lifetime: None });
        id
    }
    fn temps(&mut self, label: &str, rows: u32, c: u32) -> Temps {
        let narrow = self.allocate(format!("{label} FFN narrow"), rows, c, Format::E4);
        let quantized = self.allocate(format!("{label} FFN quantized"), rows, c, Format::E4);
        let alternate = (c <= 128).then(|| self.allocate(format!("{label} FFN quantized B"), rows, c, Format::E4));
        let attended = self.allocate(format!("{label} attended"), rows, c, Format::E4);
        Temps { narrow, quantized, alternate, attended }
    }
    fn split_temps(&mut self, label: &str, rows: u32) -> Split {
        Split {
            branch: self.allocate(format!("{label} split branch"), rows, 512, Format::E4),
            layer0: self.allocate(format!("{label} split layer0"), rows, 512, Format::E4),
            residual: self.allocate(format!("{label} split residual"), rows, 512, Format::E4),
            attended: self.allocate(format!("{label} split attended"), rows, 512, Format::E4),
        }
    }
    fn emit(&mut self, fields: Vec<(&'static str, Id)>, uses: Vec<Id>) {
        self.plan.launches.push(Bindings { fields, uses });
    }
    fn block32(&mut self, state: Id, low: Option<Id>, out: Option<Id>, out2: Option<Id>, weights: bool) {
        assert!(matches!(self.schedule[self.plan.launches.len()].arguments, Arguments::Block32(_)));
        let mut fields = vec![("pState", state), ("pLow", low.unwrap_or(state)), ("pOutE4", out.unwrap_or(state)), ("pOut2", out2.unwrap_or(state))];
        if !weights {
            fields.push(("pWf16", state));
        }
        self.emit(fields, [Some(state), low, out, out2].into_iter().flatten().collect());
    }
    fn gemm(&mut self, input: Id, output: Id, residual: Option<Id>, dual: Option<Id>) {
        let quantized = self.plan.tensors[output.0].format == Format::E4;
        let index = self.plan.launches.len();
        let args = &self.schedule[index].arguments;
        let tall_split = matches!(args, Arguments::GemmTall(a) if a.split_stride > 0)
            && self.schedule.get(index + 1).is_some_and(|l| matches!(l.arguments, Arguments::Reduce(_)));
        assert!(matches!(args, Arguments::Gemm(_) | Arguments::GemmVit(_) | Arguments::GemmTall(_)));
        let out = if quantized { output } else { dual.unwrap_or(input) };
        let out16 = if quantized { input } else { output };
        let mut fields = vec![("pA", input), ("pRes", residual.unwrap_or(input)), ("pOut", out)];
        if !tall_split {
            fields.push(("pOut16", out16));
        }
        if residual.is_none() {
            fields.push(("pAux", input));
        }
        if let Arguments::GemmVit(_) = args {
            if self.schedule[index].entry.contains("_s1") {
                fields.extend([("pPartial", input), ("pCount", input)]);
            }
        }
        let mut uses = vec![input];
        uses.extend(residual);
        if quantized {
            uses.push(output);
        } else {
            uses.extend(dual);
            if !tall_split {
                uses.push(output);
            }
        }
        self.emit(fields, uses);
        if tall_split {
            // pA is a scalar from the first launch, not a second address query.
            let mut uses = Vec::new();
            if quantized {
                uses.push(output);
            } else {
                uses.extend(dual);
                uses.push(output);
            }
            self.emit(vec![("pOut", out), ("pOut16", out16)], uses);
        }
    }
    fn mlp(&mut self, input: Id, output: Id) {
        assert!(matches!(self.schedule[self.plan.launches.len()].arguments, Arguments::Mlp(_)));
        self.emit(vec![("pA", input), ("pD", output)], vec![input, output]);
    }
    fn qkv(&mut self, input: Id, output: Id) {
        assert!(matches!(self.schedule[self.plan.launches.len()].arguments, Arguments::Qkv(_)));
        self.emit(vec![("pState", input), ("pOut", output)], vec![input, output]);
    }
    fn fused(&mut self, t: Temps, state: Id, output: Id, block: u32, raw: Option<Id>, defer: bool) {
        let publication = if block & 1 != 0 { t.alternate.unwrap_or(t.quantized) } else { t.quantized };
        if self.plan.tensors[state.0].channels <= 128 || (self.plan.tensors[state.0].channels == 256 && self.fused_c256) {
            assert!(matches!(self.schedule[self.plan.launches.len()].arguments, Arguments::ExpertFfn(_)));
            let mut fields = vec![("pA", state), ("pOut", publication), ("pStateOut", state)];
            let mut uses = vec![state, publication];
            if let Some((attended, previous)) = self.pending.take() {
                if let Some(capture) = self.deferred_capture.take() {
                    self.plan.captures[capture].after = self.plan.launches.len();
                }
                fields.extend([("pAtt", attended), ("pFfnPrev", previous)]);
                uses.extend([attended, previous]);
            } else {
                fields.extend([("pAtt", state), ("pFfnPrev", state), ("pWproj", state)]);
            }
            self.emit(fields, uses);
        } else {
            self.mlp(state, t.narrow);
            self.gemm(t.narrow, publication, Some(state), None);
        }
        self.qkv(publication, t.attended);
        if defer {
            assert!(self.pending.is_none());
            self.pending = Some((t.attended, publication));
        } else {
            self.gemm(t.attended, raw.unwrap_or(output), Some(publication), raw.map(|_| output));
        }
    }
    fn split(&mut self, t: Split, state: Id, output: Id, raw: Option<Id>) {
        self.gemm(state, t.branch, None, None);
        self.mlp(t.branch, t.layer0);
        self.gemm(t.layer0, t.residual, Some(state), None);
        self.qkv(t.residual, t.attended);
        self.gemm(t.attended, raw.unwrap_or(output), Some(t.residual), raw.map(|_| output));
    }
    fn down(&mut self, input: Id, output: Id) {
        assert!(matches!(self.schedule[self.plan.launches.len()].arguments, Arguments::Ops(_)));
        self.emit(vec![("in16", input), ("out8", output)], vec![input, output]);
    }
    fn up(&mut self, input: Id, skip: Id, output: Id) {
        assert!(matches!(self.schedule[self.plan.launches.len()].arguments, Arguments::Ops(_)));
        self.emit(vec![("in16", input), ("skip8", skip), ("out8", output)], vec![input, skip, output]);
    }
}

pub fn plan(g: &Geometry, blocks: u32, sm: u32) -> Result<Plan, String> {
    let topology = Topology::new(blocks)?;
    let schedule = super::schedule::launches(g, blocks, sm)?;
    let mut b = Builder {
        fused_c256: g.fused_c256,
        plan: Plan { tensors: Vec::new(), launches: Vec::new(), input: Id(0), head: Id(0), captures: Vec::new() },
        schedule: &schedule,
        pending: None,
        deferred_capture: None,
    };
    let rows = |s: [u32; 2]| s[0] * s[1];
    let full = rows(g.full);
    let input = b.allocate("input features", full, 16, Format::F32);
    let adapter = b.allocate("retained full block0", full, 32, Format::E4);
    let resized = b.allocate("block0 downsample", rows(g.levels[0]), 32, Format::E4);
    b.allocate("raw FP16 block0", full, 32, Format::F16);
    b.block32(input, None, Some(adapter), Some(resized), true);
    b.capture("block-0", adapter);
    b.capture("transition-0-1", resized);
    let mut state = resized;
    let mut scratch = b.allocate("encoder 32 state", rows(g.levels[0]), 32, Format::E4);
    b.allocate("raw FP16 block4", rows(g.levels[0]), 32, Format::F16);
    let down32 = b.allocate("encoder 32 downsample", rows(g.levels[1]), 32, Format::E4);
    for block in 1..=topology.enc32_last {
        b.block32(state, None, Some(scratch), (block == topology.enc32_last).then_some(down32), false);
        std::mem::swap(&mut state, &mut scratch);
        b.capture(format!("block-{block}"), state);
    }
    let skip32 = state;
    b.capture("pooled-4-5", down32);
    let mut stage = b.allocate("encoder 64 input", rows(g.levels[1]), 64, Format::E4);
    b.gemm(down32, stage, None, None);
    b.capture(format!("transition-{}-{}", topology.enc32_last, topology.enc32_last + 1), stage);
    let mut skips = Vec::new();
    for (level, c) in [64, 128, 256].into_iter().enumerate() {
        let label = format!("encoder {c}");
        let count = rows(g.levels[level + 1]);
        let mut state = stage;
        let mut scratch = b.allocate(format!("{label} state"), count, c, Format::E4);
        let raw = b.allocate(format!("{label} raw transition"), count, c, Format::F16);
        let temps = b.temps(&label, count, c);
        let range = &topology.encoder[level];
        for block in range.clone() {
            let last = block == *range.end();
            b.fused(temps, state, scratch, block, last.then_some(raw), temps.alternate.is_some() && !last);
            std::mem::swap(&mut state, &mut scratch);
            b.capture(format!("block-{block}"), state);
        }
        skips.push(state);
        let next = rows(g.levels[level + 2]);
        let pooled = b.allocate(format!("{label} downsample"), next, c, Format::E4);
        b.down(raw, pooled);
        b.capture(format!("pooled-{}-{}", range.end(), range.end() + 1), pooled);
        stage = b.allocate(format!("{label} next stage"), next, c * 2, Format::E4);
        b.gemm(pooled, stage, None, None);
        b.capture(format!("transition-{}-{}", range.end(), range.end() + 1), stage);
    }
    let count = rows(g.levels[4]);
    let mut state = stage;
    let mut scratch = b.allocate("encoder 512 state", count, 512, Format::E4);
    let raw = b.allocate("encoder 512 raw transition", count, 512, Format::F16);
    let temps = b.split_temps("encoder 512", count);
    for block in topology.enc512.clone() {
        b.split(temps, state, scratch, (block == *topology.enc512.end()).then_some(raw));
        std::mem::swap(&mut state, &mut scratch);
        b.capture(format!("block-{block}"), state);
    }
    let skip512 = state;
    let tokens = g.vit_tokens();
    let pooled = b.allocate("encoder 512 pooled", tokens, 512, Format::E4);
    b.down(raw, pooled);
    let vit = b.allocate("ViT state", tokens, 1024, Format::E4);
    b.gemm(pooled, vit, None, None);
    let expanded = b.allocate("ViT FFN 4096", tokens, 4096, Format::E4);
    let residual = b.allocate("ViT FFN residual", tokens, 1024, Format::E4);
    let qkv = b.allocate("ViT QKV", tokens, 3072, Format::F16);
    let normalized = b.allocate("ViT normalized QKV", g.padded_vit_tokens(), 3072, Format::E4);
    let attended = b.allocate("ViT attended", tokens, 1024, Format::E4);
    for block in topology.vit.clone() {
        b.gemm(vit, expanded, None, None);
        b.gemm(expanded, residual, Some(vit), None);
        b.gemm(residual, qkv, None, None);
        if g.padded_vit_tokens() > 256 {
            assert!(matches!(b.schedule[b.plan.launches.len()].arguments, Arguments::GlobalNormalize(_)));
            b.emit(vec![("pQkv", qkv), ("pOut", normalized)], vec![qkv, normalized]);
            assert!(matches!(b.schedule[b.plan.launches.len()].arguments, Arguments::GlobalStream(_)));
            b.emit(vec![("pNorm", normalized), ("pOut", attended)], vec![normalized, attended]);
        } else {
            assert!(matches!(b.schedule[b.plan.launches.len()].arguments, Arguments::GlobalAttention(_)));
            b.emit(vec![("pQkv", qkv), ("pOut", attended)], vec![qkv, attended]);
        }
        b.gemm(attended, vit, Some(residual), None);
        b.capture(format!("block-{block}"), vit);
    }
    let projected = b.allocate("decoder 512 projection", tokens, 512, Format::F16);
    b.gemm(vit, projected, None, None);
    let merged = b.allocate("decoder 512 skip merge", count, 512, Format::E4);
    b.up(projected, skip512, merged);
    b.capture(format!("block-{}", topology.dec512_transition), merged);
    let mut state = merged;
    let mut scratch = b.allocate("decoder 512 state", count, 512, Format::E4);
    let temps = b.split_temps("decoder 512", count);
    for block in topology.dec512.clone() {
        b.split(temps, state, scratch, None);
        std::mem::swap(&mut state, &mut scratch);
        b.capture(format!("block-{block}"), state);
    }
    stage = state;
    for (index, c) in [256, 128, 64, 32].into_iter().enumerate() {
        let level = 3 - index;
        let label = format!("decoder {c}");
        let count = rows(g.levels[level]);
        let projection = b.allocate(format!("{label} projection"), rows(g.levels[level + 1]), c, Format::F16);
        b.gemm(stage, projection, None, None);
        let merged = b.allocate(format!("{label} skip merge"), count, c, Format::E4);
        if c == 32 {
            b.allocate(format!("{label} raw skip merge"), count, c, Format::F16);
        }
        let skip = if c == 32 { skip32 } else { skips[level - 1] };
        if c != 32 {
            b.up(projection, skip, merged);
        }
        let mut state = merged;
        let mut scratch = b.allocate(format!("{label} state"), count, c, Format::E4);
        let temps = (c != 32).then(|| b.temps(&label, count, c));
        let range = &topology.decoder[index];
        for block in range.clone() {
            if let Some(temps) = temps {
                b.fused(temps, state, scratch, block, None, temps.alternate.is_some() && block != *range.end());
            } else if block == *range.start() {
                b.block32(skip, Some(projection), Some(scratch), None, false);
            } else {
                b.block32(state, None, Some(scratch), None, false);
            }
            std::mem::swap(&mut state, &mut scratch);
            b.capture(format!("block-{block}"), state);
        }
        stage = state;
    }
    let head = b.allocate("RGBA neural head", full, 4, Format::F32);
    b.block32(adapter, Some(stage), None, Some(head), true);
    assert!(b.pending.is_none());
    assert_eq!(b.plan.launches.len(), schedule.len());
    // The counter reset has two barriers before the first launch. Every shipped
    // launch ends a compute epoch. No activation is part of the counter fill.
    for (index, binding) in b.plan.launches.iter().enumerate() {
        let epoch = index as u32 + 2;
        for &Id(id) in &binding.uses {
            b.plan.tensors[id].lifetime.get_or_insert(Lifetime { first: epoch, last: epoch }).touch(epoch);
        }
    }
    b.plan.input = input;
    b.plan.head = head;
    Ok(b.plan)
}
