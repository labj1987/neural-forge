//! Activation shapes and edges from Linux nr_graph.cpp (mochizuki0323, MIT).
//! The host's W/H are tensor axes; image width is extent[1]. No Vulkan work.
use crate::plan::{Plan, Step};
use std::collections::BTreeMap;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Family {
    Swin,
    Down,
    Up,
    Gemm,
    Ffwd,
    Attention,
    VitAttention,
    Decoder,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Shape {
    pub family: Family,
    pub n: u32,
    pub k: u32,
    pub activation: bool,
    pub residual: bool,
    pub wide: bool,
}
impl Shape {
    pub fn of(s: &Step) -> Result<Self, String> {
        use Family::*;
        let (family, n, k, activation, residual, wide) = if s.kind.starts_with("CCTinlayoutFusedSwin") {
            if s.kernel.contains("_ds_") {
                (Down, 2 * s.channels, s.channels, false, false, false)
            } else if s.kernel.contains("_upsample") {
                (Up, s.output_channels, 2 * s.output_channels, false, false, false)
            } else {
                (Swin, s.channels, s.channels, false, true, false)
            }
        } else {
            match s.kind.as_str() {
                "CCSplitSwin16HFfwd" => (Ffwd, 512, 512, false, false, false),
                "CCSplitSwin16HQKVAttn" => (Attention, 512, 512, false, false, false),
                "CCSplitSwin16HFfwdProj" | "CCSplitSwin16HProj" | "CCSplitSwin16HProjPool" => (Gemm, 512, 512, false, true, false),
                "CCSplitSwin16HFinalHead" => (Gemm, 1024, 512, false, false, false),
                "CCVit1DFfnExpand" => (Gemm, 4096, 1024, true, false, true),
                "CCVit1DFfnContract" => (Gemm, 1024, 4096, false, true, true),
                "CCVit1DQKV" => (Gemm, 3072, 1024, false, false, true),
                "CCVit1DProjection" => (Gemm, 1024, 1024, false, true, true),
                "CCVit1DAttention" => (VitAttention, 1024, 1024, false, false, true),
                "CCTinlayoutFusedPreBlockSwin1H" | "CCTinlayoutFusedPostBlockSwin1H" => (Swin, 32, 32, false, true, false),
                "CCDecInputUpsample" => (Decoder, s.output_channels, s.input_channels, false, true, false),
                other => return Err(format!("unsupported AMD layer {other}")),
            }
        };
        Ok(Self {
            family,
            n: n.try_into().map_err(|_| "negative AMD output channels")?,
            k: k.try_into().map_err(|_| "negative AMD input channels")?,
            activation,
            residual,
            wide,
        })
    }
}

pub type Key = i32;
pub fn key(block: i32, layer: i32) -> Key {
    block * 8 + layer
}
pub fn pool(block: i32) -> Key {
    key(block, 6)
}
pub fn skip(block: i32) -> Key {
    key(block, 7)
}
pub fn up(block: i32) -> Key {
    key(block, 5)
}
pub fn pad(n: u64, a: u64) -> u64 {
    n.div_ceil(a) * a
}

/// The reference host-boundary layout before lowering records actual accesses.
/// Sizes include unused intermediates; the arena probe later removes dead ones.
#[derive(Clone, Debug)]
pub struct Geometry {
    pub sizes: BTreeMap<Key, u64>,
    /// Reserved zero tails, pinned for the entire frame, even when never written.
    pub overread: BTreeMap<Key, u64>,
    pub last_layer: BTreeMap<i32, i32>,
    pub reader_tokens: BTreeMap<i32, u64>,
    pub vit_first: i32,
    pub vit_last: i32,
    pub vit_last_layer: i32,
    /// ViT padding shared by identical tokens, or zero for all tokens.
    pub vit_tail: u32,
    pub vit_sink: bool,
}
impl Geometry {
    pub fn new(plan: &Plan, model: crate::Model) -> Result<Self, String> {
        let mut g = Self {
            sizes: BTreeMap::new(),
            overread: BTreeMap::new(),
            last_layer: BTreeMap::new(),
            reader_tokens: BTreeMap::new(),
            vit_first: -1,
            vit_last: -1,
            vit_last_layer: -1,
            vit_tail: 0,
            vit_sink: false,
        };
        for s in &plan.steps {
            Shape::of(s)?;
            g.last_layer.entry(s.block).and_modify(|l| *l = (*l).max(s.layer)).or_insert(s.layer);
            if s.kind.starts_with("CCVit1D") {
                if g.vit_first < 0 {
                    g.vit_first = s.block;
                }
                g.vit_last = s.block;
                g.vit_last_layer = s.layer;
            }
            for b in s.inputs {
                if b >= 0 && b != s.block {
                    g.reader_tokens.entry(b).or_insert(s.tokens);
                }
            }
        }
        if g.vit_first < 0 {
            return Err("AMD plan has no ViT layers".into());
        }
        let shaders = crate::pipelines::BuildPlan::new(model)?;
        g.padding(plan, shaders.markers.contains_key("vit-tail.txt"), shaders.markers.contains_key("vit-padding.txt"))?;
        for s in &plan.steps {
            let sh = Shape::of(s)?;
            let id = key(s.block, s.layer);
            let [h, w] = s.extent.map(u64::from);
            let c = u64::try_from(s.channels).map_err(|_| "negative AMD channels")?;
            let co = u64::try_from(s.output_channels).map_err(|_| "negative AMD output channels")?;
            let n = u64::from(sh.n);
            let m = s.tokens;
            match sh.family {
                Family::Up => {
                    let [oh, ow] = g.up_extent(plan, s)?;
                    let ot = pad(u64::from(oh), 8) * pad(u64::from(ow), 8);
                    g.grow(pool(s.block), m * co * 2);
                    g.grow(up(s.block), ot * co * if co == 32 { 2 } else { 1 });
                    g.grow(id, ot * co);
                    continue;
                }
                Family::Down => {
                    g.grow(skip(s.block), m * c);
                    g.grow(pool(s.block), m / 4 * c);
                    g.grow(id, g.reader_tokens.get(&s.block).copied().unwrap_or(m / 4) * n);
                    g.overread.insert(id, g.sizes[&id]);
                    continue;
                }
                _ => (),
            }
            if s.kind == "CCTinlayoutFusedPostBlockSwin1H" {
                g.sizes.insert(pool(s.block), m * n);
                g.grow(up(s.block), m * 4 * n * 2);
                g.grow(id, m * 4 * n * 2);
            }
            if s.kind == "CCTinlayoutFusedPreBlockSwin1H" {
                g.grow(up(s.block), m * n * 2);
                g.grow(skip(s.block), m * n);
                g.grow(id, g.reader_tokens.get(&s.block).copied().unwrap_or(m / 4) * n);
                continue;
            }
            if sh.family == Family::Decoder {
                let prev = plan.steps.iter().find(|p| p.block == s.inputs[0] && p.layer == 4).ok_or("AMD decoder has no preceding projection")?;
                g.sizes.insert(pool(s.block), pad(u64::from(prev.extent[0]) * u64::from(prev.extent[1]), 32) * 512 * 2);
            }
            if s.kind == "CCVit1DQKV" {
                g.sizes.insert(pool(s.block), pad(m, 32) * 3072 * 2);
            }
            if s.kind == "CCSplitSwin16HProjPool" {
                let bytes = pad(w.div_ceil(2), 4) * pad(h.div_ceil(2), 4) * 512;
                g.sizes.insert(pool(s.block), bytes);
                g.overread.entry(pool(s.block)).and_modify(|v| *v = (*v).max(bytes)).or_insert(bytes);
            }
            if s.kind == "CCSplitSwin16HFinalHead" {
                g.overread.entry(pool(s.block)).and_modify(|v| *v = (*v).max(m * 512)).or_insert(m * 512);
            }
            if s.block == g.vit_first && s.layer == 0 {
                g.sizes.insert(up(g.vit_first), pad(m, 32) * 1024);
            }
            if s.block == g.vit_last && s.layer == g.vit_last_layer {
                g.sizes.insert(up(g.vit_last), pad(m, 32) * 1024);
            }
            g.grow(id, if s.kind.starts_with("CCVit1D") { pad(m, 32) } else { m } * n);
        }
        Ok(g)
    }
    fn grow(&mut self, k: Key, bytes: u64) {
        self.sizes.entry(k).and_modify(|v| *v = (*v).max(bytes)).or_insert(bytes);
    }
    pub fn block_output(&self, block: i32) -> Key {
        key(block, self.last_layer.get(&block).copied().unwrap_or(0))
    }
    pub fn source(&self, s: &Step) -> Key {
        match s.kind.as_str() {
            "CCSplitSwin16HFinalHead" => pool(s.block),
            "CCDecInputUpsample" => up(self.vit_last),
            _ if s.block == self.vit_first && s.layer == 0 => up(self.vit_first),
            _ if s.layer > 0 => key(s.block, s.layer - 1),
            _ => self.block_output(if s.inputs[0] >= 0 { s.inputs[0] } else { s.block }),
        }
    }
    pub fn residual(&self, plan: &Plan, s: &Step) -> Result<Key, String> {
        Ok(match s.kind.as_str() {
            "CCSplitSwin16HProj" | "CCSplitSwin16HProjPool" | "CCVit1DProjection" => key(s.block, 1),
            "CCSplitSwin16HFfwdProj" | "CCVit1DFfnContract" => {
                self.source(plan.steps.iter().find(|p| p.block == s.block && p.layer == 0).ok_or("AMD block has no first layer")?)
            }
            _ if s.layer > 1 => key(s.block, s.layer - 2),
            _ => self.block_output(s.inputs[0]),
        })
    }
    pub fn up_extent(&self, plan: &Plan, s: &Step) -> Result<[u32; 2], String> {
        let encoder = plan.steps.iter().find(|p| p.block == s.inputs[1]).ok_or("AMD upsample has no encoder skip")?;
        Ok(if s.output_channels == 32 { encoder.extent.map(|n| n.div_ceil(8) * 8) } else { encoder.extent })
    }
    fn padding(&mut self, plan: &Plan, tail_marker: bool, padding_marker: bool) -> Result<(), String> {
        let find =
            |block| plan.steps.iter().find(|s| s.block == block && s.layer == 0).map(|s| s.extent.map(i64::from)).ok_or("AMD padding probe has no layer");
        let [hw, ww] = find(0)?;
        let [hc, wc] = find(self.vit_first - 1)?;
        let [rh, rw] = find(self.vit_first)?;
        let (ih, iw) = ((hw + 31) / 32, (ww + 31) / 32);
        let (zr, zc, gr, gc) = ((ih + 1) / 2, (iw + 1) / 2, (hc + 1) / 2, (wc + 1) / 2);
        let edge_rows = (rh.min(gr) - zr).max(0);
        let edge_cols = (rw.min(gc) - zc).max(0);
        let zero_rows = (rh - zr.max(gr)).max(0);
        let zero_cols = (rw - zc.max(gc)).max(0);
        // vit-tail is also the sink-raster marker, despite its historical name.
        // Read both flags from the same pipeline table as the committed shaders.
        if zero_rows > 0 && (tail_marker || padding_marker) {
            let representative = zr.max(gr) * rw - i64::from(zero_cols > 0);
            let m = ((representative + 1 + 63) / 64) * 64;
            if m < rh * rw {
                self.vit_tail = m.try_into().map_err(|_| "AMD ViT tail overflow")?;
            }
        }
        self.vit_sink = tail_marker && (edge_rows > 0 || edge_cols > 0) && zero_rows == 0 && zero_cols == 0;
        Ok(())
    }
    /// Unique initial offsets for the probe. Dead-slot decisions depend on
    /// offset equality, so each real value gets its own space before reuse.
    pub fn plain_offsets(&self, plan: &Plan) -> (BTreeMap<Key, u64>, u64) {
        let mut offsets = BTreeMap::new();
        let mut total = 0;
        for k in plan.steps.iter().map(|s| key(s.block, s.layer)).chain(self.sizes.keys().copied()) {
            if offsets.contains_key(&k) {
                continue;
            }
            offsets.insert(k, total);
            total += pad(self.sizes.get(&k).copied().unwrap_or(0), 256);
        }
        (offsets, total)
    }
}
