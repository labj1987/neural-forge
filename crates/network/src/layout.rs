//! OpenDLSS-NR nr_graph.cpp topology and source tensor layouts (MIT).
//! The full and small models differ only in stage repetition counts.
use std::collections::BTreeMap;
use std::ops::RangeInclusive;

#[derive(Clone, Debug)]
pub struct Topology {
    pub enc32_last: u32,
    pub encoder: [RangeInclusive<u32>; 3],
    pub enc512: RangeInclusive<u32>,
    pub vit: RangeInclusive<u32>,
    pub dec512_transition: u32,
    pub dec512: RangeInclusive<u32>,
    pub decoder: [RangeInclusive<u32>; 4],
    pub post: u32,
}
impl Topology {
    pub fn new(blocks: u32) -> Result<Self, String> {
        match blocks {
            71 => Ok(Self {
                enc32_last: 4,
                encoder: [5..=8, 9..=14, 15..=22],
                enc512: 23..=30,
                vit: 31..=38,
                dec512_transition: 39,
                dec512: 40..=47,
                decoder: [48..=55, 56..=61, 62..=65, 66..=69],
                post: 70,
            }),
            31 => Ok(Self {
                enc32_last: 2,
                encoder: [3..=4, 5..=6, 7..=8],
                enc512: 9..=10,
                vit: 11..=18,
                dec512_transition: 19,
                dec512: 20..=21,
                decoder: [22..=23, 24..=25, 26..=27, 28..=29],
                post: 30,
            }),
            _ => Err(format!("no graph for {blocks} blocks")),
        }
    }
}
#[derive(Clone, Debug, Default)]
pub struct FusedLayout {
    pub heads: u32,
    pub expand: u32,
    pub contract: u32,
    pub input_adapter: u32,
    pub ffn_skip: u32,
    pub qkv: u32,
    pub relative: u32,
    pub scale: u32,
    pub projection: u32,
    pub attn_skip: u32,
    pub end: u32,
    pub upsample: u32,
    pub transition_scale: u32,
    pub input_scale: u32,
    pub adapter_scale: u32,
    pub post_weights: u32,
}
impl FusedLayout {
    pub fn standard(channels: u32) -> Result<Self, String> {
        Self::build(channels, false)
    }
    pub fn upsample(channels: u32) -> Result<Self, String> {
        Self::build(channels, true)
    }
    fn build(c: u32, upsample: bool) -> Result<Self, String> {
        if ![32, 64, 128, 256].contains(&c) {
            return Err("unsupported fused channel count".into());
        }
        let experts = c / 32;
        let expand = if c >= 64 { experts * c * 128 } else { c * 128 };
        let ffn_weights = if c >= 64 { expand + experts * 128 * 32 + experts * 32 * c } else { expand + 128 * c };
        let padding = if c == 32 { 16 } else { 0 };
        let (ffn_skip, transition_scale, qkv) = if upsample {
            let ffn_skip = ffn_weights + 2 * c * c + padding;
            let transition = ffn_skip + c * 2 + padding;
            (ffn_skip, transition, transition + c * 2)
        } else {
            let ffn_skip = ffn_weights + 16;
            (ffn_skip, 0, ffn_skip + c * 2 + 16)
        };
        let relative = qkv + c * c * 3;
        let scale = relative + experts * 8192;
        let projection = scale + (experts * 4).next_multiple_of(16);
        let attn_skip = projection + c * c;
        Ok(Self {
            heads: experts,
            expand: 0,
            contract: expand,
            ffn_skip,
            qkv,
            relative,
            scale,
            projection,
            attn_skip,
            end: attn_skip + c * 2,
            upsample: if upsample { ffn_weights } else { 0 },
            transition_scale,
            ..Self::default()
        })
    }
    pub fn pre() -> Self {
        Self {
            heads: 1,
            contract: 4096,
            input_adapter: 8208,
            ffn_skip: 9232,
            qkv: 9312,
            relative: 12384,
            scale: 20576,
            projection: 20592,
            attn_skip: 21616,
            end: 21680,
            ..Self::default()
        }
    }
    pub fn post() -> Self {
        Self {
            heads: 1,
            contract: 4096,
            ffn_skip: 8208,
            input_scale: 8272,
            adapter_scale: 8336,
            qkv: 8400,
            relative: 11472,
            scale: 19664,
            projection: 19680,
            attn_skip: 20704,
            post_weights: 20784,
            end: 21808,
            ..Self::default()
        }
    }
    pub fn auxiliary_reads(&self, channels: u32) -> Vec<(u32, u32)> {
        let mut reads = vec![(self.ffn_skip, channels * 2), (self.attn_skip, channels * 2), (self.scale, self.heads * 4)];
        for offset in [self.transition_scale, self.input_scale, self.adapter_scale] {
            if offset != 0 {
                reads.push((offset, channels * 2));
            }
        }
        reads
    }
}

/// Source requests are the existing weight cache protocol, not new weight
/// arithmetic. The hidden permutation is reused from the shipped PTX generator.
#[derive(Default)]
struct Weights(BTreeMap<String, usize>);
impl Weights {
    fn tensor(block: u32, layer: u32) -> String {
        format!("block{block}.layer{layer}.layer")
    }
    #[allow(clippy::too_many_arguments)] // Keep the accepted weight-layout ABI's explicit operands.
    fn fp8(&mut self, block: u32, layer: u32, offset: u32, k: u32, n: u32, batch: u32, tile: bool, permute: bool) {
        let key = fp8_key(block, layer, offset, k, n, batch, tile, permute);
        self.0.insert(key, (k * n) as usize);
    }
    fn f16(&mut self, block: u32, offset: u32, k: u32, n: u32) {
        self.0.insert(format!("{}/f16/{offset}/{k}x{n}", Self::tensor(block, 0)), (k * n.next_multiple_of(16) * 2) as usize);
    }
    fn prior(&mut self, block: u32, layer: u32, offset: u32, heads: u32) {
        self.0.insert(format!("{}/prior/{offset}/{heads}", Self::tensor(block, layer)), (heads * 8192) as usize);
    }
    fn fused(&mut self, block: u32, c: u32, l: &FusedLayout) {
        if c == 32 {
            self.fp8(block, 0, l.expand, 32, 128, 32, true, false);
            self.fp8(block, 0, l.contract, 128, 32, 128, false, false);
            self.fp8(block, 0, l.expand, 32, 128, 32, true, true);
            self.fp8(block, 0, l.contract, 128, 32, 128, true, false);
        } else {
            let e = c / 32;
            self.fp8(block, 0, l.expand, e * c, 128, c, true, false);
            self.fp8(block, 0, l.expand, e * c, 128, c, true, true);
            self.fp8(block, 0, l.expand + e * c * 128, e * 128, 32, 128, true, false);
            self.fp8(block, 0, l.expand + e * c * 128 + e * 128 * 32, c, c, c, true, false);
        }
        self.fp8(block, 0, l.qkv, c, c * 3, c, true, false);
        self.fp8(block, 0, l.projection, c, c, c, true, false);
        self.prior(block, 0, l.relative, l.heads);
    }
    fn split(&mut self, block: u32, ptx_mlp: bool) {
        self.fp8(block, 0, 0, 512, 512, 512, true, false);
        // The native GLSL MLP reads natural hidden columns and N-major W2.
        self.fp8(block, 0, 262144, 512, 256, 64, true, ptx_mlp);
        self.fp8(block, 0, 393216, 2048, 64, 256, ptx_mlp, false);
        self.fp8(block, 1, 0, 512, 512, 512, true, false);
        self.fp8(block, 2, 0, 512, 1536, 512, true, false);
        self.prior(block, 2, 786432, 16);
        self.fp8(block, 3, 0, 512, 512, 512, true, false);
    }
}

/// Independently enumerate the same matrix requests as the shipped graph. The
/// ordered runtime launch/activation graph is the next part of the port.
pub fn weight_plan(blocks: u32) -> Result<Vec<(String, usize)>, String> {
    weight_plan_for(blocks, false)
}

/// Match the consumer of split-512 weights: native GLSL or the reference PTX.
pub fn weight_plan_for(blocks: u32, ptx_mlp: bool) -> Result<Vec<(String, usize)>, String> {
    let t = Topology::new(blocks)?;
    let mut weights = Weights::default();
    let pre = FusedLayout::pre();
    weights.f16(0, pre.input_adapter, 16, 32);
    weights.fused(0, 32, &pre);
    for block in 1..=t.enc32_last {
        weights.fused(block, 32, &FusedLayout::standard(32)?);
    }
    weights.fp8(t.enc32_last, 0, FusedLayout::standard(32)?.end, 32, 64, 32, true, false);
    for (stage, c) in t.encoder.iter().zip([64, 128, 256]) {
        let layout = FusedLayout::standard(c)?;
        for block in stage.clone() {
            weights.fused(block, c, &layout);
        }
        weights.fp8(*stage.end(), 0, layout.end, c, c * 2, c, true, false);
    }
    for block in t.enc512.clone() {
        weights.split(block, ptx_mlp);
    }
    weights.fp8(*t.enc512.end(), 4, 0, 512, 1024, 512, true, false);
    for block in t.vit.clone() {
        weights.fp8(block, 0, 0, 1024, 4096, 1024, true, false);
        weights.fp8(block, 1, 0, 4096, 1024, 4096, true, false);
        weights.fp8(block, 2, 128, 1024, 3072, 1024, true, false);
        weights.fp8(block, 4, 0, 1024, 1024, 1024, true, false);
    }
    weights.fp8(t.dec512_transition, 0, 0, 1024, 512, 1024, true, false);
    for block in t.dec512.clone() {
        weights.split(block, ptx_mlp);
    }
    for (stage, c) in t.decoder.iter().zip([256, 128, 64, 32]) {
        for block in stage.clone() {
            let layout = if block == *stage.start() { FusedLayout::upsample(c)? } else { FusedLayout::standard(c)? };
            if block == *stage.start() {
                weights.fp8(block, 0, layout.upsample, c * 2, c, c * 2, true, false);
            }
            weights.fused(block, c, &layout);
        }
    }
    let post = FusedLayout::post();
    weights.f16(t.post, post.post_weights, 32, 4);
    weights.fused(t.post, 32, &post);
    Ok(weights.0.into_iter().collect())
}

/// Offsets the host kernels read from each fused tensor, before compaction.
pub fn fused_auxiliary_reads(blocks: u32) -> Result<BTreeMap<String, Vec<(u32, u32)>>, String> {
    let t = Topology::new(blocks)?;
    let mut reads = BTreeMap::new();
    reads.insert(Weights::tensor(0, 0), FusedLayout::pre().auxiliary_reads(32));
    for block in 1..=t.enc32_last {
        reads.insert(Weights::tensor(block, 0), FusedLayout::standard(32)?.auxiliary_reads(32));
    }
    for (stage, c) in t.encoder.iter().zip([64, 128, 256]) {
        for block in stage.clone() {
            reads.insert(Weights::tensor(block, 0), FusedLayout::standard(c)?.auxiliary_reads(c));
        }
    }
    for (stage, c) in t.decoder.iter().zip([256, 128, 64, 32]) {
        for block in stage.clone() {
            let layout = if block == *stage.start() { FusedLayout::upsample(c)? } else { FusedLayout::standard(c)? };
            reads.insert(Weights::tensor(block, 0), layout.auxiliary_reads(c));
        }
    }
    reads.insert(Weights::tensor(t.post, 0), FusedLayout::post().auxiliary_reads(32));
    Ok(reads)
}

/// The existing transformed-matrix cache key shared by planning and binding.
#[allow(clippy::too_many_arguments)] // Cache keys retain the accepted layout ABI fields.
pub(super) fn fp8_key(block: u32, layer: u32, offset: u32, k: u32, n: u32, batch: u32, tile: bool, permute: bool) -> String {
    let mut key = format!("{}/{offset}/{k}x{n}/{batch}/s/{}", Weights::tensor(block, layer), if tile { "tile" } else { "rows" });
    if permute {
        for column in neural_forge_ptx::mlp_e4m3::hidden_permutation(n as usize) {
            key.push_str(&format!("/{column}"));
        }
    }
    key
}

#[cfg(test)]
mod split_layout_tests {
    use super::*;
    #[test]
    fn split_ptx_and_glsl_layouts_cover_identical_source_weights() {
        for blocks in [31, 71] {
            let native = weight_plan_for(blocks, false).unwrap();
            let ptx = weight_plan_for(blocks, true).unwrap();
            assert_eq!(native.len(), ptx.len());
            assert_eq!(native.iter().map(|(_, bytes)| bytes).sum::<usize>(), ptx.iter().map(|(_, bytes)| bytes).sum::<usize>());
            let topology = Topology::new(blocks).unwrap();
            for block in topology.enc512.chain(topology.dec512) {
                for (offset, k, n, batch, native_tile, ptx_permute) in [(262144, 512, 256, 64, true, true), (393216, 2048, 64, 256, false, false)] {
                    let a = fp8_key(block, 0, offset, k, n, batch, native_tile, false);
                    let b = fp8_key(block, 0, offset, k, n, batch, true, ptx_permute);
                    assert_ne!(a, b);
                    assert!(native.iter().any(|(key, _)| *key == a));
                    assert!(ptx.iter().any(|(key, _)| *key == b));
                    assert!(!native.iter().any(|(key, _)| *key == b));
                    assert!(!ptx.iter().any(|(key, _)| *key == a));
                    let mut am = vec![false; (offset + k * n) as usize];
                    let mut bm = am.clone();
                    crate::weight_transform::mark_source(&a, &mut am).unwrap();
                    crate::weight_transform::mark_source(&b, &mut bm).unwrap();
                    assert_eq!(am, bm);
                }
            }
        }
    }
}
