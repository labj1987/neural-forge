//! Shipped graph weight and auxiliary operands (nr_graph.cpp, OpenDLSS-NR, MIT).
//! Resolving these records needs buffer addresses and compact auxiliary layouts,
//! never operands captured from a launch.
use super::{
    auxiliary::Auxiliary,
    geometry::Geometry,
    launch_args::{Arguments, Launch, Scalar},
    layout::{FusedLayout, Topology},
};
use std::collections::BTreeMap;

#[derive(Clone, Debug)]
pub enum Resource {
    Weight { key: String, offset: u64 },
    Auxiliary(String),
}
#[derive(Clone, Debug, Default)]
pub struct Bindings {
    pub addresses: Vec<(&'static str, Resource)>,
    pub scalars: Vec<(&'static str, Scalar)>,
}
struct Builder<'a> {
    fused_c256: bool,
    ptx_mlp: bool,
    schedule: &'a [Launch],
    aux: &'a BTreeMap<String, Auxiliary>,
    bindings: Vec<Bindings>,
    pending: Option<(u32, FusedLayout)>,
}
fn tensor(block: u32, layer: u32) -> String {
    format!("block{block}.layer{layer}.layer")
}
fn fp8(block: u32, layer: u32, offset: u32, k: u32, n: u32, batch: u32, permute: bool) -> Resource {
    Resource::Weight { key: super::layout::fp8_key(block, layer, offset, k, n, batch, true, permute), offset: 0 }
}
fn prior(block: u32, layer: u32, offset: u32, heads: u32) -> Resource {
    Resource::Weight { key: format!("{}/prior/{offset}/{heads}", tensor(block, layer)), offset: 0 }
}
impl Builder<'_> {
    fn emit(&mut self, binding: Bindings) {
        self.bindings.push(binding);
    }
    fn aux(&self, block: u32, layer: u32, source: u32, bytes: u32, unit: u32) -> u32 {
        self.aux[&tensor(block, layer)].offset(source as usize, bytes as usize).expect("graph auxiliary range") / unit
    }
    fn gemm(&mut self, block: u32, layer: u32, offset: u32, k: u32, n: u32, scale: Option<u32>) {
        let index = self.bindings.len();
        assert!(matches!(self.schedule[index].arguments, Arguments::Gemm(_) | Arguments::GemmVit(_) | Arguments::GemmTall(_)));
        let mut b = Bindings::default();
        b.addresses.push(("pW", fp8(block, layer, offset, k, n, k, false)));
        if let Some(scale) = scale {
            b.addresses.push(("pAux", Resource::Auxiliary(tensor(block, layer))));
            b.scalars.push(("auxHalfOffset", Scalar::U32(self.aux(block, layer, scale, n * 2, 2))));
        }
        self.emit(b);
        if self.schedule.get(index + 1).is_some_and(|l| matches!(l.arguments, Arguments::Reduce(_))) {
            self.emit(Bindings::default());
        }
    }
    fn block32(&mut self, block: u32, l: &FusedLayout, adapter: bool, head: bool) {
        assert!(matches!(self.schedule[self.bindings.len()].arguments, Arguments::Block32(_)));
        let mut b = Bindings {
            addresses: vec![
                ("pW1", fp8(block, 0, l.expand, 32, 128, 32, true)),
                ("pW2", fp8(block, 0, l.contract, 128, 32, 128, false)),
                ("pWqkv", fp8(block, 0, l.qkv, 32, 96, 32, false)),
                ("pWproj", fp8(block, 0, l.projection, 32, 32, 32, false)),
                ("pAux", Resource::Auxiliary(tensor(block, 0))),
                ("pPrior", prior(block, 0, l.relative, 1)),
            ],
            scalars: vec![
                ("auxFfnHalf", Scalar::U32(self.aux(block, 0, l.ffn_skip, 64, 2))),
                ("auxAttnHalf", Scalar::U32(self.aux(block, 0, l.attn_skip, 64, 2))),
                ("scaleWord", Scalar::U32(self.aux(block, 0, l.scale, 4, 4))),
            ],
        };
        if adapter || head {
            let (offset, k, n) = if adapter { (l.input_adapter, 16, 32) } else { (l.post_weights, 32, 4) };
            b.addresses.push(("pWf16", Resource::Weight { key: format!("{}/f16/{offset}/{k}x{n}", tensor(block, 0)), offset: 0 }));
        }
        let input_scale = if head { l.input_scale } else { l.transition_scale };
        if input_scale != 0 {
            b.scalars.push(("auxInputHalf", Scalar::U32(self.aux(block, 0, input_scale, 64, 2))));
        }
        if head {
            b.scalars.push(("auxAdapterHalf", Scalar::U32(self.aux(block, 0, l.adapter_scale, 64, 2))));
        }
        self.emit(b);
    }
    fn mlp(&mut self, block: u32, c: u32, l: &FusedLayout, split: bool) {
        let (w1, w2) = if split {
            if self.ptx_mlp {
                (fp8(block, 0, 262144, 512, 256, 64, true), fp8(block, 0, 393216, 2048, 64, 256, false))
            } else {
                (
                    fp8(block, 0, 262144, 512, 256, 64, false),
                    Resource::Weight { key: super::layout::fp8_key(block, 0, 393216, 2048, 64, 256, false, false), offset: 0 },
                )
            }
        } else {
            (fp8(block, 0, l.expand, c / 32 * c, 128, c, true), fp8(block, 0, l.contract, c / 32 * 128, 32, 128, false))
        };
        assert!(matches!(self.schedule[self.bindings.len()].arguments, Arguments::Mlp(_)));
        self.emit(Bindings { addresses: vec![("pW1", w1), ("pW2", w2)], scalars: Vec::new() });
    }
    fn qkv(&mut self, block: u32, layer: u32, c: u32, l: &FusedLayout) {
        assert!(matches!(self.schedule[self.bindings.len()].arguments, Arguments::Qkv(_)));
        self.emit(Bindings {
            addresses: vec![
                ("pWqkv", fp8(block, layer, l.qkv, c, c * 3, c, false)),
                ("pPrior", prior(block, layer, l.relative, c / 32)),
                ("pAux", Resource::Auxiliary(tensor(block, layer))),
            ],
            scalars: vec![("scaleWord", Scalar::U32(self.aux(block, layer, l.scale, c / 32 * 4, 4)))],
        });
    }
    fn fused(&mut self, block: u32, c: u32, l: &FusedLayout, defer: bool) {
        if c == 32 {
            self.block32(block, l, false, false);
            return;
        }
        if c <= 128 || (c == 256 && self.fused_c256) {
            assert!(matches!(self.schedule[self.bindings.len()].arguments, Arguments::ExpertFfn(_)));
            let mut b = Bindings {
                addresses: vec![
                    ("pW1", fp8(block, 0, l.expand, c / 32 * c, 128, c, true)),
                    ("pW2", fp8(block, 0, l.contract, c / 32 * 128, 32, 128, false)),
                    ("pW3", fp8(block, 0, l.contract + c / 32 * 128 * 32, c, c, c, false)),
                    ("pAux", Resource::Auxiliary(tensor(block, 0))),
                ],
                scalars: vec![("auxHalfOffset", Scalar::U32(self.aux(block, 0, l.ffn_skip, c * 2, 2)))],
            };
            if let Some((previous, layout)) = self.pending.take() {
                b.addresses.extend([("pWproj", fp8(previous, 0, layout.projection, c, c, c, false)), ("pAuxPrev", Resource::Auxiliary(tensor(previous, 0)))]);
                b.scalars.push(("auxAttnHalf", Scalar::U32(self.aux(previous, 0, layout.attn_skip, c * 2, 2))));
            } else {
                b.addresses.push(("pAuxPrev", Resource::Auxiliary(tensor(block, 0))));
            }
            self.emit(b);
        } else {
            self.mlp(block, c, l, false);
            self.gemm(block, 0, l.contract + c / 32 * 128 * 32, c, c, Some(l.ffn_skip));
        }
        self.qkv(block, 0, c, l);
        if defer {
            assert!(self.pending.is_none());
            self.pending = Some((block, l.clone()));
        } else {
            self.gemm(block, 0, l.projection, c, c, Some(l.attn_skip));
        }
    }
    fn split(&mut self, block: u32) {
        self.gemm(block, 0, 0, 512, 512, None);
        self.mlp(block, 512, &FusedLayout::default(), true);
        self.gemm(block, 1, 0, 512, 512, Some(262144));
        self.qkv(block, 2, 512, &FusedLayout { relative: 786432, scale: 917504, ..FusedLayout::default() });
        self.gemm(block, 3, 0, 512, 512, Some(262144));
    }
    fn down(&mut self) {
        assert!(matches!(self.schedule[self.bindings.len()].arguments, Arguments::Ops(_)));
        self.emit(Bindings::default());
    }
    fn up(&mut self, block: u32, scale: u32, c: u32) {
        assert!(matches!(self.schedule[self.bindings.len()].arguments, Arguments::Ops(_)));
        self.emit(Bindings {
            addresses: vec![("aux", Resource::Auxiliary(tensor(block, 0)))],
            scalars: vec![("auxA", Scalar::U32(self.aux(block, 0, scale, c * 2, 2)))],
        });
    }
}

pub fn plan(g: &Geometry, blocks: u32, schedule: &[Launch], aux: &BTreeMap<String, Auxiliary>) -> Result<Vec<Bindings>, String> {
    let t = Topology::new(blocks)?;
    let mut b = Builder { ptx_mlp: g.ptx_mlp, fused_c256: g.fused_c256, schedule, aux, bindings: Vec::new(), pending: None };
    b.block32(0, &FusedLayout::pre(), true, false);
    for block in 1..=t.enc32_last {
        b.block32(block, &FusedLayout::standard(32)?, false, false);
    }
    b.gemm(t.enc32_last, 0, FusedLayout::standard(32)?.end, 32, 64, None);
    for (range, c) in t.encoder.iter().zip([64, 128, 256]) {
        let l = FusedLayout::standard(c)?;
        for block in range.clone() {
            b.fused(block, c, &l, c <= 128 && block != *range.end());
        }
        b.down();
        b.gemm(*range.end(), 0, l.end, c, c * 2, None);
    }
    for block in t.enc512.clone() {
        b.split(block);
    }
    b.down();
    b.gemm(*t.enc512.end(), 4, 0, 512, 1024, None);
    for block in t.vit.clone() {
        b.gemm(block, 0, 0, 1024, 4096, None);
        b.gemm(block, 1, 0, 4096, 1024, Some(4194304));
        b.gemm(block, 2, 128, 1024, 3072, None);
        b.emit(Bindings {
            addresses: vec![("pAux", Resource::Auxiliary(tensor(block, 2)))],
            scalars: vec![("scaleWordOffset", Scalar::U32(b.aux(block, 2, 0, 128, 4)))],
        });
        if g.padded_vit_tokens() > 256 {
            b.emit(Bindings::default());
        }
        b.gemm(block, 4, 0, 1024, 1024, Some(1048576));
    }
    b.gemm(t.dec512_transition, 0, 0, 1024, 512, None);
    b.up(t.dec512_transition, 524288, 512);
    for block in t.dec512.clone() {
        b.split(block);
    }
    for (range, c) in t.decoder.iter().zip([256, 128, 64, 32]) {
        let transition = FusedLayout::upsample(c)?;
        b.gemm(*range.start(), 0, transition.upsample, c * 2, c, None);
        if c != 32 {
            b.up(*range.start(), transition.transition_scale, c);
        }
        for block in range.clone() {
            let l = if block == *range.start() { transition.clone() } else { FusedLayout::standard(c)? };
            b.fused(block, c, &l, c > 32 && c <= 128 && block != *range.end());
        }
    }
    b.block32(t.post, &FusedLayout::post(), false, true);
    assert!(b.pending.is_none());
    assert_eq!(b.bindings.len(), schedule.len());
    Ok(b.bindings)
}
