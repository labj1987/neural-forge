//! Shipped nr_graph.cpp launch order (OpenDLSS-NR, MIT).
//! This first graph pass proves route order and geometry. Placeholder addresses
//! are resolved by the activation/weight binding pass, still to be ported.
use super::geometry::Geometry;
use super::launch_args::*;
use super::layout::{FusedLayout, Topology};

struct Schedule {
    fused_c256: bool,
    max_shared_bytes: u32,
    sm: u32,
    phases: [usize; 7],
    launches: Vec<Launch>,
}
impl Schedule {
    fn shift(&mut self, level: usize) -> [u32; 2] {
        let shift = [[0, 0], [4, 4], [4, 0], [0, 4]][self.phases[level] & 3];
        self.phases[level] += 1;
        shift
    }
    #[allow(clippy::too_many_arguments)] // Preserve the reference schedule's explicit GEMM options.
    fn gemm(&mut self, rows: u32, k: u32, n: u32, partition: u32, quantize: bool, residual: bool, dual: bool, silu: bool) -> Result<(), String> {
        self.launches.extend(
            GemmCall {
                input: 0,
                input_stride: k,
                input_column_base: 0,
                weights: 0,
                weight_columns: n,
                weight_column_offset: 0,
                output: 0,
                output_stride: n,
                output_column_offset: 0,
                dual_output: dual.then_some(0),
                residual: residual.then_some(0),
                aux: residual.then_some((0, 0)),
                quantize,
                silu,
                rows,
                k,
                n,
                partition,
                partial: 0,
                counter: 0,
                error: 0,
            }
            .launches_with_limit(self.sm, self.max_shared_bytes)?,
        );
        Ok(())
    }
    #[allow(clippy::too_many_arguments)] // Preserve the accepted block variants and their explicit geometry.
    fn block32(
        &mut self,
        size: [u32; 2],
        level: usize,
        features: bool,
        pooled: Option<[u32; 2]>,
        low_projection: bool,
        head: bool,
        low_width: u32,
    ) -> Result<(), String> {
        let shift = self.shift(level);
        self.launches.push(
            Block32Call {
                state: 0,
                features: features.then_some((0, 0)),
                low_res: head.then_some(0),
                low_projection: low_projection.then_some(0),
                w1: 0,
                w2: 0,
                wqkv: 0,
                wproj: 0,
                aux: 0,
                prior: 0,
                out_e4: (!head).then_some(0),
                head: head.then_some((0, 0)),
                pooled: pooled.map(|size| (0, size[0])),
                width: size[0],
                height: size[1],
                shift,
                ffn_scale_bytes: 0,
                attn_scale_bytes: 0,
                attention_scale_bytes: 0,
                input_scale_bytes: 0,
                adapter_scale_bytes: 0,
                low_width,
                error: 0,
            }
            .launch(self.sm)?,
        );
        Ok(())
    }
    fn mlp(&mut self, rows: u32, channels: u32, split: bool) -> Result<(), String> {
        self.launches.extend(
            MlpCall {
                input: 0,
                weights: [0, 0],
                output: 0,
                rows,
                input_stride: channels,
                input_column_base: 0,
                output_stride: channels,
                output_column_offset: 0,
                k: if split { 64 } else { channels },
                hidden: if split { 256 } else { 128 },
                n: if split { 64 } else { 32 },
                batches: if split { 8 } else { channels / 32 },
                broadcast: !split,
            }
            .launches(self.sm)?,
        );
        Ok(())
    }
    fn qkv(&mut self, size: [u32; 2], channels: u32, level: usize) -> Result<(), String> {
        let shift = self.shift(level);
        self.launches.push(
            QkvCall {
                state: 0,
                weights: 0,
                prior: 0,
                aux: 0,
                output: 0,
                width: size[0],
                height: size[1],
                heads: channels / 32,
                shift,
                scale_bytes: 0,
                error: 0,
            }
            .launch(self.sm)?,
        );
        Ok(())
    }
    fn fused(&mut self, size: [u32; 2], c: u32, level: usize, first: bool, last: bool, raw: bool) -> Result<(), String> {
        let rows = size[0] * size[1];
        // Match the native backend's fused C256 launch while comparing every
        // launch boundary; only C64/C128 defer the preceding projection.
        if c <= 128 || (c == 256 && self.fused_c256) {
            self.launches.push(
                ExpertFfnCall {
                    input: 0,
                    weights: [0, 0, 0],
                    aux: 0,
                    output: 0,
                    rows,
                    channels: c,
                    scale_bytes: 0,
                    projection: (c <= 128 && !first).then_some(FfnProjection { attended: 0, previous: 0, weights: 0, aux: 0, scale_bytes: 0 }),
                    state_out: None,
                    width: size[0],
                    error: 0,
                }
                .launch(self.sm)?,
            );
        } else {
            self.mlp(rows, c, false)?;
            self.gemm(rows, c, c, 0, true, true, false, false)?;
        }
        self.qkv(size, c, level)?;
        if c > 128 || last {
            self.gemm(rows, c, c, 0, !raw, true, raw, false)?;
        }
        Ok(())
    }
    fn split(&mut self, size: [u32; 2], raw: bool) -> Result<(), String> {
        let rows = size[0] * size[1];
        self.gemm(rows, 512, 512, 0, true, false, false, false)?;
        self.mlp(rows, 512, true)?;
        self.gemm(rows, 512, 512, 0, true, true, false, false)?;
        self.qkv(size, 512, 4)?;
        self.gemm(rows, 512, 512, 0, !raw, true, raw, false)
    }
    fn downsample(&mut self, c: u32, input: [u32; 2], output: [u32; 2]) -> Result<(), String> {
        self.launches.push(OpsCall::Downsample { input: 0, output: 0, channels: c, input_size: input, output_size: output }.launch(0, self.sm)?);
        Ok(())
    }
    fn upsample(&mut self, c: u32, input: [u32; 2], output: [u32; 2]) -> Result<(), String> {
        self.launches.push(
            OpsCall::Upsample {
                projection: 0,
                skip: 0,
                aux: 0,
                scale_bytes: 0,
                output: 0,
                raw_output: None,
                channels: c,
                input_size: input,
                output_size: output,
            }
            .launch(0, self.sm)?,
        );
        Ok(())
    }
}

pub fn launches(geometry: &Geometry, blocks: u32, sm_count: u32) -> Result<Vec<Launch>, String> {
    let t = Topology::new(blocks)?;
    let g = geometry;
    let mut s = Schedule { fused_c256: g.fused_c256, max_shared_bytes: g.max_shared_bytes, sm: sm_count, phases: [0; 7], launches: Vec::new() };
    s.block32(g.full, 6, true, Some(g.levels[0]), false, false, 0)?;
    for block in 1..=t.enc32_last {
        s.block32(g.levels[0], 0, false, (block == t.enc32_last).then_some(g.levels[1]), false, false, 0)?;
    }
    let rows = |size: [u32; 2]| size[0] * size[1];
    s.gemm(rows(g.levels[1]), 32, 64, 0, true, false, false, false)?;
    for (stage_index, c) in [64, 128, 256].into_iter().enumerate() {
        let size = g.levels[stage_index + 1];
        let next = g.levels[stage_index + 2];
        let range = &t.encoder[stage_index];
        for block in range.clone() {
            let last = block == *range.end();
            s.fused(size, c, stage_index + 1, block == *range.start(), last, last)?;
        }
        s.downsample(c, size, next)?;
        s.gemm(rows(next), c, c * 2, 0, true, false, false, false)?;
    }
    for block in t.enc512.clone() {
        s.split(g.levels[4], block == *t.enc512.end())?;
    }
    s.downsample(512, g.levels[4], g.levels[5])?;
    let tokens = g.vit_tokens();
    s.gemm(tokens, 512, 1024, 0, true, false, false, false)?;
    for _ in t.vit.clone() {
        s.gemm(tokens, 1024, 4096, 0, true, false, false, true)?;
        s.gemm(tokens, 4096, 1024, 1024, true, true, false, false)?;
        s.gemm(tokens, 1024, 3072, 512, false, false, false, false)?;
        s.launches.extend(
            GlobalAttentionCall {
                qkv: 0,
                aux: 0,
                output: 0,
                normalized: (g.padded_vit_tokens() > 256).then_some(0),
                tokens,
                padded: g.padded_vit_tokens(),
                heads: 32,
                scale_bytes: 0,
                error: 0,
            }
            .launches(sm_count)?,
        );
        s.gemm(tokens, 1024, 1024, 256, true, true, false, false)?;
    }
    s.gemm(tokens, 1024, 512, 256, false, false, false, false)?;
    s.upsample(512, g.levels[5], g.levels[4])?;
    for _ in t.dec512.clone() {
        s.split(g.levels[4], false)?;
    }
    for (stage_index, c) in [256, 128, 64, 32].into_iter().enumerate() {
        let level = 3 - stage_index;
        let low = g.levels[level + 1];
        let high = g.levels[level];
        // Check the same model-layout contract at each upsample stage.
        FusedLayout::upsample(c)?;
        s.gemm(rows(low), c * 2, c, 0, false, false, false, false)?;
        if c != 32 {
            s.upsample(c, low, high)?;
        }
        let range = &t.decoder[stage_index];
        for block in range.clone() {
            let first = block == *range.start();
            if c == 32 {
                s.block32(high, level, false, None, first, false, if first { low[0] } else { 0 })?;
            } else {
                s.fused(high, c, level, first, block == *range.end(), false)?;
            }
        }
    }
    s.block32(g.full, 6, false, None, false, true, g.levels[0][0])?;
    Ok(s.launches)
}
