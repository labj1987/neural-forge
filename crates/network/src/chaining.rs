//! Default nr_graph.cpp counter edges (OpenDLSS-NR, MIT). A false entry omits
//! the barrier after that launch; the arena must use the resulting epochs.
use super::{
    geometry::Geometry,
    launch_args::{Arguments, Gemm, Launch},
    layout::Topology,
};

struct Builder<'a> {
    launches: &'a mut [Launch],
    barriers: Vec<bool>,
    next: usize,
    counters: u64,
    sm: u32,
    c32: Option<(u64, u32, u32)>,
}
impl Builder<'_> {
    fn take(&mut self) -> Result<usize, String> {
        if self.next >= self.launches.len() {
            return Err("chain extends beyond the graph".into());
        }
        let index = self.next;
        self.next += 1;
        Ok(index)
    }
    fn gemm(&mut self) -> Result<usize, String> {
        let index = self.take()?;
        if !matches!(self.launches[index].arguments, Arguments::Gemm(_) | Arguments::GemmVit(_) | Arguments::GemmTall(_)) {
            return Err("chain expected a GEMM".into());
        }
        if self.launches.get(self.next).is_some_and(|l| matches!(l.arguments, Arguments::Reduce(_))) {
            self.take()?;
        }
        Ok(index)
    }
    fn sync(&self, block: u32, region: u32) -> u64 {
        self.counters + u64::from(block) * 6144 + u64::from(region) * 2048
    }
    fn block32(&mut self, block: u32, scale: u32, signal: bool) -> Result<(), String> {
        let index = self.take()?;
        let address = self.sync(block, 1);
        let Arguments::Block32(a) = &mut self.launches[index].arguments else {
            return Err("chain expected block32".into());
        };
        if let Some((wait, expected, shift)) = self.c32 {
            a.p_wait = wait;
            a.wait_expected = expected;
            a.wait_shift_y = shift;
            a.wait_scale = scale;
        }
        a.p_signal = if signal { address } else { 0 };
        self.c32 = signal.then_some((address, a.windows_x, a.shift_y));
        self.barriers[index] = !signal;
        Ok(())
    }
    fn expert(&mut self, range: std::ops::RangeInclusive<u32>, channels: u32) -> Result<(), String> {
        let first = *range.start();
        let last = *range.end();
        let mut pending = None;
        for block in range {
            let index = self.take()?;
            let bands = self.sync(block, 0);
            let state = self.sync(block, 2);
            let rows = self.sync(block, 1);
            let Arguments::ExpertFfn(a) = &mut self.launches[index].arguments else {
                return Err("chain expected an expert FFN".into());
            };
            if let Some((wait, expected, shift)) = pending.take() {
                a.p_wait_rows = wait;
                a.wait_expected = expected;
                a.wait_shift_y = shift;
            } else if block != first {
                a.p_wait_bands = state;
                a.wait_mul = channels / 64;
            }
            a.p_signal = bands;
            self.barriers[index] = false;
            let index = self.take()?;
            let Arguments::Qkv(a) = &mut self.launches[index].arguments else {
                return Err("chain expected QKV".into());
            };
            a.p_wait = bands;
            a.p_signal = rows;
            a.wait_mul = 1;
            a.wait_group_rows = 64;
            let expected = a.windows_x * (channels / 32);
            let shift = a.shift_y;
            let width = a.width;
            self.barriers[index] = false;
            if channels <= 128 && block != last {
                pending = Some((rows, expected, shift));
                continue;
            }
            let index = self.gemm()?;
            // Row-band chaining uses gemm2, exactly as the native scheduler:
            // gemmv's single completion counter cannot express this edge.
            if let Arguments::GemmVit(a) = self.launches[index].arguments.clone() {
                let flags = self.launches[index].entry.split('_').find_map(|p| p.strip_prefix('f')?.parse::<u32>().ok()).ok_or("GEMM flags missing")?;
                let a = Gemm {
                    p_a: a.p_a,
                    p_w: a.p_w,
                    p_res: a.p_res,
                    p_aux: a.p_aux,
                    p_out: a.p_out,
                    p_out16: a.p_out16,
                    rows: a.rows,
                    input_stride: a.input_stride,
                    input_column_base: a.input_column_base,
                    nmatrix: a.nmatrix,
                    weight_column_offset: a.weight_column_offset,
                    output_stride: a.output_stride,
                    output_column_offset: a.output_column_offset,
                    aux_half_offset: a.aux_half_offset,
                    p_wait_rows: 0,
                    wait_expected: 0,
                    wait_shift_y: 0,
                    p_signal: 0,
                    width: 0,
                    p_wait_bands: 0,
                    wait_mul: 1,
                    wait_group_rows: 64,
                    p_error: a.p_error,
                };
                self.launches[index] = Launch::new(&format!("gemm2_e4m3_K{channels}_f{flags}"), Arguments::Gemm(a), self.sm)?;
            }
            let signal = if block != last { self.sync(block + 1, 2) } else { 0 };
            let Arguments::Gemm(a) = &mut self.launches[index].arguments else {
                return Err("expert projection has no row-counter route".into());
            };
            a.p_wait_rows = rows;
            a.wait_expected = expected;
            a.wait_shift_y = shift;
            a.width = width;
            a.p_signal = signal;
            self.barriers[index] = block == last;
        }
        Ok(())
    }
    fn split_c256(&mut self, range: std::ops::RangeInclusive<u32>) -> Result<(), String> {
        for _ in range {
            let mlp = self.take()?;
            if !matches!(self.launches[mlp].arguments, Arguments::Mlp(_)) {
                return Err("expected split_c256 expert MLP".into());
            }
            self.gemm()?;
            let qkv = self.take()?;
            if !matches!(self.launches[qkv].arguments, Arguments::Qkv(_)) {
                return Err("expected split_c256 QKV".into());
            }
            self.gemm()?;
        }
        Ok(())
    }
    fn split(&mut self) -> Result<(), String> {
        self.gemm()?;
        let mlp = self.take()?;
        if !matches!(self.launches[mlp].arguments, Arguments::Mlp(_)) {
            return Err("chain expected the split MLP".into());
        }
        self.gemm()?;
        let qkv = self.take()?;
        if !matches!(self.launches[qkv].arguments, Arguments::Qkv(_)) {
            return Err("chain expected split QKV".into());
        }
        self.gemm()?;
        Ok(())
    }
    fn vit_gemm(&mut self, wait: u64, expected: u32, signal: u64) -> Result<u32, String> {
        let index = self.gemm()?;
        let launch = &mut self.launches[index];
        let Arguments::GemmVit(a) = &mut launch.arguments else {
            return Err("ViT GEMM has no single-counter route".into());
        };
        a.p_wait = wait;
        a.wait_expected = expected;
        a.p_signal = signal;
        self.barriers[index] = signal == 0;
        Ok(launch.grid[0] * launch.grid[1])
    }
    fn vit(&mut self, range: std::ops::RangeInclusive<u32>, g: &Geometry) -> Result<(), String> {
        let mut previous = (0, 0);
        let last = *range.end();
        let attention_groups = 32 * (g.padded_vit_tokens() / 64);
        for block in range {
            let base = self.sync(block, 1);
            let expand = self.vit_gemm(previous.0, previous.1, base)?;
            let contract = self.vit_gemm(base, expand, base + 4)?;
            let qkv = self.vit_gemm(base + 4, contract, base + 8)?;
            let index = self.take()?;
            match &mut self.launches[index].arguments {
                Arguments::GlobalAttention(a) => {
                    a.p_wait = base + 8;
                    a.wait_expected = qkv;
                    a.p_signal = base + 12;
                }
                Arguments::GlobalNormalize(a) => {
                    a.p_wait = base + 8;
                    a.wait_expected = qkv;
                    a.p_signal = base + 20;
                }
                _ => return Err("chain expected global attention".into()),
            }
            self.barriers[index] = false;
            if g.padded_vit_tokens() > 256 {
                let index = self.take()?;
                let Arguments::GlobalStream(a) = &mut self.launches[index].arguments else {
                    return Err("chain expected streamed attention".into());
                };
                a.p_wait = base + 20;
                a.wait_expected = attention_groups;
                a.p_signal = base + 12;
                self.barriers[index] = false;
            }
            let signal = if block != last { base + 16 } else { 0 };
            let tiles = self.vit_gemm(base + 12, attention_groups, signal)?;
            previous = (signal, tiles);
        }
        Ok(())
    }
}

pub fn apply(g: &Geometry, blocks: u32, sm: u32, counters: u64, launches: &mut [Launch]) -> Result<Vec<bool>, String> {
    if counters.checked_add(96 * 6144).is_none() {
        return Err("counter address overflow".into());
    }
    // Same per-region capacity as the native backend. Tall fields retain the
    // barrier path; no kernel may index another block's counter region.
    if (g.full[1] + 11) / 8 > 512 {
        return Ok(vec![true; launches.len()]);
    }
    let t = Topology::new(blocks)?;
    let count = launches.len();
    let mut b = Builder { launches, barriers: vec![true; count], next: 0, counters, sm, c32: None };
    b.block32(0, 0, true)?;
    for block in 1..=t.enc32_last {
        b.block32(block, u32::from(block == 1), block != t.enc32_last)?;
    }
    b.gemm()?;
    for (range, channels) in t.encoder.into_iter().zip([64, 128, 256]) {
        if channels == 256 && !g.fused_c256 {
            b.split_c256(range)?;
        } else {
            b.expert(range, channels)?;
        }
        b.take()?;
        b.gemm()?;
    }
    for _ in t.enc512 {
        b.split()?;
    }
    b.take()?;
    b.gemm()?;
    b.vit(t.vit, g)?;
    b.gemm()?;
    b.take()?;
    for _ in t.dec512 {
        b.split()?;
    }
    for (range, channels) in t.decoder.into_iter().zip([256, 128, 64, 32]) {
        b.gemm()?;
        if channels == 32 {
            b.c32 = None;
            for block in range {
                b.block32(block, 0, true)?;
            }
        } else {
            b.take()?;
            if channels == 256 && !g.fused_c256 {
                b.split_c256(range)?;
            } else {
                b.expert(range, channels)?;
            }
        }
    }
    b.block32(t.post, 2, false)?;
    if b.next != count {
        return Err("chain did not consume the whole graph".into());
    }
    Ok(b.barriers)
}

/// Inclusive arena lifetimes are expressed in barrier epochs, not launches.
pub fn epochs(barriers: &[bool]) -> Vec<u32> {
    let mut epoch = 2;
    barriers
        .iter()
        .map(|&barrier| {
            let current = epoch;
            epoch += u32::from(barrier);
            current
        })
        .collect()
}

#[cfg(test)]
mod tests {
    #[test]
    fn every_native_geometry_has_a_closed_chain_with_barrier_separated_glsl() {
        for blocks in [31, 71] {
            for [w, h] in [[640, 360], [960, 540], [1280, 720], [1486, 836], [1708, 960], [1920, 1080], [2228, 1253], [2560, 1440], [3840, 2160]] {
                let g = crate::geometry::Geometry::new(w, h).unwrap();
                let mut launches = crate::schedule::launches(&g, blocks, 48).unwrap();
                let barriers = super::apply(&g, blocks, 48, 0x100000, &mut launches).unwrap();
                assert!(barriers.iter().any(|&b| !b));
                assert!(barriers.last().copied().unwrap());
                for (launch, barrier) in launches.iter().zip(&barriers) {
                    if matches!(launch.arguments, crate::launch_args::Arguments::Mlp(_) | crate::launch_args::Arguments::Ops(_)) {
                        assert!(*barrier);
                    }
                }
            }
        }
        assert_eq!(super::epochs(&[false, false, true, false, true]), [2, 2, 2, 3, 3]);
    }
}
