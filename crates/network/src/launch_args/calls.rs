//! Shipped host calls from kernels.cpp (OpenDLSS-NR, MIT; LICENSE-MIT).
//! The graph supplies device addresses and compact auxiliary byte offsets. These
//! builders choose variants, defaults, derived geometry and ordered split launches.
use super::*;

#[derive(Clone, Debug)]
pub struct Block32Call {
    pub state: u64,
    pub features: Option<(u64, u64)>, // feature activation, adapter weights
    pub low_res: Option<u64>,
    pub low_projection: Option<u64>,
    pub w1: u64,
    pub w2: u64,
    pub wqkv: u64,
    pub wproj: u64,
    pub aux: u64,
    pub prior: u64,
    pub out_e4: Option<u64>,
    pub head: Option<(u64, u64)>,   // head activation, head weights
    pub pooled: Option<(u64, u32)>, // pooled activation, width
    pub width: u32,
    pub height: u32,
    pub shift: [u32; 2],
    pub ffn_scale_bytes: u32,
    pub attn_scale_bytes: u32,
    pub attention_scale_bytes: u32,
    pub input_scale_bytes: u32,
    pub adapter_scale_bytes: u32,
    pub low_width: u32,
    pub error: u64,
}
impl Block32Call {
    pub fn launch(&self, sm_count: u32) -> Result<Launch, String> {
        let a = self;
        let flags = if a.out_e4.is_some() { 2 } else { 0 }
            | if a.features.is_some() { 8 } else { 0 }
            | if a.low_res.is_some() { 16 } else { 0 }
            | if a.head.is_some() { 32 } else { 0 }
            | if a.pooled.is_some() { 64 } else { 0 }
            | if a.low_projection.is_some() { 128 } else { 0 };
        let state = a.features.map_or(a.state, |(features, _)| features);
        let windows_x = (a.width + a.shift[0]).div_ceil(8);
        Launch::new(
            &format!("block32_e4m3_f{flags}"),
            Arguments::Block32(Block32 {
                p_state: state,
                p_low: a.low_res.or(a.low_projection).unwrap_or(state),
                p_w1: a.w1,
                p_w2: a.w2,
                p_wqkv: a.wqkv,
                p_wproj: a.wproj,
                p_aux: a.aux,
                p_prior: a.prior,
                p_out_e4: a.out_e4.unwrap_or(state),
                p_out2: a.pooled.map(|(out, _)| out).or(a.head.map(|(out, _)| out)).unwrap_or(state),
                p_wf16: a.features.map(|(_, weights)| weights).or(a.head.map(|(_, weights)| weights)).unwrap_or(state),
                width: a.width,
                height: a.height,
                shift_x: a.shift[0],
                shift_y: a.shift[1],
                windows_x,
                window_count: windows_x * (a.height + a.shift[1]).div_ceil(8),
                aux_ffn_half: a.ffn_scale_bytes / 2,
                aux_attn_half: a.attn_scale_bytes / 2,
                scale_word: a.attention_scale_bytes / 4,
                aux_input_half: a.input_scale_bytes / 2,
                aux_adapter_half: a.adapter_scale_bytes / 2,
                low_width: a.pooled.map_or(a.low_width, |(_, width)| width),
                p_wait: 0,
                wait_expected: 0,
                wait_shift_y: 0,
                wait_scale: 0,
                p_signal: 0,
                p_error: a.error,
            }),
            sm_count,
        )
    }
}

#[derive(Clone, Debug)]
pub struct FfnProjection {
    pub attended: u64,
    pub previous: u64,
    pub weights: u64,
    pub aux: u64,
    pub scale_bytes: u32,
}
#[derive(Clone, Debug)]
pub struct ExpertFfnCall {
    pub input: u64,
    pub weights: [u64; 3],
    pub aux: u64,
    pub output: u64,
    pub rows: u32,
    pub channels: u32,
    pub scale_bytes: u32,
    pub projection: Option<FfnProjection>,
    pub state_out: Option<u64>,
    pub width: u32,
    pub error: u64,
}
impl ExpertFfnCall {
    pub fn launch(&self, sm_count: u32) -> Result<Launch, String> {
        let a = self;
        if ![64, 128, 256].contains(&a.channels) {
            return Err("unsupported expert FFN channels".into());
        }
        let proj = a.projection.as_ref();
        Launch::new(
            &format!("ffn_e4m3_C{}_R4{}", a.channels, if proj.is_some() { "_proj" } else { "" }),
            Arguments::ExpertFfn(ExpertFfn {
                p_a: a.input,
                p_w1: a.weights[0],
                p_w2: a.weights[1],
                p_w3: a.weights[2],
                p_aux: a.aux,
                p_out: a.output,
                rows: a.rows,
                aux_half_offset: a.scale_bytes / 2,
                p_att: proj.map_or(a.input, |p| p.attended),
                p_ffn_prev: proj.map_or(a.input, |p| p.previous),
                p_wproj: proj.map_or(a.input, |p| p.weights),
                aux_attn_half: proj.map_or(0, |p| p.scale_bytes / 2),
                p_aux_prev: proj.map_or(a.aux, |p| p.aux),
                p_state_out: a.state_out.unwrap_or(a.input),
                store_state: u32::from(a.state_out.is_some()),
                p_wait_rows: 0,
                wait_expected: 0,
                wait_shift_y: 0,
                p_wait_bands: 0,
                p_signal: 0,
                width: a.width,
                wait_mul: 1,
                wait_group_rows: 64,
                p_error: a.error,
            }),
            sm_count,
        )
    }
}

#[derive(Clone, Debug)]
pub struct QkvCall {
    pub state: u64,
    pub weights: u64,
    pub prior: u64,
    pub aux: u64,
    pub output: u64,
    pub width: u32,
    pub height: u32,
    pub heads: u32,
    pub shift: [u32; 2],
    pub scale_bytes: u32,
    pub error: u64,
}
impl QkvCall {
    pub fn launch(&self, sm_count: u32) -> Result<Launch, String> {
        let a = self;
        let windows_x = (a.width + a.shift[0]).div_ceil(8);
        let window_count = windows_x * (a.height + a.shift[1]).div_ceil(8);
        if !a.heads.is_power_of_two() || window_count * a.heads >= 1 << 24 || !a.scale_bytes.is_multiple_of(4) {
            return Err("invalid QKV indexing or scale offset".into());
        }
        Launch::new(
            &format!("qkv_e4m3_K{}", a.heads * 32),
            Arguments::Qkv(Qkv {
                p_state: a.state,
                p_wqkv: a.weights,
                p_prior: a.prior,
                p_aux: a.aux,
                p_out: a.output,
                width: a.width,
                height: a.height,
                shift_x: a.shift[0],
                shift_y: a.shift[1],
                windows_x,
                scale_word: a.scale_bytes / 4,
                window_count,
                item_count: a.heads * window_count,
                p_wait: 0,
                p_signal: 0,
                wait_mul: 1,
                wait_group_rows: 64,
                p_error: a.error,
            }),
            sm_count,
        )
    }
}

#[derive(Clone, Debug)]
pub struct MlpCall {
    pub input: u64,
    pub weights: [u64; 2],
    pub output: u64,
    pub rows: u32,
    pub input_stride: u32,
    pub input_column_base: u32,
    pub output_stride: u32,
    pub output_column_offset: u32,
    pub k: u32,
    pub hidden: u32,
    pub n: u32,
    pub batches: u32,
    pub broadcast: bool,
}
impl MlpCall {
    pub fn launches(&self, sm_count: u32) -> Result<Vec<Launch>, String> {
        let a = self;
        if !a.input_stride.is_multiple_of(16)
            || !a.input_column_base.is_multiple_of(16)
            || !a.output_column_offset.is_multiple_of(16)
            || a.batches == 0
            || a.input_column_base + if a.broadcast { a.k } else { a.batches * a.k } > a.input_stride
            || a.output_column_offset + a.batches * a.n > a.output_stride
        {
            return Err("invalid MLP columns".into());
        }
        let split = !a.broadcast && a.k == 64 && a.hidden == 256 && a.n == 64;
        if !split && !(a.broadcast && a.hidden == 128 && a.n == 32) {
            return Err("unsupported shipped MLP shape".into());
        }
        let entry = if split { "mlp_e4m3_K64_H256_N64".to_owned() } else { format!("mlp_e4m3_K{}", a.k) };
        let mut launches = Vec::new();
        for batch in 0..if split { a.batches } else { 1 } {
            let args = Arguments::Mlp(Mlp {
                p_a: a.input,
                p_w1: a.weights[0] + u64::from(batch * a.k * a.hidden),
                p_w2: a.weights[1] + u64::from(batch * a.hidden * a.n),
                p_d: a.output,
                rows: a.rows,
                input_stride: a.input_stride,
                input_column_base: a.input_column_base + if split { batch * a.k } else { 0 },
                output_stride: a.output_stride,
                output_column_offset: a.output_column_offset + if split { batch * a.n } else { 0 },
            });
            let mut launch = Launch::new(&entry, args, sm_count)?;
            launch.grid[0] = if split { 1 } else { a.batches };
            launches.push(launch);
        }
        Ok(launches)
    }
}

/// Only the two ops the shipped graph uses. Unbound slots use the context dummy.
#[derive(Clone, Debug)]
pub enum OpsCall {
    Downsample {
        input: u64,
        output: u64,
        channels: u32,
        input_size: [u32; 2],
        output_size: [u32; 2],
    },
    Upsample {
        projection: u64,
        skip: u64,
        aux: u64,
        scale_bytes: u32,
        output: u64,
        raw_output: Option<u64>,
        channels: u32,
        input_size: [u32; 2],
        output_size: [u32; 2],
    },
}
impl OpsCall {
    pub fn launch(&self, dummy: u64, sm_count: u32) -> Result<Launch, String> {
        let mut a = Ops {
            in32: dummy,
            in16: dummy,
            in8: dummy,
            skip8: dummy,
            aux: dummy,
            out8: dummy,
            out16: dummy,
            count: 0,
            channels: 0,
            iw: 0,
            ih: 0,
            ow: 0,
            oh: 0,
            aux_a: 0,
            aux_b: 0,
            dual: 0,
        };
        let (mode, channels, input, output) = match *self {
            Self::Downsample { input, output, channels, input_size, output_size } => {
                a.in16 = input;
                a.out8 = output;
                (2, channels, input_size, output_size)
            }
            Self::Upsample { projection, skip, aux, scale_bytes, output, raw_output, channels, input_size, output_size } => {
                a.in16 = projection;
                a.skip8 = skip;
                a.aux = aux;
                a.aux_a = scale_bytes / 2;
                a.out8 = output;
                a.out16 = raw_output.unwrap_or(dummy);
                a.dual = u32::from(raw_output.is_some());
                (4, channels, input_size, output_size)
            }
        };
        a.count = output[0] * output[1] * channels;
        a.channels = channels;
        a.iw = input[0];
        a.ih = input[1];
        a.ow = output[0];
        a.oh = output[1];
        if !a.count.is_multiple_of(8) {
            return Err("ops element count is not a multiple of 8".into());
        }
        Launch::new(&format!("ops_e4m3_m{mode}"), Arguments::Ops(a), sm_count)
    }
}

#[derive(Clone, Debug)]
pub struct GlobalAttentionCall {
    pub qkv: u64,
    pub aux: u64,
    pub output: u64,
    pub normalized: Option<u64>,
    pub tokens: u32,
    pub padded: u32,
    pub heads: u32,
    pub scale_bytes: u32,
    pub error: u64,
}
impl GlobalAttentionCall {
    pub fn launches(&self, sm_count: u32) -> Result<Vec<Launch>, String> {
        let a = self;
        if !a.padded.is_multiple_of(64) || a.padded < a.tokens || !a.scale_bytes.is_multiple_of(4) {
            return Err("invalid global attention tokens or scale offset".into());
        }
        if a.padded <= 256 {
            return Ok(vec![Launch::new(
                &format!("global_attention_e4m3_p{}", a.padded),
                Arguments::GlobalAttention(GlobalAttention {
                    p_qkv: a.qkv,
                    p_aux: a.aux,
                    p_out: a.output,
                    tokens: a.tokens,
                    heads: a.heads,
                    scale_word_offset: a.scale_bytes / 4,
                    p_wait: 0,
                    wait_expected: 0,
                    p_signal: 0,
                    p_error: a.error,
                }),
                sm_count,
            )?]);
        }
        let normalized = a.normalized.ok_or("streamed attention needs a normalized activation")?;
        Ok(vec![
            Launch::new(
                "global_normalize_e4m3",
                Arguments::GlobalNormalize(GlobalNormalize {
                    p_qkv: a.qkv,
                    p_aux: a.aux,
                    p_out: normalized,
                    tokens: a.tokens,
                    padded: a.padded,
                    heads: a.heads,
                    scale_word_offset: a.scale_bytes / 4,
                    p_wait: 0,
                    wait_expected: 0,
                    p_signal: 0,
                    p_error: a.error,
                }),
                sm_count,
            )?,
            Launch::new(
                "global_attention_stream_e4m3",
                Arguments::GlobalStream(GlobalStream {
                    p_norm: normalized,
                    p_out: a.output,
                    tokens: a.tokens,
                    padded: a.padded,
                    heads: a.heads,
                    p_wait: 0,
                    wait_expected: 0,
                    p_signal: 0,
                    p_error: a.error,
                }),
                sm_count,
            )?,
        ])
    }
}
