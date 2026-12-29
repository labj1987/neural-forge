//! Typed copies of the shipped PTX parameter records, ported from OpenDLSS-NR
//! kernels.cpp (MIT; LICENSE-MIT). No pointers or unsafe code are needed to
//! prepare a launch. NVX receives pointers to these scalar values at the Vulkan
//! border; packed() exposes the same aligned parameter bytes for comparison.

mod calls;
pub use calls::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Scalar {
    U32(u32),
    U64(u64),
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScalarType {
    U32,
    U64,
}

trait Parameter: Sized {
    const TYPE: ScalarType;
    fn scalar(self) -> Scalar;
    fn read(value: Scalar) -> Result<Self, String>;
}
impl Parameter for u32 {
    const TYPE: ScalarType = ScalarType::U32;
    fn scalar(self) -> Scalar {
        Scalar::U32(self)
    }
    fn read(value: Scalar) -> Result<Self, String> {
        if let Scalar::U32(value) = value {
            Ok(value)
        } else {
            Err("expected u32 parameter".into())
        }
    }
}
impl Parameter for u64 {
    const TYPE: ScalarType = ScalarType::U64;
    fn scalar(self) -> Scalar {
        Scalar::U64(self)
    }
    fn read(value: Scalar) -> Result<Self, String> {
        if let Scalar::U64(value) = value {
            Ok(value)
        } else {
            Err("expected u64 parameter".into())
        }
    }
}

macro_rules! parameters {
    ($record:ident { $($field:ident: $kind:ty => $name:literal),* $(,)? }) => {
        #[derive(Clone, Debug, PartialEq, Eq)]
        pub struct $record { $(pub $field: $kind),* }
        impl $record {
            pub const SIGNATURE: &'static [(&'static str, ScalarType)] = &[$(($name, <$kind>::TYPE)),*];
            pub fn values(&self) -> Vec<Scalar> { vec![$(self.$field.scalar()),*] }
            fn read(values: &[Scalar]) -> Result<Self, String> {
                let mut values = values.iter().copied();
                let result = Self { $( $field: <$kind>::read(values.next().ok_or("missing parameter")?)? ),* };
                if values.next().is_some() { return Err("extra parameter".into()); }
                Ok(result)
            }
        }
    };
}

parameters! { Gemm {
    p_a: u64 => "pA",
    p_w: u64 => "pW",
    p_res: u64 => "pRes",
    p_aux: u64 => "pAux",
    p_out: u64 => "pOut",
    p_out16: u64 => "pOut16",
    rows: u32 => "rows",
    input_stride: u32 => "inputStride",
    input_column_base: u32 => "inputColumnBase",
    nmatrix: u32 => "Nmatrix",
    weight_column_offset: u32 => "weightColumnOffset",
    output_stride: u32 => "outputStride",
    output_column_offset: u32 => "outputColumnOffset",
    aux_half_offset: u32 => "auxHalfOffset",
    p_wait_rows: u64 => "pWaitRows",
    wait_expected: u32 => "waitExpected",
    wait_shift_y: u32 => "waitShiftY",
    p_signal: u64 => "pSignal",
    width: u32 => "width",
    p_wait_bands: u64 => "pWaitBands",
    wait_mul: u32 => "waitMul",
    wait_group_rows: u32 => "waitGroupRows",
    p_error: u64 => "pError",
} }

parameters! { GemmTall {
    p_a: u64 => "pA",
    p_w: u64 => "pW",
    p_res: u64 => "pRes",
    p_aux: u64 => "pAux",
    p_out: u64 => "pOut",
    p_out16: u64 => "pOut16",
    rows: u32 => "rows",
    input_stride: u32 => "inputStride",
    input_column_base: u32 => "inputColumnBase",
    nmatrix: u32 => "Nmatrix",
    weight_column_offset: u32 => "weightColumnOffset",
    output_stride: u32 => "outputStride",
    output_column_offset: u32 => "outputColumnOffset",
    aux_half_offset: u32 => "auxHalfOffset",
    split_stride: u32 => "splitStride",
} }

parameters! { GemmVit {
    p_a: u64 => "pA",
    p_w: u64 => "pW",
    p_res: u64 => "pRes",
    p_aux: u64 => "pAux",
    p_out: u64 => "pOut",
    p_out16: u64 => "pOut16",
    p_partial: u64 => "pPartial",
    p_count: u64 => "pCount",
    rows: u32 => "rows",
    input_stride: u32 => "inputStride",
    input_column_base: u32 => "inputColumnBase",
    nmatrix: u32 => "Nmatrix",
    weight_column_offset: u32 => "weightColumnOffset",
    output_stride: u32 => "outputStride",
    output_column_offset: u32 => "outputColumnOffset",
    aux_half_offset: u32 => "auxHalfOffset",
    p_wait: u64 => "pWait",
    wait_expected: u32 => "waitExpected",
    p_signal: u64 => "pSignal",
    p_error: u64 => "pError",
} }

parameters! { Block32 {
    p_state: u64 => "pState",
    p_low: u64 => "pLow",
    p_w1: u64 => "pW1",
    p_w2: u64 => "pW2",
    p_wqkv: u64 => "pWqkv",
    p_wproj: u64 => "pWproj",
    p_aux: u64 => "pAux",
    p_prior: u64 => "pPrior",
    p_out_e4: u64 => "pOutE4",
    p_out2: u64 => "pOut2",
    p_wf16: u64 => "pWf16",
    width: u32 => "width",
    height: u32 => "height",
    shift_x: u32 => "shiftX",
    shift_y: u32 => "shiftY",
    windows_x: u32 => "windowsX",
    window_count: u32 => "windowCount",
    aux_ffn_half: u32 => "auxFfnHalf",
    aux_attn_half: u32 => "auxAttnHalf",
    scale_word: u32 => "scaleWord",
    aux_input_half: u32 => "auxInputHalf",
    aux_adapter_half: u32 => "auxAdapterHalf",
    low_width: u32 => "lowWidth",
    p_wait: u64 => "pWait",
    wait_expected: u32 => "waitExpected",
    wait_shift_y: u32 => "waitShiftY",
    wait_scale: u32 => "waitScale",
    p_signal: u64 => "pSignal",
    p_error: u64 => "pError",
} }

parameters! { ExpertFfn {
    p_a: u64 => "pA",
    p_w1: u64 => "pW1",
    p_w2: u64 => "pW2",
    p_w3: u64 => "pW3",
    p_aux: u64 => "pAux",
    p_out: u64 => "pOut",
    rows: u32 => "rows",
    aux_half_offset: u32 => "auxHalfOffset",
    p_att: u64 => "pAtt",
    p_ffn_prev: u64 => "pFfnPrev",
    p_wproj: u64 => "pWproj",
    aux_attn_half: u32 => "auxAttnHalf",
    p_aux_prev: u64 => "pAuxPrev",
    p_state_out: u64 => "pStateOut",
    store_state: u32 => "storeState",
    p_wait_rows: u64 => "pWaitRows",
    wait_expected: u32 => "waitExpected",
    wait_shift_y: u32 => "waitShiftY",
    p_wait_bands: u64 => "pWaitBands",
    p_signal: u64 => "pSignal",
    width: u32 => "width",
    wait_mul: u32 => "waitMul",
    wait_group_rows: u32 => "waitGroupRows",
    p_error: u64 => "pError",
} }

parameters! { Qkv {
    p_state: u64 => "pState",
    p_wqkv: u64 => "pWqkv",
    p_prior: u64 => "pPrior",
    p_aux: u64 => "pAux",
    p_out: u64 => "pOut",
    width: u32 => "width",
    height: u32 => "height",
    shift_x: u32 => "shiftX",
    shift_y: u32 => "shiftY",
    windows_x: u32 => "windowsX",
    scale_word: u32 => "scaleWord",
    window_count: u32 => "windowCount",
    item_count: u32 => "itemCount",
    p_wait: u64 => "pWait",
    p_signal: u64 => "pSignal",
    wait_mul: u32 => "waitMul",
    wait_group_rows: u32 => "waitGroupRows",
    p_error: u64 => "pError",
} }

parameters! { Mlp {
    p_a: u64 => "pA",
    p_w1: u64 => "pW1",
    p_w2: u64 => "pW2",
    p_d: u64 => "pD",
    rows: u32 => "rows",
    input_stride: u32 => "inputStride",
    input_column_base: u32 => "inputColumnBase",
    output_stride: u32 => "outputStride",
    output_column_offset: u32 => "outputColumnOffset",
} }

parameters! { Reduce {
    p_partial: u64 => "pPartial",
    p_out: u64 => "pOut",
    p_out16: u64 => "pOut16",
    rows: u32 => "rows",
    n: u32 => "N",
    split_stride: u32 => "splitStride",
    output_stride: u32 => "outputStride",
    output_column_offset: u32 => "outputColumnOffset",
} }

parameters! { GlobalAttention {
    p_qkv: u64 => "pQkv",
    p_aux: u64 => "pAux",
    p_out: u64 => "pOut",
    tokens: u32 => "tokens",
    heads: u32 => "heads",
    scale_word_offset: u32 => "scaleWordOffset",
    p_wait: u64 => "pWait",
    wait_expected: u32 => "waitExpected",
    p_signal: u64 => "pSignal",
    p_error: u64 => "pError",
} }

parameters! { GlobalNormalize {
    p_qkv: u64 => "pQkv",
    p_aux: u64 => "pAux",
    p_out: u64 => "pOut",
    tokens: u32 => "tokens",
    padded: u32 => "padded",
    heads: u32 => "heads",
    scale_word_offset: u32 => "scaleWordOffset",
    p_wait: u64 => "pWait",
    wait_expected: u32 => "waitExpected",
    p_signal: u64 => "pSignal",
    p_error: u64 => "pError",
} }

parameters! { GlobalStream {
    p_norm: u64 => "pNorm",
    p_out: u64 => "pOut",
    tokens: u32 => "tokens",
    padded: u32 => "padded",
    heads: u32 => "heads",
    p_wait: u64 => "pWait",
    wait_expected: u32 => "waitExpected",
    p_signal: u64 => "pSignal",
    p_error: u64 => "pError",
} }

parameters! { Ops {
    in32: u64 => "in32",
    in16: u64 => "in16",
    in8: u64 => "in8",
    skip8: u64 => "skip8",
    aux: u64 => "aux",
    out8: u64 => "out8",
    out16: u64 => "out16",
    count: u32 => "count",
    channels: u32 => "channels",
    iw: u32 => "iw",
    ih: u32 => "ih",
    ow: u32 => "ow",
    oh: u32 => "oh",
    aux_a: u32 => "auxA",
    aux_b: u32 => "auxB",
    dual: u32 => "dual",
} }

parameters! { Noise {
    features: u64 => "features",
    width: u32 => "width",
    height: u32 => "height",
    seed: u32 => "seed",
    seed_buffer: u64 => "seed_buffer",
} }

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Arguments {
    Gemm(Gemm),
    GemmTall(GemmTall),
    GemmVit(GemmVit),
    Block32(Block32),
    ExpertFfn(ExpertFfn),
    Qkv(Qkv),
    Mlp(Mlp),
    Reduce(Reduce),
    GlobalAttention(GlobalAttention),
    GlobalNormalize(GlobalNormalize),
    GlobalStream(GlobalStream),
    Ops(Ops),
    Noise(Noise),
}

impl Arguments {
    pub fn values(&self) -> Vec<Scalar> {
        match self {
            Self::Gemm(args) => args.values(),
            Self::GemmTall(args) => args.values(),
            Self::GemmVit(args) => args.values(),
            Self::Block32(args) => args.values(),
            Self::ExpertFfn(args) => args.values(),
            Self::Qkv(args) => args.values(),
            Self::Mlp(args) => args.values(),
            Self::Reduce(args) => args.values(),
            Self::GlobalAttention(args) => args.values(),
            Self::GlobalNormalize(args) => args.values(),
            Self::GlobalStream(args) => args.values(),
            Self::Ops(args) => args.values(),
            Self::Noise(args) => args.values(),
        }
    }
    pub fn for_entry(entry: &str, values: &[Scalar]) -> Result<Self, String> {
        if entry.starts_with("gemm2_e4m3_") {
            return Gemm::read(values).map(Self::Gemm);
        }
        if entry.starts_with("gemmt_e4m3_") {
            return GemmTall::read(values).map(Self::GemmTall);
        }
        if entry.starts_with("gemmv_e4m3_") {
            return GemmVit::read(values).map(Self::GemmVit);
        }
        if entry.starts_with("block32_e4m3_") {
            return Block32::read(values).map(Self::Block32);
        }
        if entry.starts_with("ffn_e4m3_") {
            return ExpertFfn::read(values).map(Self::ExpertFfn);
        }
        if entry.starts_with("qkv_e4m3_") {
            return Qkv::read(values).map(Self::Qkv);
        }
        if entry.starts_with("mlp_e4m3_") {
            return Mlp::read(values).map(Self::Mlp);
        }
        if entry.starts_with("reduce_e4m3_") {
            return Reduce::read(values).map(Self::Reduce);
        }
        if entry.starts_with("global_attention_e4m3_") {
            return GlobalAttention::read(values).map(Self::GlobalAttention);
        }
        if entry.starts_with("global_normalize_e4m3") {
            return GlobalNormalize::read(values).map(Self::GlobalNormalize);
        }
        if entry.starts_with("global_attention_stream_e4m3") {
            return GlobalStream::read(values).map(Self::GlobalStream);
        }
        if entry.starts_with("ops_e4m3_") {
            return Ops::read(values).map(Self::Ops);
        }
        if entry.starts_with("nr_before_noise") {
            return Noise::read(values).map(Self::Noise);
        }
        Err(format!("unknown neural kernel {entry}"))
    }
    pub fn signature(&self) -> &'static [(&'static str, ScalarType)] {
        match self {
            Self::Gemm(_) => Gemm::SIGNATURE,
            Self::GemmTall(_) => GemmTall::SIGNATURE,
            Self::GemmVit(_) => GemmVit::SIGNATURE,
            Self::Block32(_) => Block32::SIGNATURE,
            Self::ExpertFfn(_) => ExpertFfn::SIGNATURE,
            Self::Qkv(_) => Qkv::SIGNATURE,
            Self::Mlp(_) => Mlp::SIGNATURE,
            Self::Reduce(_) => Reduce::SIGNATURE,
            Self::GlobalAttention(_) => GlobalAttention::SIGNATURE,
            Self::GlobalNormalize(_) => GlobalNormalize::SIGNATURE,
            Self::GlobalStream(_) => GlobalStream::SIGNATURE,
            Self::Ops(_) => Ops::SIGNATURE,
            Self::Noise(_) => Noise::SIGNATURE,
        }
    }
    pub fn packed(&self) -> Vec<u8> {
        pack(&self.values())
    }
}

/// CUDA parameters have natural scalar alignment. Pad with zero for deterministic
/// comparisons; no Rust struct padding or object representation is read.
pub fn pack(values: &[Scalar]) -> Vec<u8> {
    let mut bytes = Vec::new();
    for value in values {
        match value {
            Scalar::U32(value) => {
                bytes.resize(bytes.len().next_multiple_of(4), 0);
                bytes.extend_from_slice(bytemuck::bytes_of(value));
            }
            Scalar::U64(value) => {
                bytes.resize(bytes.len().next_multiple_of(8), 0);
                bytes.extend_from_slice(bytemuck::bytes_of(value));
            }
        }
    }
    bytes
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Launch {
    pub entry: String,
    pub arguments: Arguments,
    pub grid: [u32; 3],
    pub block: [u32; 3],
    pub shared_bytes: u32,
}

fn variant_number(entry: &str, prefix: &str) -> Result<u32, String> {
    entry.split('_').find_map(|part| part.strip_prefix(prefix)?.parse().ok()).ok_or_else(|| format!("{entry} has no {prefix} variant number"))
}

fn metadata(source: &str, prefix: &str) -> u32 {
    source.lines().find_map(|line| line.strip_prefix(prefix)?.trim().parse().ok()).unwrap_or(0)
}

impl Launch {
    /// Same launch shapes as kernels.cpp. Addresses and compact aux offsets are
    /// inputs; graph/arena construction supplies them in the next port step.
    pub fn new(entry: &str, arguments: Arguments, sm_count: u32) -> Result<Self, String> {
        let source =
            super::kernels::SOURCES.iter().find(|(name, _)| *name == entry).map(|(_, source)| *source).ok_or_else(|| format!("missing kernel {entry}"))?;
        let mut shared = 0;
        let (grid, threads) = match &arguments {
            Arguments::Gemm(a) => ([a.nmatrix.div_ceil(64), a.rows.div_ceil(64), 1], metadata(source, "// threads ").max(128)),
            Arguments::GemmTall(a) => {
                let k = variant_number(entry, "K")?;
                let splits = variant_number(entry, "s")?;
                let flags = variant_number(entry, "f")?;
                let f16 = splits > 1 || flags & 8 != 0;
                let e4 = splits == 1 && flags & 4 != 0;
                shared = ((k / 32 / splits).min(3) * 8192).max(if f16 { 192 * 128 } else { 0 }) + if e4 && f16 { 192 * 64 } else { 0 };
                ([a.nmatrix / 64, a.rows.div_ceil(192), splits], 384)
            }
            Arguments::GemmVit(a) => {
                let bm = if entry.ends_with("_m96") { 96 } else { 192 };
                shared = metadata(source, "// dynamic_shared ");
                ([a.nmatrix / 128, a.rows.div_ceil(bm), variant_number(entry, "s")?], 32 * (bm / 24))
            }
            Arguments::Block32(a) => {
                let wx = (a.width + a.shift_x).div_ceil(8);
                let windows = wx * (a.height + a.shift_y).div_ceil(8);
                if a.windows_x != wx || a.window_count != windows {
                    return Err("block32 window geometry differs".into());
                }
                ([windows.min(8 * sm_count), 1, 1], 128)
            }
            Arguments::ExpertFfn(a) => {
                let channels = variant_number(entry, "C")?;
                let row_tiles = variant_number(entry, "R")?;
                let experts = channels / 32;
                shared = 2 * (experts * 4096 + 2048) + 16 * row_tiles * (channels + 16);
                ([a.rows.div_ceil(16 * row_tiles), 1, 1], 32 * experts * row_tiles)
            }
            Arguments::Qkv(a) => {
                let heads = variant_number(entry, "K")? / 32;
                let wx = (a.width + a.shift_x).div_ceil(8);
                let windows = wx * (a.height + a.shift_y).div_ceil(8);
                if a.windows_x != wx || a.window_count != windows || a.item_count != windows * heads {
                    return Err("QKV window geometry differs".into());
                }
                ([a.item_count.min(12 * sm_count), 1, 1], 128)
            }
            Arguments::Mlp(a) => {
                let batches = if entry == "mlp_e4m3_K64_H256_N64" { 1 } else { a.input_stride / 32 };
                ([batches, a.rows.div_ceil(64), 1], 128)
            }
            Arguments::Reduce(a) => ([(a.rows * a.n / 8).div_ceil(256), 1, 1], 256),
            Arguments::GlobalAttention(a) => {
                shared = metadata(source, "// dynamic_shared ");
                ([a.heads, variant_number(entry, "p")? / 64, 1], 128)
            }
            Arguments::GlobalNormalize(a) => ([a.padded / 64, a.heads, 1], 64),
            Arguments::GlobalStream(a) => ([a.heads, a.padded / 64, 1], 128),
            Arguments::Ops(a) => {
                let groups = a.count.div_ceil(256);
                ([groups.min(65535), groups.div_ceil(65535), 1], 256)
            }
            Arguments::Noise(a) => ([(a.width * a.height).div_ceil(256), 1, 1], 256),
        };
        if grid.contains(&0) || threads == 0 {
            return Err(format!("empty kernel grid {entry}"));
        }
        Ok(Self { entry: entry.to_owned(), arguments, grid, block: [threads, 1, 1], shared_bytes: shared })
    }
}

/// The emitted PTX is the independent source of parameter names and scalar types
/// for comparison capture. This reads only our emitter's entry declaration.
pub fn ptx_signature(source: &str) -> Result<Vec<(&str, ScalarType)>, String> {
    let entry = source.split_once(".visible .entry ").ok_or("missing PTX entry")?.1;
    let params = entry.split_once('(').ok_or("missing PTX parameters")?.1.split_once(')').ok_or("unterminated PTX parameters")?.0;
    params
        .split(',')
        .map(|param| {
            let mut words = param.split_whitespace();
            if words.next() != Some(".param") {
                return Err("invalid parameter declaration".into());
            }
            let kind = match words.next() {
                Some(".u32") => ScalarType::U32,
                Some(".u64") => ScalarType::U64,
                _ => return Err("unsupported PTX scalar".into()),
            };
            let name = words.next().ok_or("missing PTX parameter name")?;
            if words.next().is_some() {
                return Err("extra parameter declaration".into());
            }
            Ok((name, kind))
        })
        .collect()
}

/// The shipped, single-batch E4 GEMM call (GemmFp8Args without dormant chaining
/// and broadcast routes). Aux offsets are bytes in the compacted raw tensor.
#[derive(Clone, Debug)]
pub struct GemmCall {
    pub input: u64,
    pub input_stride: u32,
    pub input_column_base: u32,
    pub weights: u64,
    pub weight_columns: u32,
    pub weight_column_offset: u32,
    pub output: u64,
    pub output_stride: u32,
    pub output_column_offset: u32,
    pub dual_output: Option<u64>,
    pub residual: Option<u64>,
    pub aux: Option<(u64, u32)>,
    pub quantize: bool,
    pub silu: bool,
    pub rows: u32,
    pub k: u32,
    pub n: u32,
    pub partition: u32,
    pub partial: u64,
    pub counter: u64,
    pub error: u64,
}
impl GemmCall {
    /// Select the same generated route, flags, fallback addresses and split
    /// reduction schedule as Kernels::gemmFp8. Allocation belongs to the graph.
    pub fn launches(&self, sm_count: u32) -> Result<Vec<Launch>, String> {
        self.launches_with_limit(sm_count, u32::MAX)
    }
    /// Reference GEMM tile choice bounded by the imported-kernel shared memory limit.
    pub fn launches_with_limit(&self, sm_count: u32, max_shared_bytes: u32) -> Result<Vec<Launch>, String> {
        let a = self;
        if a.k == 0
            || !a.k.is_multiple_of(32)
            || a.n == 0
            || a.rows == 0
            || !a.input_stride.is_multiple_of(16)
            || !a.input_column_base.is_multiple_of(16)
            || a.input_column_base + a.k > a.input_stride
            || a.output_column_offset + a.n > a.output_stride
            || a.weight_column_offset + a.n > a.weight_columns
            || (a.partition != 0 && (!a.partition.is_multiple_of(32) || !a.k.is_multiple_of(a.partition)))
        {
            return Err("invalid shipped GEMM shape".into());
        }
        let available = |entry: &str| super::kernels::SOURCES.iter().any(|(name, _)| *name == entry);
        let out_flags = if a.silu { 2 } else { 0 } | if a.quantize || a.dual_output.is_some() { 4 } else { 0 } | if a.quantize { 0 } else { 8 };
        let flags = out_flags | u32::from(a.residual.is_some());
        let residual = a.residual.unwrap_or(a.input);
        let (aux, aux_offset) = a.aux.unwrap_or((a.input, 0));
        let out = if a.quantize { a.output } else { a.dual_output.unwrap_or(a.input) };
        let out16 = if a.quantize { a.input } else { a.output };
        let splits = if a.partition != 0 && a.k > a.partition { a.k / a.partition } else { 1 };
        if a.n.is_multiple_of(128) && a.k / 32 >= 3 {
            let mut bm = if a.rows <= 192 { 192 } else { 96 };
            let mut entry = format!("gemmv_e4m3_K{}_f{flags}_s{splits}{}", a.k, if bm == 192 { "" } else { "_m96" });
            if bm == 192
                && super::kernels::SOURCES
                    .iter()
                    .find(|(name, _)| *name == entry)
                    .is_some_and(|(_, source)| metadata(source, "// dynamic_shared ") > max_shared_bytes)
            {
                bm = 96;
                entry.push_str("_m96");
            }
            if available(&entry) && a.rows.div_ceil(bm) <= 65535 {
                let arguments = Arguments::GemmVit(GemmVit {
                    p_a: a.input,
                    p_w: a.weights,
                    p_res: residual,
                    p_aux: aux,
                    p_out: out,
                    p_out16: out16,
                    p_partial: if splits > 1 { a.partial } else { a.input },
                    p_count: if splits > 1 { a.counter } else { a.input },
                    rows: a.rows,
                    input_stride: a.input_stride,
                    input_column_base: a.input_column_base,
                    nmatrix: a.weight_columns,
                    weight_column_offset: a.weight_column_offset,
                    output_stride: a.output_stride,
                    output_column_offset: a.output_column_offset,
                    aux_half_offset: aux_offset / 2,
                    p_wait: 0,
                    wait_expected: 0,
                    p_signal: 0,
                    p_error: a.error,
                });
                return Ok(vec![Launch::new(&entry, arguments, sm_count)?]);
            }
        }
        if a.partition != 0 && a.n.is_multiple_of(64) && a.rows.div_ceil(192) <= 65535 {
            let split_stride = a.rows.next_multiple_of(64) * a.n;
            let splits = if u64::from(splits) * u64::from(split_stride) * 2 <= 16 << 20 { splits } else { 1 };
            let tall_flags = u32::from(a.residual.is_some()) | if splits == 1 { out_flags } else { 0 };
            let entry = format!("gemmt_e4m3_K{}_f{tall_flags}_p{}_s{splits}", a.k, a.partition / 32);
            if available(&entry) {
                let arguments = Arguments::GemmTall(GemmTall {
                    p_a: a.input,
                    p_w: a.weights,
                    p_res: residual,
                    p_aux: aux,
                    p_out: out,
                    p_out16: if splits > 1 { a.partial } else { out16 },
                    rows: a.rows,
                    input_stride: a.input_stride,
                    input_column_base: a.input_column_base,
                    nmatrix: a.weight_columns,
                    weight_column_offset: a.weight_column_offset,
                    output_stride: if splits > 1 { a.n } else { a.output_stride },
                    output_column_offset: if splits > 1 { 0 } else { a.output_column_offset },
                    aux_half_offset: aux_offset / 2,
                    split_stride,
                });
                let mut launches = vec![Launch::new(&entry, arguments, sm_count)?];
                if splits > 1 {
                    let entry = format!("reduce_e4m3_s{splits}_f{out_flags}");
                    let arguments = Arguments::Reduce(Reduce {
                        p_partial: a.partial,
                        p_out: out,
                        p_out16: out16,
                        rows: a.rows,
                        n: a.n,
                        split_stride,
                        output_stride: a.output_stride,
                        output_column_offset: a.output_column_offset,
                    });
                    launches.push(Launch::new(&entry, arguments, sm_count)?);
                }
                return Ok(launches);
            }
        }
        let narrow = a.n == 32 && a.k == 64 && !a.quantize && a.dual_output.is_none() && a.residual.is_none() && !a.silu;
        if a.partition == 0 && (a.n.is_multiple_of(64) || narrow) && a.rows.div_ceil(64) <= 65535 {
            let entry = format!("gemm2_e4m3_K{}_f{flags}{}", a.k, if narrow { "_n32" } else { "" });
            let arguments = Arguments::Gemm(Gemm {
                p_a: a.input,
                p_w: a.weights,
                p_res: residual,
                p_aux: aux,
                p_out: out,
                p_out16: out16,
                rows: a.rows,
                input_stride: a.input_stride,
                input_column_base: a.input_column_base,
                nmatrix: a.weight_columns,
                weight_column_offset: a.weight_column_offset,
                output_stride: a.output_stride,
                output_column_offset: a.output_column_offset,
                aux_half_offset: aux_offset / 2,
                p_wait_rows: 0,
                wait_expected: 0,
                wait_shift_y: 0,
                p_signal: 0,
                width: 0,
                p_wait_bands: 0,
                wait_mul: 1,
                wait_group_rows: 64,
                p_error: a.error,
            });
            return Ok(vec![Launch::new(&entry, arguments, sm_count)?]);
        }
        Err(format!("no shipped GEMM route {}x{} -> {}", a.rows, a.k, a.n))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn typed_parameter_records_match_every_shipped_generator_signature() {
        for (entry, source) in super::super::kernels::SOURCES {
            let signature = ptx_signature(source).unwrap();
            let values: Vec<_> = signature
                .iter()
                .enumerate()
                .map(|(i, (_, kind))| match kind {
                    ScalarType::U32 => Scalar::U32(0xf000_0000 | i as u32),
                    ScalarType::U64 => Scalar::U64(0x8877_6655_0000_0000 | i as u64),
                })
                .collect();
            let args = Arguments::for_entry(entry, &values).unwrap();
            assert_eq!(args.signature(), signature, "{entry}");
            assert_eq!(args.values(), values, "{entry}");
            assert!(!args.packed().is_empty());
            assert!(Arguments::for_entry(entry, &values[..values.len() - 1]).is_err());
            let mut wrong = values.clone();
            wrong[0] = Scalar::U32(3);
            assert!(Arguments::for_entry(entry, &wrong).is_err());
        }
    }
}
