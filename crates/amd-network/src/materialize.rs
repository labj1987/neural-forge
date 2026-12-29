//! Weight prefix of Linux nr_graph.cpp, Copyright (c) 2026 mochizuki0323 (MIT).
//! The pinned RDNA 4 configuration is weight_layout=3, math_profile=3, FP32
//! bias/residual storage. No Vulkan calls or model weights live in this module.
use crate::{blob::Blob, geometry::Shape, pack::Pack, plan::Plan, push, weights, Model};
use half::f16;

/// Exact upstream activation table, independent of the user's model weights.
pub const ACTIVATION_LUT: &[u8; 4096] = include_bytes!("../tables/activation-lut.bin");
// Keep the original exact binary fraction visible beside its source formula.
#[allow(clippy::excessive_precision)]
const EXP_BIAS: f32 = 1.30078125;

/// All offsets retain their shader units: matrix offsets are bytes, scalar
/// offsets are f32 indices, and lift/gain/output offsets are f16 indices.
#[derive(Clone, Debug)]
pub struct Swin {
    pub body: push::Swin,
    pub resample: Option<u32>,
    pub gain: Option<u32>,
    pub lift: Option<u32>,
    pub output: Option<u32>,
    /// Certified clamp-free head mask, used by persistent records/nohi kernels.
    pub nohi: u32,
}
#[derive(Clone, Debug)]
pub enum Layer {
    Swin(Swin),
    Gemm(push::Gemm),
    Ffwd(push::Ffwd),
    Attention(push::Attention),
    VitAttention(push::VitAttention),
}

/// Immutable, extent-independent prefix. Extent-dependent persistent/tile
/// records append after `blob.len()`; the noise field has its own buffer.
pub struct Weights {
    pub blob: Blob,
    /// Same order as Plan::steps; only weight fields have been filled in pushes.
    pub layers: Vec<Layer>,
}
impl Weights {
    /// Materialize every layer, including both fitted forms, from a pack made
    /// by preparation::prepare_dll. `limit` bounds logical arena bytes, not
    /// total host RAM. Source pack ownership stays with the caller.
    pub fn new(plan: &Plan, model: Model, pack: &Pack<'_>, limit: u64) -> Result<Self, String> {
        let markers = crate::pipelines::BuildPlan::new(model)?.markers;
        // Preserve the original full-optimized empty marker's extra 4096-byte
        // slabs too: offsets/prefix hashes must match the ORIGINAL host.
        let fixed = markers.contains_key("fixed-attention.txt");
        let const_heads = markers.contains_key("const-heads.txt");
        let mut a = Arena { blob: Blob::new(limit.min(u64::from(u32::MAX)), false), pack };
        let lut = a.put(ACTIVATION_LUT, 256)?;
        let mut layers = Vec::with_capacity(plan.steps.len());
        for s in &plan.steps {
            use crate::geometry::Family::*;
            let sh = Shape::of(s)?;
            let pre = s.kind == "CCTinlayoutFusedPreBlockSwin1H";
            let post = s.kind == "CCTinlayoutFusedPostBlockSwin1H";
            let folder = if pre {
                "unpacked-preblock"
            } else if post {
                "unpacked-postblock"
            } else {
                "unpacked"
            };
            let base = format!("{folder}/block{}.layer{}.layer", s.block, s.layer);
            let record = format!("inventory/weights/block{}.layer{}.layer.bin", s.block, s.layer);
            let layer = match sh.family {
                Swin | Down | Up => {
                    let c = if pre || post { 32 } else { sh.n as usize / if sh.family == Down { 2 } else { 1 } };
                    let heads = if pre || post { 1 } else { usize::try_from(s.heads).map_err(|_| "negative AMD heads")? };
                    if heads == 0 || !(4 * c).is_multiple_of(heads) {
                        return Err("invalid AMD Swin head count".into());
                    }
                    let kc = if heads > 1 { c } else { 4 * c };
                    let mut p = push::Swin {
                        e_off: a.matrix(&format!("{base}.mlp_expand.bin"), 4 * c, c, true, true)?,
                        ct_off: a.matrix(&format!("{base}.mlp_contract.bin"), c, kc, true, true)?,
                        qkv_off: a.matrix(&format!("{base}.qkv.bin"), 3 * c, c, true, true)?,
                        op_off: a.matrix(&format!("{base}.attn_out_proj.bin"), c, c, true, true)?,
                        mid_off: if heads > 1 { a.matrix(&format!("{base}.mlp_mid.bin"), c, 4 * c / heads, true, true)? } else { 0 },
                        ..Default::default()
                    };
                    let mut bias = bias(a.get(&format!("{base}.attn_pos_bias.bin"))?, heads)?;
                    for v in &mut bias {
                        *v = v.mul_add(0.044921875, EXP_BIAS);
                    }
                    let mut bytes = floats(&bias);
                    if fixed && heads == 1 && c == 32 {
                        bytes.extend(bias.iter().map(|&v| fp8(half_round(v))));
                    }
                    p.b_off = a.put(&bytes, 16)? / 4;
                    let r = halves(a.get(&format!("{base}.residual_scale.bin"))?);
                    let ars = halves(a.get(&format!("{base}.attn_residual_scale.bin"))?);
                    let padded = r.len() >= 8 && r[..8].iter().all(|&v| v == 0.0);
                    let rb = if padded { 8 } else { 0 };
                    let rs = r.get(rb..rb + c).ok_or_else(|| format!("AMD residual scale missing or truncated: {base}"))?;
                    let ars = ars.get(..c).ok_or_else(|| format!("AMD attention residual scale missing or truncated: {base}"))?;
                    let scales = float_values(a.get(&format!("{base}.scalars_b.bin"))?);
                    p.rs_off = a.f32(rs)?;
                    p.ars_off = a.f32(ars)?;
                    p.s_off = a.f32(&scales)?;
                    // These unused diagonals still affect all later offsets.
                    a.f16(&diagonal(rs))?;
                    p.rsd_off = lut;
                    p.ard_off = a.f16(&diagonal(ars))?;
                    let mut nohi = 0;
                    if scales.len() >= heads {
                        for h in 0..heads.min(32) {
                            let sa = 0.044921875f64 * (1.2 * f64::from(scales[h]).abs() + 0.05);
                            if bias[h * 4096..(h + 1) * 4096].iter().all(|&v| f64::from(v) + sa <= 1.5693359375) {
                                nohi |= 1 << h;
                            }
                        }
                    }
                    let mut w = self::Swin { body: p, resample: None, gain: None, lift: None, output: None, nohi };
                    if pre {
                        // Original imgin allocation survives even when fused.
                        let input = a.get(&format!("{base}.input_lift.bin"))?;
                        a.put(input, 16)?;
                        w.lift = Some(a.put(&weights::input_lift(input)?, 16)? / 2);
                    } else if post {
                        a.f16(&[0.; 32])?; // original provisional post-skip
                        let mut gains = halves(a.get(&format!("{base}.skip_gain.bin"))?);
                        gains.extend(halves(a.get(&format!("{base}.main_gain.bin"))?));
                        if gains.len() != 64 {
                            return Err("AMD post-block gains must contain 64 values; prepare the model again".into());
                        }
                        w.gain = Some(a.f16(&gains)?);
                        w.output = Some(a.put(a.get(&format!("{base}.out_project.bin"))?, 16)? / 2);
                    } else if sh.family == Down {
                        // Learned DS matrix stays tile-blocked in fused bodies.
                        w.resample = Some(a.matrix(&format!("{base}.resample.bin"), 2 * c, c, false, false)?);
                    } else if sh.family == Up {
                        w.resample = Some(a.matrix(&format!("{base}.resample.bin"), c, 2 * c, false, false)?);
                        let mut gains = halves(a.get(&format!("{base}.upsample_gain.bin"))?);
                        if gains.len() < c {
                            let need = c - gains.len();
                            if r.len() >= need {
                                let mut full = r[r.len() - need..].to_vec();
                                full.extend(gains);
                                gains = full;
                            }
                        }
                        gains.resize(c, 0.);
                        w.gain = Some(a.f16(&gains)?);
                    }
                    Layer::Swin(w)
                }
                Ffwd => {
                    let [ab, q0b, q2b] = weights::ffwd(a.get(&record)?)?;
                    let grouped = |src: &[u8], n, k| -> Result<Vec<u8>, String> {
                        let mut out = Vec::with_capacity(src.len());
                        for group in src.chunks_exact(n * k) {
                            out.extend(weights::tile_blocked(group, n, k)?);
                        }
                        // Packing all groups together is the original layout 2+.
                        weights::n_pair(&out, 8 * n, k)
                    };
                    Layer::Ffwd(push::Ffwd {
                        a_off: a.put(&grouped(&ab, 64, 512)?, 256)?,
                        q0_off: a.put(&grouped(&q0b, 256, 64)?, 256)?,
                        q2_off: a.put(&grouped(&q2b, 64, 256)?, 256)?,
                        ..Default::default()
                    })
                }
                Attention => {
                    let base = format!("unpacked-splitswin/block{}.layer{}.layer", s.block, s.layer);
                    let w_off = a.matrix(&format!("{base}.qkv.bin"), 1536, 512, false, true)?;
                    let bias = bias(a.get(&format!("{base}.attn_pos_bias.bin"))?, 16)?;
                    let b_off = a.f32(&bias)?;
                    let tail = float_values(a.get(&format!("{base}.tail.bin"))?);
                    let mut scales = [1.; 16];
                    for (out, value) in scales.iter_mut().zip(tail) {
                        *out = value;
                    }
                    if const_heads {
                        for h in 0..16 {
                            let l = 1.2 * f64::from(scales[h]).abs() + 0.05;
                            if bias[h * 4096..(h + 1) * 4096].iter().all(|&v| f64::from(v) + l <= -6.25) {
                                scales[h] = f32::from_bits(0x7fc00001);
                            }
                        }
                    }
                    Layer::Attention(push::Attention { w_off, b_off, s_off: a.f32(&scales)?, ..Default::default() })
                }
                VitAttention => {
                    let record = format!("inventory/weights/block{}.layer{}.layer.bin", s.block, s.layer - 1);
                    let scales = a.get(&record)?.get(..128).ok_or("AMD ViT QKV scales are truncated")?;
                    Layer::VitAttention(push::VitAttention { s_off: a.put(scales, 16)? / 4, ..Default::default() })
                }
                Gemm | Decoder => {
                    let vit = s.kind.starts_with("CCVit1D");
                    let folder = if vit { "unpacked-vit" } else { "unpacked-splitswin" };
                    let base = format!("{folder}/block{}.layer{}.layer", s.block, s.layer);
                    let n = sh.n as usize;
                    let k = sh.k as usize;
                    let mut w = if s.kind == "CCVit1DQKV" {
                        weights::vit_qkv(a.get(&record)?)?
                    } else {
                        let raw = a.get(&format!("{base}.weight.bin"))?;
                        if raw.is_empty() {
                            let mut w = Vec::new();
                            for part in ["q", "k", "v"] {
                                w.extend_from_slice(a.get(&format!("{base}.{part}.bin"))?);
                            }
                            w
                        } else {
                            raw.to_vec()
                        }
                    };
                    w = weights::tile_blocked(&w, n, k)?;
                    // FinalHead (gemmnores) and ProjPool (gemmpool) remain plain.
                    if vit || sh.family == Decoder || !matches!(s.kind.as_str(), "CCSplitSwin16HFinalHead" | "CCSplitSwin16HProjPool") {
                        w = weights::n_pair(&w, n, k)?;
                    }
                    let mut p = push::Gemm { w_off: a.put(&w, 256)?, ..Default::default() };
                    if sh.residual {
                        let gains = halves(a.get(&format!("{base}.skip_weight.bin"))?);
                        let gains = gains.get(..n).ok_or_else(|| format!("AMD skip weights missing or truncated: {base}"))?;
                        p.g_off = a.f16(gains)?;
                        p.gd_off = a.f16(&diagonal(gains))?;
                    }
                    if s.kind == "CCVit1DQKV" {
                        // Fused normalization uses scales independently of the
                        // attention's own copy, placed at the following step.
                        let scales = a.get(&record)?.get(..128).ok_or("AMD QKV scales missing")?;
                        p.r_off = a.put(scales, 16)? / 4;
                    }
                    Layer::Gemm(p)
                }
            };
            layers.push(layer);
        }
        Ok(Self { blob: a.blob, layers })
    }
}

struct Arena<'a, 'b> {
    blob: Blob,
    pack: &'a Pack<'b>,
}
impl<'b> Arena<'_, 'b> {
    fn get(&self, name: &str) -> Result<&'b [u8], String> {
        self.pack.get(name).ok_or_else(|| format!("AMD model entry missing: {name}; prepare your nvngx_dlssnr.dll 310.9.16 again"))
    }
    fn put(&mut self, data: &[u8], alignment: u64) -> Result<u32, String> {
        self.blob.append(data, alignment)?.try_into().map_err(|_| "AMD weight offset exceeds u32".into())
    }
    fn f32(&mut self, v: &[f32]) -> Result<u32, String> {
        Ok(self.put(&floats(v), 16)? / 4)
    }
    fn f16(&mut self, v: &[f32]) -> Result<u32, String> {
        let bytes: Vec<_> = v.iter().flat_map(|&v| half_bits(v).to_le_bytes()).collect();
        Ok(self.put(&bytes, 16)? / 2)
    }
    fn matrix(&mut self, name: &str, n: usize, k: usize, requantize: bool, pair: bool) -> Result<u32, String> {
        let mut tiled = weights::tile_blocked(self.get(name)?, n, k)?;
        if requantize {
            weights::requantize(&mut tiled);
        }
        if pair {
            tiled = weights::n_pair(&tiled, n, k)?;
        }
        self.put(&tiled, 256)
    }
}
fn floats(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|v| v.to_le_bytes()).collect()
}
fn float_values(v: &[u8]) -> Vec<f32> {
    v.as_chunks::<4>().0.iter().map(|&b| f32::from_le_bytes(b)).collect()
}
fn halves(v: &[u8]) -> Vec<f32> {
    v.as_chunks::<2>()
        .0
        .iter()
        .map(|&b| {
            let f = f16::from_bits(u16::from_le_bytes(b)).to_f32();
            // tin::f16_to_f answers the same positive NaN for either half sign.
            if f.is_nan() {
                f32::NAN
            } else {
                f
            }
        })
        .collect()
}
fn half_bits(v: f32) -> u16 {
    // half's established RNE conversion; tin canonicalizes NaN mantissas.
    if v.is_nan() {
        ((v.to_bits() >> 16) as u16 & 0x8000) | 0x7e00
    } else {
        f16::from_f32(v).to_bits()
    }
}
fn half_round(v: f32) -> f32 {
    f16::from_bits(half_bits(v)).to_f32()
}
fn diagonal(v: &[f32]) -> Vec<f32> {
    let mut out = vec![0.; v.len() / 16 * 256];
    for (n, &value) in v.iter().enumerate() {
        out[n / 16 * 256 + n % 16 * 16 + n % 16] = value;
    }
    out
}
fn bias(v: &[u8], heads: usize) -> Result<Vec<f32>, String> {
    Ok(halves(&weights::bias_order(v, heads)?))
}
/// tin::f_to_e4m3's exact finite-table RNE search, including its later-even
/// signed-zero tie. Used only for the 4096-value fixed-attention slab.
fn fp8(x: f32) -> u8 {
    if x.is_nan() {
        return 0x7f;
    }
    if x > 448. {
        return 0x7e;
    }
    if x < -448. {
        return 0xfe;
    }
    let (mut best, mut distance) = (0, f32::INFINITY);
    for i in 0u16..256 {
        if i == 0x7f || i == 0xff {
            continue;
        }
        let (e, m) = ((i >> 3) & 15, i & 7);
        let magnitude = if e == 0 { f32::from(m) * 0.001953125 } else { (1. + f32::from(m) / 8.) * 2f32.powi(i32::from(e) - 7) };
        let value = if i & 128 != 0 { -magnitude } else { magnitude };
        let d = (value - x).abs();
        if d < distance || (d == distance && i & 1 == 0) {
            (best, distance) = (i as u8, d);
        }
    }
    best
}
