//! PTX translation of the reference ops.comp, using Neural Forge's emitter/converters.
//! One lane per scalar. No FP8 software conversion or SPIR-V fallback.
use neural_forge_ptx::{ptxgen::Ptx, swin};

fn half(p: &Ptx, addr: &str) -> String {
    let h = p.reg("b16");
    p.emit(format!("ld.global.b16 {h}, [{addr}];"));
    h
}
fn f32half(p: &Ptx, h: &str) -> String {
    let f = p.reg("f32");
    p.emit(format!("cvt.f32.f16 {f}, {h};"));
    f
}
fn round_half(p: &Ptx, f: &str) -> String {
    let h = p.reg("b16");
    p.emit(format!("cvt.rn.f16.f32 {h}, {f};"));
    h
}
fn decode(p: &Ptx, base: &str, idx: &str) -> String {
    let code = p.reg("b32");
    let addr = p.mad_wide(idx, 1, base);
    p.emit(format!("ld.global.u8 {code}, [{addr}];"));
    let nan = p.setp("eq.u32", p.and32(&code, 127), 127);
    let clean = p.selp32(nan, 0, code);
    let pair = p.reg("b16");
    p.emit(format!("cvt.u16.u32 {pair}, {clean};"));
    let halves = swin::e4x2_to_f16x2(p, pair);
    let lo = p.reg("b16");
    let hi = p.reg("b16");
    p.emit(format!("mov.b32 {{{lo}, {hi}}}, {halves};"));
    f32half(p, &lo)
}
fn publish(p: &Ptx, h: &str, out: &str, index: &str) {
    // common.glsl: NaN -> +0 BEFORE the hardware conversion, signed zero preserved.
    let v = f32half(p, h);
    let nan = p.setp("nan.f32", &v, &v);
    let clean = p.reg("b16");
    p.emit(format!("selp.b16 {clean}, 0, {h}, {nan};"));
    let pair = p.reg("b32");
    p.emit(format!("mov.b32 {pair}, {{{clean}, {clean}}};"));
    let codes = swin::cvt_e4x2(p, pair);
    let word = p.reg("b32");
    p.emit(format!("cvt.u32.u16 {word}, {codes};"));
    let addr = p.mad_wide(index, 1, out);
    p.emit(format!("st.global.u8 [{addr}], {word};"));
}

pub fn generate(mode: u32) -> (String, String) {
    assert!(matches!(mode, 2 | 4));
    let name = format!("ops_e4m3_m{mode}");
    let p = Ptx::new();
    let mut params = Vec::new();
    for n in ["in32", "in16", "in8", "skip8", "aux", "out8", "out16"] {
        params.push(("u64", n));
    }
    for n in ["count", "channels", "iw", "ih", "ow", "oh", "auxA", "auxB", "dual"] {
        params.push(("u32", n));
    }
    p.entry(&name, &params, 0, Some(256), None, false);
    let ptrs: Vec<_> = params[..7].iter().map(|(_, n)| p.load_param_u64(n)).collect();
    let v: Vec<_> = params[7..].iter().map(|(_, n)| p.load_param_u32(n)).collect();
    let idx = p.mad32(p.mad32(p.special("ctaid.y"), 65535, p.special("ctaid.x")), 256, p.special("tid.x"));
    let end = p.setp("ge.u32", &idx, &v[0]);
    p.emit(format!("@{end} ret;"));
    {
        let channel = p.op32("rem.u32", &idx, &v[1]);
        let pixel = p.op32("div.u32", &idx, &v[1]);
        let h = if mode == 2 {
            let sx = p.mul32(p.op32("rem.u32", &pixel, &v[4]), 2);
            let sy = p.mul32(p.op32("div.u32", &pixel, &v[4]), 2);
            let badx = p.setp("ge.u32", p.add32(&sx, 1), &v[2]);
            let bady = p.setp("ge.u32", p.add32(&sy, 1), &v[3]);
            let bad = p.reg("pred");
            p.emit(format!("or.pred {bad}, {badx}, {bady};"));
            let result = p.reg("b16");
            p.emit(format!("mov.b16 {result}, 0;"));
            let done = p.label("pool_done");
            p.emit(format!("@{bad} bra {done};"));
            let top = p.mad32(p.mad32(&sy, &v[2], &sx), &v[1], &channel);
            let bottom = p.add32(&top, p.mul32(&v[2], &v[1]));
            let a = half(&p, &p.mad_wide(&top, 2, &ptrs[1]));
            let b = half(&p, &p.mad_wide(p.add32(&top, &v[1]), 2, &ptrs[1]));
            let c = half(&p, &p.mad_wide(&bottom, 2, &ptrs[1]));
            let d = half(&p, &p.mad_wide(p.add32(&bottom, &v[1]), 2, &ptrs[1]));
            let t = p.reg("b16");
            let u = p.reg("b16");
            let sum = p.reg("b16");
            p.emit(format!("add.rn.f16 {t}, {a}, {b};"));
            p.emit(format!("add.rn.f16 {u}, {c}, {d};"));
            p.emit(format!("add.rn.f16 {sum}, {t}, {u};"));
            let quarter = p.reg("b16");
            p.emit(format!("mov.b16 {quarter}, 0x3400;"));
            p.emit(format!("mul.rn.f16 {result}, {sum}, {quarter};"));
            p.emit(format!("{done}:"));
            result
        } else {
            let x = p.shr32(p.op32("rem.u32", &pixel, &v[4]), 1);
            let y = p.shr32(p.op32("div.u32", &pixel, &v[4]), 1);
            let source = p.mad32(p.mad32(&y, &v[2], &x), &v[1], &channel);
            let skip = decode(&p, &ptrs[3], &idx);
            let scale_a = f32half(&p, &half(&p, &p.mad_wide(p.add32(&v[6], &channel), 2, &ptrs[4])));
            let input = f32half(&p, &half(&p, &p.mad_wide(&source, 2, &ptrs[1])));
            let scale = scale_a;
            let product = p.reg("f32");
            let sum = p.reg("f32");
            p.emit(format!("mul.rn.f32 {product}, {skip}, {scale};"));
            p.emit(format!("add.rn.f32 {sum}, {input}, {product};"));
            round_half(&p, &sum)
        };
        publish(&p, &h, &ptrs[5], &idx);
        if mode == 4 {
            let no = p.setp("eq.u32", &v[8], 0);
            p.emit(format!("@{no} ret;"));
            let addr = p.mad_wide(&idx, 2, &ptrs[6]);
            p.emit(format!("st.global.b16 [{addr}], {h};"));
        }
    }
    p.emit("ret;");
    (name, p.finish())
}
