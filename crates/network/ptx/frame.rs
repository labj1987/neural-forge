//! The post-preprocess Gaussian uses the original half rounding and NVIDIA PTX
//! transcendental instructions. The rest of the vendored temporal pass is unchanged.
use neural_forge_ptx::ptxgen::Ptx;
fn unary(p: &Ptx, op: &str, v: &str) -> String {
    let r = p.reg("f32");
    p.emit(format!("{op} {r}, {v};"));
    r
}
fn mul(p: &Ptx, a: &str, b: &str) -> String {
    let r = p.reg("f32");
    p.emit(format!("mul.ftz.f32 {r}, {a}, {b};"));
    r
}
fn hash(p: &Ptx, v: &str) -> String {
    let shift = p.add32(p.shr32(v, 28), 4);
    let x = p.xor32(p.op32("shr.u32", v, &shift), v);
    let x = p.mul32(x, "0x108ef2d9");
    let x = p.add32(p.xor32(p.shr32(&x, 30), p.shr32(&x, 8)), 1);
    let f = unary(p, "cvt.rn.f32.u32", &x);
    mul(p, &f, "0f33800000")
}
pub fn generate_before() -> (String, String) {
    let p = Ptx::new();
    let name = "nr_before_noise";
    let arguments = [("u64", "features"), ("u32", "width"), ("u32", "height"), ("u32", "seed"), ("u64", "seed_buffer")];
    p.entry(name, &arguments, 0, Some(256), None, false);
    let out = p.load_param_u64("features");
    let w = p.load_param_u32("width");
    let h = p.load_param_u32("height");
    let address = p.load_param_u64("seed_buffer");
    let seed = p.reg("u32");
    p.emit(format!("ld.global.u32 {seed}, [{address}];"));
    let i = p.mad32(p.special("ctaid.x"), 256, p.special("tid.x"));
    let bad = p.setp("ge.u32", &i, p.mul32(&w, &h));
    p.emit(format!("@{bad} ret;"));
    let x = p.op32("rem.u32", &i, &w);
    let y = p.op32("div.u32", &i, &w);
    let b = p.xor32(p.xor32(p.mul32(&x, "0x8da6b343"), p.mul32(&y, "0xd8163841")), p.xor32(p.mul32(&seed, "0x9e3779b9"), "0x243f6a88"));
    let b = p.xor32(p.op32("shr.u32", &b, p.add32(p.shr32(&b, 28), 4)), &b);
    let b = p.mul32(b, "0x108ef2d9");
    let b = p.xor32(p.shr32(&b, 22), &b);
    let us: Vec<_> = [("0x2c9277b5", "0xac564b05"), ("0xfa6dc5f9", "0x4712a88e"), ("0xcaa5b80d", "0x21dd796b"), ("0x83232c31", "0x3463e0ac")]
        .iter()
        .map(|(a, c)| hash(&p, &p.add32(p.mul32(&b, a), c)))
        .collect();
    let radius = |v: &str| {
        let l = unary(&p, "lg2.approx.ftz.f32", v);
        let l = mul(&p, &l, "0f3f317218");
        let l = mul(&p, &l, "0fC0000000");
        unary(&p, "sqrt.approx.ftz.f32", &l)
    };
    let r0 = radius(&us[0]);
    let r1 = radius(&us[2]);
    let a0 = mul(&p, &us[1], "0f40c90fdb");
    let a1 = mul(&p, &us[3], "0f40c90fdb");
    let values = [
        mul(&p, &r0, &unary(&p, "cos.approx.ftz.f32", &a0)),
        mul(&p, &r0, &unary(&p, "sin.approx.ftz.f32", &a0)),
        mul(&p, &r1, &unary(&p, "cos.approx.ftz.f32", &a1)),
    ];
    let addr = p.mad_wide(&i, 64, &out);
    for (lane, v) in values.iter().enumerate() {
        let half = p.reg("b16");
        p.emit(format!("cvt.rn.f16.f32 {half}, {v};"));
        let f = unary(&p, "cvt.f32.f16", &half);
        p.emit(format!("st.global.f32 [{addr}+{}], {f};", lane * 4));
    }
    p.emit("ret;");
    (name.into(), p.finish())
}
