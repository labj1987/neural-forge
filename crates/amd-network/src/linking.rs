//! Native RDNA 4 tile-counter links and final routing, from nr_graph.cpp
//! (mochizuki0323, MIT). Research NR_CHAIN/ViT splitting are not in the pinned
//! product configuration. All state is per build, with no process globals.
use crate::{
    blob::Blob,
    lowering::{put_words, Dispatch, Merged},
    materialize::{Layer, Weights},
    pipelines::BuildPlan,
    plan::Plan,
    push, Model,
};

const NONE: u32 = u32::MAX;
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Expected {
    pub word: u32,
    pub need: u32,
    pub pair: u32,
}
pub struct Linked {
    pub dispatches: Vec<Dispatch>,
    pub no_barrier_after: Vec<bool>,
    pub activation_bytes: u64,
    pub counter_base: u32,
    /// Initially all zero; the arena is cleared before its first evaluation.
    pub counter_words: Vec<u32>,
    /// Indices relative to counter_base, as in the original session.
    pub errors: Vec<u32>,
    pub expected: Vec<Expected>,
    pub pairs: Vec<String>,
}
pub fn persistent(k: &str) -> bool {
    matches!(
        k,
        "fswinp32" | "fswinp64" | "fswinp128" | "fswinp256" | "fswinpds64" | "fswinpds128" | "fswinpds256" | "fswinpup64" | "fswinpup128" | "fswinpup256"
    )
}
fn projection(k: &str) -> bool {
    matches!(k, "gemmproj" | "gemmprojw" | "gemmprojt" | "gemmprojh")
}
fn ffwd(k: &str) -> bool {
    matches!(k, "ffwd3" | "ffwd3w" | "ffwd3q")
}
fn up(k: &str) -> bool {
    matches!(k, "fswinpup64" | "fswinpup128" | "fswinpup256")
}
pub fn pair(p: &str, q: &str) -> bool {
    (p == "attn" && q == "gemmprojc")
        || (p == "gemmprojc" && ffwd(q))
        || (ffwd(p) && q == "gemmprojc")
        || (p == "gemmprojc" && q == "attn")
        || (matches!(p, "gemmvact" | "gemmvacts") && projection(q))
        || (projection(p) && matches!(q, "gemmvqkvnorm" | "gemmvqkvnorms"))
        || (p == "vitattn" && projection(q))
        || (projection(p) && matches!(q, "gemmvact" | "gemmvacts"))
        || ((p == "gemmprojc" || up(p)) && up(q))
        || matches!((p, q), ("fswindsp32", "fswinpds64") | ("fswinpds64", "fswinpds128") | ("fswinpds128", "fswinpds256"))
        || (p == "fswinpds256" && ffwd(q))
}
fn counter_kernel(k: &str) -> bool {
    matches!(
        k,
        "attn"
            | "gemmprojc"
            | "ffwd3"
            | "ffwd3w"
            | "ffwd3q"
            | "gemmvact"
            | "gemmvacts"
            | "gemmproj"
            | "gemmprojw"
            | "gemmprojt"
            | "gemmprojh"
            | "gemmvqkvnorm"
            | "gemmvqkvnorms"
            | "vitattn"
            | "fswinpup256"
            | "fswinpup128"
            | "fswinpup64"
            | "fswinfusedup32"
            | "fswinpds256"
            | "fswinpds128"
            | "fswinpds64"
            | "fswindsp32"
            | "fswin32"
    )
}
pub fn big_barrier(p: &str, q: &str, big: bool) -> bool {
    big && !matches!((p, q), ("fswinpup64", "fswinfusedup32") | ("fswinpup128", "fswinpup64") | ("fswinpds128", "fswinpds256") | ("fswinpds256", "ffwd3w"))
        && (persistent(p) || persistent(q) || matches!(p, "fswinfusedup32" | "fswindsp32") || matches!(q, "fswinfusedup32" | "fswindsp32"))
}
pub fn big_frame(ds: &[Dispatch]) -> bool {
    ds.iter().filter(|d| persistent(&d.kernel)).any(|d| {
        let p: push::Persist = d.read();
        p.n_layers != 0 && p.total_windows / p.n_layers > 4096
    })
}
fn word(b: &Blob, i: u32) -> Result<u32, String> {
    let mut out = [0; 4];
    b.read(u64::from(i) * 4, &mut out)?;
    Ok(u32::from_le_bytes(out))
}
fn record<T: bytemuck::Pod>(b: &Blob, i: u32) -> Result<T, String> {
    let mut bytes = vec![0; std::mem::size_of::<T>()];
    b.read(u64::from(i) * 4, &mut bytes)?;
    Ok(bytemuck::pod_read_unaligned(&bytes))
}
fn io(d: &Dispatch, b: &Blob, output: bool) -> Result<u32, String> {
    let f = if d.kernel.starts_with("gemm") {
        let p: push::Gemm = d.read();
        [p.x_off, p.o_off]
    } else if persistent(&d.kernel) {
        let p: push::Persist = d.read();
        let x = word(b, if up(&d.kernel) && p.ds_off != 0 { p.ds_off } else { p.layers_off })?;
        let o = word(b, if d.kernel.starts_with("fswinpds") && p.ds_off != 0 { p.ds_off + 1 } else { p.layers_off + (p.n_layers - 1) * 24 + 1 })?;
        [x, o]
    } else if d.kernel == "fswindsp32" {
        [d.push[0], d.push[21]]
    } else if d.kernel == "fswinfusedup32" {
        [d.push[20], 0xfffffffe]
    } else {
        [d.push[0], d.push[1]]
    };
    Ok(f[usize::from(output)])
}
fn up_grid(d: &Dispatch, b: &Blob) -> Result<Option<[u32; 2]>, String> {
    let p: push::Up = if persistent(&d.kernel) {
        let pp: push::Persist = d.read();
        if pp.ds_off == 0 {
            return Ok(None);
        }
        record(b, pp.ds_off)?
    } else {
        bytemuck::pod_read_unaligned(bytemuck::cast_slice(&d.push[20..30]))
    };
    Ok(if p.itiles_x != 0 && p.itiles_y != 0 { Some([p.itiles_x, p.itiles_y]) } else { None })
}
fn raster(d: &Dispatch, b: &Blob, last: bool) -> Result<[u32; 2], String> {
    let pp: push::Persist = d.read();
    let i = pp.layers_off + if last { (pp.n_layers - 1) * 24 } else { 0 };
    Ok([word(b, i + 13)?, word(b, i + 14)?])
}
fn mt_wn(k: &str) -> [u32; 2] {
    match k {
        "gemmvqkvnorms" => [32, 4],
        "gemmvact" | "gemmvqkvnorm" => [64, 4],
        "gemmvacts" => [32, 4],
        "gemmprojw" => [64, 2],
        _ => [32, 4],
    }
}
fn entry(counter: u32, need: u32) -> Result<u32, String> {
    if counter >= 1 << 20 || need >= 1 << 12 {
        return Err("AMD tile-counter entry exceeds its packed fields".into());
    }
    Ok(counter | (need << 20))
}
fn set(table: &mut [u32], index: u32, value: u32) -> Result<(), String> {
    *table.get_mut(index as usize).ok_or("AMD tile-counter table bounds")? = value;
    Ok(())
}
impl Linked {
    /// Append counter tables/records after persistent data. This is a CPU
    /// linking stage; descriptors and GPU recording are not created here.
    pub fn new(merged: &Merged, weights: &mut Weights, source_height: u32, plan: &Plan, model: Model) -> Result<Self, String> {
        let mut ds = merged.dispatches.clone();
        trim_rows(&mut ds, source_height);
        let tick = ds.iter().position(|d| d.kernel == "fswin32").unwrap_or(ds.len());
        let base_bytes = merged.activation_bytes.checked_add(255).ok_or("AMD counter arena overflow")? / 256 * 256;
        let base = u32::try_from(base_bytes / 4).map_err(|_| "AMD counter base exceeds u32")?;
        let mut words = vec![0u32];
        let mut rec = vec![[NONE, 0, NONE, NONE, base, 0, 0x54434852]; ds.len()];
        if tick < ds.len() {
            rec[tick][1] = 1;
        }
        let mut no_barrier = vec![false; ds.len()];
        let (mut errors, mut expected, mut pairs) = (Vec::new(), Vec::new(), Vec::new());
        let big = big_frame(&ds);
        for i in 0..ds.len().saturating_sub(1) {
            let (p, q) = (&ds[i], &ds[i + 1]);
            if merged.epoch_word.is_none()
                || !pair(&p.kernel, &q.kernel)
                || i < tick
                || big_barrier(&p.kernel, &q.kernel, big)
                || io(p, &weights.blob, true)? != io(q, &weights.blob, false)?
            {
                continue;
            }
            let qup = up(&q.kernel) || q.kernel == "fswinfusedup32";
            let ug = if qup {
                match up_grid(q, &weights.blob)? {
                    Some(g) => g,
                    None => continue,
                }
            } else {
                [0, 0]
            };
            let mut capacity = 4096;
            if persistent(&q.kernel) {
                let [x, y] = raster(q, &weights.blob, false)?;
                capacity = capacity.max(x * y);
            }
            if persistent(&p.kernel) {
                let [x, y] = raster(p, &weights.blob, true)?;
                capacity = capacity.max(x * y);
            }
            if qup {
                capacity = capacity.max(ug[0] * ug[1]);
            }
            let mut table = vec![NONE; capacity as usize];
            let mut counters = capacity;
            if p.kernel == "attn" {
                let a: push::Attention = p.read();
                counters = p.grid[0] * p.grid[1];
                for wy in 0..p.grid[1] {
                    for wx in 0..p.grid[0] {
                        for j in 0..4 {
                            let (tx, ty) = (2 * wx as i32 + a.shift + (j & 1), 2 * wy as i32 + a.shift_y + (j >> 1));
                            if tx < 0 || ty < 0 || tx >= a.tiles_x as i32 || ty >= a.tiles_y as i32 {
                                continue;
                            }
                            set(&mut table, ty as u32 * a.tiles_x + tx as u32, entry(wy * p.grid[0] + wx, p.grid[2])?)?;
                        }
                    }
                }
            } else if p.kernel.starts_with("gemm") {
                let [mt, wn] = mt_wn(&p.kernel);
                for k in 0..p.grid[0] * (mt / 16) {
                    set(&mut table, k, entry(k, p.grid[1] * wn)?)?;
                }
            } else if p.kernel == "vitattn" {
                let a: push::VitAttention = p.read();
                let n = if a.mode >> 20 != 0 { a.mode >> 20 } else { a.tokens.div_ceil(16) };
                for k in 0..n {
                    set(&mut table, k, entry(k, p.grid[1])?)?;
                }
            } else if p.kernel == "fswindsp32" || p.kernel.starts_with("fswinpds") {
                let (a, d, gx, gy) = if p.kernel == "fswindsp32" {
                    (p.read::<push::Swin>(), bytemuck::pod_read_unaligned::<push::DownProjection>(bytemuck::cast_slice(&p.push[20..31])), p.grid[0], p.grid[1])
                } else {
                    let pp: push::Persist = p.read();
                    if pp.ds_off == 0 {
                        continue;
                    }
                    let lb = pp.layers_off + (pp.n_layers - 1) * 24;
                    (record(&weights.blob, lb)?, record(&weights.blob, pp.ds_off)?, word(&weights.blob, lb + 20)?, word(&weights.blob, lb + 21)?)
                };
                let wr = if d.writer_rows != 0 { d.writer_rows } else { d.rows };
                if d.mode == 2 || d.raster != d.crow || wr != d.rows {
                    continue;
                }
                if persistent(&q.kernel) && raster(q, &weights.blob, false)?[0] != d.otx {
                    continue;
                }
                let lx = (a.pool_tiles_x * 4).min(d.raster).min(d.otx * 4) as i32 - 1;
                let ly = (a.pool_tiles_y * 4).min(wr) as i32 - 1;
                let mut need = vec![0; capacity as usize];
                for wy in 0..gy {
                    for wx in 0..gx {
                        let (px, py) = ((2 * wx as i32 + a.shift) * 2, (2 * wy as i32 + a.shift_y) * 2);
                        let (x0, x1, y0, y1) = (px.max(0), (px + 3).min(lx), py.max(0), (py + 3).min(ly));
                        if x0 > x1 || y0 > y1 {
                            continue;
                        }
                        for ty in y0 / 4..=y1 / 4 {
                            for tx in x0 / 4..=x1 / 4 {
                                *need.get_mut((ty as u32 * d.otx + tx as u32) as usize).ok_or("AMD DS counter table bounds")? += 1;
                            }
                        }
                    }
                }
                for (k, n) in need.into_iter().enumerate() {
                    if n != 0 {
                        table[k] = entry(k as u32, n)?;
                    }
                }
            } else if persistent(&p.kernel) {
                let [x, y] = raster(p, &weights.blob, true)?;
                if qup && ug[0] != x {
                    continue;
                }
                for k in 0..x * y {
                    set(&mut table, k, entry(k, 1)?)?;
                }
            } else {
                let f: push::Ffwd = p.read();
                for k in 0..f.m.div_ceil(16) {
                    set(&mut table, k, entry(k, 8)?)?;
                }
            }
            let err = base.checked_add(words.len() as u32).ok_or("AMD counter offset overflow")?;
            errors.push(words.len() as u32);
            words.push(0);
            let count = base.checked_add(words.len() as u32).ok_or("AMD counter offset overflow")?;
            words.resize(words.len() + counters as usize, 0);
            for &t in &table {
                if t != NONE {
                    expected.push(Expected { word: count - base + (t & 0xfffff), need: t >> 20, pair: pairs.len() as u32 });
                }
            }
            pairs.push(format!("{} -> {}", p.kernel, q.kernel));
            if ds[i + 1].kernel == "gemmprojc" {
                let mut g: push::Gemm = ds[i + 1].read();
                g.remap = 1;
                ds[i + 1].set(&g);
            }
            rec[i][3] = count;
            rec[i + 1][0] = count;
            rec[i + 1][2] = put_words(&mut weights.blob, &table)?;
            rec[i + 1][5] = err;
            no_barrier[i] = true;
        }
        for (d, r) in ds.iter_mut().zip(rec) {
            if counter_kernel(&d.kernel) {
                let off = if r[1] == 0 && r[2] == NONE && r[3] == NONE { NONE } else { put_words(&mut weights.blob, &r)? };
                d.push.push(off);
            }
        }
        expected.sort_by_key(|e| e.word);
        expected.dedup_by_key(|e| e.word);
        let bytes = base_bytes.checked_add((words.len() as u64 * 4).div_ceil(256) * 256).ok_or("AMD counter arena overflow")?;
        route(&mut ds, weights, plan, model)?;
        Ok(Self { dispatches: ds, no_barrier_after: no_barrier, activation_bytes: bytes, counter_base: base, counter_words: words, errors, expected, pairs })
    }
}
fn trim_rows(ds: &mut [Dispatch], height: u32) {
    if let Some(i) = ds.iter().position(|d| d.kernel == "fswinimagepost32") {
        let f: push::Swin = ds[i].read();
        let limit = height as i32 - 4 * f.shift_y;
        let gy = ds[i].grid[1].min(((limit + 7) / 8).max(1) as u32);
        ds[i].grid[1] = gy;
        let mut rows = (8 * gy as i32 + 4 * f.shift_y + 1) / 2;
        let mut input = ds[i].push[20];
        for j in (0..i).rev() {
            if ds[j].kernel != "fswin32" {
                break;
            }
            let f: push::Swin = ds[j].read();
            if f.o_off != input {
                break;
            }
            let gy = ds[j].grid[1].min(((rows - 4 * f.shift_y + 7) / 8).max(1) as u32);
            if gy == ds[j].grid[1] {
                break;
            }
            ds[j].grid[1] = gy;
            rows = 8 * gy as i32 + 4 * f.shift_y;
            input = f.x_off;
        }
    }
}
fn route(ds: &mut [Dispatch], weights: &Weights, plan: &Plan, model: Model) -> Result<(), String> {
    let build = BuildPlan::new(model)?;
    let exists = |name: &str| build.shaders.contains_key(&format!("g_{name}.spv"));
    for d in ds.iter_mut() {
        if matches!(d.kernel.as_str(), "fswin32" | "fswindsp32" | "fswinfusedup32" | "fswinimagepreds32")
            && matches!(&weights.layers[d.step],Layer::Swin(w) if w.nohi==1)
        {
            let eligible = if d.kernel == "fswinfusedup32" {
                let f: push::Swin = d.read();
                f.shift == 0 && f.shift_y == 0 && f.tiles_x == 2 * d.grid[0] && f.tiles_y == 2 * d.grid[1]
            } else {
                true
            };
            let name = format!("{}nh", d.kernel);
            if eligible && exists(&name) {
                d.kernel = name;
            }
        }
    }
    if let Some(routes) = build.markers.get("block-routes.txt") {
        for line in routes.lines() {
            let (head, tail) = line.split_once(':').ok_or("invalid AMD block route")?;
            let mut head = head.split_whitespace();
            let suffix = head.next().ok_or("AMD route suffix missing")?;
            let kernels: Vec<_> = head.collect();
            let blocks: Vec<i32> = tail.split_whitespace().map(|s| s.parse().map_err(|_| "invalid AMD route block")).collect::<Result<_, _>>()?;
            for d in ds.iter_mut() {
                let name = format!("{}{suffix}", d.kernel);
                if blocks.contains(&plan.steps[d.step].block) && kernels.contains(&d.kernel.as_str()) && exists(&name) {
                    d.kernel = name;
                }
            }
        }
    }
    for d in ds {
        if !exists(&d.kernel) {
            return Err(format!("AMD final pipeline missing: {}", d.kernel));
        }
        if d.push.len() > 32 {
            return Err("AMD linked push exceeds 128 bytes".into());
        }
    }
    Ok(())
}
