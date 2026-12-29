//! The picture of the `pan` example (`pan.rs`): frame N is a function of N alone, so the test viewer (`cargo xtask
//! finished-frame-probe --pan`) draws it again and sees whether a frame it received was edited.

/// Texture size: powers of two, so wrapping is a mask, and a multiple of every noise lattice
/// and cell size used below, so the texture tiles without a seam.
pub const TW: usize = 4096;
pub const TH: usize = 2048;
const CELL: usize = 256;

/// The example's default speed.
pub const PX_PER_FRAME: f32 = 2.0;

/// Frame stamp geometry (see `pan.rs`); `cargo xtask agreement` mirrors it.
pub const BLOCK: u32 = 8;
pub const MAGIC: [bool; 4] = [true, false, true, true];
const STAMP_BLOCKS: u32 = 4 + 32 + 1;
pub const STAMP_WIDTH: u32 = STAMP_BLOCKS * BLOCK;

fn hash(mut x: u32) -> u32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7feb_352d);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846c_a68b);
    x ^= x >> 16;
    x
}

fn hash3(a: u32, b: u32, c: u32) -> u32 {
    hash(a ^ hash(b ^ hash(c.wrapping_add(0x9e37_79b9))))
}

fn unit(h: u32) -> f32 {
    (h >> 8) as f32 / (1u32 << 24) as f32
}

/// Seamless value noise in 0..1 at lattice spacing `scale` (a power of two dividing TW, TH).
fn value_noise(x: usize, y: usize, scale: usize, seed: u32) -> f32 {
    let (gw, gh) = ((TW / scale) as u32, (TH / scale) as u32);
    let (gx, gy) = ((x / scale) as u32, (y / scale) as u32);
    let fx = (x % scale) as f32 / scale as f32;
    let fy = (y % scale) as f32 / scale as f32;
    let (sx, sy) = (fx * fx * (3.0 - 2.0 * fx), fy * fy * (3.0 - 2.0 * fy));
    let at = |i: u32, j: u32| unit(hash3(i % gw, j % gh, seed));
    let top = at(gx, gy) * (1.0 - sx) + at(gx + 1, gy) * sx;
    let bottom = at(gx, gy + 1) * (1.0 - sx) + at(gx + 1, gy + 1) * sx;
    top * (1.0 - sy) + bottom * sy
}

fn palette(h: u32) -> [f32; 3] {
    [(h & 0xff) as f32, ((h >> 8) & 0xff) as f32, ((h >> 16) & 0xff) as f32]
}

fn lerp3(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t]
}

/// One texel, RGB 0..255 before contrast.
fn texel(x: usize, y: usize) -> [f32; 3] {
    let (cx, cy) = ((x / CELL) as u32, (y / CELL) as u32);
    let (lx, ly) = (x % CELL, y % CELL);
    let h = hash3(cx, cy, 1);
    // Large-scale shading over everything, so cells are not perfectly flat tiles.
    let shade = 0.85 + 0.3 * value_noise(x, y, 512, 2);
    // Eight of ten cell kinds are detailed (noise, glyphs, shapes, stripes); two are smooth.
    let rgb = match h % 10 {
        // Detail: fBm, coloured by two slow fields; kind 9 is a finer "gravel" variant.
        0..=2 | 9 => {
            let (octaves, falloff): (&[usize], f32) = if h % 10 == 9 { (&[16, 8, 4, 2, 1], 0.95) } else { (&[64, 32, 16, 8, 4, 2], 0.8) };
            let mut v = 0.0;
            let mut amp = 0.5;
            let mut total = 0.0;
            for (i, &scale) in octaves.iter().enumerate() {
                v += amp * value_noise(x, y, scale, 10 + i as u32);
                total += amp;
                amp *= falloff;
            }
            let v = (v / total - 0.5) * 2.2 + 0.5;
            let tint = lerp3(palette(hash(h)), palette(hash(h ^ 0xabcd)), value_noise(x, y, 128, 3));
            [tint[0] * v, tint[1] * v, tint[2] * v]
        }
        // Text-like glyph rows: dark 5x7 random glyphs on a light ground.
        3 | 4 => {
            let s = 2 + (hash(h) % 2) as usize;
            let (cw, ch) = (6 * s, 10 * s);
            let ground = 200.0 + (hash(h ^ 7) % 40) as f32;
            let ink = (hash(h ^ 9) % 50) as f32;
            let margin = 8;
            if lx < margin || ly < margin || lx >= CELL - margin || ly >= CELL - margin {
                [ground; 3]
            } else {
                let (px, py) = (lx - margin, ly - margin);
                let (col, row) = ((px / cw) as u32, (py / ch) as u32);
                let (gx, gy) = ((px % cw) / s, (py % ch) / s);
                let glyph = hash3(cx * 64 + col, cy * 64 + row, 4);
                // 35 bits of a 32-bit hash: the shift wraps, as release builds always did (a debug build's
                // overflow check would abort here).
                let on = !glyph.is_multiple_of(6) && gx < 5 && gy < 7 && hash(glyph).wrapping_shr((gy * 5 + gx) as u32) & 1 == 1;
                if on {
                    [ink; 3]
                } else {
                    [ground; 3]
                }
            }
        }
        // Smooth gradient: the flat, low-detail areas.
        5 => {
            let t = if hash(h) & 1 == 0 { lx as f32 / CELL as f32 } else { ly as f32 / CELL as f32 };
            lerp3(palette(hash(h ^ 1)), palette(hash(h ^ 2)), t)
        }
        // Hard-edged shapes and thin lines on a mid ground.
        6 => {
            let mut c = palette(hash(h ^ 3));
            for k in 0..6u32 {
                let sh = hash3(cx, cy, 100 + k);
                let (ox, oy) = ((sh % CELL as u32) as f32, ((sh >> 8) % CELL as u32) as f32);
                let r = 12.0 + ((sh >> 16) % 60) as f32;
                let (dx, dy) = (lx as f32 - ox, ly as f32 - oy);
                let inside = if k % 2 == 0 { dx * dx + dy * dy < r * r } else { dx.abs() < r && dy.abs() < r * 0.6 };
                if inside {
                    c = palette(hash(sh));
                }
            }
            if (lx + 2 * ly) % 37 < 2 {
                c = [20.0, 20.0, 20.0];
            }
            c
        }
        // Fine stripes / checks: the highest-frequency detail.
        7 => {
            let period = 2 + (hash(h) % 4) as usize;
            let on = if hash(h ^ 5) & 1 == 0 { (lx / period + ly / period).is_multiple_of(2) } else { (lx / period).is_multiple_of(2) };
            if on {
                palette(hash(h ^ 6))
            } else {
                [235.0, 235.0, 235.0]
            }
        }
        // Flat fill.
        _ => palette(hash(h ^ 8)),
    };
    [rgb[0] * shade, rgb[1] * shade, rgb[2] * shade]
}

/// The whole texture as packed pixels in the swapchain's byte order, alpha 255.
pub fn build_texture(contrast: f32, bgr: bool) -> Vec<u32> {
    let mut tex = vec![0u32; TW * TH];
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get());
    let rows_per = TH.div_ceil(threads);
    std::thread::scope(|s| {
        for (chunk_index, chunk) in tex.chunks_mut(rows_per * TW).enumerate() {
            s.spawn(move || {
                for (i, px) in chunk.iter_mut().enumerate() {
                    let (x, y) = (i % TW, chunk_index * rows_per + i / TW);
                    let c = texel(x, y).map(|v| (128.0 + (v - 128.0) * contrast).round().clamp(0.0, 255.0) as u32);
                    let (b0, b2) = if bgr { (c[2], c[0]) } else { (c[0], c[2]) };
                    *px = b0 | (c[1] << 8) | (b2 << 16) | (255 << 24);
                }
            });
        }
    });
    tex
}

/// `a` to `b` by `w`/256 on all four bytes at once (two bytes per 16-bit lane, no overflow).
#[inline]
fn lerp_packed(a: u32, b: u32, w: u32) -> u32 {
    let iw = 256 - w;
    let even = (((a & 0x00ff_00ff) * iw + (b & 0x00ff_00ff) * w) >> 8) & 0x00ff_00ff;
    let odd = ((((a >> 8) & 0x00ff_00ff) * iw + ((b >> 8) & 0x00ff_00ff) * w) >> 8) & 0x00ff_00ff;
    even | (odd << 8)
}

/// Fills `out` (`width`x`height` packed pixels) with frame `frame`.
pub fn render_frame(out: &mut [u32], tex: &[u32], width: usize, height: usize, frame: u64, px_per_frame: f32, grain: f32) {
    // The picture moves right by `px` and down by `px / 2` per frame: pixel (x, y) shows texel
    // (x - ox, y - oy). Pure translation, so the bilinear weights are the same for every pixel.
    let ox = (frame as f64 * f64::from(px_per_frame)).rem_euclid(TW as f64);
    let oy = (frame as f64 * f64::from(px_per_frame) * 0.5).rem_euclid(TH as f64);
    let (sx, sy) = ((TW as f64 - ox).rem_euclid(TW as f64), (TH as f64 - oy).rem_euclid(TH as f64));
    let (bx, by) = (sx.floor() as usize, sy.floor() as usize);
    let wx = ((sx - sx.floor()) * 256.0).round() as u32;
    let wy = ((sy - sy.floor()) * 256.0).round() as u32;
    let grain = (grain * 48.0) as i32;
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get());
    let rows_per = height.div_ceil(threads);
    std::thread::scope(|s| {
        for (chunk_index, chunk) in out.chunks_mut(rows_per * width).enumerate() {
            s.spawn(move || {
                for (r, row) in chunk.chunks_mut(width).enumerate() {
                    let y = chunk_index * rows_per + r;
                    let ty0 = (by + y) & (TH - 1);
                    let ty1 = (ty0 + 1) & (TH - 1);
                    let (row0, row1) = (&tex[ty0 * TW..][..TW], &tex[ty1 * TW..][..TW]);
                    for (x, px) in row.iter_mut().enumerate() {
                        let tx0 = (bx + x) & (TW - 1);
                        let tx1 = (tx0 + 1) & (TW - 1);
                        let top = lerp_packed(row0[tx0], row0[tx1], wx);
                        let bottom = lerp_packed(row1[tx0], row1[tx1], wx);
                        let mut p = lerp_packed(top, bottom, wy) | 0xff00_0000;
                        if grain > 0 {
                            // Deterministic per (x, y, frame), luma-only.
                            let h = hash3(x as u32, y as u32, frame as u32 ^ (frame >> 32) as u32);
                            let g = (h % (2 * grain as u32 + 1)) as i32 - grain;
                            let ch = |shift: u32| (((p >> shift) & 0xff) as i32 + g).clamp(0, 255) as u32;
                            p = ch(0) | (ch(8) << 8) | (ch(16) << 16) | 0xff00_0000;
                        }
                        *px = p;
                    }
                }
            });
        }
    });
    // The stamp needs its corner: a window resized below it (or a tiled one) gets no stamp rather
    // than writes past the frame.
    if width >= STAMP_WIDTH as usize && height >= 2 * BLOCK as usize {
        stamp(out, width, frame as u32);
    }
}

/// Writes the frame stamp (see `pan.rs`) into the top-left corner.
fn stamp(out: &mut [u32], width: usize, frame: u32) {
    let mut bits = Vec::with_capacity(STAMP_BLOCKS as usize);
    bits.extend_from_slice(&MAGIC);
    bits.extend((0..32).rev().map(|i| (frame >> i) & 1 == 1));
    bits.push(frame.count_ones() % 2 == 1);
    for (i, &bit) in bits.iter().enumerate() {
        let colour = if bit { 0xffff_ffff } else { 0xff00_0000 };
        for y in 0..BLOCK as usize {
            let start = y * width + i * BLOCK as usize;
            out[start..start + BLOCK as usize].fill(colour);
        }
    }
}
