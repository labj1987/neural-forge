//! OpenDLSS-NR nr_graph.cpp geometry (MIT; LICENSE-MIT).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Geometry {
    /// Imported-kernel choices, set together before planning activations or launches.
    pub fused_c256: bool,
    /// Split-512 PTX consumes permuted W1 and tiled W2; native GLSL does not.
    pub ptx_mlp: bool,
    pub max_shared_bytes: u32,
    pub valid: [u32; 2],
    pub full: [u32; 2],
    pub levels: [[u32; 2]; 6],
}
fn field_alignment(mut size: u32) -> u32 {
    let mut reductions = 0;
    for level in 0..6 {
        let half = size.div_ceil(2).next_multiple_of(4);
        reductions += u32::from(half < size);
        reductions += u32::from(level == 0 && !half.is_multiple_of(8));
        size = half;
    }
    1 << reductions
}
impl Geometry {
    pub fn new(width: u32, height: u32) -> Option<Self> {
        if width == 0 || height == 0 || width > neural_forge_protocol::MAX_W || height > neural_forge_protocol::MAX_H {
            return None;
        }
        let aw = field_alignment(width);
        let ah = field_alignment(height);
        let mut full = [width.next_multiple_of(aw).max(320), height.next_multiple_of(ah).max(320)];
        if full[0].is_multiple_of(4 * aw) && full[1].is_multiple_of(4 * ah) {
            full[0] += aw;
        }
        let mut size = full;
        let levels = std::array::from_fn(|_| {
            size = size.map(|v| v.div_ceil(2).next_multiple_of(4));
            size
        });
        if levels[0].iter().any(|v| v % 8 != 0) {
            return None;
        }
        Some(Self { fused_c256: true, ptx_mlp: false, max_shared_bytes: u32::MAX, valid: [width, height], full, levels })
    }
    pub fn vit_tokens(&self) -> u32 {
        self.levels[5][0] * self.levels[5][1]
    }
    pub fn padded_vit_tokens(&self) -> u32 {
        self.vit_tokens().next_multiple_of(64)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_layers_fields_use_the_original_padding_beyond_the_reference_titles_extent() {
        for (valid, full) in [([2560, 1440], [2560, 1472]), ([3840, 2160], [3840, 2176]), ([2228, 1253], [2304, 1280])] {
            let g = Geometry::new(valid[0], valid[1]).unwrap();
            assert_eq!(g.full, full);
            assert!(g.levels[0].iter().all(|v| v.is_multiple_of(8)));
        }
        assert!(Geometry::new(0, 1440).is_none());
        assert!(Geometry::new(u32::MAX, 1440).is_none());
    }
}
