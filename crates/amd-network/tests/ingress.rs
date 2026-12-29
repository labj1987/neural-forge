//! Test-only harness for the real layer record reader + new AMD ingress file.
//! No replacement parser, layer build, installation, window or GPU is needed.
//! Only the logging sink is a stand-in. The full reader's own tests also run.
#[cfg(test)]
#[path = "../../layer/src/preupscale/amd_ingress.rs"]
#[allow(dead_code)]
mod amd_ingress;
#[cfg(test)]
#[path = "../../layer/src/ngx_ring.rs"]
#[allow(dead_code)]
mod ngx_ring;
#[cfg(test)]
#[macro_export]
macro_rules! log {
    ($($args:tt)*) => { eprintln!($($args)*) };
}
#[cfg(test)]
mod logging {
    pub fn flush() {}
}
#[cfg(test)]
mod tests {
    use super::{
        amd_ingress::{self, Image, Images, Placement},
        ngx_ring::{self, Record, FEATURE_RR, FEATURE_SR},
    };
    use ash::vk::{self, Handle};
    fn fixture() -> (Record, Images) {
        let image = |id, extent| Image { image: vk::Image::from_raw(id), format: vk::Format::R32G32B32A32_SFLOAT, extent };
        let images = Images { colour: image(1, [1920, 1080]), output: Some(image(2, [3840, 2160])), motion: Some(image(3, [1920, 1080])), depth: None };
        let record = Record {
            seq: 3,
            api: 12,
            handle: 42,
            feature: FEATURE_SR,
            colour: images.colour.image,
            output: images.output.unwrap().image,
            mvec: images.motion.unwrap().image,
            render: (1280, 720),
            output_size: (1920, 1080),
            jitter: [-0.25, 0.125],
            mv_scale: [1., -1.],
            pre_exposure: 2.,
            exposure_scale: 4.,
            ..Record::default()
        };
        (record, images)
    }
    fn resolve(record: &Record, placement: Placement, images: Images) -> Result<amd_ingress::Resolved, String> {
        // SAFETY: synthetic CPU-only evaluate/metadata; no Vulkan operation or
        // hold is performed. The real hook's authorization remains external.
        unsafe { amd_ingress::resolve(record, placement, images) }
    }
    #[test]
    fn existing_record_crop_decides_input_output_and_motion_regions() {
        let (record, images) = fixture();
        let high = resolve(&record, Placement::BeforeUpscaler, images).unwrap();
        assert_eq!(high.colour.size, [1280, 720]);
        assert_eq!(high.motion.unwrap().size, [1920, 1080]);
        let low = resolve(&Record { create_flags: ngx_ring::FLAG_MV_LOW_RES, ..record }, Placement::BeforeUpscaler, images).unwrap();
        assert_eq!(low.motion.unwrap().size, [1280, 720]);
        let output = resolve(&record, Placement::AfterUpscaler, images).unwrap();
        assert_eq!(output.colour.image, images.output.unwrap().image);
        assert_eq!(output.colour.size, [1920, 1080]);
        let whole = Record { render: (1920, 1080), output_size: (1280, 720), ..record };
        assert_eq!(resolve(&whole, Placement::BeforeUpscaler, images).unwrap().motion.unwrap().size, [1280, 720]);
    }
    #[test]
    fn crops_use_independent_nonzero_bases_and_reject_invalid_colour() {
        let (record, mut images) = fixture();
        let depth = Image { image: vk::Image::from_raw(4), format: vk::Format::D32_SFLOAT_S8_UINT, extent: [1300, 740] };
        images.depth = Some(depth);
        let record = Record { depth: depth.image, colour_base: (10, 11), mvec_base: (7, 9), depth_base: (3, 5), create_flags: 2, ..record };
        let got = resolve(&record, Placement::BeforeUpscaler, images).unwrap();
        assert_eq!(got.colour.origin, [10, 11]);
        assert_eq!(got.motion.unwrap().origin, [7, 9]);
        assert_eq!(got.depth.unwrap().origin, [3, 5]);
        assert_eq!(got.depth.unwrap().format, depth.format, "geometry only, never pretend depth/stencil is colour");
        assert!(resolve(&Record { colour_base: (u32::MAX, 0), ..record }, Placement::BeforeUpscaler, images).is_err());
        assert!(resolve(&Record { output_base: (3840, 0), ..record }, Placement::AfterUpscaler, images).is_err());
    }
    #[test]
    fn authoritative_temporal_colour_and_identity_fields_are_retained() {
        let (record, images) = fixture();
        let record = Record { create_flags: 1 | 4 | 8, reset: true, exposure: vk::Image::from_raw(9), ..record };
        let got = resolve(&record, Placement::BeforeUpscaler, images).unwrap();
        assert_eq!((got.feature.api, got.feature.handle, got.feature.kind, got.sequence), (12, 42, FEATURE_SR, 3));
        assert_eq!((got.render_size, got.mv_units, got.jitter), ([1280, 720], Some([1., -1.]), [-0.25, 0.125]));
        assert!(got.motion_jittered && got.depth_inverted && got.reset && got.hdr);
        assert_eq!((got.exposure, got.paper_white_factor), (record.exposure, 0.5));
        assert!(resolve(&Record { jitter: [f32::NAN, 0.], ..record }, Placement::BeforeUpscaler, images).is_err());
        assert_eq!(resolve(&Record { mv_scale: [0., 1.], ..record }, Placement::BeforeUpscaler, images).unwrap().mv_units, None);
    }
    #[test]
    fn normalized_motion_uses_render_pixels_for_both_placements_and_motion_resolutions() {
        let (record, images) = fixture();
        // Motion is at output resolution in the first case and render
        // resolution in the second. MV.Scale still means render pixels.
        for flags in [0, ngx_ring::FLAG_MV_LOW_RES] {
            let record = Record { create_flags: flags, mv_scale: [1280., -720.], ..record };
            for placement in [Placement::BeforeUpscaler, Placement::AfterUpscaler] {
                let got = resolve(&record, placement, images).unwrap();
                let (source, scale) = got.normalized_motion().unwrap().unwrap();
                assert_eq!(scale, [1., -1.]);
                assert_eq!(source, got.motion.unwrap());
                assert_eq!(source.size, if flags == 0 { [1920, 1080] } else { [1280, 720] });
            }
        }
        let record = Record { create_flags: ngx_ring::FLAG_MV_LOW_RES, mvec_base: (11, 13), ..record };
        let got = resolve(&record, Placement::AfterUpscaler, images).unwrap();
        assert_eq!(got.normalized_motion().unwrap().unwrap().1, [1. / 1280., -1. / 720.]);
        assert_eq!(got.motion.unwrap().origin, [11, 13]);
    }
    #[test]
    fn normalized_motion_does_not_guess_missing_record_units_from_image_extents() {
        let (record, images) = fixture();
        for units in [[0., 1.], [f32::NAN, 1.], [1., f32::INFINITY]] {
            let got = resolve(&Record { mv_scale: units, ..record }, Placement::BeforeUpscaler, images).unwrap();
            assert!(got.normalized_motion().unwrap_err().contains("MV.Scale"));
        }
        let got = resolve(&record, Placement::BeforeUpscaler, Images { motion: None, ..images }).unwrap();
        assert_eq!(got.normalized_motion().unwrap(), None);
    }
    #[test]
    fn no_creation_end_frame_generation_rr_input_or_unrelated_image_is_admitted() {
        let (record, images) = fixture();
        for bad in
            [Record { seq: 0, ..record }, Record { end: true, ..record }, Record { colour: vk::Image::null(), ..record }, Record { feature: 11, ..record }]
        {
            assert!(resolve(&bad, Placement::AfterUpscaler, images).is_err());
        }
        let rr = Record { feature: FEATURE_RR, ..record };
        assert!(resolve(&rr, Placement::BeforeUpscaler, images).is_err());
        assert!(resolve(&rr, Placement::AfterUpscaler, images).is_ok());
        assert!(resolve(&Record { mvec: vk::Image::from_raw(999), ..record }, Placement::BeforeUpscaler, images).is_err());
        assert!(resolve(&record, Placement::AfterUpscaler, Images { output: None, ..images }).is_err());
    }
}
