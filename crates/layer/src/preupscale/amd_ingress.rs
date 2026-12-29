//! Record-authoritative AMD ingress data. Not registered by this worktree:
//! the common layer job must supply an actual AMD evaluate boundary first.
//! Reuses the layer's existing NGX record/crop logic, never a second parser or
//! a kernel/image-identity heuristic. No Vulkan command is recorded here.
use crate::ngx_ring::{Record, Rect, FEATURE_RR, FEATURE_SR};
use ash::vk;
use neural_forge_amd_network::frame_image::Region;

#[derive(Clone, Copy, Debug)]
pub(crate) struct Image {
    pub image: vk::Image,
    pub format: vk::Format,
    pub extent: [u32; 2],
}
impl Image {
    fn region(self, rect: Rect) -> Result<Region, String> {
        let region = Region { image: self.image, format: self.format, extent: self.extent, origin: [rect.at.0, rect.at.1], size: [rect.size.0, rect.size.1] };
        region.validate()?;
        Ok(region)
    }
    fn matches(self, expected: vk::Image) -> bool {
        expected != vk::Image::null() && self.image == expected
    }
    fn extent(self) -> (u32, u32) {
        (self.extent[0], self.extent[1])
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Images {
    pub colour: Image,
    pub output: Option<Image>,
    pub motion: Option<Image>,
    pub depth: Option<Image>,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Placement {
    BeforeUpscaler,
    AfterUpscaler,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Feature {
    pub api: u32,
    pub handle: u32,
    pub kind: u32,
}
/// Raw record metadata, deliberately distinct from an AMD encoded Frame. The
/// common border must encode colour and prepare motion/jitter before recording
/// an Owner. A depth Region here describes geometry, not a colour-aspect view:
/// real depth/stencil formats still require sampled extraction.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Resolved {
    pub feature: Feature,
    pub sequence: u64,
    pub colour: Region,
    pub motion: Option<Region>,
    pub depth: Option<Region>,
    /// SR MV.Scale converts values to render pixels, NOT normalized UV. The
    /// common border must reconcile this with AMD's normalized backward motion.
    pub mv_units: Option<[f32; 2]>,
    pub render_size: [u32; 2],
    pub jitter: [f32; 2],
    pub motion_jittered: bool,
    pub depth_inverted: bool,
    pub reset: bool,
    pub hdr: bool,
    pub exposure: vk::Image,
    pub paper_white_factor: f32,
}

impl Resolved {
    /// Scale recorded backward motion to AMD's logical-frame UV displacement.
    /// SR MV.Scale produces render pixels; after-upscaler reprojection first
    /// scales those pixels by output/render, then divides by output. Both
    /// placements therefore divide by the logical render size, never by the
    /// motion allocation or its subrectangle. Preserve the producer's sign.
    /// This prepares units only: jitter compensation and the colour proxy are
    /// still the common frame boundary's responsibility. It authorizes no hold.
    pub(crate) fn normalized_motion(&self) -> Result<Option<(Region, [f32; 2])>, String> {
        let Some(source) = self.motion else { return Ok(None) };
        let units = self.mv_units.ok_or("AMD recorded motion has no usable MV.Scale")?;
        if self.render_size.contains(&0) {
            return Err("AMD recorded motion has no logical render extent".into());
        }
        Ok(Some((source, [units[0] / self.render_size[0] as f32, units[1] / self.render_size[1] as f32])))
    }
}

/// # Safety
/// The caller has passed target filtering/ownership and proved this evaluate
/// belongs to this device and injection boundary. Images are tracked metadata
/// from that same device, not guesses from handles or a recent record. This
/// function does not discover a boundary, take a lease, or authorize a hold.
pub(crate) unsafe fn resolve(record: &Record, placement: Placement, images: Images) -> Result<Resolved, String> {
    if record.seq == 0 || !record.is_evaluate() || !matches!(record.feature, FEATURE_SR | FEATURE_RR) {
        return Err("AMD ingress needs a matched SR/RR evaluate record".into());
    }
    if placement == Placement::BeforeUpscaler && record.feature != FEATURE_SR {
        return Err("AMD ingress never holds Ray Reconstruction before the upscaler".into());
    }
    if !images.colour.matches(record.colour)
        || images.output.is_some_and(|i| !i.matches(record.output))
        || images.motion.is_some_and(|i| !i.matches(record.mvec))
        || images.depth.is_some_and(|i| !i.matches(record.depth))
    {
        return Err("AMD ingress image metadata does not belong to this evaluate".into());
    }
    let render = record.render_size(images.colour.extent());
    let crop = record.crop(images.colour.extent(), images.motion.map(Image::extent), images.depth.map(Image::extent))?;
    let input = images.colour.region(crop.map_or(Rect::whole(images.colour.extent()), |c| c.colour))?;
    let colour = match placement {
        Placement::BeforeUpscaler => input,
        Placement::AfterUpscaler => {
            let output = images.output.ok_or("AMD ingress has no tracked evaluate output")?;
            output.region(record.output_crop(output.extent())?.unwrap_or_else(|| Rect::whole(output.extent())))?
        }
    };
    // mvec_rect follows MVLowRes/output size even when colour covers its whole
    // allocation. Calling crop alone loses that distinction for whole colour.
    let motion = images.motion.and_then(|i| record.mvec_rect(images.colour.extent(), i.extent()).map(|r| i.region(r))).transpose()?;
    let depth = images
        .depth
        .and_then(|i| {
            let rect = Rect { at: record.depth_base, size: render };
            rect.fits(i.extent()).then(|| i.region(rect))
        })
        .transpose()?;
    if record.jitter.iter().any(|v| !v.is_finite()) {
        return Err("AMD ingress received non-finite NGX jitter".into());
    }
    Ok(Resolved {
        feature: Feature { api: record.api, handle: record.handle, kind: record.feature },
        sequence: record.seq,
        colour,
        motion,
        depth,
        mv_units: record.mv_units(),
        render_size: [render.0, render.1],
        jitter: record.jitter,
        motion_jittered: record.create_flags & 4 != 0,
        depth_inverted: record.create_flags & 8 != 0,
        reset: record.reset,
        hdr: record.hdr(),
        exposure: record.exposure,
        paper_white_factor: record.paper_white_factor(),
    })
}
