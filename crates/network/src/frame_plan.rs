//! Neural Forge frame allocation order (AGPL-3.0-or-later).
//! Shared by admission and frame ownership so budget queries describe the exact
//! resources the frame creates, including both history and RR gain buffers.
use ash::vk;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ImageId {
    Colour,
    Encoded,
    Answer,
    HistoryA,
    HistoryB,
}
#[derive(Clone, Copy, Debug)]
pub struct Image {
    pub id: ImageId,
    pub extent: [u32; 2],
}
impl Image {
    pub fn info(&self) -> vk::ImageCreateInfo<'static> {
        vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(vk::Format::R16G16B16A16_SFLOAT)
            .extent(vk::Extent3D { width: self.extent[0], height: self.extent[1], depth: 1 })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST)
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BufferId {
    Parameters,
    Exposure,
    History,
    Motion,
    Histogram,
    Adaptation,
    Thumbnail,
    Partials,
    Decision,
    Answer,
    Gain,
    GainA,
    GainB,
}
#[derive(Clone, Copy, Debug)]
pub struct Buffer {
    pub id: BufferId,
    pub bytes: u64,
}
impl Buffer {
    pub fn info(&self) -> vk::BufferCreateInfo<'static> {
        let mut usage = vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::TRANSFER_SRC
            | vk::BufferUsageFlags::TRANSFER_DST
            | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS;
        if self.id == BufferId::Parameters {
            usage |= vk::BufferUsageFlags::UNIFORM_BUFFER;
        }
        vk::BufferCreateInfo::default().size(self.bytes).usage(usage)
    }
}
#[derive(Clone, Debug)]
pub struct Plan {
    pub images: [Image; 5],
    pub buffers: [Buffer; 13],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PassId {
    Encode,
    Preprocess,
    Composite,
    Exposure,
    Scene,
    Decide,
    Seed,
    Rr,
}
impl PassId {
    pub const ALL: [Self; 8] = [Self::Encode, Self::Preprocess, Self::Composite, Self::Exposure, Self::Scene, Self::Decide, Self::Seed, Self::Rr];
    pub fn shader(self) -> &'static str {
        match self {
            Self::Encode => "preupscale_encode",
            Self::Preprocess => "native_preprocess",
            Self::Composite => "native_composite",
            Self::Exposure => "preupscale_exposure",
            Self::Scene | Self::Decide => "preupscale_scene_cut",
            Self::Seed => "nr_before_seed",
            Self::Rr => "nr_before_rr_gain",
        }
    }
    pub fn specialized(self) -> bool {
        matches!(self, Self::Preprocess | Self::Composite | Self::Decide)
    }
    pub fn bindings(self, parity: bool) -> Vec<Descriptor> {
        use BufferId as B;
        use Descriptor as D;
        use ImageId as I;
        let current = if parity { I::HistoryB } else { I::HistoryA };
        let previous = if parity { I::HistoryA } else { I::HistoryB };
        match self {
            Self::Encode => vec![D::Image(I::Colour), D::Image(I::Encoded), D::Buffer(B::Exposure), D::Image(I::Answer)],
            Self::Preprocess | Self::Composite => vec![
                D::Image(I::Encoded),
                D::Sampled(previous),
                D::Buffer(B::Motion),
                D::Features,
                D::Uniform(B::Parameters),
                D::Buffer(B::History),
                D::Buffer(B::Exposure),
                D::Image(current),
                D::Buffer(B::Answer),
                D::Head,
                D::Buffer(B::History),
            ],
            Self::Exposure => vec![D::Image(I::Colour), D::Buffer(B::Histogram), D::Buffer(B::Adaptation), D::Buffer(B::Exposure)],
            Self::Scene | Self::Decide => {
                vec![D::Image(I::Encoded), D::Buffer(B::Thumbnail), D::Buffer(B::Partials), D::Buffer(B::Decision), D::Buffer(B::History)]
            }
            Self::Seed => vec![D::Buffer(B::Parameters), D::Buffer(B::History), D::Buffer(B::Exposure)],
            Self::Rr => vec![
                D::Image(I::Colour),
                D::Image(I::Encoded),
                D::Buffer(B::Exposure),
                D::Image(I::Answer),
                D::Buffer(B::GainA),
                D::Buffer(B::GainB),
                D::Buffer(B::Gain),
                D::Buffer(B::Motion),
                D::Buffer(B::History),
            ],
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Descriptor {
    Image(ImageId),
    Sampled(ImageId),
    Buffer(BufferId),
    Uniform(BufferId),
    Features,
    Head,
}
impl Descriptor {
    pub fn kind(self) -> vk::DescriptorType {
        match self {
            Self::Image(_) => vk::DescriptorType::STORAGE_IMAGE,
            Self::Sampled(_) => vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
            Self::Uniform(_) => vk::DescriptorType::UNIFORM_BUFFER,
            _ => vk::DescriptorType::STORAGE_BUFFER,
        }
    }
}
impl Plan {
    pub fn new(width: u32, height: u32) -> Result<Self, String> {
        if width == 0 || height == 0 {
            return Err("zero frame extent".into());
        }
        let pw = width.checked_add(width & 1).ok_or("frame width overflow")?;
        let ph = height.checked_add(height & 1).ok_or("frame height overflow")?;
        let pixels = u64::from(width) * u64::from(height);
        let answer = u64::from(pw).checked_mul(u64::from(ph)).and_then(|v| v.checked_mul(8)).ok_or("frame answer size overflow")?;
        let motion = pixels.checked_mul(8).ok_or("frame motion size overflow")?;
        let gain = pixels.checked_mul(4).ok_or("frame gain size overflow")?;
        let thumbnail = u64::from(width.div_ceil(8)) * u64::from(height.div_ceil(8));
        Ok(Self {
            images: [
                Image { id: ImageId::Colour, extent: [width, height] },
                Image { id: ImageId::Encoded, extent: [pw, ph] },
                Image { id: ImageId::Answer, extent: [pw, ph] },
                Image { id: ImageId::HistoryA, extent: [width, height] },
                Image { id: ImageId::HistoryB, extent: [width, height] },
            ],
            buffers: [
                Buffer { id: BufferId::Parameters, bytes: 240 },
                Buffer { id: BufferId::Exposure, bytes: 16 },
                Buffer { id: BufferId::History, bytes: 32 },
                Buffer { id: BufferId::Motion, bytes: motion },
                Buffer { id: BufferId::Histogram, bytes: 2048 },
                Buffer { id: BufferId::Adaptation, bytes: 32 },
                Buffer { id: BufferId::Thumbnail, bytes: thumbnail * 4 },
                Buffer { id: BufferId::Partials, bytes: thumbnail.div_ceil(256) * 4 },
                Buffer { id: BufferId::Decision, bytes: 16 },
                Buffer { id: BufferId::Answer, bytes: answer },
                Buffer { id: BufferId::Gain, bytes: gain },
                Buffer { id: BufferId::GainA, bytes: gain },
                Buffer { id: BufferId::GainB, bytes: gain },
            ]
            .map(|mut buffer: Buffer| {
                // Context::createBuffer retains a minimum 16-byte range, also
                // for one-pixel motion, gain and scene partial buffers.
                buffer.bytes = buffer.bytes.max(16);
                buffer
            }),
        })
    }
}
