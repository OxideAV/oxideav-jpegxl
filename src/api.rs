//! The image-crate contract surface: `probe` / `info` / `decode*` /
//! `encode*` over [`JxlImage`].
//!
//! Every function here is framework-free; the `registry` adapter calls
//! into these (one implementation).

use std::io::{Read, Write};
use std::time::Duration;

use crate::container::{self, MetadataKind, Signature};
use crate::enc_source::Pixels;
use crate::encoder::{AnimationSpec, ColourSpec, EncodeSpec};
use crate::error::{Error, Result};
use crate::image::{ColorInfo, ColorRange, JxlImage, Metadata, PixelFormat, Plane, RawFrame};
use crate::layer::{LayerBlend, LayerDispose, LayerRecord};
use crate::metadata_fdis::{
    ColourSpace, ExtraChannelType, ImageMetadataFdis, Primaries, TransferFunction,
};
use crate::options::{DecodeOptions, EncodeOptions};
use crate::{
    Opened, Prelude, SequenceFrame, SequenceMode, decode_sequence, frame_params, open,
    read_prelude_at_level, walk_frame_headers,
};

/// Cap on a Brotli-compressed (`brob`) metadata box's decompressed
/// size: Exif and XMP payloads larger than this are left out of
/// [`Metadata`] rather than decompressed.
const METADATA_BOX_CAP: usize = 64 << 20;

/// Animation parameters from the §A.6 `AnimationHeader`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct AnimationInfo {
    /// Ticks per second, as a `numerator / denominator` fraction
    /// (`tps_numerator`, `tps_denominator`).
    pub ticks_per_second: (u32, u32),
    /// Repeat count; `0` means loop forever.
    pub loops: u32,
}

impl AnimationInfo {
    /// `ticks_per_second = numerator / denominator`, repeated `loops`
    /// times (`0` = forever).
    pub fn new(numerator: u32, denominator: u32, loops: u32) -> Self {
        Self {
            ticks_per_second: (numerator, denominator),
            loops,
        }
    }

    /// Duration of `ticks` animation ticks.
    pub fn tick_duration(&self, ticks: u32) -> Duration {
        let (num, den) = self.ticks_per_second;
        if num == 0 {
            return Duration::ZERO;
        }
        // seconds = ticks × den / num
        let nanos = u128::from(ticks) * u128::from(den) * 1_000_000_000u128 / u128::from(num);
        Duration::from_nanos(nanos.min(u128::from(u64::MAX)) as u64)
    }
}

/// Header-level description of a JPEG XL file, from `SizeHeader` /
/// `ImageMetadata` (plus the first `FrameHeader` for the sample layout)
/// — no pixels are decoded.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct ImageInfo {
    /// Width in pixels after the Table A.17 orientation transform (what
    /// [`decode`] returns).
    pub width: u32,
    /// Height in pixels after the orientation transform.
    pub height: u32,
    /// Layout [`decode`] produces.
    pub format: PixelFormat,
    /// Presented frame count: `1` for a still image (layers compose
    /// into one picture), the number of presented frames for an
    /// animation.
    pub frames: u32,
    /// Whether an alpha extra channel is declared.
    pub has_alpha: bool,
    /// Colour signalling (see [`ColorInfo`]).
    pub color: ColorInfo,
    /// Whether the codestream embeds an ICC profile.
    pub has_icc: bool,
    /// Whether the container carries an `Exif` box.
    pub has_exif: bool,
    /// Whether the container carries an `xml ` box.
    pub has_xmp: bool,
    /// Declared `bits_per_sample` (integer depth; see `float_sample`).
    pub bits_per_sample: u32,
    /// Whether the codestream declares floating-point samples. The
    /// decoder widens these to binary32, including alpha.
    pub float_sample: bool,
    /// Whether the codestream is XYB-encoded.
    pub xyb_encoded: bool,
    /// Table A.17 orientation code (1 = upright).
    pub orientation: u8,
    /// Number of extra channels (alpha included).
    pub num_extra_channels: u32,
    /// Animation parameters when `have_animation`.
    pub animation: Option<AnimationInfo>,
    /// Wrapping: raw codestream or ISOBMFF box file.
    pub signature: Signature,
    /// Whether a `jbrd` JPEG-reconstruction box is present (see
    /// [`crate::jpeg_reconstruct`]).
    pub has_jpeg_reconstruction: bool,
}

/// One frame of [`decode_all`].
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct Frame {
    /// The frame's pixels.
    pub image: JxlImage,
    /// Display duration from the frame header's `duration` ticks and
    /// the animation header's tick rate; `None` for non-animated files.
    pub delay: Option<Duration>,
    /// Position in the codestream's frame array.
    pub index: u32,
    /// Raw `duration` in animation ticks.
    pub ticks: u32,
    /// Crop offset in sample-grid space (non-zero only when
    /// [`DecodeOptions::coalesce`] is `false`).
    pub x: i32,
    /// See `x`.
    pub y: i32,
    /// Whether the frame is presented (`duration > 0 || is_last`);
    /// always `true` when coalescing.
    pub presented: bool,
    /// The frame as a layer of the image canvas: set by the layer
    /// decode mode ([`DecodeOptions::layers`]), where `image` holds
    /// the record's `width × height` rather than the canvas; read by
    /// [`encode_all`], which then writes the frame as that
    /// sub-rectangle with its blending and disposal (see
    /// [`crate::layer`]). `None`: the frame is the whole canvas.
    pub layer: Option<LayerRecord>,
}

impl Frame {
    /// A presented frame holding `image` with no timing (`delay`
    /// `None`, zero ticks, index 0, no offset).
    pub fn new(image: JxlImage) -> Self {
        Self {
            image,
            delay: None,
            index: 0,
            ticks: 0,
            x: 0,
            y: 0,
            presented: true,
            layer: None,
        }
    }

    /// Builder: set `layer`.
    pub fn with_layer(mut self, layer: impl Into<Option<LayerRecord>>) -> Self {
        self.layer = layer.into();
        self
    }

    /// Builder: set `delay`.
    pub fn with_delay(mut self, delay: impl Into<Option<Duration>>) -> Self {
        self.delay = delay.into();
        self
    }

    /// Builder: set `ticks`.
    pub fn with_ticks(mut self, ticks: u32) -> Self {
        self.ticks = ticks;
        self
    }

    /// Builder: set `index`.
    pub fn with_index(mut self, index: u32) -> Self {
        self.index = index;
        self
    }
}

/// Signature sniff: the `FF 0A` codestream signature or the 12-byte
/// ISOBMFF `JXL ` signature box. Allocation-free; `false` on short
/// input.
pub fn probe(bytes: &[u8]) -> bool {
    container::detect(bytes).is_some()
}

/// Header-only inspection (see [`ImageInfo`]).
pub fn info(bytes: &[u8]) -> Result<ImageInfo> {
    let opened = open(bytes)?;
    let prelude = read_prelude_at_level(&opened.codestream, opened.level())?;
    let md = &prelude.metadata;
    let (width, height) = oriented_size(&prelude);
    let bytes_per_sample = first_frame_bytes_per_sample(&opened, &prelude);
    let has_alpha = alpha_channel_index(md).is_some();
    let format = match transcode_layout(&opened, &prelude) {
        Some(t) => t.format,
        None => PixelFormat::for_layout(colour_channels(md), has_alpha, bytes_per_sample)?,
    };
    let frames = if md.have_animation {
        walk_frame_headers(&opened.codestream, &prelude)?
            .presented
            .max(1)
    } else {
        1
    };
    let (has_exif, has_xmp, has_jbrd) = match &opened.file {
        Some(f) => (
            f.metadata.iter().any(|m| m.kind == MetadataKind::Exif),
            f.metadata.iter().any(|m| m.kind == MetadataKind::Xml),
            f.jbrd.is_some(),
        ),
        None => (false, false, false),
    };
    Ok(ImageInfo {
        width,
        height,
        format,
        frames,
        has_alpha,
        color: color_info(md),
        has_icc: md.colour_encoding.want_icc,
        has_exif,
        has_xmp,
        bits_per_sample: md.bit_depth.bits_per_sample,
        float_sample: md.bit_depth.float_sample,
        xyb_encoded: md.xyb_encoded,
        orientation: md.orientation,
        num_extra_channels: md.num_extra_channels,
        animation: animation_info(md),
        signature: opened.signature,
        has_jpeg_reconstruction: has_jbrd,
    })
}

/// Storage width of the decoded samples: one byte through 8 bits,
/// two through 16, four for floating-point samples — whatever the
/// frame encoding. A depth the decoder has no storage for reads as two
/// bytes here (`info` still describes the file; decoding reports it).
fn first_frame_bytes_per_sample(_opened: &crate::Opened<'_>, prelude: &Prelude) -> usize {
    crate::sample_store(&prelude.metadata).map_or(2, |s| s.bytes())
}

/// FrameHeader + TOC of the first frame and the byte offset (into the
/// codestream) of its first TOC section; `None` when the header does
/// not parse (the decode paths report the error).
fn first_frame_header(
    opened: &crate::Opened<'_>,
    prelude: &Prelude,
) -> Option<(crate::frame_header::FrameHeader, crate::toc::Toc, usize)> {
    let params = frame_params(prelude);
    let slice = opened.codestream.get(prelude.frames_offset..)?;
    let mut br = crate::bitreader::BitReader::new(slice);
    let (fh, toc) = crate::read_frame_header_and_toc(&mut br, &params, slice).ok()?;
    Some((fh, toc, prelude.frames_offset + br.bytes_consumed()))
}

/// The native planar layout of a losslessly recompressed JPEG, decided
/// from headers alone: a still (no animation), identity orientation, no
/// extra channels, RGB colour space, whose single frame is `kVarDCT +
/// do_YCbCr` (a JPEG transcode) with luma at full resolution and both
/// chroma channels on one lattice. Such a file decodes to the JPEG's
/// own YCbCr planes (`YuvJ444P` / `YuvJ422P` / `YuvJ420P` / `Yuv440P`,
/// README "Supported layouts"); everything else goes through the
/// generic frame pipeline (RGB output).
struct TranscodeLayout {
    format: PixelFormat,
    fh: crate::frame_header::FrameHeader,
    toc: crate::toc::Toc,
    /// Codestream offset of the frame's first TOC section.
    frame_bytes_offset: usize,
}

fn transcode_layout(opened: &crate::Opened<'_>, prelude: &Prelude) -> Option<TranscodeLayout> {
    let md = &prelude.metadata;
    if md.have_animation
        || md.orientation > 1
        || md.num_extra_channels != 0
        || md.xyb_encoded
        || md.colour_encoding.colour_space != ColourSpace::Rgb
    {
        return None;
    }
    let (fh, toc, frame_bytes_offset) = first_frame_header(opened, prelude)?;
    if fh.encoding != crate::frame_header::Encoding::VarDct
        || !fh.do_ycbcr
        || !fh.is_last
        || fh.have_crop
        || fh.frame_type != crate::frame_header::FrameType::Regular
        || fh.width != prelude.size.width
        || fh.height != prelude.size.height
    {
        return None;
    }
    let shifts = fh.jpeg_upsampling_shifts();
    if shifts[1] != (0, 0) || shifts[0] != shifts[2] {
        return None;
    }
    let format = match shifts[0] {
        (0, 0) => PixelFormat::YuvJ444P,
        (1, 0) => PixelFormat::YuvJ422P,
        (1, 1) => PixelFormat::YuvJ420P,
        (0, 1) => PixelFormat::Yuv440P,
        _ => return None,
    };
    Some(TranscodeLayout {
        format,
        fh,
        toc,
        frame_bytes_offset,
    })
}

/// Decode a [`transcode_layout`] file to its planar YCbCr image.
fn decode_transcode_image(
    opened: &crate::Opened<'_>,
    prelude: &Prelude,
    layout: &TranscodeLayout,
    pts: Option<i64>,
    with_metadata: bool,
) -> Result<JxlImage> {
    let md = &prelude.metadata;
    let frame_bytes = opened
        .codestream
        .get(layout.frame_bytes_offset..)
        .ok_or_else(|| Error::invalid("jxl decoder: frame data start past codestream end"))?;
    let tc = crate::jpeg_reconstruct::decode_transcoded_frame(
        &layout.fh,
        &layout.toc,
        md,
        frame_bytes,
        layout.fh.width,
        layout.fh.height,
        None,
    )?;
    let planes =
        crate::jpeg_pixels::planes_from_coefficients(&tc, layout.fh.width, layout.fh.height)?;
    let raw = planes.into_planar_frame(pts);
    let mut img = JxlImage::new(layout.fh.width, layout.fh.height, layout.format, raw.planes)?
        .with_color(color_info(md).with_matrix(ColorInfo::MATRIX_BT601))
        .with_bits_per_sample(8);
    if with_metadata {
        let mut meta = Metadata::new().with_gamma(gamma(md));
        meta.icc = prelude.icc.clone();
        container_metadata(opened.file.as_ref(), &mut meta);
        img.metadata = meta;
    }
    Ok(img)
}

/// What the framework demuxer publishes before any sample is decoded —
/// [`info`] with the layout made optional and the per-frame timing.
#[cfg(feature = "registry")]
pub(crate) struct Described {
    pub width: u32,
    pub height: u32,
    /// The contract layout, `None` when the channel set has none: the
    /// stream still opens, the decoder reports `Unsupported`.
    pub format: Option<PixelFormat>,
    pub color: ColorInfo,
    pub animation: Option<AnimationInfo>,
    /// FrameHeader `duration` in ticks of every presented frame, in
    /// order — one per frame `decode_all` returns. A single entry (`0`)
    /// for a still.
    pub durations: Vec<u32>,
    pub has_icc: bool,
    pub has_exif: bool,
    pub has_xmp: bool,
    /// Whether an alpha extra channel is declared.
    pub has_alpha: bool,
    /// The codestream ICC profile and the first `Exif` / `xml ` box
    /// payloads (the stream-level metadata blobs).
    pub metadata: Metadata,
}

/// Header-only walk for the framework demuxer (FrameHeader + TOC of
/// every frame, no section decode). Only an `Unsupported` layout
/// verdict is absorbed — malformed input is an error here as in
/// [`info`].
#[cfg(feature = "registry")]
pub(crate) fn describe(bytes: &[u8]) -> Result<Described> {
    let opened = open(bytes)?;
    let prelude = read_prelude_at_level(&opened.codestream, opened.level())?;
    let md = &prelude.metadata;
    let (width, height) = oriented_size(&prelude);
    let bytes_per_sample = first_frame_bytes_per_sample(&opened, &prelude);
    let has_alpha = alpha_channel_index(md).is_some();
    let format = match transcode_layout(&opened, &prelude) {
        Some(t) => Some(t.format),
        None => match PixelFormat::for_layout(colour_channels(md), has_alpha, bytes_per_sample) {
            Ok(f) => Some(f),
            Err(Error::Unsupported(_)) => None,
            Err(e) => return Err(e),
        },
    };
    let durations = if md.have_animation {
        let walk = walk_frame_headers(&opened.codestream, &prelude)?;
        if walk.durations.is_empty() {
            vec![0]
        } else {
            walk.durations
        }
    } else {
        vec![0]
    };
    let (has_exif, has_xmp) = match &opened.file {
        Some(f) => (
            f.metadata.iter().any(|m| m.kind == MetadataKind::Exif),
            f.metadata.iter().any(|m| m.kind == MetadataKind::Xml),
        ),
        None => (false, false),
    };
    let mut metadata = Metadata::new().with_gamma(gamma(md));
    metadata.icc = prelude.icc.clone();
    container_metadata(opened.file.as_ref(), &mut metadata);
    Ok(Described {
        width,
        height,
        format,
        color: color_info(md),
        animation: animation_info(md),
        durations,
        has_icc: md.colour_encoding.want_icc,
        has_exif,
        has_xmp,
        has_alpha,
        metadata,
    })
}

/// Decode the primary image (the first presented frame, composed onto
/// the image canvas and oriented) with default options.
pub fn decode(bytes: &[u8]) -> Result<JxlImage> {
    decode_with(bytes, &DecodeOptions::default())
}

/// [`decode`] with limits / strictness.
pub fn decode_with(bytes: &[u8], opts: &DecodeOptions) -> Result<JxlImage> {
    let opened = open(bytes)?;
    let prelude = read_prelude_at_level(&opened.codestream, opened.level())?;
    let transcode = transcode_layout(&opened, &prelude);
    check_limits(&prelude, opts, transcode.as_ref().map(|t| t.format))?;
    if opts.strict {
        check_trailing(&opened, &prelude)?;
    }
    if let Some(t) = &transcode {
        return decode_transcode_image(&opened, &prelude, t, None, true);
    }
    let mut seq = crate::par::with_decode_threads(opts.threads, || {
        decode_sequence(
            &opened.codestream,
            &prelude,
            None,
            SequenceMode::FirstPresented,
        )
    })?;
    let frame = seq
        .frames
        .pop()
        .ok_or_else(|| Error::invalid("jxl decoder: no presentable frame"))?;
    pack_frame(
        frame.frame,
        frame.bytes_per_sample,
        &prelude,
        opened.file.as_ref(),
        true,
    )
}

/// Decode to tightly packed RGB8 (alpha dropped, grey replicated).
pub fn decode_rgb8(bytes: &[u8]) -> Result<crate::RgbImage> {
    let img = decode(bytes)?;
    Ok(crate::RgbImage::new(
        img.width,
        img.height,
        img.try_to_rgb8()?,
    ))
}

/// Decode to tightly packed RGBA8 (alpha 255 when the image has none).
pub fn decode_rgba8(bytes: &[u8]) -> Result<crate::RgbaImage> {
    let img = decode(bytes)?;
    Ok(crate::RgbaImage::new(
        img.width,
        img.height,
        img.try_to_rgba8()?,
    ))
}

/// Decode every presented frame (animations: in display order,
/// §C.2-composed) with default options. A still image yields one frame.
pub fn decode_all(bytes: &[u8]) -> Result<Vec<Frame>> {
    decode_all_with(bytes, &DecodeOptions::default())
}

/// [`decode_all`] with options. With [`DecodeOptions::coalesce`] off,
/// every frame of the array is returned un-composed at its own
/// frame-rectangle geometry (see [`Frame::x`]); with
/// [`DecodeOptions::layers`] on, every presented frame is returned as
/// a layer of the canvas (see [`Frame::layer`]).
pub fn decode_all_with(bytes: &[u8], opts: &DecodeOptions) -> Result<Vec<Frame>> {
    let opened = open(bytes)?;
    let prelude = read_prelude_at_level(&opened.codestream, opened.level())?;
    let transcode = transcode_layout(&opened, &prelude);
    check_limits(&prelude, opts, transcode.as_ref().map(|t| t.format))?;
    if opts.strict {
        check_trailing(&opened, &prelude)?;
    }
    if let Some(t) = &transcode {
        // A transcode is one presented full frame: the same planar image
        // `decode` returns, in either coalescing mode.
        let image = decode_transcode_image(&opened, &prelude, t, None, true)?;
        let layer = opts.layers.then(|| {
            LayerRecord::new(image.width, image.height)
                .with_canvas(image.width, image.height)
                .with_blend(LayerBlend::Source)
                .with_dispose(LayerDispose::None)
        });
        return Ok(vec![Frame {
            image,
            delay: None,
            index: 0,
            ticks: 0,
            x: 0,
            y: 0,
            presented: true,
            layer,
        }]);
    }
    let (canvas_width, canvas_height) = oriented_size(&prelude);
    let mode = if opts.layers {
        SequenceMode::PresentedLayers
    } else if opts.coalesce {
        SequenceMode::Coalesced
    } else {
        SequenceMode::Layers
    };
    let seq = crate::par::with_decode_threads(opts.threads, || {
        decode_sequence(&opened.codestream, &prelude, None, mode)
    })?;
    let anim = animation_info(&prelude.metadata);
    let mut out = Vec::with_capacity(seq.frames.len());
    for (i, f) in seq.frames.into_iter().enumerate() {
        let SequenceFrame {
            frame,
            bytes_per_sample,
            duration,
            index,
            x0,
            y0,
            presented,
            layer,
        } = f;
        // Metadata rides on the first frame only (one ICC / Exif / XMP
        // per file).
        let image = pack_frame(
            frame,
            bytes_per_sample,
            &prelude,
            opened.file.as_ref(),
            i == 0,
        )?;
        let layer = layer.map(|(blend, dispose)| {
            LayerRecord::new(image.width, image.height)
                .with_canvas(canvas_width, canvas_height)
                .with_offset(x0, y0)
                .with_blend(blend)
                .with_dispose(dispose)
        });
        out.push(Frame {
            image,
            delay: anim.map(|a| a.tick_duration(duration)),
            index,
            ticks: duration,
            x: x0,
            y: y0,
            presented,
            layer,
        });
    }
    Ok(out)
}

/// Read `r` to end and [`decode`] it.
pub fn decode_from<R: Read>(mut r: R) -> Result<JxlImage> {
    let mut buf = Vec::new();
    r.read_to_end(&mut buf)?;
    decode(&buf)
}

/// One picture as the encoder wants it: a view of its packed samples
/// (grey or R, G, B, then alpha), the sample depth and the codestream
/// colour description.
struct EncodeInput<'a> {
    pixels: Pixels<'a>,
    grey: bool,
    alpha: bool,
    bits: u32,
    colour: ColourSpec,
}

/// Describe a [`JxlImage`] to the encoder. Only the packed grey / RGB
/// layouts (8- and 16-bit) are encoder inputs; the planar YCbCr
/// transcode layouts are refused by type rather than converted. The
/// samples are read in place, a group at a time.
fn encode_input(image: &JxlImage) -> Result<EncodeInput<'_>> {
    let fmt = image.format;
    let (grey, alpha) = match fmt {
        PixelFormat::Gray8 | PixelFormat::Gray16Le => (true, false),
        PixelFormat::Ya8 | PixelFormat::Ya16Le => (true, true),
        PixelFormat::Rgb24 | PixelFormat::Rgb48Le => (false, false),
        PixelFormat::Rgba | PixelFormat::Rgba64Le => (false, true),
        other => {
            return Err(Error::unsupported(format!(
                "JPEG XL encoder: {other:?} is not an encoder input layout (packed Gray8 / Ya8 / \
                 Rgb24 / Rgba and their 16-bit forms are)"
            )));
        }
    };
    let bytes = fmt.bytes_per_sample();
    let channels_n = fmt.channels();
    let bits = u32::from(image.bits_per_sample);
    if bits == 0 || bits > 16 || bits > (bytes as u32) * 8 {
        return Err(Error::invalid(format!(
            "JPEG XL encoder: bits_per_sample {bits} does not fit {fmt:?}"
        )));
    }
    let width = image.width as usize;
    let height = image.height as usize;
    let plane = image
        .planes
        .first()
        .ok_or_else(|| Error::invalid("JPEG XL encoder: image has no plane"))?;
    let row = width * channels_n * bytes;
    if width == 0 || height == 0 {
        return Err(Error::invalid("JXL encoder: zero image dimension"));
    }
    if plane.stride < row || plane.data.len() < plane.stride * (height - 1) + row {
        return Err(Error::invalid(
            "JPEG XL encoder: plane too short for the geometry",
        ));
    }
    let colour = match &image.metadata.icc {
        Some(icc) => ColourSpec::Icc(icc.clone()),
        None => ColourSpec::from_color_info(&image.color),
    };
    Ok(EncodeInput {
        pixels: Pixels::Packed {
            data: &plane.data,
            stride: plane.stride,
            channels: channels_n,
            bytes,
        },
        grey,
        alpha,
        bits,
        colour,
    })
}

fn encode_spec(
    input: &EncodeInput<'_>,
    (width, height): (u32, u32),
    opts: &EncodeOptions,
    animation: Option<AnimationSpec>,
) -> EncodeSpec {
    // Lossy requests go to VarDCT whenever the picture qualifies (8-bit
    // sRGB); everything else — and `modular` on request — keeps the
    // Modular coder, quantised below quality 100.
    let distance = match opts.distance {
        Some(d) if d > 0.0 => Some(d),
        Some(_) => None,
        None if opts.quality < 100 => Some(crate::vardct_enc::distance_for_quality(opts.quality)),
        None => None,
    };
    let vardct_distance = distance
        .filter(|_| !opts.modular && crate::encoder::vardct_applies(input.bits, &input.colour));
    // A distance without a quality still means lossy on the Modular
    // fallback: map it back onto the quality ladder.
    let quality = match (opts.distance, vardct_distance) {
        (Some(d), None) if d > 0.0 => (100.0 - d * 10.0).clamp(0.0, 99.0) as u8,
        (Some(_), None) => 100,
        _ => opts.quality.min(100),
    };
    EncodeSpec {
        width,
        height,
        bits: input.bits,
        grey: input.grey,
        alpha: input.alpha,
        colour: input.colour.clone(),
        animation,
        quality,
        group_size_shift: u32::from(opts.group_size_shift.min(3)),
        effort: opts.effort,
        vardct_distance,
        threads: opts.threads,
        vardct_transform: None,
        patches: opts.patches,
        lz77: opts.lz77,
        exact_when_smaller: opts.patches,
    }
}

/// Box the codestream when the metadata needs a box (or the options
/// ask for the container).
fn finish_file(codestream: Vec<u8>, meta: &Metadata, opts: &EncodeOptions) -> Result<Vec<u8>> {
    if opts.container || meta.exif.is_some() || meta.xmp.is_some() {
        crate::encoder::wrap_container(&codestream, meta.exif.as_deref(), meta.xmp.as_deref())
    } else {
        Ok(codestream)
    }
}

/// Encode one picture (Modular, lossless at the default quality 100).
///
/// The output is a bare codestream, or the 18181-2 box file when the
/// image's [`Metadata`] carries Exif / XMP (written as `Exif` / `xml `
/// boxes) or [`EncodeOptions::container`] is set; an ICC profile is
/// embedded in the codestream (E.4) and the enumerated colour
/// description otherwise comes from [`JxlImage::color`]. Only the
/// packed grey / RGB layouts are accepted — a planar YCbCr transcode
/// layout is `Error::Unsupported`.
pub fn encode(image: &JxlImage, opts: &EncodeOptions) -> Result<Vec<u8>> {
    let input = encode_input(image)?;
    let spec = encode_spec(&input, (image.width, image.height), opts, None);
    let cs = crate::encoder::encode_frames(
        &spec,
        std::iter::once(crate::encoder::FrameSource::new(input.pixels, 0)),
    )?;
    finish_file(cs, &image.metadata, opts)
}

/// [`encode`] of a tightly packed RGB8 picture.
pub fn encode_rgb8(width: u32, height: u32, rgb: &[u8], opts: &EncodeOptions) -> Result<Vec<u8>> {
    encode(&JxlImage::from_rgb8(width, height, rgb.to_vec())?, opts)
}

/// [`encode`] of a tightly packed RGBA8 picture.
pub fn encode_rgba8(width: u32, height: u32, rgba: &[u8], opts: &EncodeOptions) -> Result<Vec<u8>> {
    encode(&JxlImage::from_rgba8(width, height, rgba.to_vec())?, opts)
}

/// [`encode`] into a writer.
pub fn encode_to<W: Write>(image: &JxlImage, opts: &EncodeOptions, mut w: W) -> Result<()> {
    let bytes = encode(image, opts)?;
    w.write_all(&bytes)?;
    Ok(())
}

/// Encode an animation: one frame per input picture with the
/// `AnimationHeader` of [`EncodeOptions::animation`] (or a 1000 Hz
/// tick, millisecond delays and an endless loop). Every frame must
/// share the first frame's layout and depth, and — unless it is a
/// layer — its geometry (`Error::Unsupported` names the mismatch);
/// metadata (ICC / Exif / XMP) is taken from the first frame. A single
/// frame is a still, as with [`encode`].
///
/// A frame with a [`Frame::layer`] record is written as that
/// sub-rectangle of the canvas with the record's blending and disposal
/// (see [`crate::layer`] for the mapping onto frame headers). The
/// canvas is the first non-zero canvas size the records state, else
/// the first frame's own size; frames without a record are whole
/// canvases that replace it and stay. With no record anywhere the
/// output is what it was before layers existed.
pub fn encode_all(frames: &[Frame], opts: &EncodeOptions) -> Result<Vec<u8>> {
    encode_layers(frames, opts, false)
}

/// [`encode_all`]; `name_disposal` also writes each layer's disposal
/// as its frame name ([`crate::encoder::DISPOSE_NAMES`]) — what the
/// registry encoder does for the lone layer of a packet, whose frame
/// header has no field for it.
pub(crate) fn encode_layers(
    frames: &[Frame],
    opts: &EncodeOptions,
    name_disposal: bool,
) -> Result<Vec<u8>> {
    let Some(first) = frames.first() else {
        return Err(Error::invalid("JPEG XL encoder: no frame to encode"));
    };
    let layered = frames.iter().any(|f| f.layer.is_some());
    if frames.len() == 1 && !layered {
        return encode(&first.image, opts);
    }
    let (anim, ticks): (AnimationSpec, Vec<u32>) = match opts.animation {
        Some(a) => (
            AnimationSpec {
                tps_numerator: a.ticks_per_second.0,
                tps_denominator: a.ticks_per_second.1,
                num_loops: a.loops,
            },
            frames.iter().map(|f| f.ticks).collect(),
        ),
        None => (
            AnimationSpec {
                tps_numerator: 1000,
                tps_denominator: 1,
                num_loops: 0,
            },
            frames
                .iter()
                .map(|f| {
                    f.delay
                        .map(|d| {
                            (d.as_secs_f64() * 1000.0)
                                .round()
                                .clamp(0.0, f64::from(u32::MAX)) as u32
                        })
                        .unwrap_or(100)
                })
                .collect(),
        ),
    };
    let canvas = frames
        .iter()
        .filter_map(|f| f.layer)
        .find(|l| l.canvas_width != 0 && l.canvas_height != 0)
        .map_or((first.image.width, first.image.height), |l| {
            (l.canvas_width, l.canvas_height)
        });
    let first_input = encode_input(&first.image)?;
    let animation = (frames.len() > 1).then_some(anim);
    let spec = encode_spec(&first_input, canvas, opts, animation);
    let last = frames.len() - 1;
    // The frame fields of every layer, and the clearing frames the
    // background disposals need (their samples live here while the
    // frame list below views them).
    let mut steps = Vec::with_capacity(if layered { frames.len() } else { 0 });
    let mut clears: Vec<Vec<Vec<i32>>> = Vec::new();
    if layered {
        for (i, f) in frames.iter().enumerate() {
            let img = &f.image;
            let record = match f.layer {
                Some(l) => {
                    if (l.width, l.height) != (img.width, img.height) {
                        return Err(Error::invalid(format!(
                            "JPEG XL encoder: frame {i} is {}×{}, its layer record says {}×{}",
                            img.width, img.height, l.width, l.height
                        )));
                    }
                    if (l.canvas_width != 0 && l.canvas_width != canvas.0)
                        || (l.canvas_height != 0 && l.canvas_height != canvas.1)
                    {
                        return Err(Error::unsupported(format!(
                            "JPEG XL encoder: frame {i} is on a {}×{} canvas, the animation's is \
                             {}×{} — an animation has one canvas",
                            l.canvas_width, l.canvas_height, canvas.0, canvas.1
                        )));
                    }
                    l
                }
                // A whole canvas that replaces what is there and stays.
                None => LayerRecord::new(img.width, img.height)
                    .with_blend(LayerBlend::Source)
                    .with_dispose(LayerDispose::None),
            };
            if f.layer.is_none() && (img.width, img.height) != canvas {
                return Err(Error::unsupported(format!(
                    "JPEG XL encoder: frame {i} is {}×{} without a layer record, the canvas is \
                     {}×{}",
                    img.width, img.height, canvas.0, canvas.1
                )));
            }
            let mut step = crate::encoder::plan_layer(
                canvas,
                (record.x, record.y, record.width, record.height),
                record.blend == LayerBlend::Over,
                first_input.alpha,
                record.dispose,
                i == last,
            );
            if name_disposal {
                step.placement.name = crate::encoder::DISPOSE_NAMES
                    .iter()
                    .find(|(d, _)| *d == record.dispose)
                    .map_or("", |(_, name)| name);
            }
            if let Some(c) = step.clear {
                clears.push(crate::encoder::fill_planes(
                    c.width,
                    c.height,
                    &vec![0; spec_channels(&first_input)],
                ));
            }
            steps.push(step);
        }
    }
    let mut clears = clears.iter();
    let mut inputs = Vec::with_capacity(frames.len() + clears.len());
    for (i, f) in frames.iter().enumerate() {
        let img = &f.image;
        if img.format != first.image.format
            || img.bits_per_sample != first.image.bits_per_sample
            || (!layered && (img.width, img.height) != canvas)
        {
            return Err(Error::unsupported(format!(
                "JPEG XL encoder: frame {i} is {}×{} {:?} at {} bits, frame 0 is {}×{} {:?} at {} bits — \
                 an animation has one geometry",
                img.width,
                img.height,
                img.format,
                img.bits_per_sample,
                first.image.width,
                first.image.height,
                first.image.format,
                first.image.bits_per_sample
            )));
        }
        let pixels = if i == 0 {
            first_input.pixels
        } else {
            encode_input(img)?.pixels
        };
        let step = steps.get(i);
        inputs.push(crate::encoder::FrameSource {
            pixels,
            duration: ticks[i],
            placement: step.map(|s| s.placement),
        });
        if let Some(c) = step.and_then(|s| s.clear) {
            let planes = clears.next().expect("one plane set per clearing frame");
            inputs.push(crate::encoder::FrameSource {
                pixels: Pixels::Planes {
                    planes,
                    width: c.width as usize,
                },
                duration: 0,
                placement: Some(c),
            });
        }
    }
    let cs = crate::encoder::encode_frames(&spec, inputs.into_iter())?;
    finish_file(cs, &first.image.metadata, opts)
}

/// Channels of the codestream an [`EncodeInput`] describes.
fn spec_channels(input: &EncodeInput<'_>) -> usize {
    usize::from(!input.grey) * 2 + 1 + usize::from(input.alpha)
}

/// Parse the committee-draft (2019) `SizeHeader` + `ImageMetadata`
/// preamble. The 2024 bundle layout is [`crate::probe_fdis`]; the
/// contract-level header view is [`info`].
pub fn headers(input: &[u8]) -> Result<crate::Headers> {
    crate::metadata::parse_headers(input)
}

/// Signature detection returning the wrapping kind.
#[deprecated(note = "use oxideav_jpegxl::probe (IMAGE_CRATE_API); container::detect for the kind")]
pub fn detect(data: &[u8]) -> Option<Signature> {
    container::detect(data)
}

// ---- helpers -----------------------------------------------------------

fn colour_channels(md: &ImageMetadataFdis) -> usize {
    if md.colour_encoding.colour_space == ColourSpace::Grey {
        1
    } else {
        3
    }
}

/// Index (among the extra channels) of the first alpha channel.
fn alpha_channel_index(md: &ImageMetadataFdis) -> Option<usize> {
    md.extra_channel_info
        .iter()
        .position(|ec| ec.kind == ExtraChannelType::Alpha)
}

/// Image size after the orientation transform (5..=8 transpose).
fn oriented_size(prelude: &Prelude) -> (u32, u32) {
    let (w, h) = (prelude.size.width, prelude.size.height);
    if prelude.metadata.orientation >= 5 {
        (h, w)
    } else {
        (w, h)
    }
}

fn animation_info(md: &ImageMetadataFdis) -> Option<AnimationInfo> {
    if !md.have_animation {
        return None;
    }
    md.animation.map(|a| AnimationInfo {
        ticks_per_second: (a.tps_numerator, a.tps_denominator),
        loops: a.num_loops,
    })
}

/// [`ColorInfo`] from the §A.6 `ColourEncoding`. The enum values are
/// H.273 code points by construction (Tables A.9 – A.12); `Custom`
/// primaries map to unspecified (2), a `have_gamma` transfer to
/// unspecified with the exponent in [`Metadata::gamma`]. With an ICC
/// profile the enumerated fields are not meaningful and only the
/// (always full) range is reported.
pub(crate) fn color_info(md: &ImageMetadataFdis) -> ColorInfo {
    let ce = &md.colour_encoding;
    if ce.want_icc {
        return ColorInfo::unspecified().with_range(ColorRange::Full);
    }
    let primaries = match ce.primaries {
        Primaries::SRgb => ColorInfo::PRIMARIES_BT709,
        Primaries::P2100 => ColorInfo::PRIMARIES_BT2100,
        Primaries::P3 => ColorInfo::PRIMARIES_P3,
        Primaries::Custom => ColorInfo::UNSPECIFIED,
    };
    let transfer = if ce.tf.have_gamma {
        ColorInfo::UNSPECIFIED
    } else {
        match ce.tf.transfer_function {
            TransferFunction::Bt709 => 1,
            TransferFunction::Unknown => 2,
            TransferFunction::Linear => 8,
            TransferFunction::SRgb => 13,
            TransferFunction::Pq => 16,
            TransferFunction::Dci => 17,
            TransferFunction::Hlg => 18,
        }
    };
    ColorInfo::new(
        ColorRange::Full,
        primaries,
        transfer,
        ColorInfo::MATRIX_IDENTITY,
    )
}

fn gamma(md: &ImageMetadataFdis) -> Option<f32> {
    let ce = &md.colour_encoding;
    if ce.want_icc || !ce.tf.have_gamma {
        return None;
    }
    Some(ce.tf.gamma as f32 / 10_000_000.0)
}

/// Exif / XMP from the container boxes (first of each kind).
pub(crate) fn container_metadata(file: Option<&container::JxlFile<'_>>, meta: &mut Metadata) {
    let Some(file) = file else { return };
    for m in &file.metadata {
        match m.kind {
            MetadataKind::Exif if meta.exif.is_none() => {
                if let Ok(content) = m.content(METADATA_BOX_CAP) {
                    // 18181-2 Table 6: u32 `tiff header offset` then the
                    // Exif payload; expose the payload from its TIFF
                    // header onwards.
                    if content.len() >= 4 {
                        let off =
                            u32::from_be_bytes([content[0], content[1], content[2], content[3]])
                                as usize;
                        let start = 4usize.saturating_add(off).min(content.len());
                        meta.exif = Some(content[start..].to_vec());
                    }
                }
            }
            MetadataKind::Xml if meta.xmp.is_none() => {
                if let Ok(content) = m.content(METADATA_BOX_CAP) {
                    meta.xmp = Some(content.into_owned());
                }
            }
            _ => {}
        }
    }
}

/// Enforce [`DecodeOptions`] against the header geometry before any
/// pixel buffer exists. `max_bytes` is checked against the native
/// output size (`width × height × channels × bytes_per_sample`, alpha
/// included).
fn check_limits(
    prelude: &Prelude,
    opts: &DecodeOptions,
    planar: Option<PixelFormat>,
) -> Result<()> {
    let (w, h) = oriented_size(prelude);
    if let Some(mw) = opts.max_width
        && w > mw
    {
        return Err(Error::limit(format!("width {w} exceeds max_width {mw}")));
    }
    if let Some(mh) = opts.max_height
        && h > mh
    {
        return Err(Error::limit(format!("height {h} exceeds max_height {mh}")));
    }
    let pixels = u64::from(w) * u64::from(h);
    if let Some(mp) = opts.max_pixels
        && pixels > mp
    {
        return Err(Error::limit(format!(
            "{pixels} pixels exceed max_pixels {mp}"
        )));
    }
    let md = &prelude.metadata;
    let bytes = match planar {
        // Planar YCbCr: luma plus two chroma planes on their lattice.
        Some(f) => {
            let (hs, vs) = f.chroma_shift();
            let cw = u64::from(w).div_ceil(1 << hs);
            let ch = u64::from(h).div_ceil(1 << vs);
            pixels.saturating_add(cw.saturating_mul(ch).saturating_mul(2))
        }
        None => {
            let format = PixelFormat::for_layout(
                colour_channels(md),
                alpha_channel_index(md).is_some(),
                crate::sample_store(md).map_or(2, |s| s.bytes()),
            )?;
            pixels.saturating_mul(format.bytes_per_pixel() as u64)
        }
    };
    if let Some(mb) = opts.max_bytes
        && bytes > mb
    {
        return Err(Error::limit(format!(
            "decoded image of {bytes} bytes exceeds max_bytes {mb}"
        )));
    }
    if bytes > usize::MAX as u64 {
        return Err(Error::unsupported(format!(
            "decoded image of {bytes} bytes cannot be addressed on this platform"
        )));
    }
    Ok(())
}

/// `strict`: a raw codestream must end with its `is_last` frame.
fn check_trailing(opened: &Opened<'_>, prelude: &Prelude) -> Result<()> {
    if opened.signature != Signature::RawCodestream {
        return Ok(());
    }
    let walk = walk_frame_headers(&opened.codestream, prelude)?;
    let len = opened.codestream.len();
    if walk.end_offset < len {
        return Err(Error::invalid(format!(
            "jxl decoder: {} trailing byte(s) after the last frame",
            len - walk.end_offset
        )));
    }
    Ok(())
}

/// Interleave the per-channel planes of a decoded frame into the
/// contract's packed layout: colour channels (1 or 3) then the alpha
/// extra channel when the header declares one; other extra channels
/// (depth, spot colours, selection masks, …) are not carried.
pub(crate) fn pack_frame(
    mut frame: RawFrame,
    bytes: usize,
    prelude: &Prelude,
    file: Option<&container::JxlFile<'_>>,
    with_metadata: bool,
) -> Result<JxlImage> {
    let md = &prelude.metadata;
    let n_colour = colour_channels(md);
    if frame.planes.len() < n_colour {
        return Err(Error::invalid(format!(
            "jxl decoder: frame carries {} plane(s), {n_colour} colour channel(s) expected",
            frame.planes.len()
        )));
    }
    let p0 = &frame.planes[0];
    if p0.stride == 0 || p0.data.len() < p0.stride || !p0.stride.is_multiple_of(bytes) {
        return Err(Error::invalid("jxl decoder: degenerate plane geometry"));
    }
    let width = p0.stride / bytes;
    let height = p0.data.len() / p0.stride;
    if width == 0 || height == 0 || width > u32::MAX as usize || height > u32::MAX as usize {
        return Err(Error::invalid("jxl decoder: degenerate frame geometry"));
    }
    // A kGrey image may still arrive as three colour planes: the VarDCT
    // path and the §L.2.2 inverse XYB always produce (R, G, B). The
    // grey output is the GREEN plane — the luminance carrier of the
    // opsin matrix (R = G = B for genuinely grey content up to
    // quantisation; the same arbitration the Modular XYB path applies).
    let physical_colour = if n_colour == 1 && frame.planes.len() >= 3 {
        3
    } else {
        n_colour
    };
    let alpha_plane = alpha_channel_index(md)
        .map(|k| physical_colour + k)
        .filter(|&i| i < frame.planes.len());
    let format = PixelFormat::for_layout(n_colour, alpha_plane.is_some(), bytes)?;
    let grey_plane = usize::from(physical_colour == 3 && n_colour == 1);
    let plane_bytes = p0.stride * height;
    let y = &frame.planes[grey_plane];
    let data = match (n_colour, alpha_plane) {
        (1, None) => {
            // The selected grey plane is already tightly packed.
            if y.stride != p0.stride || y.data.len() < plane_bytes {
                return Err(Error::unsupported(
                    "jxl decoder: grey plane geometry differs from channel 0",
                ));
            }
            let mut data = frame.planes.swap_remove(grey_plane).data;
            data.truncate(plane_bytes);
            data
        }
        (1, Some(a)) if bytes == 4 => {
            // Float grey + alpha shares the registry's RGBA layout.
            interleave([y, y, y, &frame.planes[a]], p0.stride, height, bytes)?
        }
        (1, Some(a)) => interleave([y, &frame.planes[a]], p0.stride, height, bytes)?,
        (3, None) => interleave(
            [p0, &frame.planes[1], &frame.planes[2]],
            p0.stride,
            height,
            bytes,
        )?,
        (3, Some(a)) => interleave(
            [p0, &frame.planes[1], &frame.planes[2], &frame.planes[a]],
            p0.stride,
            height,
            bytes,
        )?,
        _ => unreachable!("for_layout validated the colour channel count"),
    };
    let declared = md.bit_depth.bits_per_sample.clamp(1, 16) as u8;
    let bits = match bytes {
        1 => declared.min(8),
        2 => declared,
        // Floats: the storage word.
        _ => 32,
    };
    let mut img = JxlImage::packed(width as u32, height as u32, format, data)?
        .with_color(color_info(md))
        .with_bits_per_sample(bits);
    if with_metadata {
        let mut meta = Metadata::new().with_gamma(gamma(md));
        meta.icc = prelude.icc.clone();
        container_metadata(file, &mut meta);
        img.metadata = meta;
    }
    Ok(img)
}

/// Combine tightly packed planes in one pass over the destination. Each
/// sample is an opaque little-endian word, including float bit patterns.
fn interleave<const N: usize>(
    planes: [&Plane; N],
    stride: usize,
    height: usize,
    bytes: usize,
) -> Result<Vec<u8>> {
    let plane_bytes = stride * height;
    for (c, p) in planes.iter().enumerate() {
        if p.stride != stride || p.data.len() < plane_bytes {
            return Err(Error::unsupported(format!(
                "jxl decoder: channel {c} geometry ({} × {} bytes) differs from channel 0 \
                 ({} × {height}); sub-sampled extra channels are not packed",
                p.stride,
                p.data.len(),
                stride
            )));
        }
    }
    let len = plane_bytes
        .checked_mul(N)
        .ok_or_else(|| Error::limit("packed frame size overflows usize"))?;
    let mut data = vec![0; len];
    fn pack<const N: usize, const B: usize>(planes: [&Plane; N], out: &mut [u8]) {
        let words = planes.map(|p| p.data.as_chunks::<B>().0);
        let pixels = out.as_chunks_mut::<B>().0.as_chunks_mut::<N>().0;
        for (i, pixel) in pixels.iter_mut().enumerate() {
            *pixel = std::array::from_fn(|c| words[c][i]);
        }
    }
    match bytes {
        1 => pack::<N, 1>(planes, &mut data),
        2 => pack::<N, 2>(planes, &mut data),
        4 => pack::<N, 4>(planes, &mut data),
        _ => unreachable!("for_layout validated the storage width"),
    }
    Ok(data)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn probe_is_total() {
        assert!(!probe(&[]));
        assert!(!probe(&[0xFF]));
        assert!(probe(&[0xFF, 0x0A]));
        assert!(!probe(&[0x89, b'P', b'N', b'G']));
        assert!(probe(&[
            0x00, 0x00, 0x00, 0x0C, b'J', b'X', b'L', b' ', 0x0D, 0x0A, 0x87, 0x0A
        ]));
    }

    #[test]
    fn tick_duration_uses_the_fraction() {
        let a = AnimationInfo {
            ticks_per_second: (1000, 1),
            loops: 0,
        };
        assert_eq!(a.tick_duration(250), Duration::from_millis(250));
        let b = AnimationInfo {
            ticks_per_second: (30000, 1001),
            loops: 0,
        };
        assert_eq!(b.tick_duration(1).as_nanos(), 33_366_666);
    }

    #[test]
    fn encode_round_trips_through_decode() {
        let mut data = Vec::new();
        for i in 0..(7 * 5 * 3) as u32 {
            data.push(((i * 37) ^ (i >> 2)) as u8);
        }
        let img = JxlImage::from_rgb8(7, 5, data).unwrap();
        let bytes = encode(&img, &EncodeOptions::default()).unwrap();
        assert!(probe(&bytes));
        assert_eq!(&bytes[..2], &[0xFF, 0x0A]);
        let back = decode(&bytes).unwrap();
        assert_eq!(back.format, PixelFormat::Rgb24);
        assert_eq!(back.as_bytes(), img.as_bytes());
        let mut sink = Vec::new();
        encode_to(&img, &EncodeOptions::default(), &mut sink).unwrap();
        assert_eq!(sink, bytes);
        assert_eq!(
            encode_rgb8(7, 5, img.as_bytes().unwrap(), &EncodeOptions::default()).unwrap(),
            bytes
        );
    }

    #[test]
    fn planar_layouts_are_refused_by_type() {
        let yuv = JxlImage::new(
            2,
            2,
            PixelFormat::YuvJ444P,
            vec![
                Plane::new(2, vec![0; 4]),
                Plane::new(2, vec![0; 4]),
                Plane::new(2, vec![0; 4]),
            ],
        )
        .unwrap();
        assert!(matches!(
            encode(&yuv, &EncodeOptions::default()),
            Err(Error::Unsupported(_))
        ));
    }

    #[test]
    fn info_and_decode_fail_cleanly_on_a_bare_signature() {
        assert!(matches!(info(&[0xFF, 0x0A]), Err(Error::InvalidData(_))));
        assert!(matches!(decode(&[0xFF, 0x0A]), Err(Error::InvalidData(_))));
        assert!(matches!(info(b"PNG!"), Err(Error::InvalidData(_))));
    }
}
