//! JPEG XL **encoder** — a Modular (Annex H) codestream writer.
//!
//! What it writes, in codestream order:
//!
//! * the signature, `SizeHeader` (D.2) and `ImageMetadata` (D.3) —
//!   integer samples at 1..=16 bits, grey or RGB, an optional alpha
//!   extra channel, the enumerated `ColourEncoding` (E.2) or an
//!   embedded ICC profile (E.4, written as one verbatim command so
//!   the profile bytes round-trip exactly), the `AnimationHeader`
//!   (D.3.4) for multi-frame input;
//! * one `kModular` frame per picture (F.2): no upsampling, no crop,
//!   `kReplace` blending, no restoration filter, `group_size_shift`
//!   from the options; one global MA tree (H.4.2) learned from the
//!   picture (`crate::modular_enc`: property splits, any of the
//!   fourteen predictors per leaf, the leaf `multiplier` as the
//!   quality quantiser — `1` = lossless) and the RCT (H.6.3) whose
//!   output is cheapest in front of three colour channels;
//! * the channel residuals (H.3), closed-loop quantised when
//!   `multiplier > 1`, entropy coded ([`crate::entropy_write`]) with
//!   clustered contexts and whichever of prefix codes and ANS is
//!   smaller; the whole picture in `GlobalModular` when it fits one
//!   group, else one `PassGroup` section per group (G.4.2) sharing the
//!   global tree.
//!
//! Everything produced here is decodable by [`crate::decode`] and
//! round-trips bit-exactly at quality 100 (the integration tests pin
//! that on every layout, and against a black-box decoder where one is
//! installed).

use crate::bitreader::U32Dist;
use crate::bitwriter::BitWriter;
use crate::enc_source::Pixels;
use crate::enc_transforms::{Transform, plan_transforms};
use crate::entropy_write::{
    Coding, EntropyCodes, HybridConfig, PackedSymbols, SymbolStats, ValueStats,
};
use crate::error::{Error, Result};
use crate::icc::icc_context;
use crate::image::ColorInfo;
use crate::modular_enc::{LearnParams, Section, encode_section_into, learn_tree_from};
pub use crate::options::Effort;

/// `U32(1 + u(9), 1 + u(13), 1 + u(18), 1 + u(30))` — SizeHeader dims.
const SIZE_DIST: [U32Dist; 4] = [
    U32Dist::BitsOffset(9, 1),
    U32Dist::BitsOffset(13, 1),
    U32Dist::BitsOffset(18, 1),
    U32Dist::BitsOffset(30, 1),
];

/// `U32(u(10), 1024 + u(14), 17408 + u(22), 4211712 + u(30))` — TOC.
const TOC_DIST: [U32Dist; 4] = [
    U32Dist::Bits(10),
    U32Dist::BitsOffset(14, 1024),
    U32Dist::BitsOffset(22, 17408),
    U32Dist::BitsOffset(30, 4211712),
];

/// `U32(0, 1, 2 + u(4), 18 + u(8))` — `nb_transforms`.
const NB_TRANSFORMS_DIST: [U32Dist; 4] = [
    U32Dist::Val(0),
    U32Dist::Val(1),
    U32Dist::BitsOffset(4, 2),
    U32Dist::BitsOffset(8, 18),
];

/// `U32(u(3), 8 + u(6), 72 + u(10), 1096 + u(13))` — `begin_c`.
const BEGIN_C_DIST: [U32Dist; 4] = [
    U32Dist::Bits(3),
    U32Dist::BitsOffset(6, 8),
    U32Dist::BitsOffset(10, 72),
    U32Dist::BitsOffset(13, 1096),
];

/// Largest section the TOC can describe.
const MAX_SECTION_BYTES: usize = 4211712 + (1 << 30) - 1;

/// Streams with at least this many symbols are ANS coded (fractional
/// bits per symbol); shorter ones keep prefix codes, whose histograms
/// are cheaper than the 32-bit ANS state initialiser.
const ANS_MIN_SYMBOLS: usize = 64;

fn coding_for(num_symbols: usize) -> Coding {
    if num_symbols >= ANS_MIN_SYMBOLS {
        Coding::Ans
    } else {
        Coding::Prefix
    }
}

/// Colour signalling of the codestream.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ColourSpec {
    /// The enumerated E.2 description: H.273 primaries / transfer code
    /// points (anything unmapped falls back to sRGB).
    Enumerated { primaries: u8, transfer: u8 },
    /// An embedded ICC profile (E.4).
    Icc(Vec<u8>),
}

impl ColourSpec {
    /// From the contract's [`ColorInfo`].
    pub fn from_color_info(c: &ColorInfo) -> Self {
        Self::Enumerated {
            primaries: c.primaries,
            transfer: c.transfer,
        }
    }
}

/// `AnimationHeader` fields (D.3.4).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AnimationSpec {
    pub tps_numerator: u32,
    pub tps_denominator: u32,
    pub num_loops: u32,
}

/// The image-level parameters of one codestream.
#[derive(Debug, Clone, PartialEq)]
pub struct EncodeSpec {
    pub width: u32,
    pub height: u32,
    /// Integer sample depth of the colour channels and the alpha
    /// channel, 1..=16.
    pub bits: u32,
    /// One colour channel instead of three.
    pub grey: bool,
    /// An alpha extra channel follows the colour channels.
    pub alpha: bool,
    pub colour: ColourSpec,
    /// `Some` writes `have_animation` and per-frame durations.
    pub animation: Option<AnimationSpec>,
    /// 0..=100; 100 is lossless (see [`quantizer_for_quality`]).
    pub quality: u8,
    /// `group_dim = 128 << group_size_shift`, 0..=3.
    pub group_size_shift: u32,
    /// Speed / density trade-off of the Modular coder.
    pub effort: Effort,
    /// `Some(distance)` codes lossy VarDCT frames in XYB (sRGB
    /// input only); `None` codes Modular frames.
    pub vardct_distance: Option<f32>,
    /// Worker budget for the per-group work (`0` and `1` are serial).
    /// The output does not depend on it.
    pub threads: usize,
    /// Testing: a VarDCT frame uses this transform type wherever it
    /// fits (`None`: the encoder's own choice).
    pub vardct_transform: Option<crate::dct_select::TransformType>,
    /// Look for repeated glyph-like regions and code them once, in a
    /// reference frame placed in front of the picture's own frame
    /// (K.2). Stills only.
    pub patches: bool,
    /// Let the Modular symbol streams copy earlier symbols (LZ77,
    /// C.3.3) where that is estimated smaller.
    pub lz77: bool,
    /// A lossy still that looks like screen content is also coded
    /// losslessly, and the lossless codestream is kept when it is no
    /// larger (flat colour and repeated glyphs cost the Modular coder
    /// less than any DCT).
    pub exact_when_smaller: bool,
}

impl EncodeSpec {
    fn num_colour(&self) -> usize {
        if self.grey { 1 } else { 3 }
    }
    fn num_channels(&self) -> usize {
        self.num_colour() + usize::from(self.alpha)
    }
    fn group_dim(&self) -> u32 {
        128 << self.group_size_shift
    }
    fn num_lf_groups(&self) -> u64 {
        let g = u64::from(self.group_dim()) * 8;
        u64::from(self.width).div_ceil(g) * u64::from(self.height).div_ceil(g)
    }
}

/// One picture to encode: `channels` in codestream order (grey or R,
/// G, B, then alpha), each `width × height` samples in raster order,
/// already in the integer range of `bits`.
#[derive(Debug, Clone)]
pub struct FrameInput {
    pub channels: Vec<Vec<i32>>,
    /// Frame duration in animation ticks (ignored without an
    /// `AnimationSpec`).
    pub duration: u32,
}

fn learn_params_for(effort: Effort) -> LearnParams {
    match effort {
        Effort::Fast => LearnParams {
            max_samples: 60_000,
            max_leaves: 48,
            use_wp: false,
            ..LearnParams::default()
        },
        Effort::Thorough => LearnParams {
            max_samples: 1_200_000,
            max_leaves: 2048,
            ..LearnParams::default()
        },
        _ => LearnParams::default(),
    }
}

/// The Modular residual quantiser for `quality` at `bits` per sample:
/// `1` (lossless) at 100, otherwise `round(2^((100 − q) / 12))` scaled
/// by `2^(bits − 8)` so the step is the same fraction of the sample
/// range at every depth. Monotone: a lower quality never yields a
/// smaller step.
pub fn quantizer_for_quality(quality: u8, bits: u32) -> u32 {
    let q = quality.min(100);
    if q == 100 {
        return 1;
    }
    let base = (2f64.powf(f64::from(100 - q) / 12.0)).round() as u32;
    let base = base.max(2);
    let scaled = if bits > 8 {
        u64::from(base) << (bits - 8)
    } else if bits < 8 {
        (u64::from(base) >> (8 - bits)).max(1)
    } else {
        u64::from(base)
    };
    scaled.min(1 << 24) as u32
}

// ---- headers ---------------------------------------------------------------

/// Signature + `SizeHeader` + `ImageMetadata` (+ ICC stream), then
/// `ZeroPadToByte` — what precedes the first frame.
pub fn write_prelude(w: &mut BitWriter, spec: &EncodeSpec) -> Result<()> {
    if spec.width == 0 || spec.height == 0 {
        return Err(Error::invalid("JXL encoder: zero image dimension"));
    }
    if spec.width > (1 << 30) || spec.height > (1 << 30) {
        return Err(Error::unsupported(
            "JXL encoder: dimensions beyond the SizeHeader range (2^30)",
        ));
    }
    if spec.bits == 0 || spec.bits > 16 {
        return Err(Error::unsupported(format!(
            "JXL encoder: {} bits per sample (1..=16 supported)",
            spec.bits
        )));
    }
    if spec.group_size_shift > 3 {
        return Err(Error::invalid("JXL encoder: group_size_shift > 3"));
    }
    w.write_bits(8, 0xFF);
    w.write_bits(8, 0x0A);
    write_size_header(w, spec.width, spec.height)?;

    // ImageMetadata (Table D.3).
    w.write_bool(false); // all_default
    let extra_fields = spec.animation.is_some();
    w.write_bool(extra_fields);
    if extra_fields {
        w.write_bits(3, 0); // orientation 1
        w.write_bool(false); // have_intr_size
        w.write_bool(false); // have_preview
        w.write_bool(true); // have_animation
        let a = spec.animation.expect("extra_fields implies animation");
        if a.tps_numerator == 0 || a.tps_denominator == 0 {
            return Err(Error::invalid(
                "JXL encoder: animation ticks per second is not a rate",
            ));
        }
        w.write_u32(
            [
                U32Dist::Val(100),
                U32Dist::Val(1000),
                U32Dist::BitsOffset(10, 1),
                U32Dist::BitsOffset(30, 1),
            ],
            a.tps_numerator,
        )?;
        w.write_u32(
            [
                U32Dist::Val(1),
                U32Dist::Val(1001),
                U32Dist::BitsOffset(8, 1),
                U32Dist::BitsOffset(10, 1),
            ],
            a.tps_denominator,
        )?;
        w.write_u32(
            [
                U32Dist::Val(0),
                U32Dist::Bits(3),
                U32Dist::Bits(16),
                U32Dist::Bits(32),
            ],
            a.num_loops,
        )?;
        w.write_bool(false); // have_timecodes
    }
    write_bit_depth(w, spec.bits)?;
    // modular_16bit_buffers: signed 16-bit holds every sample and
    // inverse-RCT intermediate only up to 8-bit input.
    w.write_bool(spec.bits <= 8);
    w.write_u32(
        [
            U32Dist::Val(0),
            U32Dist::Val(1),
            U32Dist::BitsOffset(4, 2),
            U32Dist::BitsOffset(12, 1),
        ],
        u32::from(spec.alpha),
    )?;
    if spec.alpha {
        // ExtraChannelInfo (Table D.8): the all-default alpha channel is
        // 8-bit; any other depth spells the bundle out.
        if spec.bits == 8 {
            w.write_bool(true);
        } else {
            w.write_bool(false);
            w.write_enum(0)?; // kAlpha
            write_bit_depth(w, spec.bits)?;
            w.write_u32(
                [
                    U32Dist::Val(0),
                    U32Dist::Val(3),
                    U32Dist::Val(4),
                    U32Dist::BitsOffset(3, 1),
                ],
                0,
            )?; // dim_shift
            w.write_u32(
                [
                    U32Dist::Val(0),
                    U32Dist::Bits(4),
                    U32Dist::BitsOffset(5, 16),
                    U32Dist::BitsOffset(10, 48),
                ],
                0,
            )?; // name_len
            w.write_bool(false); // alpha_associated
        }
    }
    w.write_bool(spec.vardct_distance.is_some()); // xyb_encoded
    write_colour_encoding(w, spec)?;
    if extra_fields {
        w.write_bool(true); // tone_mapping.all_default
    }
    w.write_u64(0); // extensions
    w.write_bool(true); // default_m (default transform data)

    if let ColourSpec::Icc(profile) = &spec.colour {
        write_icc_stream(w, profile)?;
    }
    w.zero_pad_to_byte();
    Ok(())
}

fn write_size_header(w: &mut BitWriter, width: u32, height: u32) -> Result<()> {
    let small =
        width.is_multiple_of(8) && height.is_multiple_of(8) && width <= 256 && height <= 256;
    w.write_bool(small);
    if small {
        w.write_bits(5, height / 8 - 1);
    } else {
        w.write_u32(SIZE_DIST, height)?;
    }
    w.write_bits(3, 0); // ratio: explicit width
    if small {
        w.write_bits(5, width / 8 - 1);
    } else {
        w.write_u32(SIZE_DIST, width)?;
    }
    Ok(())
}

fn write_bit_depth(w: &mut BitWriter, bits: u32) -> Result<()> {
    w.write_bool(false); // float_sample
    w.write_u32(
        [
            U32Dist::Val(8),
            U32Dist::Val(10),
            U32Dist::Val(12),
            U32Dist::BitsOffset(6, 1),
        ],
        bits,
    )
}

/// Table E.5 / E.6 code points from the H.273 values [`ColorInfo`]
/// carries.
fn enum_primaries(primaries: u8) -> u32 {
    match primaries {
        9 => 9,   // kP2100 (BT.2100)
        11 => 11, // kP3
        _ => 1,   // kSRGB
    }
}

fn enum_transfer(transfer: u8) -> u32 {
    match transfer {
        1 => 1,   // k709
        8 => 8,   // kLinear
        16 => 16, // kPQ
        17 => 17, // kDCI
        18 => 18, // kHLG
        _ => 13,  // kSRGB
    }
}

fn write_colour_encoding(w: &mut BitWriter, spec: &EncodeSpec) -> Result<()> {
    match &spec.colour {
        ColourSpec::Icc(_) => {
            w.write_bool(false); // all_default
            w.write_bool(true); // want_icc
            w.write_enum(u32::from(spec.grey))?; // kRGB = 0, kGrey = 1
        }
        ColourSpec::Enumerated {
            primaries,
            transfer,
        } => {
            let prim = enum_primaries(*primaries);
            let tf = enum_transfer(*transfer);
            if !spec.grey && prim == 1 && tf == 13 {
                w.write_bool(true); // all_default: sRGB
                return Ok(());
            }
            w.write_bool(false);
            w.write_bool(false); // want_icc
            w.write_enum(u32::from(spec.grey))?; // colour_space
            w.write_enum(1)?; // white_point kD65
            if !spec.grey {
                w.write_enum(prim)?;
            }
            w.write_bool(false); // have_gamma
            w.write_enum(tf)?;
            w.write_enum(1)?; // rendering_intent kRelative
        }
    }
    Ok(())
}

// ---- ICC ---------------------------------------------------------------------

fn varint(out: &mut Vec<u8>, mut v: u64) {
    loop {
        let b = (v & 127) as u8;
        v >>= 7;
        if v == 0 {
            out.push(b);
            return;
        }
        out.push(b | 128);
    }
}

/// The E.4.2 encoded ICC stream for `profile`: header bytes as
/// residuals against the E.4.3 prediction, then — for profiles longer
/// than 128 bytes — an empty tag list (`num_tags = -1`) and one
/// verbatim main-content command carrying the rest, so the decoded
/// profile is byte-identical whatever its tag structure.
pub fn encoded_icc_stream(profile: &[u8]) -> Vec<u8> {
    let size = profile.len();
    let header_len = size.min(128);
    let mut commands = Vec::new();
    if size > 128 {
        varint(&mut commands, 0); // num_tags + 1 = 0 → no tag list
        commands.push(1); // main content: verbatim bytes
        varint(&mut commands, (size - header_len) as u64);
    }
    let mut out = Vec::with_capacity(size + 16);
    varint(&mut out, size as u64);
    varint(&mut out, commands.len() as u64);
    out.extend_from_slice(&commands);
    for i in 0..header_len {
        let p = crate::icc::predict_header_byte(i, &profile[..i], size as u64);
        out.push(profile[i].wrapping_sub(p));
    }
    out.extend_from_slice(&profile[header_len..]);
    out
}

/// E.4.1: `enc_size` as `U64()`, the 41-context prelude and the
/// entropy-coded encoded ICC stream.
pub fn write_icc_stream(w: &mut BitWriter, profile: &[u8]) -> Result<()> {
    if profile.len() < 128 {
        return Err(Error::invalid(
            "JXL encoder: an ICC profile is at least 128 bytes (the header)",
        ));
    }
    let encoded = encoded_icc_stream(profile);
    let mut stats = SymbolStats::single(41, HybridConfig::BYTES)?;
    let mut prev = 0u8;
    let mut prev_prev = 0u8;
    for (i, &b) in encoded.iter().enumerate() {
        stats.add(icc_context(i, prev, prev_prev), u32::from(b));
        prev_prev = prev;
        prev = b;
    }
    let codes = EntropyCodes::build_with(&stats, coding_for(encoded.len()))?;
    w.write_u64(encoded.len() as u64);
    codes.write_prelude(w);
    let mut prev = 0u8;
    let mut prev_prev = 0u8;
    let symbols: Vec<(u32, u32)> = encoded
        .iter()
        .enumerate()
        .map(|(i, &b)| {
            let ctx = icc_context(i, prev, prev_prev);
            prev_prev = prev;
            prev = b;
            (ctx, u32::from(b))
        })
        .collect();
    codes.write_symbols(w, symbols.iter().copied());
    Ok(())
}

// ---- Modular frame coding --------------------------------------------------

/// Everything needed to serialise one frame.
struct CodedFrame {
    tree_codes: EntropyCodes,
    tree_syms: Vec<(u32, u32)>,
    leaf_codes: EntropyCodes,
    transforms: Vec<Transform>,
    /// Symbols of the channels carried by `GlobalModular` (empty when
    /// it carries none).
    global: PackedSymbols,
    /// One entry per group in raster order (empty for a one-group
    /// picture).
    groups: Vec<PackedSymbols>,
}

/// Code one Modular frame read from `src`.
///
/// Working set, for a picture of `N` samples (pixels × channels): the
/// symbols of the sections coded so far (`3 N` bytes in the end, see
/// [`PackedSymbols`]), the learner's sample (bounded by the effort,
/// not by the picture), and per worker one group's planes and symbols
/// at a time — the picture itself stays where the caller keeps it and
/// each group is fetched and transformed when a worker codes it.
///
/// With `raw` the channels are coded as they are, whatever their
/// range: no transform is elected and nothing is quantised (the
/// reference frame of a lossy picture's patches holds signed XYB
/// differences).
fn code_frame(spec: &EncodeSpec, src: &Pixels<'_>, raw: bool) -> Result<CodedFrame> {
    let width = spec.width as usize;
    let height = spec.height as usize;
    let n_ch = spec.num_channels();
    let (multiplier, planned) = if raw {
        if src.num_channels() != n_ch {
            return Err(Error::invalid("JXL encoder: reference frame channel count"));
        }
        (
            1,
            crate::enc_transforms::Planned {
                transforms: Vec::new(),
                metas: Vec::new(),
                map: crate::enc_transforms::PixelMap::identity(n_ch),
            },
        )
    } else {
        src.validate(width, height, n_ch, (1i64 << spec.bits) - 1)?;
        let multiplier = quantizer_for_quality(spec.quality, spec.bits);
        let planned = plan_transforms(
            src,
            width,
            height,
            if spec.grey { 1 } else { 3 },
            spec.bits,
            multiplier == 1,
        );
        (multiplier, planned)
    };
    let transforms = planned.transforms;
    let map = planned.map;

    // Independently decoded sections: the meta channels and — when the
    // picture fits one group — everything else go into GlobalModular
    // (section 0); otherwise each group carries its rectangle of every
    // non-meta channel. A group's section is cut out of the picture
    // when a worker asks for it, never all of them at once.
    let group_dim = spec.group_dim() as usize;
    let single = width <= group_dim && height <= group_dim;
    let mut global_chans = planned.metas;
    if single {
        global_chans.extend(map.rect(src, 0, 0, width, height));
    }
    let global = Section {
        stream_index: 0,
        chans: global_chans,
    };
    let gx = width.div_ceil(group_dim);
    let n_groups = if single {
        0
    } else {
        gx * height.div_ceil(group_dim)
    };
    let base = 1 + 3 * spec.num_lf_groups() as i64 + 17;
    if i32::try_from(base + n_groups as i64).is_err() {
        return Err(Error::unsupported(
            "JXL encoder: too many groups for a stream index",
        ));
    }
    let group_rect = |g: usize| -> (usize, usize, usize, usize) {
        let (x0, y0) = ((g % gx) * group_dim, (g / gx) * group_dim);
        (
            x0,
            y0,
            group_dim.min(width - x0),
            group_dim.min(height - y0),
        )
    };
    let section_at = |i: usize| -> Section {
        if i == 0 {
            return global.clone();
        }
        let (x0, y0, rw, rh) = group_rect(i - 1);
        Section {
            stream_index: (base + (i - 1) as i64) as i32,
            chans: map.rect(src, x0, y0, rw, rh),
        }
    };
    let samples_of = |i: usize| -> usize {
        if i == 0 {
            global.num_samples()
        } else {
            let (_, _, rw, rh) = group_rect(i - 1);
            rw * rh * map.num_coded()
        }
    };
    let count = 1 + n_groups;

    let params = LearnParams {
        multiplier,
        threads: spec.threads,
        ..learn_params_for(spec.effort)
    };
    let tree = learn_tree_from(count, &samples_of, &section_at, &params);
    let tree_syms = tree.symbols();
    let mut tree_stats = ValueStats::new(6);
    for &(c, v) in &tree_syms {
        tree_stats.add(c, v);
    }
    let tree_codes = EntropyCodes::build_clustered(&tree_stats, 1, 6)?;

    // Sections are independent given the tree. Every worker codes one
    // section at a time — fetched from the picture, packed and counted
    // as its symbols are made — and keeps one set of statistics for
    // all the sections it takes; the sets are added up at the end
    // (counts: the total does not depend on who took what).
    let num_ctx = tree.num_ctx;
    let (coded, worker_stats) = crate::par::par_map_fold(
        spec.threads,
        (0..count).collect(),
        || ValueStats::new(num_ctx),
        |stats, _, i| {
            let mut section = section_at(i);
            let mut syms = PackedSymbols::with_capacity(section.num_samples());
            encode_section_into(&mut section, &tree, |c, v| {
                syms.push(c, v);
                stats.add(c, v);
            });
            syms
        },
    );
    let mut leaf_stats = ValueStats::new(num_ctx);
    for stats in &worker_stats {
        leaf_stats.merge(stats);
    }
    drop(worker_stats);
    let n_streams = coded.iter().filter(|s| !s.is_empty()).count().max(1);
    let leaf_codes = EntropyCodes::build_clustered(&leaf_stats, n_streams, 256)?;
    let (leaf_codes, coded) = if spec.lz77 {
        // The row length the two-dimensional distance codes of each
        // section refer to: its widest channel (H.3).
        let global_width = global.chans.iter().map(|c| c.w).max().unwrap_or(0);
        let row_length = |i: usize| -> u32 {
            if i == 0 {
                global_width as u32
            } else {
                group_rect(i - 1).2 as u32
            }
        };
        elect_lz77(
            leaf_codes,
            &leaf_stats,
            coded,
            &row_length,
            n_streams,
            spec.threads,
        )?
    } else {
        (leaf_codes, coded)
    };
    let mut it = coded.into_iter();
    let global = it.next().unwrap_or_default();
    Ok(CodedFrame {
        tree_codes,
        tree_syms,
        leaf_codes,
        transforms,
        global,
        groups: it.collect(),
    })
}

/// Parse the sections' symbol streams into literals and LZ77 copies
/// (C.3.3) and keep the parse when, with codes rebuilt for it, the
/// frame is estimated smaller. A sample of the sections is parsed
/// first: content without repeats (photographs) stops there.
fn elect_lz77(
    plain: EntropyCodes,
    plain_stats: &ValueStats,
    coded: Vec<PackedSymbols>,
    row_length: &(dyn Fn(usize) -> u32 + Sync),
    n_streams: usize,
    threads: usize,
) -> Result<(EntropyCodes, Vec<PackedSymbols>)> {
    /// Sections parsed before deciding to parse them all.
    const PROBE_SECTIONS: usize = 8;
    /// Share of the probed bits the copies have to save.
    const PROBE_GAIN: f64 = 0.01;
    /// Share of the estimated frame the rebuilt codes have to save.
    const KEEP_GAIN: f64 = 0.005;
    let num_ctx = plain_stats.num_dist();
    let cost = plain.literal_cost();
    let parse = |i: usize| -> (Option<Vec<(u32, u32)>>, f64, f64) {
        let pairs: Vec<(u32, u32)> = coded[i].iter().collect();
        let literal_bits: f64 = pairs.iter().map(|&(c, v)| f64::from(cost.bits(c, v))).sum();
        match crate::entropy_write::lz77_parse(&pairs, row_length(i), &cost) {
            Some((parsed, saved)) => (Some(parsed), saved, literal_bits),
            None => (None, 0.0, literal_bits),
        }
    };
    let count = coded.len();
    let step = count.div_ceil(PROBE_SECTIONS).max(1);
    let probe: Vec<usize> = (0..count).step_by(step).collect();
    let (mut saved, mut total) = (0.0f64, 0.0f64);
    for (_, s, t) in crate::par::par_map(threads, probe, |_, i| parse(i)) {
        saved += s;
        total += t;
    }
    if saved <= total * PROBE_GAIN {
        drop(cost);
        return Ok((plain, coded));
    }
    // Every section: the parsed stream packed by the worker that made
    // it and counted into that worker's statistics.
    let (parsed, worker_stats) = crate::par::par_map_fold(
        threads,
        (0..count).collect(),
        || crate::entropy_write::Lz77Stats::new(num_ctx),
        |stats, _, i| match parse(i).0 {
            Some(ops) => {
                for &(c, v) in &ops {
                    stats.add(c, v);
                }
                PackedSymbols::from_pairs(&ops)
            }
            None => {
                for (c, v) in coded[i].iter() {
                    stats.add(c, v);
                }
                coded[i].clone()
            }
        },
    );
    let mut stats = crate::entropy_write::Lz77Stats::new(num_ctx);
    for worker in &worker_stats {
        stats.merge(worker);
    }
    drop(worker_stats);
    let (codes, bits) = EntropyCodes::build_clustered_lz77(&stats, n_streams, 256)?;
    let plain_bits = plain.estimated_size(plain_stats, n_streams);
    drop(cost);
    if bits < plain_bits * (1.0 - KEEP_GAIN) {
        Ok((codes, parsed))
    } else {
        Ok((plain, coded))
    }
}

// ---- frame serialisation ----------------------------------------------------

/// The frame-header fields of a VarDCT frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VarDctShape {
    pub x_qm_scale: u32,
    pub b_qm_scale: u32,
    /// The Gabor-like transform (J.2) with its default weights.
    pub gab: bool,
    /// Iterations of the edge-preserving filter (J.3) with its
    /// default parameters, `0..=3`.
    pub epf_iters: u32,
}

/// The frame-header fields this writer emits (F.2).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FrameShape {
    /// The VarDCT fields of the header (XYB, adaptive LF smoothing
    /// off), `None` for a Modular frame.
    pub vardct: Option<VarDctShape>,
    /// The image is `xyb_encoded` (a Modular frame of such an image
    /// has no `do_YCbCr` field).
    pub xyb: bool,
    pub group_size_shift: u32,
    pub num_extra: u32,
    pub have_animation: bool,
    pub duration: u32,
    pub is_last: bool,
    /// `Some((width, height))` writes a `kReferenceOnly` frame of that
    /// size, recorded before the colour transform in
    /// `Reference[`[`PATCH_REFERENCE_SLOT`]`]`: the source of a patch
    /// dictionary. The animation and `is_last` fields do not apply.
    pub reference: Option<(u32, u32)>,
    /// The frame carries a patch dictionary (`kPatches`).
    pub patches: bool,
    /// The frame is a layer of the canvas (crop, blending, reference
    /// slots); `None` writes the whole canvas with `kReplace`, not
    /// saved.
    pub placement: Option<FramePlacement>,
}

/// The `Reference[]` slot the encoder's patch sources are saved in.
pub const PATCH_REFERENCE_SLOT: u32 = 1;

/// The `Reference[]` slot a layered animation keeps its canvas in: a
/// layer blends over it and, unless it is disposed, is saved back.
pub const CANVAS_REFERENCE_SLOT: u32 = 1;

/// Frame names the registry encoder gives a layer's still so the
/// `jpegxl` muxer finds the disposal the frame header of a lone frame
/// has no field for; the muxer turns them into reference-slot fields
/// and drops the names.
pub const DISPOSE_NAMES: [(crate::layer::LayerDispose, &str); 3] = [
    (crate::layer::LayerDispose::None, "dispose-none"),
    (crate::layer::LayerDispose::Background, "dispose-background"),
    (crate::layer::LayerDispose::Previous, "dispose-previous"),
];

/// Where a frame sits on the image canvas and how it is combined with
/// it (Table F.2 `have_crop` … `save_as_reference`, Table F.7).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FramePlacement {
    /// The image size.
    pub canvas_width: u32,
    pub canvas_height: u32,
    /// The frame's rectangle; the frame is coded at `width × height`.
    pub x0: i32,
    pub y0: i32,
    pub width: u32,
    pub height: u32,
    /// `kBlend` on the colour channels and on alpha (which the image
    /// must have) instead of `kReplace`.
    pub blend: bool,
    /// `Reference[]` slot blended over.
    pub source: u32,
    /// `Reference[]` slot the result is saved in (`0`: not saved,
    /// unless its duration is zero).
    pub save_as_reference: u32,
    /// The frame's name (at most 1071 bytes).
    pub name: &'static str,
}

impl FramePlacement {
    /// The frame is exactly the canvas: no crop is written.
    fn is_canvas(&self) -> bool {
        self.x0 == 0
            && self.y0 == 0
            && self.width == self.canvas_width
            && self.height == self.canvas_height
    }

    /// Table F.2 `full_frame`: the rectangle covers the image.
    fn covers_canvas(&self) -> bool {
        self.x0 <= 0
            && self.y0 <= 0
            && i64::from(self.x0) + i64::from(self.width) >= i64::from(self.canvas_width)
            && i64::from(self.y0) + i64::from(self.height) >= i64::from(self.canvas_height)
    }

    fn check(&self, num_extra: u32) -> Result<()> {
        // Crop sizes are `U32(.., 18688 + u(30))`; offsets go through
        // PackSigned into the same field.
        const MAX_SIDE: u32 = 18688 + ((1 << 30) - 1);
        const MAX_OFFSET: i32 = (MAX_SIDE / 2) as i32;
        if self.width == 0 || self.height == 0 {
            return Err(Error::invalid("JXL encoder: zero layer dimension"));
        }
        if self.width > MAX_SIDE
            || self.height > MAX_SIDE
            || self.x0.unsigned_abs() > MAX_OFFSET as u32
            || self.y0.unsigned_abs() > MAX_OFFSET as u32
        {
            return Err(Error::unsupported(format!(
                "JXL encoder: layer {}x{}{:+}{:+} is outside the frame-crop range",
                self.width, self.height, self.x0, self.y0
            )));
        }
        if self.blend && num_extra == 0 {
            return Err(Error::invalid("JXL encoder: kBlend needs an alpha channel"));
        }
        if self.source > 3 || self.save_as_reference > 3 || self.name.len() > 1071 {
            return Err(Error::invalid("JXL encoder: layer field out of range"));
        }
        Ok(())
    }
}

/// One `BlendingInfo` (Table F.7): `kReplace` or `kBlend` over alpha
/// channel 0 without clamping, then the source slot unless the frame
/// resets the canvas.
fn write_blending_info(w: &mut BitWriter, blend: bool, resets_canvas: bool, source: u32) {
    if blend {
        w.write_bits(2, 2); // mode kBlend
        w.write_bits(2, 0); // alpha_channel 0
        w.write_bool(false); // clamp
    } else {
        w.write_bits(2, 0); // mode kReplace
    }
    if !resets_canvas {
        w.write_bits(2, source);
    }
}

/// `U32(u(8), 256 + u(11), 2304 + u(14), 18688 + u(30))` — frame
/// crop fields.
const CROP_DIST: [U32Dist; 4] = [
    U32Dist::Bits(8),
    U32Dist::BitsOffset(11, 256),
    U32Dist::BitsOffset(14, 2304),
    U32Dist::BitsOffset(30, 18688),
];

/// `FrameHeader` (Table F.2) + TOC (F.3) for a plain Modular frame;
/// `toc` holds the section sizes in bytes. Leaves the writer
/// byte-aligned at the first section.
pub fn write_frame_header_and_toc(
    w: &mut BitWriter,
    shape: &FrameShape,
    toc: &[u32],
) -> Result<()> {
    // kPatches (Table F.3).
    let feature_flags = if shape.patches { 0x02 } else { 0 };
    w.write_bool(false); // all_default
    // frame_type: kRegularFrame, or kReferenceOnly.
    w.write_bits(2, if shape.reference.is_some() { 2 } else { 0 });
    if shape.vardct.is_some() {
        w.write_bits(1, 0); // encoding kVarDCT
        w.write_u64(0x80 | feature_flags); // kSkipAdaptiveLFSmoothing
    // do_YCbCr is absent: the image is xyb_encoded.
    } else {
        w.write_bits(1, 1); // encoding kModular
        w.write_u64(feature_flags);
        if !shape.xyb {
            w.write_bool(false); // do_YCbCr
        }
    }
    w.write_bits(2, 0); // upsampling = 1
    for _ in 0..shape.num_extra {
        w.write_bits(2, 0); // ec_upsampling = 1
    }
    if let Some(v) = shape.vardct {
        w.write_bits(3, v.x_qm_scale);
        w.write_bits(3, v.b_qm_scale);
    } else {
        w.write_bits(2, shape.group_size_shift);
    }
    if let Some((width, height)) = shape.reference {
        // No passes, blending, duration or is_last on a
        // kReferenceOnly frame; its crop has a size and no origin.
        w.write_bool(true); // have_crop
        w.write_u32(CROP_DIST, width)?;
        w.write_u32(CROP_DIST, height)?;
        w.write_bits(2, PATCH_REFERENCE_SLOT); // save_as_reference
        w.write_bool(true); // save_before_ct
        return write_frame_header_tail(w, shape, toc);
    }
    w.write_bits(2, 0); // passes.num_passes = 1
    let mut save_as_reference = 0;
    let mut resets_canvas = true;
    match shape.placement {
        None => {
            w.write_bool(false); // have_crop
            w.write_bits(2, 0); // blending_info.mode kReplace
            for _ in 0..shape.num_extra {
                w.write_bits(2, 0); // ec_blending_info kReplace
            }
        }
        Some(p) => {
            p.check(shape.num_extra)?;
            let crop = !p.is_canvas();
            w.write_bool(crop);
            if crop {
                w.write_u32(CROP_DIST, crate::bitwriter::pack_signed(p.x0))?;
                w.write_u32(CROP_DIST, crate::bitwriter::pack_signed(p.y0))?;
                w.write_u32(CROP_DIST, p.width)?;
                w.write_u32(CROP_DIST, p.height)?;
            }
            resets_canvas = p.covers_canvas() && !p.blend;
            write_blending_info(w, p.blend, resets_canvas, p.source);
            for _ in 0..shape.num_extra {
                write_blending_info(w, p.blend, resets_canvas, p.source);
            }
            save_as_reference = p.save_as_reference;
        }
    }
    if shape.have_animation {
        w.write_u32(
            [
                U32Dist::Val(0),
                U32Dist::Val(1),
                U32Dist::Bits(8),
                U32Dist::Bits(32),
            ],
            shape.duration,
        )?;
    }
    w.write_bool(shape.is_last);
    if !shape.is_last {
        w.write_bits(2, save_as_reference);
        // save_before_ct is present only for a frame that resets the
        // canvas and can be referenced (Table F.2): a whole-canvas
        // kReplace frame that names a slot or has a zero duration.
        let can_reference = !shape.have_animation || shape.duration == 0 || save_as_reference != 0;
        if resets_canvas && can_reference {
            w.write_bool(false); // save_before_ct
        }
    }
    write_frame_header_tail(w, shape, toc)
}

/// The end of a `FrameHeader` (name, restoration filter, extensions)
/// and the TOC.
fn write_frame_header_tail(w: &mut BitWriter, shape: &FrameShape, toc: &[u32]) -> Result<()> {
    let name = shape
        .placement
        .filter(|_| shape.reference.is_none())
        .map_or("", |p| p.name);
    w.write_u32(
        [
            U32Dist::Val(0),
            U32Dist::Bits(4),
            U32Dist::BitsOffset(5, 16),
            U32Dist::BitsOffset(10, 48),
        ],
        name.len() as u32,
    )?;
    for &b in name.as_bytes() {
        w.write_bits(8, u32::from(b));
    }
    // RestorationFilter (Table J.1): the filters a VarDCT frame asks
    // for with their default parameters, none on a Modular frame.
    let (gab, epf_iters) = shape.vardct.map_or((false, 0), |v| (v.gab, v.epf_iters));
    w.write_bool(false); // all_default
    w.write_bool(gab);
    if gab {
        w.write_bool(false); // gab_custom
    }
    w.write_bits(2, epf_iters);
    if epf_iters > 0 {
        w.write_bool(false); // epf_sharp_custom
        w.write_bool(false); // epf_weight_custom
        w.write_bool(false); // epf_sigma_custom
    }
    w.write_u64(0); // rf extensions
    w.write_u64(0); // frame extensions
    // TOC.
    w.write_bool(false); // permuted_toc
    w.zero_pad_to_byte();
    for &entry in toc {
        w.write_u32(TOC_DIST, entry)?;
    }
    w.zero_pad_to_byte();
    Ok(())
}

fn write_transforms(w: &mut BitWriter, transforms: &[Transform]) -> Result<()> {
    w.write_u32(NB_TRANSFORMS_DIST, transforms.len() as u32)?;
    for t in transforms {
        match *t {
            Transform::Palette {
                begin_c,
                num_c,
                nb_colours,
            } => {
                w.write_bits(2, 1); // kPalette
                w.write_u32(BEGIN_C_DIST, begin_c)?;
                w.write_u32(
                    [
                        U32Dist::Val(1),
                        U32Dist::Val(3),
                        U32Dist::Val(4),
                        U32Dist::BitsOffset(13, 1),
                    ],
                    num_c,
                )?;
                w.write_u32(
                    [
                        U32Dist::BitsOffset(8, 0),
                        U32Dist::BitsOffset(10, 256),
                        U32Dist::BitsOffset(12, 1280),
                        U32Dist::BitsOffset(16, 5376),
                    ],
                    nb_colours,
                )?;
                w.write_u32(
                    [
                        U32Dist::Val(0),
                        U32Dist::BitsOffset(8, 1),
                        U32Dist::BitsOffset(10, 257),
                        U32Dist::BitsOffset(16, 1281),
                    ],
                    0,
                )?; // nb_deltas
                w.write_bits(4, 0); // d_pred
            }
            Transform::Rct { begin_c, rct_type } => {
                w.write_bits(2, 0); // kRCT
                w.write_u32(BEGIN_C_DIST, begin_c)?;
                w.write_u32(
                    [
                        U32Dist::Val(6),
                        U32Dist::Bits(2),
                        U32Dist::BitsOffset(4, 2),
                        U32Dist::BitsOffset(6, 10),
                    ],
                    rct_type,
                )?;
            }
        }
    }
    Ok(())
}

/// `lf_weights`: the LF dequantisation weights `m_x_lf`, `m_y_lf`,
/// `m_b_lf` when they are not the defaults (they scale the integers
/// of a Modular frame of an XYB image, L.2.2).
fn write_global_modular_header(
    w: &mut BitWriter,
    coded: &CodedFrame,
    lf_weights: Option<[f32; 3]>,
) -> Result<()> {
    // LfChannelDequantization.
    match lf_weights {
        None => w.write_bool(true), // all_default
        Some(weights) => {
            w.write_bool(false);
            for m in weights {
                w.write_f16(m)?;
            }
        }
    }
    // GlobalModular: the global tree.
    w.write_bool(true); // use_global_tree
    coded.tree_codes.write_prelude(w);
    coded
        .tree_codes
        .write_symbols(w, coded.tree_syms.iter().copied());
    coded.leaf_codes.write_prelude(w);
    // Inner ModularHeader.
    w.write_bool(true); // use_global_tree
    w.write_bool(true); // wp_params.default_wp
    write_transforms(w, &coded.transforms)
}

/// What a frame is in the codestream.
#[derive(Clone, Copy)]
enum FrameRole<'a> {
    /// A frame of the picture; `patches` are the symbols of its patch
    /// dictionary when it has one.
    Regular {
        duration: u32,
        is_last: bool,
        patches: Option<&'a [(u32, u32)]>,
        placement: Option<FramePlacement>,
    },
    /// A `kReferenceOnly` frame: the source of a later frame's
    /// patches, never shown. With `xyb_weights` its channels are XYB
    /// integers under those LF weights, coded as they are.
    Reference { xyb_weights: Option<[f32; 3]> },
}

/// The patch dictionary of LfGlobal: a ten-context entropy stream.
fn write_patch_dictionary(w: &mut BitWriter, symbols: &[(u32, u32)]) -> Result<()> {
    let mut stats = ValueStats::new(crate::patches::PATCH_NUM_CONTEXTS);
    for &(c, v) in symbols {
        stats.add(c, v);
    }
    let codes = EntropyCodes::build_clustered(&stats, 1, crate::patches::PATCH_NUM_CONTEXTS)?;
    codes.write_prelude(w);
    codes.write_symbols(w, symbols.iter().copied());
    Ok(())
}

/// Append one frame of the picture (header, TOC, sections) to a
/// byte-aligned writer — preceded by a reference frame when a patch
/// dictionary makes the pair smaller.
fn write_frame(
    w: &mut BitWriter,
    spec: &EncodeSpec,
    frame: FrameSource<'_>,
    is_last: bool,
) -> Result<()> {
    let FrameSource {
        pixels,
        duration,
        placement,
    } = frame;
    // A layer is coded at its own size; the image headers keep the
    // canvas. Patches would put a second frame in front of it and
    // take the canvas's reference slot.
    let layer_spec;
    let spec = match placement {
        Some(p) => {
            layer_spec = EncodeSpec {
                width: p.width,
                height: p.height,
                patches: false,
                ..spec.clone()
            };
            &layer_spec
        }
        None => spec,
    };
    if let Some(distance) = spec.vardct_distance {
        return write_vardct_frame(w, spec, &pixels, duration, is_last, distance, placement);
    }
    let role = FrameRole::Regular {
        duration,
        is_last,
        patches: None,
        placement,
    };
    let lossless = quantizer_for_quality(spec.quality, spec.bits) == 1;
    let plan = if spec.patches && spec.animation.is_none() && lossless {
        pixels.validate(
            spec.width as usize,
            spec.height as usize,
            spec.num_channels(),
            (1i64 << spec.bits) - 1,
        )?;
        crate::enc_patches::find_patches(
            &pixels,
            spec.width as usize,
            spec.height as usize,
            spec.num_colour(),
            false,
        )
    } else {
        None
    };
    let plain = modular_frame(spec, &pixels, role)?;
    if let Some(plan) = plan {
        // Coded both ways: the dictionary stays only when the
        // reference frame and the emptied picture are smaller
        // together than the picture as it is.
        let pair = patched_modular_frames(spec, &pixels, &plan, duration, is_last)?;
        if pair.len() < plain.len() {
            w.write_bytes(&pair);
            return Ok(());
        }
    }
    w.write_bytes(&plain);
    Ok(())
}

/// A reference frame holding the patches of `plan`, then the picture
/// coded without them and with their dictionary.
fn patched_modular_frames(
    spec: &EncodeSpec,
    pixels: &Pixels<'_>,
    plan: &crate::enc_patches::PatchPlan,
    duration: u32,
    is_last: bool,
) -> Result<Vec<u8>> {
    let atlas_spec = EncodeSpec {
        width: plan.atlas_width as u32,
        height: plan.atlas_height as u32,
        patches: false,
        ..spec.clone()
    };
    // The reference frame carries every channel of the image: the
    // extra ones are not patched and stay empty.
    let mut planes = plan.atlas.clone();
    while planes.len() < spec.num_channels() {
        planes.push(vec![0i32; plan.atlas_width * plan.atlas_height]);
    }
    let atlas = Pixels::Planes {
        planes: &planes,
        width: plan.atlas_width,
    };
    let mut out = modular_frame(
        &atlas_spec,
        &atlas,
        FrameRole::Reference { xyb_weights: None },
    )?;
    let symbols = crate::enc_patches::dictionary_symbols(
        &plan.entries,
        PATCH_REFERENCE_SLOT,
        usize::from(spec.alpha),
        crate::enc_patches::BLEND_REPLACE,
    );
    let emptied = Pixels::Filled {
        base: pixels,
        fills: &plan.fills,
    };
    out.extend(modular_frame(
        spec,
        &emptied,
        FrameRole::Regular {
            duration,
            is_last,
            patches: Some(&symbols),
            placement: None,
        },
    )?);
    Ok(out)
}

/// One Modular frame (header, TOC, sections) as bytes.
fn modular_frame(spec: &EncodeSpec, pixels: &Pixels<'_>, role: FrameRole<'_>) -> Result<Vec<u8>> {
    let xyb_weights = match role {
        FrameRole::Reference { xyb_weights } => xyb_weights,
        FrameRole::Regular { .. } => None,
    };
    let coded = code_frame(spec, pixels, xyb_weights.is_some())?;
    let single = coded.groups.is_empty();
    let mut sections: Vec<Vec<u8>> = Vec::new();
    {
        let mut lf = BitWriter::new();
        if let FrameRole::Regular {
            patches: Some(symbols),
            ..
        } = role
        {
            write_patch_dictionary(&mut lf, symbols)?;
        }
        write_global_modular_header(&mut lf, &coded, xyb_weights)?;
        if !coded.global.is_empty() {
            // One section's symbols are unpacked at a time (the ANS
            // writer walks them backwards).
            let pairs: Vec<(u32, u32)> = coded.global.iter().collect();
            coded
                .leaf_codes
                .write_symbols(&mut lf, pairs.iter().copied());
        }
        lf.zero_pad_to_byte();
        sections.push(lf.into_bytes());
    }
    if !single {
        for _ in 0..spec.num_lf_groups() {
            sections.push(Vec::new()); // ModularLfGroup: nothing to code
        }
        sections.push(Vec::new()); // HfGlobal: absent for kModular
        // Each group's symbols are freed as soon as its bytes exist.
        let leaf_codes = &coded.leaf_codes;
        sections.extend(crate::par::par_map(
            spec.threads,
            coded.groups,
            |_, group| {
                let mut gw = BitWriter::new();
                gw.write_bool(true); // use_global_tree
                gw.write_bool(true); // default_wp
                gw.write_bits(2, 0); // nb_transforms = 0
                let pairs: Vec<(u32, u32)> = group.iter().collect();
                drop(group);
                leaf_codes.write_symbols(&mut gw, pairs.iter().copied());
                gw.into_bytes()
            },
        ));
    }
    let mut toc = Vec::with_capacity(sections.len());
    for s in &sections {
        if s.len() > MAX_SECTION_BYTES {
            return Err(Error::unsupported(
                "JXL encoder: section exceeds the TOC range",
            ));
        }
        toc.push(s.len() as u32);
    }
    let (duration, is_last, patches, placement) = match role {
        FrameRole::Regular {
            duration,
            is_last,
            patches,
            placement,
        } => (duration, is_last, patches.is_some(), placement),
        FrameRole::Reference { .. } => (0, false, false, None),
    };
    let shape = FrameShape {
        vardct: None,
        xyb: spec.vardct_distance.is_some(),
        group_size_shift: spec.group_size_shift,
        num_extra: u32::from(spec.alpha),
        have_animation: spec.animation.is_some(),
        duration,
        is_last,
        reference: matches!(role, FrameRole::Reference { .. }).then_some((spec.width, spec.height)),
        patches,
        placement,
    };
    let mut w = BitWriter::new();
    write_frame_header_and_toc(&mut w, &shape, &toc)?;
    for s in &sections {
        w.write_bytes(s);
    }
    Ok(w.into_bytes())
}

/// LF weights of the reference frame of a lossy picture's patches:
/// its integers are XYB differences in steps of `m / 128` (L.2.2) —
/// about a third of an 8-bit code of luma at distance 1, coarser in
/// proportion to the distance (the weights are powers of two, exact
/// in the half floats they are written as).
fn patch_weights(distance: f32) -> [f32; 3] {
    let coarser = 2f32.powi(distance.clamp(1.0, 8.0).log2().round() as i32);
    [coarser / 64.0, coarser / 8.0, coarser / 8.0]
}

/// The reference picture of `plan` for an XYB image: per entry the
/// XYB difference between its pixels and the colour its occurrences
/// are painted over with, as the integers (Y', X', B' − Y') a Modular
/// frame of an XYB image carries, followed by empty extra channels.
fn xyb_patch_planes(
    spec: &EncodeSpec,
    plan: &crate::enc_patches::PatchPlan,
    weights: [f32; 3],
) -> Vec<Vec<i32>> {
    let opsin = crate::vardct_enc::Opsin::new(spec.bits);
    let n = plan.atlas_width * plan.atlas_height;
    let mut planes = vec![vec![0i32; n]; 3 + usize::from(spec.alpha)];
    let xyb_of = |rgb: [i32; 3]| -> [f32; 3] {
        if spec.grey {
            opsin.xyb(rgb[0], rgb[0], rgb[0])
        } else {
            opsin.xyb(rgb[0], rgb[1], rgb[2])
        }
    };
    let scale = weights.map(|m| 128.0 / m);
    for e in &plan.entries {
        let ground = xyb_of(e.fill);
        for y in 0..e.h {
            for x in 0..e.w {
                let i = (e.ay + y) * plan.atlas_width + e.ax + x;
                let mut rgb = [0i32; 3];
                for (slot, plane) in rgb.iter_mut().zip(&plan.atlas) {
                    *slot = plane[i];
                }
                let v = xyb_of(rgb);
                let x_q = ((v[0] - ground[0]) * scale[0]).round() as i32;
                let y_q = ((v[1] - ground[1]) * scale[1]).round() as i32;
                let b_q = ((v[2] - ground[2]) * scale[2]).round() as i32;
                planes[0][i] = y_q;
                planes[1][i] = x_q;
                planes[2][i] = b_q - y_q;
            }
        }
    }
    planes
}

/// Append one VarDCT frame of the picture — preceded by a reference
/// frame when the picture has patches and the pair is no larger.
fn write_vardct_frame(
    w: &mut BitWriter,
    spec: &EncodeSpec,
    pixels: &Pixels<'_>,
    duration: u32,
    is_last: bool,
    distance: f32,
    placement: Option<FramePlacement>,
) -> Result<()> {
    pixels.validate(
        spec.width as usize,
        spec.height as usize,
        spec.num_channels(),
        (1i64 << spec.bits) - 1,
    )?;
    let plain = vardct_frame(spec, pixels, duration, is_last, distance, None, placement)?;
    let plan = if spec.patches && spec.animation.is_none() {
        // Added to the frame, a patch is the difference to the colour
        // under it: one entry per glyph and ground.
        crate::enc_patches::find_patches(
            pixels,
            spec.width as usize,
            spec.height as usize,
            spec.num_colour(),
            true,
        )
    } else {
        None
    };
    if let Some(plan) = plan {
        let weights = patch_weights(distance);
        let planes = xyb_patch_planes(spec, &plan, weights);
        let atlas_spec = EncodeSpec {
            width: plan.atlas_width as u32,
            height: plan.atlas_height as u32,
            grey: false,
            quality: 100,
            patches: false,
            ..spec.clone()
        };
        let atlas = Pixels::Planes {
            planes: &planes,
            width: plan.atlas_width,
        };
        let mut pair = modular_frame(
            &atlas_spec,
            &atlas,
            FrameRole::Reference {
                xyb_weights: Some(weights),
            },
        )?;
        let symbols = crate::enc_patches::dictionary_symbols(
            &plan.entries,
            PATCH_REFERENCE_SLOT,
            usize::from(spec.alpha),
            crate::enc_patches::BLEND_ADD,
        );
        let mut dictionary = BitWriter::new();
        write_patch_dictionary(&mut dictionary, &symbols)?;
        let emptied = Pixels::Filled {
            base: pixels,
            fills: &plan.fills,
        };
        pair.extend(vardct_frame(
            spec,
            &emptied,
            duration,
            is_last,
            distance,
            Some(&dictionary),
            None,
        )?);
        // The glyphs of the pair are exact to a fraction of a code
        // where the plain frame quantises them: the pair is taken
        // whenever it is not also larger.
        if pair.len() <= plain.len() {
            w.write_bytes(&pair);
            return Ok(());
        }
    }
    w.write_bytes(&plain);
    Ok(())
}

/// One VarDCT frame (header, TOC, sections) as bytes; `dictionary` is
/// its serialised patch dictionary when it has one.
fn vardct_frame(
    spec: &EncodeSpec,
    pixels: &Pixels<'_>,
    duration: u32,
    is_last: bool,
    distance: f32,
    dictionary: Option<&BitWriter>,
    placement: Option<FramePlacement>,
) -> Result<Vec<u8>> {
    let n_colour = spec.num_colour();
    let input = crate::vardct_enc::VarDctInput {
        width: spec.width as usize,
        height: spec.height as usize,
        bits: spec.bits,
        pixels,
        n_colour,
    };
    let learn = LearnParams {
        threads: spec.threads,
        ..learn_params_for(spec.effort)
    };
    let opts = crate::vardct_enc::VarDctOptions {
        distance,
        effort: spec.effort,
        threads: spec.threads,
        forced: spec.vardct_transform,
    };
    let (sections, rate) = crate::vardct_enc::encode_frame(&input, &opts, &learn, dictionary)?;
    let mut toc = Vec::with_capacity(sections.len());
    for s in &sections {
        if s.len() > MAX_SECTION_BYTES {
            return Err(Error::unsupported(
                "JXL encoder: section exceeds the TOC range",
            ));
        }
        toc.push(s.len() as u32);
    }
    let shape = FrameShape {
        vardct: Some(VarDctShape {
            x_qm_scale: rate.x_qm_scale,
            b_qm_scale: rate.b_qm_scale,
            gab: rate.gab,
            epf_iters: rate.epf_iters,
        }),
        xyb: true,
        group_size_shift: 1,
        num_extra: u32::from(spec.alpha),
        have_animation: spec.animation.is_some(),
        duration,
        is_last,
        reference: None,
        patches: dictionary.is_some(),
        placement,
    };
    let mut w = BitWriter::new();
    write_frame_header_and_toc(&mut w, &shape, &toc)?;
    for s in &sections {
        w.write_bytes(s);
    }
    Ok(w.into_bytes())
}

/// Whether the VarDCT coder takes this picture: integer samples of
/// any supported depth in sRGB (the forward XYB transform here is
/// defined from sRGB). The depth only sets how finely the decoded
/// picture is presented — XYB is coded the same whatever it is.
pub fn vardct_applies(bits: u32, colour: &ColourSpec) -> bool {
    (1..=16).contains(&bits)
        && matches!(colour, ColourSpec::Enumerated { primaries, transfer }
            if enum_primaries(*primaries) == 1 && enum_transfer(*transfer) == 13)
}

/// Encode `frames` as one bare codestream (`FF 0A` …). One frame
/// without an [`AnimationSpec`] is a still; several frames require
/// one.
pub fn encode_codestream(spec: &EncodeSpec, frames: &[FrameInput]) -> Result<Vec<u8>> {
    let width = spec.width as usize;
    encode_frames(
        spec,
        frames.iter().map(|f| {
            FrameSource::new(
                Pixels::Planes {
                    planes: &f.channels,
                    width,
                },
                f.duration,
            )
        }),
    )
}

/// [`encode_codestream`] taking the frames by value.
pub fn encode_codestream_owned(spec: &EncodeSpec, frames: Vec<FrameInput>) -> Result<Vec<u8>> {
    encode_codestream(spec, &frames)
}

/// [`encode_codestream`] over picture views with their durations: the
/// coders read each group from the view when they code it, so no copy
/// of a picture is made.
pub(crate) fn encode_frames<'a>(
    spec: &EncodeSpec,
    frames: impl ExactSizeIterator<Item = FrameSource<'a>>,
) -> Result<Vec<u8>> {
    if frames.len() == 0 {
        return Err(Error::invalid("JXL encoder: no frame to encode"));
    }
    if frames.len() > 1 && spec.animation.is_none() {
        return Err(Error::invalid(
            "JXL encoder: several frames need an AnimationSpec (tick rate)",
        ));
    }
    let mut frames = frames.peekable();
    if spec.exact_when_smaller
        && spec.vardct_distance.is_some()
        && spec.animation.is_none()
        && frames.len() == 1
        && let Some(&only) = frames.peek()
    {
        let pixels = only.pixels;
        let (width, height) = only
            .placement
            .map_or((spec.width as usize, spec.height as usize), |p| {
                (p.width as usize, p.height as usize)
            });
        if width == 0 || height == 0 {
            return Err(Error::invalid("JXL encoder: zero image dimension"));
        }
        pixels.validate(width, height, spec.num_channels(), (1i64 << spec.bits) - 1)?;
        if crate::enc_patches::looks_like_screen_content(&pixels, width, height, spec.num_colour())
        {
            let lossy = EncodeSpec {
                exact_when_smaller: false,
                ..spec.clone()
            };
            let exact = EncodeSpec {
                vardct_distance: None,
                quality: 100,
                ..lossy.clone()
            };
            let lossy = encode_frames(&lossy, std::iter::once(only))?;
            let exact = encode_frames(&exact, std::iter::once(only))?;
            return Ok(if exact.len() <= lossy.len() {
                exact
            } else {
                lossy
            });
        }
    }
    let mut w = BitWriter::new();
    write_prelude(&mut w, spec)?;
    let last = frames.len() - 1;
    for (i, frame) in frames.enumerate() {
        write_frame(&mut w, spec, frame, i == last)?;
    }
    Ok(w.into_bytes())
}

/// One frame for [`encode_frames`]: a view of its samples, its
/// duration in ticks and, for a layer, its place on the canvas (the
/// view then holds the layer's own `width × height`).
#[derive(Debug, Clone, Copy)]
pub(crate) struct FrameSource<'a> {
    pub pixels: Pixels<'a>,
    pub duration: u32,
    pub placement: Option<FramePlacement>,
}

impl<'a> FrameSource<'a> {
    /// A whole-canvas frame.
    pub(crate) fn new(pixels: Pixels<'a>, duration: u32) -> Self {
        Self {
            pixels,
            duration,
            placement: None,
        }
    }
}

/// How one layer of a layered animation is written: its frame fields,
/// and the rectangle a zero-duration clearing frame empties after it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct LayerStep {
    pub placement: FramePlacement,
    pub clear: Option<FramePlacement>,
}

/// The frame fields of a layer `rect` (`x, y, width, height`) of a
/// `canvas` (see [`crate::layer`] for the mapping): the layer blends
/// over the canvas kept in [`CANVAS_REFERENCE_SLOT`] and is saved back
/// unless it is disposed; a background disposal is a clearing frame
/// over the part of the rectangle that is on the canvas. `over` asks
/// for alpha compositing, which is `kBlend` when the image has alpha
/// and `kReplace` when it has none. `is_last`: nothing follows, so
/// nothing is saved or cleared.
pub(crate) fn plan_layer(
    canvas: (u32, u32),
    rect: (i32, i32, u32, u32),
    over: bool,
    has_alpha: bool,
    dispose: crate::layer::LayerDispose,
    is_last: bool,
) -> LayerStep {
    use crate::layer::LayerDispose;
    let base = FramePlacement {
        canvas_width: canvas.0,
        canvas_height: canvas.1,
        x0: rect.0,
        y0: rect.1,
        width: rect.2,
        height: rect.3,
        blend: over && has_alpha,
        source: CANVAS_REFERENCE_SLOT,
        save_as_reference: 0,
        name: "",
    };
    let keep = matches!(dispose, LayerDispose::None | LayerDispose::Unspecified);
    let clear = (dispose == LayerDispose::Background && !is_last)
        .then(|| crate::layer::clip_rect(rect.0, rect.1, rect.2, rect.3, canvas.0, canvas.1))
        .flatten()
        .map(|(x, y, w, h)| FramePlacement {
            x0: x as i32,
            y0: y as i32,
            width: w,
            height: h,
            blend: false,
            save_as_reference: CANVAS_REFERENCE_SLOT,
            ..base
        });
    LayerStep {
        placement: FramePlacement {
            save_as_reference: if keep && !is_last {
                CANVAS_REFERENCE_SLOT
            } else {
                0
            },
            ..base
        },
        clear,
    }
}

/// The channels of a clearing frame: `width × height` samples of
/// `fill` per channel (codestream order).
pub(crate) fn fill_planes(width: u32, height: u32, fill: &[i32]) -> Vec<Vec<i32>> {
    let n = width as usize * height as usize;
    fill.iter().map(|&v| vec![v; n]).collect()
}

/// Append one frame of `spec`'s image to a byte-aligned writer (the
/// `jpegxl` muxer's clearing and background frames).
#[cfg(feature = "registry")]
pub(crate) fn append_frame(
    w: &mut BitWriter,
    spec: &EncodeSpec,
    frame: FrameSource<'_>,
    is_last: bool,
) -> Result<()> {
    write_frame(w, spec, frame, is_last)
}

// ---- container -----------------------------------------------------------------

fn push_box(out: &mut Vec<u8>, kind: &[u8; 4], payload: &[u8]) -> Result<()> {
    let len = payload.len() + 8;
    if len > u32::MAX as usize {
        return Err(Error::unsupported("JXL encoder: box larger than 4 GiB"));
    }
    out.extend_from_slice(&(len as u32).to_be_bytes());
    out.extend_from_slice(kind);
    out.extend_from_slice(payload);
    Ok(())
}

/// Wrap a codestream in the 18181-2 box file: signature, `ftyp`, then
/// the metadata boxes (`Exif` with a zero TIFF-header offset, `xml `)
/// ahead of the `jxlc` codestream box.
pub fn wrap_container(
    codestream: &[u8],
    exif: Option<&[u8]>,
    xmp: Option<&[u8]>,
) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(codestream.len() + 64);
    out.extend_from_slice(&[
        0, 0, 0, 0x0C, b'J', b'X', b'L', b' ', 0x0D, 0x0A, 0x87, 0x0A,
    ]);
    out.extend_from_slice(&[
        0, 0, 0, 0x14, b'f', b't', b'y', b'p', b'j', b'x', b'l', b' ', 0, 0, 0, 0, b'j', b'x',
        b'l', b' ',
    ]);
    if let Some(exif) = exif {
        let mut payload = Vec::with_capacity(exif.len() + 4);
        payload.extend_from_slice(&0u32.to_be_bytes());
        payload.extend_from_slice(exif);
        push_box(&mut out, b"Exif", &payload)?;
    }
    if let Some(xmp) = xmp {
        push_box(&mut out, b"xml ", xmp)?;
    }
    push_box(&mut out, b"jxlc", codestream)?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quantizer_is_monotone_and_lossless_only_at_100() {
        assert_eq!(quantizer_for_quality(100, 8), 1);
        assert_eq!(quantizer_for_quality(100, 16), 1);
        let mut prev = 1;
        for q in (0..100).rev() {
            let m = quantizer_for_quality(q, 8);
            assert!(m >= 2, "q{q} is lossy");
            assert!(m >= prev, "q{q}: {m} < {prev}");
            prev = m;
        }
        assert_eq!(
            quantizer_for_quality(90, 16),
            quantizer_for_quality(90, 8) << 8
        );
        assert_eq!(quantizer_for_quality(90, 8), 2);
        assert_eq!(quantizer_for_quality(50, 8), 18);
    }

    #[test]
    fn encoded_icc_header_only_profile_is_the_residual_stream() {
        let profile = vec![7u8; 128];
        let enc = encoded_icc_stream(&profile);
        assert_eq!(enc[0], 128);
        assert_eq!(enc[1], 1); // varint(128) = 0x80 0x01
        assert_eq!(enc[2], 0); // commands_size 0
        assert_eq!(enc.len(), 3 + 128);
        assert_eq!(crate::icc::reconstruct_icc_profile(&enc).unwrap(), profile);
        let mut long = vec![0u8; 300];
        for (i, b) in long.iter_mut().enumerate() {
            *b = (i * 31) as u8;
        }
        let enc = encoded_icc_stream(&long);
        assert_eq!(crate::icc::reconstruct_icc_profile(&enc).unwrap(), long);
    }
}
