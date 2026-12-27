//! [`DecodeOptions`] and [`EncodeOptions`].

use crate::api::AnimationInfo;

/// Decode limits and behaviour switches.
///
/// Limits are checked against the codestream's `SizeHeader` /
/// `ImageMetadata` **before** any pixel buffer is allocated; a hit
/// returns [`Error::LimitExceeded`](crate::Error::LimitExceeded).
/// `None` means unlimited.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct DecodeOptions {
    /// Maximum image width in pixels.
    pub max_width: Option<u32>,
    /// Maximum image height in pixels.
    pub max_height: Option<u32>,
    /// Maximum `width × height`.
    pub max_pixels: Option<u64>,
    /// Maximum size of the decoded output image in bytes
    /// (`width × height × bytes_per_pixel` of the native layout). The
    /// decoder's working set is larger — every channel is held as
    /// `i32` (or `f32`) samples while decoding, roughly four bytes per
    /// sample per channel — so budget accordingly.
    pub max_bytes: Option<u64>,
    /// Reject trailing bytes after the last frame of a raw codestream
    /// (an ISOBMFF file's box structure is always validated). Default
    /// `false`: trailing bytes are ignored.
    pub strict: bool,
    /// Whether [`decode_all`](crate::decode_all) composes frames onto
    /// the image canvas per ISO/IEC 18181-1 §C.2 (blending, crops,
    /// reference frames) and returns only the *presented* frames.
    /// With `false` every decoded frame is returned as-is at its own
    /// frame-rectangle geometry, un-blended, including zero-duration
    /// layers. Default `true`.
    pub coalesce: bool,
    /// Whether [`decode_all`](crate::decode_all) hands out the
    /// animation as layers: one frame per presented frame, each with a
    /// [`LayerRecord`](crate::layer::LayerRecord) in
    /// [`Frame::layer`](crate::Frame::layer) — the file's own
    /// sub-rectangle with its offset, blending and disposal where the
    /// record model can draw it, the changed rectangle of the composed
    /// picture otherwise (see [`crate::layer`]). Playing the layers
    /// shows the pictures the default mode returns. Takes precedence
    /// over `coalesce`. Default `false`.
    pub layers: bool,
    /// Worker budget for the decoder (default `1`: serial). Advisory —
    /// the decoded pixels never depend on it.
    pub threads: usize,
}

impl DecodeOptions {
    /// Default `max_bytes`: 1 GiB of decoded output.
    pub const DEFAULT_MAX_BYTES: u64 = 1 << 30;
    /// Default `max_width` / `max_height`: 2^30 − 1 (the largest
    /// `SizeHeader` dimension the `u(30)` field can express).
    pub const DEFAULT_MAX_DIMENSION: u32 = (1 << 30) - 1;

    /// Same as [`Default::default`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Builder: set `max_width` (`None` = unlimited).
    pub fn with_max_width(mut self, max_width: impl Into<Option<u32>>) -> Self {
        self.max_width = max_width.into();
        self
    }

    /// Builder: set `max_height` (`None` = unlimited).
    pub fn with_max_height(mut self, max_height: impl Into<Option<u32>>) -> Self {
        self.max_height = max_height.into();
        self
    }

    /// Builder: set `max_pixels` (`None` = unlimited).
    pub fn with_max_pixels(mut self, max_pixels: impl Into<Option<u64>>) -> Self {
        self.max_pixels = max_pixels.into();
        self
    }

    /// Builder: set `max_bytes` (`None` = unlimited).
    pub fn with_max_bytes(mut self, max_bytes: impl Into<Option<u64>>) -> Self {
        self.max_bytes = max_bytes.into();
        self
    }

    /// Builder: set `strict`.
    pub fn with_strict(mut self, strict: bool) -> Self {
        self.strict = strict;
        self
    }

    /// Builder: set `coalesce`.
    pub fn with_coalesce(mut self, coalesce: bool) -> Self {
        self.coalesce = coalesce;
        self
    }

    /// Builder: set `layers`.
    pub fn with_layers(mut self, layers: bool) -> Self {
        self.layers = layers;
        self
    }

    /// Builder: set `threads` (`0` is treated as `1`).
    pub fn with_threads(mut self, threads: usize) -> Self {
        self.threads = threads.max(1);
        self
    }

    /// Remove every limit (`strict` and `coalesce` unchanged).
    pub fn unlimited(mut self) -> Self {
        self.max_width = None;
        self.max_height = None;
        self.max_pixels = None;
        self.max_bytes = None;
        self
    }
}

impl Default for DecodeOptions {
    fn default() -> Self {
        Self {
            max_width: Some(Self::DEFAULT_MAX_DIMENSION),
            max_height: Some(Self::DEFAULT_MAX_DIMENSION),
            max_pixels: Some(Self::DEFAULT_MAX_BYTES),
            max_bytes: Some(Self::DEFAULT_MAX_BYTES),
            strict: false,
            coalesce: true,
            layers: false,
            threads: 1,
        }
    }
}

/// How much work the encoder spends on context modelling: a
/// speed / density trade-off that never changes the decoded pixels.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum Effort {
    /// A small MA tree over the simple predictors, no self-correcting
    /// predictor: the fastest.
    Fast,
    /// A learned MA tree with the self-correcting predictor (default).
    #[default]
    Balanced,
    /// A larger learning sample and a deeper tree.
    Thorough,
}

/// Encoder options.
///
/// `#[non_exhaustive]`: build with [`new`](Self::new) / `Default` and
/// the `with_*` builders.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct EncodeOptions {
    /// Advisory quality `0..=100` (default `100`). `100` is lossless
    /// Modular; below it the Modular residuals are quantised with the
    /// step [`crate::encoder::quantizer_for_quality`] documents
    /// (`round(2^((100 − q) / 12))` at 8 bits, scaled with the depth),
    /// so a lower quality never produces a larger file on textured
    /// content.
    pub quality: u8,
    /// Always write the 18181-2 box file (signature, `ftyp`, `jxlc`).
    /// Default `false`: a bare codestream unless an `Exif` / `xml `
    /// box is needed for the image's metadata.
    pub container: bool,
    /// `group_dim = 128 << group_size_shift` (F.2), `0..=3`; default
    /// `1` (256-pixel groups).
    pub group_size_shift: u8,
    /// Tick rate and loop count for [`encode_all`](crate::encode_all):
    /// frame durations are then the frames' `ticks`. `None` (default)
    /// writes a 1000 Hz tick and takes each frame's `delay` rounded to
    /// milliseconds (`100` ms when a frame has none).
    pub animation: Option<AnimationInfo>,
    /// Speed / density trade-off of the Modular coder (default
    /// [`Effort::Balanced`]).
    pub effort: Effort,
    /// Lossy target as a distance instead of a quality: about `1.0` is
    /// visually lossless, larger is smaller and worse, `0.0` is
    /// lossless. `None` (default) derives it from `quality`
    /// (`(100 − quality) / 10` down to quality 50, then steeper).
    pub distance: Option<f32>,
    /// Keep lossy requests on the Modular coder (quantised residuals)
    /// instead of VarDCT. Default `false`.
    pub modular: bool,
    /// Worker budget for the per-group work of the encoder (default
    /// `1`: serial). The output bytes are identical at every budget.
    /// The registry encoder sets it from the framework's
    /// `ExecutionContext`; this crate never asks the host for its
    /// core count.
    pub threads: usize,
    /// Look for repeated glyph-like regions (text, icons) and code
    /// each once, in a reference frame in front of the picture's own
    /// frame, placed by a patch dictionary — kept only when the file
    /// comes out smaller. Default `true`; stills only. The output then
    /// holds two frames, so turn it off for a stream that is to be
    /// re-timed frame by frame (the registry encoder does).
    pub patches: bool,
    /// Let the lossless symbol streams copy earlier symbols (LZ77
    /// with the two-dimensional distance codes) — elected per frame,
    /// kept only where it is estimated smaller. Default `true`.
    pub lz77: bool,
}

impl EncodeOptions {
    /// Builder: set `distance` (negative values are treated as 0).
    pub fn with_distance(mut self, distance: impl Into<Option<f32>>) -> Self {
        self.distance = distance.into().map(|d| d.max(0.0));
        self
    }

    /// Builder: set `modular`.
    pub fn with_modular(mut self, modular: bool) -> Self {
        self.modular = modular;
        self
    }

    /// Builder: set `threads` (`0` is treated as `1`).
    pub fn with_threads(mut self, threads: usize) -> Self {
        self.threads = threads.max(1);
        self
    }

    /// Builder: set `patches`.
    pub fn with_patches(mut self, patches: bool) -> Self {
        self.patches = patches;
        self
    }

    /// Builder: set `lz77`.
    pub fn with_lz77(mut self, lz77: bool) -> Self {
        self.lz77 = lz77;
        self
    }

    /// Builder: set `effort`.
    pub fn with_effort(mut self, effort: Effort) -> Self {
        self.effort = effort;
        self
    }

    /// Same as [`Default::default`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Builder: set `quality` (clamped to `100`).
    pub fn with_quality(mut self, quality: u8) -> Self {
        self.quality = quality.min(100);
        self
    }

    /// Builder: set `container`.
    pub fn with_container(mut self, container: bool) -> Self {
        self.container = container;
        self
    }

    /// Builder: set `group_size_shift` (clamped to `3`).
    pub fn with_group_size_shift(mut self, shift: u8) -> Self {
        self.group_size_shift = shift.min(3);
        self
    }

    /// Builder: set `animation`.
    pub fn with_animation(mut self, animation: impl Into<Option<AnimationInfo>>) -> Self {
        self.animation = animation.into();
        self
    }

    /// `true` when the output is lossy (`quality < 100` or a positive
    /// `distance`).
    pub fn is_lossy(&self) -> bool {
        match self.distance {
            Some(d) => d > 0.0,
            None => self.quality < 100,
        }
    }
}

impl PartialEq for EncodeOptions {
    fn eq(&self, other: &Self) -> bool {
        // The distance compares by bit pattern so equality stays total.
        self.quality == other.quality
            && self.container == other.container
            && self.group_size_shift == other.group_size_shift
            && self.animation == other.animation
            && self.effort == other.effort
            && self.distance.map(f32::to_bits) == other.distance.map(f32::to_bits)
            && self.modular == other.modular
            && self.threads == other.threads
            && self.patches == other.patches
            && self.lz77 == other.lz77
    }
}

impl Eq for EncodeOptions {}

impl Default for EncodeOptions {
    fn default() -> Self {
        Self {
            quality: 100,
            container: false,
            group_size_shift: 1,
            animation: None,
            effort: Effort::default(),
            distance: None,
            modular: false,
            threads: 1,
            patches: true,
            lz77: true,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_are_finite() {
        let d = DecodeOptions::default();
        assert!(d.max_width.is_some() && d.max_height.is_some());
        assert_eq!(d.max_bytes, Some(1 << 30));
        assert!(!d.strict);
        assert!(d.coalesce);
        let u = d.unlimited();
        assert!(u.max_width.is_none() && u.max_bytes.is_none() && u.max_pixels.is_none());
    }

    #[test]
    fn encode_defaults_are_lossless_bare_codestream() {
        let e = EncodeOptions::default();
        assert_eq!(e.quality, 100);
        assert!(!e.container && !e.is_lossy());
        assert_eq!(e.group_size_shift, 1);
        assert!(e.animation.is_none());
        let e = e
            .with_quality(200)
            .with_group_size_shift(9)
            .with_container(true);
        assert_eq!((e.quality, e.group_size_shift), (100, 3));
        assert!(e.container);
        assert!(EncodeOptions::new().with_quality(50).is_lossy());
    }
}
