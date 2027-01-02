# oxideav-jpegxl

[![CI](https://github.com/OxideAV/oxideav-jpegxl/actions/workflows/ci.yml/badge.svg)](https://github.com/OxideAV/oxideav-jpegxl/actions/workflows/ci.yml) [![crates.io](https://img.shields.io/crates/v/oxideav-jpegxl.svg)](https://crates.io/crates/oxideav-jpegxl) [![docs.rs](https://docs.rs/oxideav-jpegxl/badge.svg)](https://docs.rs/oxideav-jpegxl) [![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

Pure-Rust **JPEG XL** (JXL, ISO/IEC 18181-1 codestream + 18181-2 box
file format) decoder and encoder (lossless Modular, lossy VarDCT),
usable standalone or through
the [oxideav](https://github.com/OxideAV/oxideav-workspace) framework. Built
clean-room from the published specification and the conformance /
behavioural-trace fixtures committed under `docs/image/jpegxl/` only —
no external codec source is consulted. Zero C dependencies, zero FFI,
zero `*-sys`.

The crate follows the workspace's image-crate API contract
(`IMAGE_CRATE_API.md`): `probe` / `info` / `decode` / `decode_rgba8` /
`decode_all` / `encode` / `encode_all` over a packed `JxlImage`, with
`oxideav-core` optional behind the default-on `registry` feature. The
decoder reads Modular images with ordinary or delta palettes, as well as
VarDCT codestreams. Progressive AC supports full-resolution integer
alpha, including across multiple groups. Progressive DC still requires
a scaled LF reference and returns `Error::Unsupported`. The encoder writes
Modular codestreams when lossless (learned MA trees, palettes) and
VarDCT codestreams in XYB when lossy, with ICC / Exif / XMP carriage
and animations.

[Engineering notes](ENGINEERING.md) cover encoding decisions, decoder coverage, format limits and planar byte layout.

For a losslessly recompressed JPEG, use
`oxideav_jpegxl::jpeg_reconstruct::reconstruct_jpeg(&bytes)?` to recover
the original file, including its scan structure and metadata. This requires
a boxed JPEG XL file with a `jbrd` reconstruction box. See
[format limits](ENGINEERING.md#not-yet-implemented).

## Standalone use

```toml
[dependencies]
oxideav-jpegxl = { version = "0.0", default-features = false }
```

```rust
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let bytes = std::fs::read("in.jxl")?;
    if oxideav_jpegxl::probe(&bytes) {
        let info = oxideav_jpegxl::info(&bytes)?;      // headers only
        println!("{}x{} {:?} frames={} alpha={} icc={}",
            info.width, info.height, info.format, info.frames, info.has_alpha, info.has_icc);

        let img = oxideav_jpegxl::decode(&bytes)?;     // JxlImage, native packed layout
        let rgba: Vec<u8> = img.to_rgba8();            // 4 * width bytes per row
        let (w, h) = (img.width(), img.height());

        // Animations: every presented frame with its display delay.
        for frame in oxideav_jpegxl::decode_all(&bytes)? {
            let _ = (frame.image.width(), frame.delay);
        }

        // Encode: lossless Modular by default; `quality < 100` quantises.
        let out = oxideav_jpegxl::encode(&img, &oxideav_jpegxl::EncodeOptions::new())?;
        assert_eq!(oxideav_jpegxl::decode(&out)?.as_bytes(), img.as_bytes());
        let smaller = oxideav_jpegxl::encode(
            &img, &oxideav_jpegxl::EncodeOptions::new().with_quality(80))?;
        let _ = smaller;
    }
    Ok(())
}
```

Root items: `probe(&[u8]) -> bool`, `info -> ImageInfo`,
`decode -> JxlImage`, `decode_with(&DecodeOptions)`,
`decode_rgb8 -> RgbImage`, `decode_rgba8 -> RgbaImage`,
`decode_all -> Vec<Frame>` (+ `decode_all_with`), `decode_from<R: Read>`,
`encode` / `encode_rgb8` / `encode_rgba8` / `encode_to` /
`encode_all` (see *Encoding* below), types
`JxlImage`, `Plane`, `ColorInfo`,
`ColorRange`, `Metadata`, `RgbImage`, `RgbaImage`, `PixelFormat`
(= `JxlPixelFormat`), `ImageInfo`, `Frame`, `AnimationInfo`,
`DecodeOptions`, `EncodeOptions`, `Error` (= `JxlError`).

`JxlImage` is `{ width, height, format, planes: Vec<Plane>, color,
metadata, bits_per_sample }` — one packed plane (stride `width ×
bytes_per_pixel`), or the three `Y` / `Cb` / `Cr` planes of a
recompressed JPEG (`PixelFormat::plane_count`, `plane_dims`); no
`palette` (the Modular palette transform is undone inside the
decoder). `JxlImage::new` / `from_rgb8` /
`from_rgba8` validate geometry and return `Result`.

Depth APIs keep their names: `headers` (committee-draft preamble),
`probe_fdis -> HeadersFdis` (2024 bundle layout), `container::JxlFile`
(18181-2 boxes), `jpeg_reconstruct::reconstruct_jpeg` (byte-exact JPEG
reconstruction from a `jbrd`-carrying transcode), `extract_codestream`.

## Framework use

With the default `registry` feature:

```rust
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut ctx = oxideav_core::RuntimeContext::new();
    oxideav_jpegxl::register(&mut ctx);               // codec "jpegxl", decoder + encoder
    let mut params = oxideav_core::CodecParameters::video(
        oxideav_core::CodecId::new(oxideav_jpegxl::CODEC_ID_STR));
    let decoder = oxideav_jpegxl::make_decoder(&params)?;  // one .jxl file per packet
    params.width = Some(64);
    params.height = Some(64);
    params.pixel_format = Some(oxideav_core::PixelFormat::Rgb24);
    params.options.insert("quality", "90");
    let encoder = oxideav_jpegxl::make_encoder(&params)?;  // one still file per frame
    let _ = (decoder, encoder);
    Ok(())
}
```

* `register(&mut RuntimeContext)` / `register_codecs(&mut CodecRegistry)`
  / `register_containers(&mut ContainerRegistry)`; `make_decoder` and
  `make_encoder` are both live.
* **Encoder** (`make_encoder`): one complete still file per frame
  received (packet `pts` = frame `pts`, keyframe). It declares the
  eight layouts it codes in `CodecCapabilities::accepted_pixel_formats`
  (`registry::ACCEPTED_PIXEL_FORMATS`: `Rgb24`, `Rgba`, `Rgb48Le`,
  `Rgba64Le`, `Gray8`, `Ya8`, `Gray16Le`, `Ya16Le`) — any other
  `pixel_format` is a typed `Unsupported`, never a silent conversion —
  and the `JxlEncoderOptions` schema: `quality` (`0..=100`, default
  `100` = lossless), `container` (bool), `group_size_shift` (`0..=3`),
  `loop_count` (plays, `0` = forever; handed on with the output
  parameters for the muxer to write). The significant-bits side-channel
  sets the codestream depth (`Rgb48Le` at 12 significant bits is a
  12-bit codestream). It lists `icc`, `exif`, `xmp` and `image-layer`
  in `CodecCapabilities::embedded_blob_kinds`; a frame carrying an
  `image-layer` blob is a layer of the stream's canvas (see *Layers*).
* **Metadata blobs** (`oxideav_core::blob`, core 0.1.40): the demuxer
  puts the codestream ICC profile and the `Exif` / `xml ` box payloads
  on the stream's `CodecParameters::blobs` as `BlobKind::ICC` / `EXIF`
  / `XMP`, the decoder repeats them on the first frame; the encoder
  reads the frame's blobs first and the stream's second (a frame blob
  overrides the stream blob of the same kind) and writes the ICC into
  the codestream, Exif / XMP as boxes. See *Metadata and colour*.
* The `jpegxl` container (`oxideav_jpegxl::demux`, extension `.jxl`,
  both signatures probed) has a demuxer and a muxer. The demuxer
  declares one video stream the way `info` describes the file (native
  `pixel_format`, the enumerated `ColourEncoding` as `color_signal`,
  `pixel_format = None` when the channel set has no contract layout)
  and sets the decoder option `pacing = packet`. A still is one keyframe
  packet with the whole file (time base 1/1). An animation is one packet
  per presented frame: the stream time base is the animation tick
  (`tps_denominator / tps_numerator` s), `duration` the frame's tick
  count and `pts` the running sum; because JPEG XL frames are not
  independently decodable, only the first packet carries bytes and the
  rest are zero-length pacing packets. `metadata()` carries
  `("loop_count", n)` — `AnimationHeader.num_loops`, the number of
  plays, `0` = forever — `("background_color", "#000000ff")` for an
  animation without an alpha channel (see *Layers*) and
  `("icc" | "exif" | "xmp", "present")` flags.
* **Muxer** (`demux::open_muxer`, one `jpegxl` video stream): one
  packet is written verbatim; several packets — one still per picture,
  as the registry encoder and the gateway's per-picture re-encode
  produce — are **spliced** into one animated codestream: the image
  headers are rewritten with an `AnimationHeader` whose tick is the
  stream time base, each frame header is re-emitted with the packet's
  `duration` in ticks (else the gap to the next `pts`, else the
  previous duration; the last packet becomes `is_last`), and the TOCs
  and section bytes are copied verbatim; the first packet's metadata
  boxes are kept. `num_loops` is the stream option `loop_count`
  (plays, `0` = forever, the default); `set_metadata` takes
  `background_color`. Layers are written as cropped, blended frames
  (see *Layers*). Only this crate's frame shapes (`kModular` or XYB
  `kVarDCT`, `kReplace` or `kBlend`, no upsampling / TOC permutation,
  matching canvas, depth and channel set) can be re-timed; anything
  else is `Unsupported` naming the mismatch.
* Decoder option `layers`: `true` hands every presented frame out as
  a layer with its `image-layer` blob instead of the composed canvas
  (default `false`; see *Layers*).
* Decoder option `pacing`: `all` (default — every frame of the file
  comes out of the packet that carried it) or `packet` (one frame per
  packet received, the remainder at `flush`; a packet lends its `pts` to
  the frame it releases). The demuxer asks for `packet`.
* The framework `Decoder` calls `decode_all` and hands out one
  `VideoFrame` per presented frame in the **native packed layout**
  (`Gray8` / `Ya8` / `Rgb24` / `Rgba` / `Gray16Le` / `Ya16Le` /
  `Rgb48Le` / `Rgba64Le`, 1:1 with `oxideav_core::PixelFormat`), with the
  colour-signal side-channel stamped (JPEG XL always signals a
  `ColourEncoding`) and the significant-bits side-channel when the
  declared depth is not the storage width (e.g. 12-bit in `Rgba64Le`).
* `From<JxlImage> for VideoFrame`, `JxlImage::from_video_frame(&VideoFrame,
  &CodecParameters) -> Result` and `TryFrom<(&VideoFrame, &CodecParameters)>`
  bridge the two layers; `From<JxlError> for oxideav_core::Error`
  (`LimitExceeded` → `ResourceExhausted`).
* Deprecated for one release: `decode_one_frame`, `decode_all_frames`,
  `decode_vardct_frame_from_codestream` (planar `VideoFrame`s, see
  the [plane layout notes](ENGINEERING.md)) and root `detect`. The old
  `probe -> Headers` is now `headers` (the contract reuses the name
  `probe` for the `bool` sniff).

## Supported layouts

Decode (native layout of `decode` / `info.format`; the framework frame
uses the same label):

| Codestream | `PixelFormat` | Notes |
|---|---|---|
| grey, `bits_per_sample ≤ 8` | `Gray8` | samples in `0 ..= 2^bits − 1` |
| grey + alpha, ≤ 8 | `Ya8` | |
| RGB, ≤ 8 | `Rgb24` | |
| RGB + alpha, ≤ 8 | `Rgba` | |
| grey, 9 ..= 16 | `Gray16Le` | little-endian `u16`, `bits_per_sample` significant |
| grey + alpha, 9 ..= 16 | `Ya16Le` | |
| RGB, 9 ..= 16 | `Rgb48Le` | |
| RGB + alpha, 9 ..= 16 | `Rgba64Le` | |
| recompressed JPEG, 4:4:4 | `YuvJ444P` | three planes `Y`, `Cb`, `Cr`; full range, matrix 5 (sYCC) |
| recompressed JPEG, 4:2:0 | `YuvJ420P` | chroma `ceil(w / 2) × ceil(h / 2)` |
| recompressed JPEG, 4:2:2 | `YuvJ422P` | chroma `ceil(w / 2) × h` |
| recompressed JPEG, 4:4:0 | `Yuv440P` | chroma `w × ceil(h / 2)`; full range on `ColorInfo` (core has no `YuvJ440P`) |
| recompressed greyscale JPEG | `Gray8` | the luma plane |
| grey, floating point | `GrayF32Le` | little-endian IEEE binary32; `1.0` is the nominal maximum, nothing is clamped |
| RGB, floating point | `RgbF32Le` | 12 bytes per pixel |
| grey + alpha, floating point | `RgbaF32Le` | grey replicated across R, G and B, followed by alpha |
| RGB + alpha, floating point | `RgbaF32Le` | 16 bytes per pixel |

* **A losslessly recompressed JPEG decodes to the JPEG's own samples**
  (round 473): a still whose single frame is `kVarDCT + do_YCbCr`
  (what `cjxl --lossless_jpeg=1` writes, with or without the `jbrd`
  box) runs the exact coefficient decoder of Annex A reconstruction,
  then dequantisation + the 10918-1 A.3.3 IDCT per channel on its own
  sampling lattice, clamped to 8 bits like any JPEG decoder — the
  planar native layout carries exactly those samples. `to_rgb8` /
  `to_rgba8` upsample the chroma planes with the ISO/IEC 18181-1 J.2
  triangle filter (`0.25·A + 0.75·B`, edge-replicated) and apply the
  §L.3 (T.871) matrix. Against `djpeg` on the original JPEG every
  committed fixture is within **≤ 3 per sample** (4:4:4 / grey:
  ≥ 96 % of samples exact, IDCT rounding only; subsampled: ≥ 60 %
  exact, mean ≤ 0.36 — the upsampled chroma stays float here where
  `djpeg` rounds it first). Transcode frames inside an animation, with
  a non-identity orientation or alongside extra channels take the
  generic pipeline and come out as `Rgb24` (J.2 + §L.3 applied in the
  decoder); `info` / the registry stream publish the same label
  `decode` returns. 4:1:1 / 4:1:0 JPEGs cannot be recompressed at all
  (`jpeg_upsampling` describes {1,1}, {2,2}, {2,1}, {1,2} only).
* **Every frame decodes at the declared depth** (round 490): VarDCT
  and XYB frames are converted from their float planes straight to
  `bits_per_sample` (they used to stop at 8 bits), Modular frames keep
  their integers. A 16-bit lossy file of a black-box encoder decodes
  within 3 of 65 535 of the black-box decoder's output (mean 0.06).
* **Floating-point samples** (`float_sample`, round 490) decode to the
  `*F32Le` layouts with `bits_per_sample = 32`, whatever the coded
  width: Modular integers are read as the bit patterns D.3.5 defines
  (one sign bit, `exp_bits` exponent bits, the rest mantissa — binary32
  passes through bit for bit, binary16 and the odd widths are widened
  exactly, subnormals included), VarDCT / XYB frames are converted
  without clamping (the transfer curve continued above 1 and mirrored
  below 0). Lossless binary32 and binary16 streams of a black-box
  encoder decode to the very bit patterns the black-box decoder
  writes; lossy ones agree to 7 × 10⁻⁵. `to_rgb8` / `to_rgba8` clamp
  to `0..=1`.
* A kGrey image decoded through XYB or VarDCT arrives as three planes
  (R, G, B); the grey output is the **G** plane (the opsin luminance
  carrier; R = G = B for genuinely grey content up to quantisation).
* Extra channels other than the first alpha channel (depth, spot
  colours, selection masks, CFA, thermal) are decoded but **not
  carried** in `JxlImage`; a sub-sampled (`dim_shift > 0`) alpha channel
  is `Error::Unsupported`.
* Integer `bits_per_sample > 16` is `Error::Unsupported` on a Modular
  frame without a colour transform (an `xyb_encoded` image, whose
  depth is only a suggested presentation, is presented at 16 bits).
* `to_rgb8` / `to_rgba8`: grey replicated to R = G = B, alpha dropped /
  set to 255, deeper samples scaled by `255 / (2^bits_per_sample − 1)`
  with round-to-nearest; the planar layouts as described above.
  `as_bytes()` is `None` for the planar layouts (`into_raw` concatenates
  the three planes).

### Encoding

`encode` / `encode_rgb8` / `encode_rgba8` / `encode_to` /
`encode_all` write a `kModular` codestream (Annex H) when lossless and
— for sRGB input of any depth — a `kVarDCT` codestream (Annex I, XYB)
when lossy. Declared input
layouts — the same table in both directions, the output label is what
`decode` returns:

| Input `PixelFormat` | codestream | notes |
|---|---|---|
| `Gray8` | grey, `bits_per_sample` 1..=8 | depth from `JxlImage::bits_per_sample` |
| `Ya8` | grey + alpha extra channel, ≤ 8 | |
| `Rgb24` | RGB, ≤ 8 | YCoCg RCT (`rct_type = 6`) in front of the three channels |
| `Rgba` | RGB + alpha, ≤ 8 | |
| `Gray16Le` | grey, 9..=16 | |
| `Ya16Le` | grey + alpha, 9..=16 | |
| `Rgb48Le` | RGB, 9..=16 | `bits_per_sample = 12` writes a 12-bit codestream |
| `Rgba64Le` | RGB + alpha, 9..=16 | |
| `YuvJ444P` / `YuvJ422P` / `YuvJ420P` / `Yuv440P` | — | `Error::Unsupported` (planar transcode layouts are decode-only; never converted) |
| `GrayF32Le` / `RgbF32Le` / `RgbaF32Le` | — | `Error::Unsupported` (float samples are decode-only) |

## Options

`DecodeOptions` (`Default`: 1 GiB `max_bytes`, `2^30 − 1` max
dimension, `2^30` max pixels, `strict = false`, `coalesce = true`,
`layers = false`):

| Field | Meaning |
|---|---|
| `max_width`, `max_height`, `max_pixels`, `max_bytes` | checked against the headers **before** any pixel buffer is allocated; `None` = unlimited; a hit is `Error::LimitExceeded`. `max_bytes` bounds the native output size (`width × height × channels × bytes_per_sample`) — the decoder's working set is about four bytes per sample per channel on top |
| `strict` | reject trailing bytes after the `is_last` frame of a raw codestream (a box file's structure is always validated) |
| `coalesce` | `decode_all` composes frames onto the canvas per §C.2 and returns only presented frames (`true`), or returns every frame of the array as decoded — frame-rectangle geometry, un-blended, un-oriented, `Frame::x` / `y` offsets, zero-duration layers included (`false`) |
| `layers` | `decode_all` returns one layer per presented frame, each with a `Frame::layer` record (default `false`; see *Layers*). Takes precedence over `coalesce` |
| `threads` | worker budget (default `1`): Modular groups, VarDCT groups (entropy decode and reconstruction), the edge-preserving filter, the Gabor-like transform and the XYB → RGB conversion (row bands) run on that many workers; the pixels never depend on it |

`decode` is always the first **presented** frame, §C.2-composed over
any preceding layers and oriented (Table A.17) — for a multi-layer
still image that is the finished picture, not the bare first layer.

`EncodeOptions` (`Default`: `quality = 100`, `container = false`,
`group_size_shift = 1`, `animation = None`, `effort = Balanced`,
`distance = None`, `modular = false`, `threads = 1`, `patches = true`,
`lz77 = true`):

| Field | Meaning |
|---|---|
| `quality` | `0..=100`; `100` = lossless Modular; below it lossy — VarDCT at distance `(100 − q) / 10` (steeper under 50) for sRGB input of any depth, the Modular residual quantiser otherwise (see *Encoding*) |
| `distance` | lossy target as a distance instead (`Some(0.0)` = lossless, about `1.0` visually lossless); overrides `quality` |
| `modular` | keep lossy requests on the Modular coder |
| `effort` | `Fast` / `Balanced` / `Thorough`: how much the Modular coder learns (never changes the pixels of a lossless file) and how far the VarDCT coder searches transforms |
| `threads` | worker budget for per-group work; the bytes are the same at every budget |
| `container` | always write the 18181-2 box file |
| `group_size_shift` | `group_dim = 128 << shift`, `0..=3` (Modular frames) |
| `animation` | tick rate and loop count (`AnimationInfo::loops`: plays, `0` = forever) for `encode_all`; without it a 1000 Hz tick and an endless loop |
| `patches` | the screen-content tools, stills only (default `true`): repeated glyph-like regions coded once, in a reference frame in front of the picture — the file then holds two frames — and, for a lossy request on screen content, the lossless codestream when it is no larger |
| `lz77` | lossless: let the symbol streams copy earlier symbols where that is smaller (default `true`) |

The registry schema (`registry::JxlEncoderOptions`) carries `quality`
/ `container` / `group_size_shift` / `distance` / `modular` / `effort`
under the same names, plus `loop_count`; the worker budget comes from
the framework's `ExecutionContext`.

## Layers

An animation frame can be a sub-rectangle of the canvas. The layer
record (`oxideav_jpegxl::layer::LayerRecord`: offset, own size,
`LayerDispose`, `LayerBlend`) is the `image-layer` record of the
`oxideav-image` gateway, read and written here without depending on
it (28 bytes, little-endian: version `1`; disposal `0` unspecified /
`1` none / `2` background / `3` previous; blending `0` over / `1`
source; a zero byte; canvas width and height, `0` = the stream's;
offset x and y as `i32`; the frame's own width and height).

| Where | Reading | Writing |
|---|---|---|
| Framework-free | `DecodeOptions::with_layers(true)`: `decode_all_with` returns one `Frame` per presented frame with `Frame::layer` set and `image` holding the layer's own rectangle | `encode_all` writes every `Frame` that has a `layer` as that rectangle; frames without one are whole canvases, written as before |
| Registry | decoder option `layers = true`: each `VideoFrame` holds the layer's own planes and an `image-layer` blob (canvas words `0`) | a frame with the blob is encoded as a cropped still of the stream's canvas; the muxer assembles the animation |
| Stream facts | demuxer metadata `loop_count` (plays, `0` = forever), `background_color` | muxer stream option `loop_count`, `set_metadata` key `background_color` |

Default decoding is unchanged: composed canvases, no record.

How the record maps onto frame headers (ISO/IEC 18181-1 Table F.2,
F.7, F.8):

| Record | Written as | Read from |
|---|---|---|
| offset, own size | `have_crop`, signed `x0` / `y0`, `width`, `height` (no crop when the frame is exactly the canvas) | the same fields |
| `Source` | `kReplace` on colour and alpha | the same |
| `Over` | `kBlend` on colour and alpha (straight alpha); `kReplace` when the image has no alpha, where the two are the same — such a frame reads back as `Source` | `kBlend` on both with straight alpha |
| dispose `None` / `Unspecified` | the frame is saved in `Reference[1]`, the next frame blends over it | the next frame blends over the canvas this frame left; `Unspecified` reads back as `None` |
| dispose `Previous` | the frame is not saved | the next frame blends over the canvas this frame was drawn on |
| dispose `Background` | the frame is not saved, and a zero-duration `kReplace` frame of background samples over its rectangle follows | that clearing frame, or a whole-canvas frame followed by one drawn on an empty canvas |

The disposal of the last frame is not in the file (nothing follows
it) and reads back as `None`. On the first frame `Previous` and
`Background` are the same thing and read back as `Previous` unless a
clearing frame says `Background`.

**Background.** JPEG XL has no background colour field: the canvas
starts as zero samples — transparent black with an alpha channel,
opaque black without one. The demuxer reports `background_color =
#000000ff` for an animation without alpha and nothing otherwise
(transparent black is the gateway's default). The muxer accepts the
key: a colour other than zero samples becomes a zero-duration
whole-canvas frame in front of the animation, and what a `Background`
disposal clears to. Such a file plays correctly everywhere, but its
colour is not a header field and is not reported when it is read
back.

**What the record cannot hold.** `kAdd`, `kMul` and `kMulAdd`
blending, premultiplied-alpha `kBlend`, a colour mode that differs
from the alpha channel's, blending over a saved canvas that none of
the three disposals reaches (JPEG XL has four reference slots), and
frames of an image with a non-identity orientation. For such a frame
the layer mode hands out the composed picture instead — the smallest
rectangle of it that differs from the picture before, as a `Source`
layer — so playing the layers always shows the pictures the default
decode returns (checked on the committed conformance streams).

**Zero-duration frames.** A frame with `duration = 0` that is not the
last one is not presented: it is a layer of the next presented
picture. The layer mode keeps one layer per presented frame, so a
group of such frames comes out as one layer (the changed rectangle of
its composite), except a clearing frame, which becomes the
`Background` disposal of the frame before it. `DecodeOptions::
with_coalesce(false)` still returns every frame of the array as
decoded, zero-duration ones included, with `Frame::x` / `y`. A still
(no animation header) with several frames is one composite picture
and one layer.

**Encoder limits.** Layers are written by the Modular and the VarDCT
coder alike. Not written: blend modes other than `kReplace` /
`kBlend`, reference slots other than `Reference[1]`, per-frame names,
`save_before_ct` references, and layers on a canvas other than the
animation's single one (`Unsupported`). Offsets and sizes beyond the
frame-crop field range (`±2^29`) are `Unsupported`. Patches are not
searched in a layer (its reference slot holds the canvas).

## Metadata and colour

* `JxlImage::color` (`ColorInfo { range, primaries, transfer, matrix }`,
  H.273 code points) comes from the codestream's `ColourEncoding`: range
  is always `Full`; primaries sRGB → 1, BT.2100 → 9, P3 → 11, custom
  → 2; transfer BT.709 → 1, linear → 8, sRGB → 13, PQ → 16, DCI → 17,
  HLG → 18, unknown → 2; `have_gamma` → transfer 2 with the exponent
  (`gamma / 10^7`, PNG `gAMA` semantics) in `metadata.gamma`; matrix
  is always 0 (RGB output). With an embedded ICC profile the enumerated
  fields are unspecified (2) and the profile is in `metadata.icc`.
  The default `all_default` encoding is sRGB (`ColorInfo::srgb()`).
* `Metadata { icc, exif, xmp, gamma }`: `icc` is the E.4 encoded ICC
  stream reconstructed to profile bytes; `exif` is the container's
  `Exif` box payload from its TIFF header (18181-2 Table 6 offset
  applied); `xmp` the `xml ` box; `brob`-compressed boxes are
  decompressed up to 64 MiB. Metadata rides on the first frame of
  `decode_all`. The encoder writes the same three back (ICC into the
  codestream, Exif / XMP as boxes).
* **Blob carriage** (`registry` feature, `oxideav_core::blob`):

  | blob | decode: stream (`CodecParameters::blobs`) | decode: frame (first) | encode: read from | written as |
  |---|---|---|---|---|
  | `BlobKind::ICC` | codestream E.4 profile | yes | frame, else stream | codestream (E.4) |
  | `BlobKind::EXIF` | `Exif` box payload after the TIFF-header offset | yes | frame, else stream | `Exif` box, offset 0 |
  | `BlobKind::XMP` (`application/rdf+xml`) | `xml ` box | yes | frame, else stream | `xml ` box |
  | other kinds | — | — | ignored | — |

  A losslessly recompressed JPEG reports the same blobs its byte-exact
  reconstruction (`jpeg_reconstruct::reconstruct_jpeg`) re-emits as
  `APP1` Exif / XMP and `APP2 ICC_PROFILE` segments (pinned).
* `ImageInfo` extras: `bits_per_sample`, `float_sample`, `xyb_encoded`,
  `orientation`, `num_extra_channels`, `animation`
  (`AnimationInfo { ticks_per_second, loops }`), `signature`,
  `has_jpeg_reconstruction` (a `jbrd` box is present).
* `Frame { image, delay, index, ticks, x, y, presented }`: `delay` is
  `duration × tps_denominator / tps_numerator`, `None` for
  non-animated files.

## Limits

* `probe` is total and allocation-free; `info` parses the SizeHeader,
  ImageMetadata and (when present) the ICC stream, peeks the first
  frame header for the layout and, for animations, walks every frame
  header + TOC to count presented frames — no pixels are decoded.
* Every decode path returns `Error` on hostile input (never panics);
  the fuzz battery covers `probe` / `info` / `headers` / `probe_fdis`,
  `decode` (lenient + strict), `decode_all` (coalesced + layers) and
  the container / ICC / JPEG-reconstruction depth APIs.
* `info` may succeed on geometry that cannot be allocated; `decode`
  then fails with `LimitExceeded` (default limits) or `Unsupported`
  (unlimited, `usize` overflow).
* Fixed hostile-input budgets (independent of `DecodeOptions`): the
  Annex M (Table M.1) spline bounds — `num_splines ≤ min(2^24,
  fw·fh/4)`, total control points `≤ min(2^20, fw·fh/2)`, total
  `estimated_area_reached` at level 5 (`min(8·fw·fh + 2^25, 2^30)`) or
  level 10 when the container's `jxll` box says so — are enforced
  before the §K.4 renderer runs; an MA tree is capped at the D.4.2
  bound of 2^26 nodes and at 64 nodes per remaining codestream byte
  (+ 2^16), far above any LZ77-free packing. Both are `InvalidData`.

## License

MIT — see [LICENSE](LICENSE).
