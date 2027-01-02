# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.0.20](https://github.com/OxideAV/oxideav-jpegxl/compare/v0.0.19...v0.0.20) - 2027-01-02

### Added

- preserve float grey alpha and pack JPEG XL planes in one pass
- decode Modular delta palettes and implicit colors at the coded depth

### Fixed

- decode deferred Squeeze planes and progressive AC alpha across JPEG XL groups
- reconstruct JPEG chroma with staged fixed-point prediction

### Other

- replace obsolete decoder history with the current image API

## [0.0.19](https://github.com/OxideAV/oxideav-jpegxl/compare/v0.0.18...v0.0.19) - 2027-01-01

### Other

- simplify intra-doc links for warning-free rustdoc builds

## [0.0.18](https://github.com/OxideAV/oxideav-jpegxl/compare/v0.0.17...v0.0.18) - 2026-12-27

### Other

- Require oxideav-core 0.3

## [0.0.17](https://github.com/OxideAV/oxideav-jpegxl/compare/v0.0.16...v0.0.17) - 2026-12-27

### Other

- save_before_ct default of a last frame, loop_count in the schema
- README, CHANGELOG: layers, loop count, background
- animation frames as sub-rectangles with offset, blending, disposal
- save_before_ct only where Table F.2 has it

### Added

- Layers: an animation frame can be read and written as a
  sub-rectangle of the canvas with its offset, blending and disposal
  (`oxideav_jpegxl::layer`: `LayerRecord`, `LayerBlend`,
  `LayerDispose` — the 28-byte `image-layer` record of the
  `oxideav-image` gateway, without depending on it).
  - Decoding, opt-in: `DecodeOptions::with_layers(true)` /
    `Frame::layer`; registry decoder option `layers = true`, each frame
    then carries an `image-layer` blob and its planes hold the layer's
    own rectangle. Frames the record model cannot draw (`kAdd`, `kMul`,
    `kMulAdd`, premultiplied `kBlend`, other reference slots, oriented
    images) come out as the changed rectangle of the composed picture.
    Default decoding is unchanged.
  - Encoding: `encode_all` writes a `Frame` with a `layer` as a cropped
    frame (`have_crop`, `kReplace` / `kBlend`, `Reference[1]`, a
    clearing frame for a background disposal), Modular and VarDCT. The
    registry encoder lists `image-layer` (and `icc` / `exif` / `xmp`)
    in `CodecCapabilities::embedded_blob_kinds` and encodes a frame
    carrying the blob as a cropped still; the `jpegxl` muxer assembles
    them. Frames without a record are written as before.
- Loop count is written: the `jpegxl` muxer reads the stream option
  `loop_count` (plays, `0` = forever — `AnimationHeader.num_loops`) and
  the registry encoder declares the option and hands it on. It was
  read (`loop_count` demuxer metadata) but always written as `0`.
- Background: the demuxer reports `background_color = #000000ff` for
  an animation without an alpha channel; the muxer takes the
  `background_color` metadata key (`set_metadata`,
  `carries_metadata_key`) and writes another colour as a frame under
  the animation.
- `benches/layers.rs`: full-canvas against layered animation timing
  and allocations.

### Fixed

- Decoder: `save_before_ct` is read only where Table F.2 of the 2024
  edition has it (a kReferenceOnly frame, or a whole-image `kReplace`
  frame that can be referenced). A cropped or blended frame that is
  saved or has a zero duration was read with one bit too many, which
  mis-framed its TOC whenever that bit moved the header across a byte
  boundary.
- Decoder: a zero-duration frame that names no reference slot is
  recorded in `Reference[0]`, and grey images compose their frames
  (crops, blending, references) instead of presenting each frame as
  decoded.

## [0.0.16](https://github.com/OxideAV/oxideav-jpegxl/compare/v0.0.15...v0.0.16) - 2026-12-13

### Other

- Repair rustdoc links and mark literal notation as code
- Repair rustdoc links and mark literal notation as code
- separate jpegxl usage from engineering notes
- decoder refuses delta palette entries instead of mis-decoding them; README — round 490 time / memory / screen-content tables
- encode speed (lane-batched forward DCT, per-worker statistics), and the lossless codestream for lossy screen content when it is no larger
- decoder — two fuzz findings: UnpackSigned at the top of the range, the weighted predictor's modulo-2^32 error sum
- decoder — a Modular frame of an XYB image may carry extra channels (lossy Modular with alpha, patch reference frames)
- patches on lossy VarDCT frames — glyphs stored once as XYB differences, added back after the filters
- patches and LZ77 for lossless screen content; decoder reads patch position deltas in context 6
- lossy VarDCT at 10 / 12 / 16 bits; decoder presents VarDCT and XYB frames at the declared depth; floating-point sample output
- encoder reads the picture where the caller keeps it — groups fetched and transformed on demand, symbols in three bytes, learner sample appended in batches
- staged VarDCT fixture ratchets at the rounding floor; README / CHANGELOG record the final accuracy
- decoder — adaptive LF smoothing per the 2024 edition (expression and place in the pipeline)
- VarDCT encoder — quantisation field keeps edges fine (calmest 4x4 cell in reach)
- parallel-decode test tries two budgets on the large staged streams
- lossless encoder memory — planes taken over, group rectangles cut on demand, symbols packed in 32 bits
- decoder — Gabor-like transform in row bands, one channel at a time
- decoder — VarDCT groups, edge-preserving filter, Gabor-like transform and colour conversion on the worker budget; indexed EPF interior
- VarDCT encoder — transform search over all 21 types, rate-distortion quantisation, quantisation field, fitted chroma-from-luma, Gabor-like sharpening and edge-preserving filter
- entropy-stream context clustering without per-pair allocation
- range loops rewritten as iterators (clippy 1.100 needless_range_loop)
- decoder — edge-preserving filter per the 2024 edition (linear Weight, 1.65 step multiplier, quantization_width = 65536 / (global_scale x HfMul))
- decoder — tall-block LLF placement, DCT8x4 orientation, AFV DC terms (2024 edition), DCT8x8 B-channel default weights
- rolling-row Modular decode, parallel groups and tree learning, tabulated IDCT cosines; Modular-XYB rescale follows the LF weight divisors
- VarDCT lossy encoder (XYB, DCT8x8, chroma-from-luma, LF as Modular, I.4 context model), alpha on VarDCT frames, distance / threads options
- Modular density — learned MA tree (property splits, 14 predictors incl. the self-correcting one), palettes, clustered contexts, prefix/ANS and RCT election
- API hygiene: non_exhaustive colour-encoding enums and parsed header/container/jbrd records

### Added

- **A lossy request on screen content is answered with the lossless
  codestream when that is no larger** (round 490; gated by
  `EncodeOptions::patches` like the other screen-content tools). A
  still whose rows have the long runs of flat colour, text or pixel
  art is coded both ways; flat colour and repeated glyphs cost the
  Modular coder less than any DCT. Pixel art (12 colours in 8-pixel
  cells, 256×192): 9 943 bytes of VarDCT at distance 1, 720 bytes
  exact. On the screenshot corpus at distance 1 every picture comes
  back exact (50 659 bytes against 57 193 with patches alone and
  551 188 without); a photograph fails the run test on a sample of
  rows and is not coded twice.
- **Patches for lossy screen content** (round 490). The VarDCT coder
  stores each repeated glyph once — its XYB difference to the colour
  it stands on, in a `kReferenceOnly` Modular frame — codes the frame
  with the glyphs painted over, and adds them back with a patch
  dictionary (`kAdd`). On the screenshot corpus at distance 1:
  551 188 bytes / 41.06 dB → 57 193 bytes / 55.16 dB; at distance 3:
  338 912 / 33.85 → 43 131 / 42.89 (the black-box encoder at its
  default effort: 502 008 / 48.37 and 93 116 / 42.92). A black-box
  decoder agrees within two 8-bit codes on every stream.
- **Patches for lossless screen content** (round 490,
  `EncodeOptions::patches`, default on, stills). Repeated glyph-like
  regions — found by cutting rows into runs, taking regions larger
  than a glyph as background, grouping the rest into boxes and hashing
  their pixels — are coded once in a `kReferenceOnly` frame and placed
  by a patch dictionary (`kReplace`); the picture is coded with them
  painted over. Kept only when the pair of frames is smaller than the
  picture alone. On the synthesised screenshot corpus of
  `tests/r490_screen.rs`: 243 046 → 50 659 bytes (−79 %), every
  stream bit-exact here and in a black-box decoder (a black-box
  encoder at its efforts 7 / 9 writes 307 875 / 271 778 bytes for the
  corpus). The corpus repeats its glyphs exactly, as text on a pixel
  grid does; sub-pixel positioned text repeats less.
- **LZ77 in the Modular entropy coder** (`EncodeOptions::lz77`,
  default on): section symbol streams parsed into literals and copies
  with the two-dimensional distance codes of C.3.3, elected per frame
  on estimated size. −16 % on the same corpus without patches
  (−11 % and −24 % on the two window pictures, nothing on pure text).
- **Lossy VarDCT encoding at every integer depth** (round 490): 10-,
  12- and 16-bit input (and anything from 1 to 16 bits), grey or
  colour, with or without alpha, is coded as VarDCT in XYB like 8-bit
  input was; alpha stays lossless at its own depth. Pinned on eight
  layouts at three distances against this crate's decoder and, where
  installed, a black-box decoder (within one code at 10 / 12 bits and
  for 16-bit colour).
- Decoder: **VarDCT and XYB frames decode at the declared depth**
  instead of 8 bits — `Gray16Le` / `Ya16Le` / `Rgb48Le` / `Rgba64Le`
  for 9 to 16 bits (the Modular XYB path included, which refused
  them). A 16-bit lossy stream of a black-box encoder decodes within
  3 of 65 535 of the black-box decoder's output. Extra channels of a
  VarDCT frame are brought to the colour depth exactly when the depths
  match. `info` reports the same layout `decode` returns.
- Decoder: **floating-point samples** (`float_sample`, binary32,
  binary16 and the other D.3.5 widths) decode to the new
  `GrayF32Le` / `RgbF32Le` / `RgbaF32Le` layouts
  (`JxlPixelFormat::is_float`, mapped to the framework labels of the
  same names): lossless Modular integers read as the bit patterns
  D.3.5 defines, VarDCT / XYB frames converted without clamping
  (`TransferEncoder::encode_extended`), §C.2 composition unclamped in
  float. Lossless binary32 / binary16 streams of a black-box encoder
  decode to the bit patterns the black-box decoder writes; lossy ones
  agree to 7 × 10⁻⁵.

### Fixed

- Decoder (fuzz, `decode_vardct`): `UnpackSigned` of `u32::MAX` is
  −2^31 without an intermediate one past the signed range (it
  computed `u / 2 + 1` first: a panic with overflow checks on, on an
  HF coefficient token of a hostile VarDCT stream; in the library
  since the routine was written). Pinned with the fuzz input.
- Decoder (fuzz, `decode_full`): the self-correcting predictor's
  modulo-2^32 error sum is 32-bit wrapping arithmetic throughout — a
  sub-predictor error of a sample at the top of the 32-bit range,
  kept as a 32-bit pattern, was widened with its sign into the sum of
  the last column and overflowed (a panic with overflow checks on;
  introduced with this round's exact 32-bit sample arithmetic, never
  released). Pinned in `tests/r490_fuzz_regressions.rs`.
- Decoder: **a Modular frame of an XYB image may carry extra
  channels** (it was refused with "expected 3 channels"): lossy
  Modular streams with alpha decode — one of a black-box encoder
  (`-m 1 -d 1` on RGBA) now agrees with the black-box decoder within
  one 8-bit code, alpha exact — and so does the reference frame this
  crate's encoder writes for the patches of a lossy picture with
  alpha (which this crate could write but not read back).
- Decoder: **patch position deltas are read in context 6** (K.3.1 of
  the 2024 edition; the 2021 listing read them in context 5, with the
  blend mode). Streams of the black-box encoder join the two contexts
  in one cluster and decoded either way; a dictionary whose clusters
  separate them — which this crate's encoder now writes — is read by
  a black-box decoder only with the deltas in 6 and the mode in 5.
- Decoder: an LZ77 two-dimensional distance code that lands before
  the start of the stream is clamped to 1 (C.3.3) instead of being
  refused.
- Decoder: **Modular arithmetic is exact for samples that use all 32
  bits** (lossless binary32 pictures). The reconstructed sample is the
  32 low bits of `diff × multiplier + offset + prediction` (a stream
  whose residual only exists modulo 2^32 was refused as out of range);
  the gradient predictor and the previous-channel gradient are clamped
  as exact 64-bit values instead of after a 32-bit wrap; the
  self-correcting predictor works in 64 bits in its eight-times domain
  and narrows only the stored `true_err` (H.5.1). Nothing changes for
  content of 24 bits or fewer. The encoder shares the scan and is
  unchanged in output.

### Changed

- Decoder: **a stream that uses a delta palette entry (H.6.4) is
  refused** (`Error::Unsupported`) instead of decoded. On the one
  specimen at hand — a stream of a black-box encoder with
  `nb_deltas = 9`, `d_pred = 13` — this crate's reading of the
  listing decoded without error to other pixels than the black-box
  decoder (71 501 of 72 000 samples), and a black-box decoder refuses
  streams written from the same reading. The specimen and the
  black-box decoder's output are committed for the round that settles
  it; plain palettes are unaffected.
- **Encode speed** (round 490, output unchanged byte for byte). The
  forward DCT runs every one-dimensional transform of a block side by
  side — the same operations in the same order per transform, across
  lanes the compiler vectorises (a quarter of the lossy encode's
  samples were in the scalar recursion). Workers keep one set of
  entropy statistics each for all the groups they code instead of one
  per group merged batch by batch, so groups are handed out once and
  no worker waits at a batch boundary. See the README table for the
  megapixels per second before and after.
- A VarDCT or XYB image that declares more than 8 bits now decodes to
  the 16-bit layouts (it decoded to the 8-bit ones); a float image
  decodes instead of reporting `Unsupported`.
- **Encoder memory: the picture is read where the caller keeps it**
  (round 490). The Modular and VarDCT coders fetch each group's
  rectangle from the caller's packed samples when a worker codes it
  and apply the elected transforms (palette, RCT, channel palettes —
  all pointwise) to that rectangle; no integer plane copy of the
  picture exists any more. Coded symbols are kept in three bytes each
  (16-bit context, 8-bit value, a side list for the rest) instead of
  four, a group's symbols are freed as soon as its section is written,
  and the tree learner appends its sample a batch of sections at a
  time instead of holding it per section and again joined. A 12 MP
  RGB picture: peak live heap of a lossless encode 313 → 142 MiB
  (picture included), peak resident set of one encode 433 → 226 MiB;
  lossy 295 → 133 MiB resident. The bytes written are the same as
  before at every effort and worker budget. `benches/codec.rs` now
  reports the peak of live heap bytes next to the time, and
  `tests/r490_memory.rs` pins the budget.

### Added

- **VarDCT encoder: rate–distortion tools** (round 488). The lossy
  coder now chooses, per varblock, among **all 21 transform types up
  to DCT64×64** (the square and rectangular DCTs, DCT4×4, DCT4×8,
  DCT8×4, DCT2×2, IDENTITY, AFV0..3) by Lagrangian cost; quantises
  each coefficient to its cheapest level and cuts the scan where the
  tail stops paying; drives `HfMul` per block from a **quantisation
  field** (luma variance of the block and its neighbours); fits the
  **chroma-from-luma factors of every 64×64 tile**; signals the
  **Gabor-like transform** and codes the picture sharpened by its
  inverse; and signals the **edge-preserving filter** from distance
  2.5 up, its strength following each block's quantisation width.
  `Effort::Fast` keeps DCT8×8 only, `Thorough` searches everything.
  On the corpus, at matched size and through this crate's decoder:
  +2.4 dB PSNR / +2.3 dB SSIM (grey photo) and +1.1 / +1.1 dB (RGB)
  over round 487, and +0.94 / +0.38 dB and +0.30 / +0.46 dB over a
  black-box encoder at its default effort (it was 3 dB and 1 – 2 dB
  ahead). The quantisation field looks for the calmest 4×4 cell in
  reach of a block, so edges and glyphs beside flat patches are not
  mistaken for texture (+1.2 dB at matched size on the corpus
  screenshot; screen content otherwise remains 5 – 10 dB behind the
  black-box encoder, which has patches and palettes for it). Every stream decodes in a black-box decoder to within one
  or two 8-bit codes of this crate's decode (pinned for each
  transform type, each effort and the distance range).
- Decoder: **VarDCT frames decode on the `DecodeOptions::threads`
  budget** — the PassGroup sections of a frame (entropy decode,
  dequantisation, inverse transforms) in parallel, each worker on its
  own copy of the entropy state; the edge-preserving filter, the
  Gabor-like transform and the colour conversion in row bands. Serial by default, the samples identical at every
  budget (pinned on this crate's streams and on the staged black-box
  streams, 96-group and multi-pass ones included), the stream
  diagnostics the workers count handed back to the caller. A 12 MP
  lossy decode goes from 1.26 s on one worker to 0.30 s on eight
  (0.115 s → 0.037 s at 1 MP).
- `tests/r488_rd.rs`: a rate–distortion harness (PSNR, luma SSIM,
  optional black-box decoder agreement and black-box encoder
  reference) over a directory of pictures.

- **VarDCT lossy encoder** (round 487). Any lossy request
  (`quality < 100` or `EncodeOptions::distance > 0`) on 8-bit sRGB
  input now writes `kVarDCT` frames in XYB: sRGB → linear → XYB (the
  inverse of L.2.2), 8×8 DCT on every block, quantisation against the
  default dequantisation matrices scaled by `global_scale` and
  `HfMul`, chroma-from-luma with the default correlation (B and X
  coded against the *dequantised* Y, for LF and HF alike), the LF
  image as a Modular sub-bitstream with signalled LF weights (X and B
  twice as fine as the defaults), HF coefficients in the natural order
  with the I.4 context model and clustered histograms, one `PassGroup`
  per 256×256 group, restoration filters off. An alpha channel rides
  the frame losslessly as Modular data; `encode_all` writes lossy
  animations. Decoded by this crate and by a black-box decoder to the
  same picture (worst sample difference ≤ 3, mean < 0.5 — pinned).
  Other inputs (16-bit, non-sRGB, ICC) keep the quantised Modular
  coder; `EncodeOptions::modular` forces it.
- `EncodeOptions::distance` / `with_distance` (about 1 = visually
  lossless; `quality` maps to `(100 − q) / 10` down to 50, then
  steeper) and `EncodeOptions::modular` / `with_modular`; registry
  options `distance`, `modular`, `effort`.
- `EncodeOptions::threads` / `with_threads` (and the registry
  encoder's `set_execution_context`): per-group work — Modular
  residual coding, VarDCT colour conversion / transform / quantisation
  / tokenisation, section serialisation — runs on that many scoped
  workers. Serial by default; the bytes are identical at every budget
  (pinned). `DecodeOptions::threads` is accepted for symmetry.
- The `jpegxl` muxer splices VarDCT stills (this encoder's lossy
  output) into animations, as it does Modular ones.
- `benches/codec.rs`: an encode / decode timing harness on a
  synthesised photo-like picture (one process per measurement, for
  peak-memory readings).
- Decoder: **extra channels on VarDCT frames** (alpha next to lossy
  colour — `GlobalModular` for one-group frames, the Modular tail of
  every `PassGroup` otherwise); previously `Unsupported`.

### Changed

- Encoder memory, lossless: the coder takes the caller's channel
  planes over instead of copying them, cuts a group's rectangle out
  of the picture when a worker codes it (it used to cut every group
  up front — a second copy of the picture — and clone the scanned
  ones again for tree learning), and keeps the coded symbols packed
  in one 32-bit word each (`PackedSymbols`; they were pairs of `u32`)
  until the histograms are final. Peak resident set of a 12 MP RGB
  encode: 846 MiB → 527 MiB on one worker, 846 MiB → 557 MiB on
  eight; the files are byte-identical. What remains is accounted for
  in the README (*Time and memory*).
- Decoder: the edge-preserving filter reads the neighbourhood of a
  sample at least three pixels inside the frame by index instead of
  through the mirrored accessors (same terms in the same order,
  pinned sample for sample); a 1.2 MP frame with one iteration of the
  filter decodes in 157 ms instead of 481 ms on one worker.
- Encoder: the context clustering of an entropy stream no longer
  allocates a merged histogram per candidate pair and tabulates
  `c × log2(c)` for small counts (same sums in the same order, so the
  clusters and the bytes are unchanged); on a 12 MP lossy encode,
  whose coefficient stream has 7 425 contexts, it was a seventh of the
  time.
- Modular channel decode runs on rolling row state (the neighbours,
  Table H.4 properties and the self-correcting predictor's history
  are kept for two rows instead of being re-derived, with an
  allocation, per sample); the sample-by-sample walk remains behind
  the diagnostic hooks. Modular groups of a pass decode on the
  `DecodeOptions::threads` budget. MA-tree learning in the encoder
  samples sections and searches properties on the worker budget; the
  tree, and so the file, is the same at every budget.

- The inverse DCT tabulates its cosines once per transform size
  instead of evaluating one per term of every vector (same values,
  same order of operations: bit-identical output).
- Fuzz: `encode_roundtrip` also drives the effort and the lossy coder
  (VarDCT / Modular).

### Fixed

- Decoder, four VarDCT corrections found by decoding this crate's own
  streams with a black-box decoder (round 488; pinned by
  `tests/r488_decoder_fixtures.rs`, a stream using all 21 transform
  types up to DCT64×64 with the black-box decode as reference — this
  decoder is within one 8-bit code of it everywhere):
  - the LLF block of a varblock **taller than wide** (DCT32×16,
    DCT64×32 and larger) was placed untransposed into the coefficient
    grid;
  - **DCT8×4** was reconstructed as two stacked 4 × 8 halves (the
    DCT4×8 layout) instead of two 8 × 4 halves side by side;
  - **AFV0..3** used the 2021 FDIS's DC terms; the 2024 edition swaps
    the two differential coefficients between the 4×8 half and the
    4×4 quarter;
  - the **default DCT8×8 dequantisation weights of the B channel**
    had a transcription error in the last three band multipliers
    (`0.0, 0.0, −1.0` for Table I.6's `0.0, −1.0, −2.0`).
- Decoder: **adaptive LF smoothing follows the 2024 edition**
  (I.5.2): the smoothed value is `(wa − s) × max(0, 3 − 4 × gap) + s`
  and the smoothing runs after the LF chroma-from-luma step. It ran
  before that step with the ramp `clamp(4·gap − 3, 0, 1)`; on a stream
  with the smoothing on at a large distance that was up to 41 codes
  from a black-box decode, now within one (pinned by
  `r488_lf_smoothing`). The black-box encoder turns this smoothing on
  by default, so the staged fixtures move too: `vardct-256x256-d3`
  from MAD 0.47 / 0.31 / 0.55 to 0.25 / 0.25 / 0.25 and
  `large-1024x768-d2` from 0.39 / 0.33 / 0.30 to 0.25 / 0.25 / 0.25 —
  the rounding floor between the two decoders; their ratchets are
  tightened to 0.35.
- Decoder: the **edge-preserving filter follows the 2024 edition**
  (J.4.3) — `Weight()` is linear in the scaled distance (no square, no
  `zeroflush` cut-off), `step_multiplier` carries the factor `1.65`,
  and `quantization_width` is `(1 << 16) / (global_scale × HfMul)`
  instead of `HfMul` itself. Pinned by three committed streams (one,
  two and three iterations, with and without the Gabor-like
  transform, over a varying quantisation field) against the black-box
  decode. Together with the transform corrections the staged
  black-box-encoder fixtures improve too — the multi-pass stream from
  MAD 1.97 / 1.36 / 0.68 to 0.13 / 0.10 / 0.16, the multi-LfGroup
  stream from 0.60 / 0.41 / 0.47 to 0.14 / 0.10 / 0.16 — and their
  ratchets are tightened.
- Decoder: signalled (non-default) `LfChannelDequantization` weights
  were used as read instead of as the `128 / m` divisors the LF
  dequantiser works with — any VarDCT stream with custom LF weights
  decoded with wrong LF. Pinned against a black-box decoder through
  the encoder, which signals such weights. The Modular-XYB rescale
  (L.2.2) reads the same fields and now divides by them: signalled
  weights decode as before (the round-441 fixtures hold), default
  weights — previously scaled by `m` instead of `1/m` there — now
  follow the same rule.
- Entropy writer: an ANS stream whose hybrid configuration had a
  `split_exponent` above the alphabet's log size wrote an unreadable
  prelude (reachable through the general cluster map).

- **Modular density** (round 487). The encoder learns one MA tree per
  frame instead of fixing one leaf per channel: a sample of the
  picture is scanned with the decoder's own property vector (Table
  H.4, including the previous-channel properties) and every node takes
  the property / threshold split and per-side predictors that minimise
  the estimated coded size, as long as the saving pays for the new
  context. All fourteen predictors of Table H.3 are candidates,
  including the **self-correcting (weighted) predictor** of H.5 and its
  `max_error` property. Contexts are **clustered** (greedy
  agglomerative merge on estimated cost, general cluster-map coding of
  C.2.2 beyond eight clusters), each cluster elects its hybrid-integer
  configuration, and every stream elects **prefix codes or ANS** by
  estimated size. The RCT is elected among all 42 `rct_type`s on a row
  sample.
- **Palette transforms** (H.6.4) in the lossless encoder: a palette
  over all channels (brightness-sorted colour table, pixels as indices
  the MA tree models from their neighbours) for pictures with few
  distinct colours, and one-channel palettes for channels — taken
  after the RCT — whose values are a sparse subset of their span
  (8-bit content in a 16-bit container, quantised gradients): the
  samples become ranks. Both elected on estimated size.
- `EncodeOptions::effort` / `with_effort` and the `Effort` enum
  (`Fast` / `Balanced` (default) / `Thorough`): how large a sample the
  tree is learned from and whether the self-correcting predictor is
  offered. Never changes the decoded pixels.

### Changed

- `#[non_exhaustive]` on the growable enums `ColourSpace`, `ExtraChannelType`, `MetadataKind`, `Primaries`, `RenderingIntent`, `TransferFunction`, `WhitePoint`.
- `#[non_exhaustive]` on the parsed header / container / JPEG-reconstruction
  records `AnimationHeader`, `AppMarker`, `BitDepthFdis`, `ColourEncoding`, `CustomTransferFunction`, `Extensions`, `ExtraChannelInfo`, `ExtraZeroRun`, `FrameIndex`, `FrameIndexEntry`, `Headers`, `HeadersFdis`, `HuffmanCode`, `ImageMetadata`, `ImageMetadataFdis`, `JpegBitstreamData`, `JxlFile`, `MetadataBox`, `OpsinInverseMatrix`, `Patch`, `PatchBlending`, `PreCtFrame`, `PreviewHeader`, `QuantTable`, `RawBox`, `ReferenceFrames`, `ScanComponentInfo`, `ScanInfo`, `ScanMoreInfo`, `SizeHeader`, `SizeHeaderFdis`, `ToneMapping`, `TrailingData`, `TranscodedCoefficients`. `Signature`, `PatchBlendMode` (spec-fixed) and
  `BitDepth` (built by callers) stay exhaustive.

## [0.0.15](https://github.com/OxideAV/oxideav-jpegxl/compare/v0.0.14...v0.0.15) - 2026-10-23

### Other

- edition 2024, MSRV 1.95
- ANS entropy streams in the encoder (C.2.5 distributions, C.3.2 rANS)
- TOC slot lookups are bounds-checked (mux_splice fuzz find), regression pin
- Modular encoder (lossless + quality-quantised), registry encoder with declared layouts, blob carriage, splicing muxer
- README / CHANGELOG — planar transcode layouts, the reconstruction matrix (sampling × progressive × DRI) and what remains
- fuzz — jpeg_recon also drives the pixel path (decode + to_rgb8) of transcode inputs; corpus seeded with every subsampled fixture
- Annex A reconstruction matrix — 4:4:4 / 4:2:0 / 4:2:2 / 4:4:0 × baseline / progressive × DRI, byte-exact; 4:4:0 joins the pin set
- pixel decode of recompressed JPEGs on every sampling lattice — planar YuvJ444P/422P/420P + Yuv440P native layouts, exact coefficient decode shared with Annex A reconstruction

### Added

- **A JPEG XL encoder** (round 477): `encode` / `encode_rgb8` /
  `encode_rgba8` / `encode_to` / `encode_all` write `kModular`
  codestreams — lossless at the default `quality = 100`, with the
  Modular residuals quantised (MA-tree leaf `multiplier =
  round(2^((100 − q) / 12))` at 8 bits, scaled with the depth,
  closed-loop prediction) below it, so the size ladder is monotone on
  textured content. Every packed layout is an input (`Gray8` / `Ya8` /
  `Rgb24` / `Rgba` and the 16-bit forms, depths 1..=16 from
  `bits_per_sample`); the planar transcode layouts are a typed
  `Unsupported`. One global MA tree with one leaf per channel
  (predictor picked per channel among West / North / Select /
  Gradient), the YCoCg RCT ahead of RGB, ANS entropy streams (C.2.5
  distributions at full precision, C.3.2 rANS ending on `0x130000`)
  for streams of 64 symbols or more and prefix codes below that,
  `GlobalModular` for pictures within one group and one `PassGroup`
  section per group otherwise. Lossless output lands between a
  black-box encoder's efforts 1 and 3 on the committed content (a
  924×1386 RGBA logo: 864 464 bytes vs 1 115 085 / 846 578). ICC profiles are embedded in the
  codestream (E.4, byte-exact round trip), Exif / XMP become `Exif` /
  `xml ` boxes (the box file is written whenever a box is needed or
  `EncodeOptions::container` is set), the enumerated `ColourEncoding`
  follows `JxlImage::color`. `encode_all` writes animations
  (`EncodeOptions::animation` or a 1000 Hz tick from the frames'
  delays); mixed geometries are refused by type. Validated bit-exact
  through `decode` on every layout and geometry class, and against a
  black-box decoder where one is installed.
- `EncodeOptions { quality, container, group_size_shift, animation }`
  with builders; `Frame::new` / `with_delay` / `with_ticks` /
  `with_index`; `AnimationInfo::new`.
- Registry (`registry` feature): `make_encoder` is live under
  `jpegxl` with `CodecCapabilities::accepted_pixel_formats` declaring
  the eight packed layouts (`registry::ACCEPTED_PIXEL_FORMATS`) and
  the `JxlEncoderOptions` schema (`quality` / `container` /
  `group_size_shift`); one complete still file per frame. The `jpegxl`
  container gains a **muxer** that writes one packet verbatim and
  splices several stills into an animated codestream (headers rewritten
  with the stream time base as the tick, frame headers re-timed from
  the packets' durations, TOCs and section bytes copied verbatim, the
  first packet's metadata boxes kept).
- **Metadata blobs through the registry** (core 0.1.40
  `oxideav_core::blob`): the demuxer puts the codestream ICC profile
  and the `Exif` / `xml ` box payloads on the stream's
  `CodecParameters::blobs` (`BlobKind::ICC` / `EXIF` / `XMP`), the
  decoder repeats them on the first frame, the encoder reads frame
  blobs first and stream blobs second (frame overrides stream per
  kind) and writes them back. `registry::blobs_of_metadata` /
  `metadata_of_blobs`; `JxlImage::from_video_frame` fills `metadata`
  from the blobs. A recompressed JPEG's blobs equal the `APP1` / `APP2`
  payloads its byte-exact reconstruction re-emits (pinned on a new
  Exif + XMP transcode fixture).
- Fuzz targets `encode_roundtrip` and `mux_splice`.

### Fixed

- `FrameHeader.save_before_ct` is read only for a `kReferenceOnly`
  frame or a frame that can be referenced (`!is_last && (duration == 0
  || save_as_reference != 0)`), per Table F.2 — the earlier `!is_last`
  reading consumed a bit that a presented animation frame with
  `save_as_reference = 0` does not carry, mis-aligning every header
  after it (pinned on the committed streams: zero-duration layers
  carry the bit whatever their blend mode, presented frames only when
  saved as a reference).
- E.4.4: a tag list with `num_tags == -1` outputs nothing and proceeds
  to the main content (E.4.5) instead of ending the profile — the
  layout the encoder writes for any profile longer than 128 bytes.

### Added

- **Pixel decode of losslessly recompressed JPEGs on every sampling
  lattice** (round 473). A `do_YCbCr` VarDCT frame — what
  `cjxl --lossless_jpeg=1` writes — previously decoded as garbage RGB
  (4:4:4) or `Unsupported` ("subsampled LF channels", 4:2:0 / 4:2:2 /
  4:4:0) on both the standalone and the registry path; it now runs the
  exact coefficient decoder behind Annex A reconstruction and the JPEG
  sample pipeline (dequant + 10918-1 IDCT per channel on its own
  lattice, 8-bit clamp). Stills decode to the JPEG's own planar
  samples in the new `PixelFormat::{YuvJ444P, YuvJ422P, YuvJ420P,
  Yuv440P}` layouts (full range, matrix 5 on `ColorInfo`; chroma
  planes `ceil(w / h) × ceil(h / v)`); greyscale transcodes to
  `Gray8`; transcode frames in animations or under a non-identity
  orientation come out as `Rgb24`. `to_rgb8` / `to_rgba8` apply the
  ISO/IEC 18181-1 J.2 triangle upsampling and the §L.3 (T.871) matrix.
  Every committed fixture is within ≤ 3 per sample of `djpeg` on the
  original JPEG (4:4:4 / grey ≥ 96 % exact, subsampled ≥ 60 % exact,
  mean ≤ 0.36).
- `JxlPixelFormat::{is_planar, plane_count, chroma_shift, plane_dims}`,
  `ColorInfo::MATRIX_BT601`; `JxlImage::new` accepts and validates the
  three planes of a planar layout; `as_bytes()` is `None` for planar
  images. The framework frame bridge carries all planes both ways and
  maps the four new labels 1:1.
- `jpeg_reconstruct::decode_transcoded_frame` (`#[doc(hidden)]`): the
  frame-level half of `decode_transcoded_coefficients`, callable with
  an already-parsed FrameHeader / TOC.
- Reconstruction matrix fixtures (`r473_*`): 4:4:4 / 4:2:0 / 4:2:2 /
  4:4:0 × baseline / progressive × with / without DRI, byte-exact
  against the original JPEG (4:4:0 is new to the pin set; `cjxl`
  refuses the 4:2:0 and 4:2:2 progressive + DRI sources).

### Changed

- edition 2024, MSRV 1.95
- `info().format` and the `jpegxl` demuxer's `pixel_format` report the
  planar label for a recompressed JPEG still; `DecodeOptions::max_bytes`
  counts luma plus the two chroma planes for them.
- The `jpeg_recon` fuzz target also drives `decode` + `to_rgb8` on its
  inputs.

## [0.0.14](https://github.com/OxideAV/oxideav-jpegxl/compare/v0.0.13...v0.0.14) - 2026-10-05

### Other

- `jpegxl` framework container (demuxer only) — one packet per frame in the animation tick, `pacing = packet` decoder option, register_containers
- fleet sweep — exact `exclude`, encode_all (Unsupported), zero-dimension rejection in JxlImage::new, non_exhaustive RgbImage/RgbaImage with constructors
- floor the oxideav-png dev-dependency at 0.1.11
- decode reference PNGs with oxideav-png instead of the png crate
- Annex M spline bounds + MA tree budget (two round-469 fuzz findings); fuzz targets drive the contract API
- image-crate contract + oxideav-core optional behind the registry feature

### Added

- The `jpegxl` framework container (`oxideav_jpegxl::demux`,
  `registry` feature): probe (both signatures) + demuxer + `.jxl`
  extension, installed by `register` / the new `register_containers`,
  so `ctx.containers.probe_input` → `open_demuxer` → `first_decoder`
  opens JPEG XL files through the registry (`oxideav-image`). Stills
  are one packet; animations one packet per presented frame in the
  animation tick (`pts` cumulative, `duration` from the FrameHeader),
  with `("loop_count", n)` and ICC / Exif / XMP presence flags in
  `metadata()`. No muxer — the crate is decoder-only.
- Decoder option `pacing` (`all` default / `packet`): with `packet` the
  framework decoder releases one frame per packet received (zero-length
  pacing packets accepted, their `pts` lent to the frame) and the rest
  at `flush`; the default keeps the historical every-frame-per-packet
  behaviour.
- `demux` fuzz target.

- `encode_all(&[Frame], &EncodeOptions)` — the multi-frame mirror of
  `decode_all` required by the contract on animated formats; like every
  `encode*` function of this decoder-only crate it returns
  `Error::Unsupported` (round 470 fleet sweep).
- `RgbImage::new` / `RgbaImage::new`; both records are now
  `#[non_exhaustive]` like every other contract record.

- The image-crate API contract (`IMAGE_CRATE_API.md`) at the crate
  root: `probe(&[u8]) -> bool`, `info -> ImageInfo`, `decode -> JxlImage`,
  `decode_with(&DecodeOptions)`, `decode_rgb8 -> RgbImage`,
  `decode_rgba8 -> RgbaImage`, `decode_all -> Vec<Frame>` (+
  `decode_all_with`), `decode_from<R: Read>`, `encode` / `encode_rgb8` /
  `encode_rgba8` / `encode_to` (decoder-only crate: all return
  `Error::Unsupported`), with `JxlImage` (one packed plane: `Gray8` /
  `Ya8` / `Rgb24` / `Rgba` / `Gray16Le` / `Ya16Le` / `Rgb48Le` /
  `Rgba64Le`, `color`, `metadata`, `bits_per_sample`), `Plane`,
  `ColorInfo` / `ColorRange`, `Metadata` (ICC from the Annex B stream,
  Exif / XMP from the 18181-2 boxes, gamma), `RgbImage` / `RgbaImage`,
  `PixelFormat` (= `JxlPixelFormat`), `ImageInfo` (header-only, with
  presented-frame count for animations), `Frame` (with `delay` from the
  frame header ticks), `AnimationInfo`, `DecodeOptions` (limits
  enforced before allocation, `strict`, `coalesce`), `EncodeOptions`
  (empty, `#[non_exhaustive]`) and `JxlError` (+ `Error` / `Result`
  aliases: `InvalidData`, `Unsupported`, `LimitExceeded`,
  `Io(std::io::Error)`, `Eof`, `NeedMore`, `Other`).
- `registry` feature (default-on): `register`, `register_codecs`,
  `make_decoder`, `make_encoder`, `From<JxlImage> for VideoFrame`,
  `JxlImage::from_video_frame` + `TryFrom<(&VideoFrame,
  &CodecParameters)>`, `From<JxlError> for oxideav_core::Error`,
  pixel-format and colour-signal mappings.
- Inline `ci-standalone` CI job (`--no-default-features` build, tests,
  clippy); fuzz targets now drive `probe` / `info` / `decode`
  (lenient + strict) / `decode_all` (coalesced + layers).

### Changed

- `JxlImage::new` / `packed` / `from_rgb8` / `from_rgba8` reject a zero
  width or height with `Error::InvalidData` (fleet sweep: a geometry
  defect, not an empty image).
- `Cargo.toml` `exclude` is the contract's exact `["/tests", "/fuzz"]`;
  the `round*-d1-*.md` working notes (~100 KB) now ship in the package.

- `oxideav-core` is optional behind the default-on `registry` feature;
  the whole decode pipeline speaks the crate-local `JxlError` and the
  per-channel planes ride a crate-local carrier, so the crate builds
  and tests with `default-features = false`.
- The framework `Decoder` now emits the contract's **packed** native
  layout (one plane, colour-signal + significant-bits side-channels)
  instead of one planar `VideoPlane` per channel, and returns frames
  composed per §C.2 (the primary image of a multi-layer still is the
  finished composition).
- Codec capabilities are registered under `"jpegxl"` (was the
  placeholder `"jpegxl_headers_only"`).
- `probe -> Result<Headers>` (committee-draft preamble parse) is renamed
  `headers`; the contract reuses `probe` for the `bool` signature sniff.
  The root `detect` re-export is a deprecated wrapper (use `probe`, or
  `container::detect` for the wrapping kind).
- The decoded ICC profile is now surfaced (`JxlImage::metadata.icc`)
  instead of being validated and dropped.

### Fixed

- Two round-469 fuzz findings, regression-pinned
  (`tests/r469_fuzz_regressions.rs`): a 68-byte stream whose
  LZ77-driven MA tree grew to the D.4.2 `2^26` node bound and cost
  > 2 GiB before rejection (the tree is now also budgeted at 64 nodes
  per remaining codestream byte + 2^16), and a 75-byte 64×64 stream
  whose 217 × 217-control-point spline dictionary rendered for 65 s (the
  Annex M Table M.1 `num_splines`, total-control-point and
  `estimated_area_reached` bounds are now enforced before rendering,
  level 5 by default and level 10 when the `jxll` box signals it).

### Deprecated

- `decode_one_frame`, `decode_all_frames`,
  `decode_vardct_frame_from_codestream` (planar `VideoFrame` wrappers,
  `registry` only) — use `decode` / `decode_all`.
- Root `detect` — use `probe`.

## [0.0.13](https://github.com/OxideAV/oxideav-jpegxl/compare/v0.0.12...v0.0.13) - 2026-09-01

### Other

- r454 findings 8-9 + CI-leg crash - wide-arithmetic fences across the committee-draft Modular path
- r454 finding 7 - i64+clamp fence on the D.7.2 gradient properties
- SS C.7.1 multiplicity erratum - one order bundle per PASS; multi-preset streams decode
- r454 fuzz findings - six hostile-input fixes, regression-pinned
- r454 battery standup - eight libFuzzer targets + daily Fuzz workflow
- recharacterise the open corner - decode-side, CfL rule CONFIRMED
- xyb_encoded -> Grey output hand-off (C.4.8 / SS L.2.2)
- round 451 - SS C.8.3 desync class closed, Annex A recon complete
- custom_orders_t256_e1 tightened to the clean-decode band
- grey-noise byte-exact pin + the open CfL near-half corner
- close the noisy-content SS C.8.3 desync class - two errata
- CfL tie-rounding erratum - halves round TOWARD ZERO
- progressive (SOF2) JPEG reconstruction
- ICC-profile APP2 reconstruction (A.9 kind 1)
- MCU-padded transcode dimensions (F.2 padded block grids)
- greyscale JPEG reconstruction (18181-2 Annex A, is_grey)
- round-448 followthrough: d1 ratchet tightened to 0.35 (MAD 0.25/0.25/0.26 after the prev fix)
- round-448 README + CHANGELOG: 18181-2 file format + byte-exact JPEG reconstruction, wave-leakage desync closed
- sec F.2/I.4/I.6 subsampled transcodes byte-exact; round-444 wave64 desync CLOSED
- sec I.2.4 RAW + I.4 prev + 18181-2 Annex A: JPEG reconstruction lands byte-exact
- sec 18181-2 clauses 5/8/9 + sec 9.11: typed box layer + jbrd bundle parse
- round-444 README + CHANGELOG: impulse deficiency closed, two new FDIS errata recorded, open desync class documented
- sec C.8.3/D.3.6 + I.4 + F.3 + I.16 + C.7.1: the impulse deficiency root-caused - six wire-arbitrated fixes
- round-441 README + CHANGELOG: patches/splines wired, two new FDIS errata recorded
- round-441 fixtures + pins: patches bit-exact, spline wire fixture, modular-XYB band
- sec C.4.5/K.2 + K.3: patches decode + render; splines wired into the decode path
- sec C.4.6: Listing C.3 field-order erratum - quant_adjust follows the start-point loop
- sec L.2: kModular XYB rescale erratum - the multiply by m divides by 128
- round-437 README: used_orders per-channel layout, kNoise, kModular EPF posture, multi-pass gate; refresh Not-yet-implemented
- sec C.7.1: Listing C.12 per-channel permutation layout erratum - used_orders streams decode
- sec K.4: kNoise image feature decodes end to end (C.4.7 LUT + per-group XorShift128Plus + Listing K.5 injection)
- sec J.3 kModular: resolve the Part 9 sample-domain + grey-mapping SPECGAP by the prescribed grid bisection
- sec C.7.1: exhaust the Part 8.3 six-way bisection; lift the multi-pass gate; enforce D.3.3 closure on the C.3.2 stream
- round-420 README + CHANGELOG: multi-group Squeeze tail closed, Modular restoration filters
- sec J: wire Gaborish + EPF into the registered Modular decode path
- sec J.2: EPF weight-sign erratum - Weight() must DECREASE with distance
- sec I.3: coded-domain forward-Squeeze oracle closes the multi-group residual tail
- doc(hidden) internal decode plumbing so semver-checks sees only the stable API
- round-408 second-block README + CHANGELOG (Squeeze + multi-LfGroup)
- sq_32 bit-exact + sq_512 / grayscale_public_university ratchets
- Listing I.19 default params, I.21 tendency floor erratum, D.8 rleft=0; single-group Squeeze bit-exact
- sec C.5.2 ModularLfGroup: multi-LfGroup Modular frames decode; group slices clamp to channel extent
- round-408 README + CHANGELOG rollup
- sec C.3.2: end is the count of coded Lehmer entries, not an endpoint (C.7.1 gap narrowed)
- Annex B ICC decode: unaligned enc_size, Listing B.1 digit class, simple-prefix first-symbol codes; grayscale conformance ICC decodes
- sec A.6 Table A.16 tail: unconditional default_transform, inverted gating (SPECGAP resolved) + metadata-tail gating trace
- README — round-406 conformance status + ICC/multi-LfGroup gap notes
- sec 5.2 Idiv — Listing C.16 averaging predictors + I.21 tendency round toward zero; sunset_logo bit-exact
- sec C.2 conformance composition — 18181-3 alpha/blendmodes bit-exact, signed crops, orientation
- round-393 README + CHANGELOG rollup
- sec C.5 multi-LfGroup framing + LZ77 TOC permutation + full-D.3 clustering sub-streams
- sec C.2 kBlend / kAlphaWeightedAdd — alpha blending in frame composition
- sec F.2 LF-smoothing ramp arbitrated — erratum candidate 4 resolved on the flat-content fixture
- sec F.3 HfMul divides — erratum candidate closes the d1 HF accuracy tail
- add CI / crates.io / docs.rs / MIT-license badges
- round-389 README + CHANGELOG rollup
- sec C.2 frame composition — Reference slots + Table C.8 blending in decode_all_frames
- real sec C.8.3 qdc[3] lookup — lf_thresholds block-context gate removed
- sec C.8.3 multi-pass framing — per-pass HfPass slices + pass-major PassGroup loop
- lift the public-path VarDCT pixel withhold — decode_one_frame returns pixels
- save_before_ct shares save_as_reference's !is_last gate — d3 decodes at MAD <1
- Table A.10 transfer encoding on XYB output — sRGB bytes, d2 MAD 0.5/255
- multi-group VarDCT framing — 12-section PassGroup decode lands reference-exact XYB
- sec C.8.1 group-rect views — grid/LF/CfL-tile slicing for multi-group frames
- ANS-state init moved to the PassGroup stream (D.3.3 per-stream read)
- D.3.5 general clustering — drop the bits-remaining mis-heuristic

### Added

- Round 454 — **cargo-fuzz battery + daily Fuzz workflow**: eight
  libFuzzer targets under `fuzz/` (header/ICC parse, 18181-2 box
  walk, geometry-capped full / VarDCT / partial-input decodes,
  structure-aware Modular single-channel decode, Annex A JPEG
  reconstruction), seeded from the staged fixtures and wired to the
  fleet's reusable `crate-fuzz.yml`.
- Round 454 — **§C.7.1 multiplicity erratum (multi-preset streams
  DECODE)**: the FDIS §C.7.1 lead-in "read `num_hf_presets` times" is
  superseded by ISO/IEC 18181-1:2024 §I.3.1 — the HF coefficient
  orders `order[p][b][c]` are read ONCE PER PASS with no preset
  dimension; `num_hf_presets` multiplies only the §C.7.2 / I.3.3
  histogram count and the I.4 `hfp` histogram-offset selection.
  Wire-arbitrated on both staged 2-preset streams: the
  one-bundle-per-pass layout consumes each HfGlobal section to its
  byte-padded end (slack 7 and 6 bits) with every D.3.3 ANS closure
  passing, while every per-preset repetition variant misparses.
  `read_hf_pass_sequence` is removed; `HfPassData` carries the pass's
  single `orders` bundle and `hfp` routes histogram offsets only.

### Fixed

- Round 454 (fuzz findings, each pinned in
  `tests/r454_fuzz_regressions.rs`):
  - `matree`: a decision node naming a property beyond the
    caller-supplied table (the BEGABRAC1 read spans
    `[0, n_props + 12)`) now rejects as `InvalidData` instead of
    indexing out of bounds.
  - `Extensions::payload_bits`: saturating sum — a hostile
    `extension_bits` vector no longer add-overflows (debug panic);
    the saturated total fails the existing `skip_payload` bound.
  - ICC `Shuffle` (E.4.5): shapes whose matrix is missing more than
    one element read one byte past the input under the uniform
    row indexing; rows after `last_col_filled_rows` now start one
    element earlier, matching the spec's "concatenation of all rows
    excluding the possibly missing last element of each row".
  - `modular::property_ranges`: full-range i32 channel headers
    overflowed the derived `2·min − max` property bounds (debug
    panic); computed in i64 and clamped.
  - `ans::cluster::num_clusters`: a general-clustering stream
    decoding a cluster index of `u32::MAX` overflowed the `+ 1`;
    saturating, with the existing `num_clusters ≤ num_distributions`
    validation rejecting the stream.
  - `jbrd` Brotli transient fenced: the trailing-stream decompressor
    now caps output at the exact Table 11 declared total (sum of
    verbatim segment lengths + tail) instead of always allowing the
    full 64 MiB — a tiny hostile payload can no longer force a
    64 MiB transient per parse.
  - Committee-draft Modular arithmetic fences (findings 7–9, the
    later fuzz waves + the first CI Fuzz leg): the D.7.2 gradient
    properties, the channel-header Varint forms (`m1 + 1`, `1 − v0`,
    `min + span`), the BEGABRAC signed-range negation at
    `lower == i32::MIN`, the Gradient predictor sum, and the
    `predicted + diff` pixel write all computed at i32 and
    overflowed (debug panic) on hostile extremes; each now computes
    wide and clamps (or checks), pinned with its minimized artifact.

### Added

- Round 451 — **xyb_encoded → Grey output hand-off** (C.4.8 /
  §L.2.2): an xyb frame always carries the three (Y′, X′, B′)
  channels even for `colour_space == kGrey`; the single grey output
  plane is the GREEN channel of the inverse-XYB RGB (wire-arbitrated
  pixel-wise, max ±1/255, on a locally generated 64×64 lossy-Modular
  grey stream — `r451_grey_xyb`). Previously refused loudly at the
  channel-count contract.
- Round 451 — the r437 `custom_orders_t256_e1` accuracy deficiency
  (synthetic-edge content at MAD ≈ 20/13/8, best-effort-ratcheted at
  33/23/27 since round 444) was the SAME §C.8.3 desync class: with
  the two errata the stream decodes with clean closure/underrun
  diagnostics at MAD 0.55 / 0.46 / 0.76 — photo-fixture-class
  accuracy. The test now asserts zero diagnostics and a 1.0-MAD
  ratchet.
- Round 451 — open corner, pinned loudly: a rare self-consistent
  §C.8.3 chroma mis-parse — ~0.03 % of chroma coefficients on some
  noisy 4:4:4 content decode off by one while every ANS closure
  invariant passes (a VALID parse differing from the encoder's; some
  context-model input still diverges on a rare block shape). The CfL
  integer rule itself is CONFIRMED at ~47 000 datapoints (nearest;
  exact half-way ties toward zero — 413/413 near-half specimens away,
  163/163 ties toward zero). A sequential and a progressive transcode
  of the same content (`r451_icc` / `r451_prog`) deviate identically;
  the pin flips to byte-exact when the input is isolated.
- Round 451 — **the §C.8.3 noisy-content desync class is CLOSED** —
  two independent errata, both wire-arbitrated against a 18-stream
  noise ladder and the r448 photo fixture:
  * **`CoeffNumNonzeroContext[21]` transcription error**: Listing
    C.13 prints eight 152 entries (`non_zeros` 13..=20) and twelve
    180 entries (21..=32); the in-crate table (rounds 159–450)
    carried a ninth 152 at index 21. Invisible until a stream's
    cluster map splits the 152-family contexts from the 180-family
    AND a block's remaining count walks through exactly 21 — the
    near-uniform histograms of noisy content — where the misrouted
    read desynced the shared ANS state (the r444/r448 walk-underrun
    class).
  * **Alias-map exactly-full buckets** (2024 IS C.2.6 vs FDIS
    Listing D.1): a bucket with `cutoffs[i] == bucket_size` goes on
    NEITHER Vose worklist. The FDIS's plain `else` queues it as
    underfull; popping it is a mass-free no-op that still consumes a
    pump step and re-queues the overfull bucket, permuting every
    later pairing — a different alias table whose redirected slices
    decode wrong symbols. Reachable only through histograms with an
    exactly-bucket-size entry.

  `r448_noise444` (256×256 noisy photo) now reconstructs BYTE-EXACT
  (its three-round-old loud-refusal pin is flipped), as does every
  stream of the 18-fixture noise ladder; new direct pins
  `r451_noise48` (CNNC[21]) and `r451_noise64hist` (alias buckets).
- Round 451 — **the CfL tie-rounding erratum** (§C.4.4 / I.6 integer
  chroma re-correlation): the stored chroma re-correlates as
  `c += round(tile × y × qY / (cf × qC))` — an EXACT rational — and
  the wire rounds half-way values TOWARD ZERO (2.5 → 2, −3.5 → −3;
  13 tie specimens across seven noisy fixtures, both chroma
  channels, both signs). Rounds 448–450 computed the prediction in
  f64 with `round()` (half-away) and reconstructed a **silently
  wrong JPEG** (±1 on one chroma coefficient) whenever noisy content
  produced a tie — the desync guards never fired because the stream
  stayed in sync. The inversion is now pure integer arithmetic.
  Pinned byte-exact on the minimal 16×16 tie specimen
  (`r451_noise16`) and a 64×64 six-tie specimen (`r451_noise64`).
- Round 451 — **progressive (SOF2) JPEG reconstruction** (10918-1
  Annex G re-encode with the 18181-2 A.6 amendments): DC first scans
  (arithmetic-shift point transform, interleaved MCU walk) and DC
  refinement scans (one raw bit per block); AC first scans
  (G.1.2.2 — non-interleaved band coding with the shared EOB run,
  extra ZRLs consumed before the end-of-band bookkeeping) and AC
  refinement scans (G.1.2.3 — newly-nonzero (run, 1) symbols whose
  runs count only zero-history positions, correction bits buffered
  behind each emitted symbol and behind the EOB-run flush);
  `smi.reset_points` force `Encode_EOBRUN` before the named blocks,
  the run caps at 32767, and every RSTn flushes the run and
  byte-aligns from the A.6 padding-bit source. Arithmetic-coded
  JPEGs (SOF9/SOF10) refuse precisely. Pinned byte-exact on four
  transcode pairs: 64×64 4:4:4 (`r451_prog_g`), 89×53 4:2:0
  MCU-padded (`r451_prog420`), 72×40 greyscale (`r451_proggrey`) and
  a jpegtran restart-interval stream (`r451_prog_rst`).
- Round 451 — **ICC-carrying JPEG reconstruction** (A.9 kind 1): a
  transcode of a JPEG with `ICC_PROFILE` APP2 markers signals
  `want_icc`; the Annex B / E.4 encoded ICC stream (between
  ImageMetadata and the frame, at the very next bit) now decodes on
  the transcode path, and A.9 re-chunks the profile into APP2
  segments — `{0xE2, len}` + zero-terminated `ICC_PROFILE` + 1-based
  chunk index + chunk count + the next `am.length − 17` profile
  bytes. Pinned byte-exact on a 64×64 sRGB-profile transcode
  (`r451_icc_g`).
- Round 451 — **MCU-padded transcode dimensions** (§F.2): for a
  subsampled frame the per-channel block grid is "divided (rounding
  up) by the maximum subsampling factor across all channels, and then
  multiplied by the subsampling factor for the current channel" —
  which PADS the full-resolution channels up to the MCU boundary when
  the image dims aren't a multiple of it (a 100×60 4:2:0 transcode's
  luma grid is 14×8 blocks, not 13×8). The transcode decoder now pads
  the frame dims to the MCU multiple before every grid derivation
  (LfQuant shapes, HfMetadata nb_blocks, NonZeros lattices, group
  rects), so the JPEG's MCU dummy blocks decode as real wire blocks;
  non-interleaved scans still walk the component's TRUE 10918-1
  A.1.1 block grid. Pinned byte-exact on gradient + noisy 100×60
  4:2:0 pairs and a restart-interval variant
  (`r451_odd420_g` / `r451_odd420` / `r451_seq420_rst`).
- Round 451 — **greyscale JPEG reconstruction** (18181-2 Annex A): a
  jbrd bundle with `is_grey` maps its single luma component to JXL
  channel 1 (the codestream still decodes three channels; the chroma
  planes carry all-zero coefficients) and the single-component scan
  walks the luma block grid. Pinned byte-exact on a 96×80 greyscale
  sequential transcode pair (`r451_grey_g`), alongside a 4:4:4 colour
  control specimen (`r451_seq_g`).

- Round 448 — the **complete ISO/IEC 18181-2:2024 file format layer**
  (`container`): Clause 8 box walk, byte-exact Signature / File Type
  validation, `jxll` Level box, `jxli` Frame Index parse (Table 9 +
  E.4.2 Varint), strict `jxlc` XOR `jxlp` codestream population with
  the §9.10 index sequence, ordered `Exif` / `xml ` / `jumb` metadata
  capture including `brob`-wrapped equivalents (Brotli decompression
  via `compcol`, the new workspace dependency), and `jbrd` capture.
- Round 448 — **§9.11 JPEG Bitstream Reconstruction Data parse**
  (`jpeg_bitstream`, Tables 11–18 + the trailing Brotli streams).
  Wire-arbitrated corrections to the printed tables: the HuffmanCode
  counts field has 17 slots (code lengths 0..16) and its values
  selector reaches 256 — the sentinel symbol the A.3 serialization
  rule drops (the fixture's DHT L/V bytes reproduce exactly).
- Round 448 — **Annex A JPEG reconstruction**
  (`jpeg_reconstruct::reconstruct_jpeg`): lossless JPEG→JXL
  transcodes reproduce the original JPEG file **byte-exactly** —
  coefficient-level codestream decode (§I.2.4 RAW dequant matrices =
  the JPEG quant tables, §C.8.3 entropy, §C.5.3 quantized LF = JPEG
  DC, integer chroma-from-luma inversion
  `c += round(k·y·qY/qC)`), the A.1–A.11 segment loop and the
  ISO/IEC 10918-1 sequential entropy re-encode (restart markers,
  extra ZRL symbols, recorded/default padding bits). Ten committed
  transcode pairs pin byte-exactness (4:4:4 / 4:2:0 / 4:2:2, custom
  coefficient orders, COM, DRI/restarts, multi-group 512×320, and
  the staged docs `jpeg-transcode` photo fixture). Progressive,
  greyscale, ICC APP2 and MCU-padded dimensions refuse precisely.

### Fixed

- Round 448 — **the round-444 open §C.8.3 "wave-leakage desync" class
  is CLOSED: a 2021/2024 edition divergence in `prev`.** The 2021
  FDIS Listing C.14 prints `non_zeros > size/16 → prev = 1` for a
  block's first HF coefficient read; the 2024 IS (I.4) prints
  `→ prev = 0`. The crate implemented the 2021 text; blocks opening
  with `1 ≤ non_zeros ≤ size/16` routed their first read to the
  wrong cluster wherever the cluster map splits the two contexts.
  Arbitrated byte-exactly by the JPEG-reconstruction oracles;
  `r444_wave64` now closes cleanly (MAD < 1.0 / max 2, pin
  tightened per its own instruction) and the committed photo
  `vardct-256x256-d1` collapses from MAD 0.66/0.47/0.61 to
  0.25/0.25/0.26 (max ≤ 3, ratchet tightened to 0.35). Also corrected: the I.4
  `BlockContext()` `lf_idx` rescale (channel 1's threshold count,
  not channel 0's — invisible on every committed stream).
- Round 448 — **F.2 channel scaling for `jpeg_upsampling`**: the
  subsampled channels are those whose sampling factors sit BELOW the
  frame-wide maximum (chroma halves at 4:2:0, not luma), and the
  §G.2.2 LfCoefficients channel shapes are listed in the
  sub-bitstream's modular order (Y', X', B'). Both unreachable
  before round 448 (every decoded frame was 4:4:4). The new I.4
  subsampled varblock walk decodes a subsampled channel only on its
  lattice with NonZeros bookkeeping on the channel's own grid; §I.6
  CfL is skipped for subsampled frames.
- Round 448 — `probe_fdis` on box-structured files skips the
  extracted codestream's `FF 0A` signature (previously the two
  signature bytes were parsed as SizeHeader bits, coincidentally
  yielding a plausible-but-wrong header for 256-px-tall images).

- Round 444 — **the round-437/441 "synthetic-content VarDCT accuracy
  deficiency" (vanishing impulses) is root-caused and FIXED**: six
  stacked defects across the §C.8.3 entropy layer and the VarDCT
  reconstruction chain, each arbitrated black-box on purpose-built
  probe streams (committed as `tests/fixtures/r444_*` with their
  reference decodes; single-pixel impulses, custom-orders impulse
  lattices and multi-basis blocks all land at max ±1/255):
  - §C.8.3 symbol reads are full **D.3.6 hybrid-integer reads**
    (token → value completion + LZ77 window, `dist_multiplier = 0`);
    the histogram-backed path previously returned raw tokens,
    truncating every value ≥ the cluster split and skipping its raw
    bits (`multi_pass_hf_histogram_decoder`).
  - **Per-section D.3.3 stream lifecycle**: fresh `u(32)` ANS init
    per PassGroup section (previously skipped for sections ≥ 1 by an
    idempotency guard), terminal-state check + teardown per section
    (`HfCoefficientHistograms::begin_section` / `finish_section`).
  - **Listing I.4 orientation (FDIS erratum)**: the IDCT
    pre-transpose runs ONLY for `C > R`; square and tall blocks
    previously decoded with transposed coefficient axes. The forward
    `DCT_2D` helpers now implement Listing I.3 literally.
  - **§F.3/§C.6.2 global quantization scale (new FDIS erratum)**: the
    dequantization matrices carry `2^16 / global_scale`
    (`materialise_default_dequant_set_for_quantizer`); wire-fit
    `65536 / global_scale` across five streams spanning
    `global_scale` 1022..10223, independent of `quant_lf` and HfMul
    (the round-393 §F.3 HfMul division is re-confirmed by the same
    data).
  - **Listing I.16 LLF normalisation** (round-385 erratum refined):
    each LLF axis carries the Listing I.15 `C(c, 8c, u)` boundary
    term over the §I.2.1-normalised DCT (measured 0.7871/0.9018 at
    u = 3/2, the cosine products exactly).
  - **§C.7.1 per-channel permutation assignment** (round-437 erratum
    refined): the three per-bit §C.3.2 permutations are assigned in
    channel-INDEX order X, Y, B, not the §C.8.3 decode order —
    bit-invisible either way, arbitrated by the 171-byte
    `r444_minidots` custom-orders impulse specimen.
- Round 444 — desynced §C.8.3 streams are **diagnosed loudly, never
  silently**: two public per-thread counters —
  `hf_coefficient_histograms::section_closure_failures()` (D.3.3
  terminal-state misses) and `pass_group_hf::walk_underruns()`
  (declared NonZeros never materialised, or over-cap NonZeros reads,
  now clamped) — pinned per fixture in CI. One desync class remains
  open (near-uniform non-dyadic §C.7.2 histograms — wave-leakage
  content, the r437 synthetic-edge stream, the committed d1 photo
  fixture) and is pinned as a loud known-deficiency ratchet
  (`r444_wave64`, `custom_orders_t256_e1`); see the README.

### Added

- Round 441 — the **§C.4.5 + §K.2 kPatches image feature decodes and
  renders end to end** (`crate::patches`): Listing C.2 dictionary
  parse (10-distribution §D.3 stream with the D.3.3 final-state
  guard) and Table K.1 blending (kNone / kReplace / kAdd / kMul;
  alpha modes and extra-channel blending refuse precisely — no
  specimen exercises them). The §C.2 plumbing underneath: Table C.3
  kReferenceOnly frames decode and are excluded from composition and
  presentation, and `save_before_ct` recordings land in a walk-level
  pre-CT `Reference[0..4]` store (`patches::ReferenceFrames`) — the
  §K.2 sample source — while a pre-CT slot named as a §C.2 *blending*
  source refuses precisely (the composer's blending domain is
  post-CT). Pinned on locally generated fixtures: two lossless
  Modular patch streams decode **bit-exact** against black-box
  reference decodes (`round441_patches_dots_lossless_bit_exact`,
  60 single-position dot patches; `..glyphs..`, 9×5-dict non-square
  multi-position patches), and a VarDCT+XYB sibling (Modular-XYB
  dictionary consumed in the pre-CT float-XYB domain) is ratcheted at
  MAD < 2.2 (its residual is the round-437 impulse deficiency, not
  patch error). The Listing C.2 `mode`-context question (printed
  ctx 5 vs the otherwise-unused ctx 6) is unarbitrable on available
  wire evidence (every specimen's cluster map merges 5 and 6): the
  printed reading ships with a CI equivalence pin
  (`round441_patches_mode_ctx_5_vs_6_equivalent_on_wire`).
- Round 441 — the **§C.4.6 + §K.3 kSplines feature is wired into the
  registered decode path** (VarDCT + Modular-XYB frames, §K.1 draw
  order patches → splines → noise) and **wire-validated for the first
  time**: no encoder emits spline streams, so a 43-byte codestream is
  hand-assembled from the FDIS bundle tables in
  `round441_image_features.rs` (the builder must reproduce the
  committed fixture byte-for-byte); the reference decoder binary
  accepts it black-box and our render matches its decode to max
  ±1/255 (`round441_spline_synth_renders_reference_exact_band`).
  `decode_splines_raw` / `finalize_splines` split the wire parse from
  dequantisation so LfGlobal can apply the §C.4.4 base correlations
  that Table C.10 places after the Splines bundle.

### Fixed

- Round 441 — **the §C.4.6 Listing C.3 field-order erratum**: on the
  wire `quant_adjust` follows the starting-coordinate loop; the
  listing prints it immediately after `num_splines`. Arbitrated
  black-box on hand-assembled single-spline codestreams: under the
  printed order the reference decode places the spline at
  `y = sp_x`, starts x at 0, and scales the brush by exactly
  `1 + sp_y/8` — it consumed our second token as a start coordinate
  and our fourth as `quant_adjust`; three independent geometry/σ
  probes fit the corrected order exactly.
- Round 441 — **the §L.2 kModular XYB rescale erratum: the ×`m`
  product divides by 128** (`xyb::modular_xyb_rescale`). The literal
  FDIS reading (`X = X' × m_x_lf_unscaled`) saturates every sample on
  real streams (≈128× too large); per-channel linear regression of
  the wire integers against black-box reference decodes of three
  independently generated lossy-Modular-XYB streams fits slope
  `m / 128` on every channel to within 0.02 % with zero intercept.
  The Modular-XYB output path (never pixel-validated before) now
  lands max ±1/255 (`round441_modular_xyb_rescale_erratum`), and the
  VarDCT patches fixture's XYB dictionary decodes on the correct
  scale.
- Round 441 — the round-437 synthetic-content VarDCT deficiency is
  **characterised** (not yet fixed): isolated single-pixel impulses
  vanish because the affected Hornuss / DCT2×2 varblocks decode fewer
  nonzero coefficients than their declared NonZeros
  (`remaining_non_zeros > 0` after the full §C.8.3 k-walk, currently
  accepted silently) — follow-up material with a standalone
  reproducer.

- Round 437 (second block) — **the §C.7.1 `used_orders != 0` custom
  coefficient orders DECODE**: the Listing C.12 **per-channel
  permutation layout erratum**. The printed listing shows ONE
  `DecodePermutation()` per set `used_orders` bit; the wire carries
  THREE — one per colour channel, in the §C.8.3 decode sequence
  Y, X, B. Two independent oracles pin it: the staged
  `patches-256x256` fixture's clean-room decode trace (under
  one-per-bit our §C.7.2 read starts 281 bits early and misparses;
  under one-per-channel the §C.7.2 stream begins at the recorded
  position, parses to the recorded shape — ANS, no LZ77, 74
  clusters — and the section lands on the trace's `AC_GLOBAL_END` to
  the bit) and the D.3.3 ANS final-state closure on locally generated
  ANS-coded specimens (fails under one-per-bit for every Part 8.3
  grid combination, closes under one-per-channel). `HfPass::orders`
  is now per-channel (`orders[3][13]`), `order_for(channel, oid)`,
  and the §C.8.3 block decode threads its channel through.
  - Newly decoding end-to-end: single-preset single-pass
    `used_orders` streams — including the 18181-3 `grayscale`
    conformance stream (refused at this boundary since round 393; its
    pixel output still awaits the documented ICC-`kTRC`
    transfer-curve limitation) and the new
    `custom_orders_t256_e1` fixture (`round437_custom_orders_decode`).
  - Known limitation (ratcheted, not silent): synthetic-edge content
    decodes structurally exactly (closure invariant, byte-exact flat
    regions) but carries a high-detail accuracy deficiency
    (MAD ≈ 20 vs sub-1 on photo content) that is INDEPENDENT of the
    permutation content (eight alternative order compositions move
    the MAD < 0.4) — an open follow-up.
  - Multi-preset / multi-pass §C.7 slices (the staged
    `progressive-ac-multipass` fixture) still refuse loudly one
    boundary later (`round437_custom_orders_boundary`).

### Added

- Round 437 — the **§K.4 kNoise image feature decodes end to end**
  (`crate::noise`): the §C.4.7 `NoiseParameters` 8-entry LUT parses in
  LfGlobal (Table C.10 position), and the VarDCT finish step renders
  noise after the §J filters per the §5.2 order — per-group
  XorShift128Plus/SplitMix64 pseudorandom channels (Listings K.2/K.3,
  seeded from each group's top-left pixel), Listing K.4 `[1, 2)`
  floats, the frame-level 5×5 Laplacian-like convolution with §6.5
  mirroring, and the Listing K.5 strength-modulated injection with the
  §C.4.4 base correlations. The staged `noise-feature-256x256` fixture
  (photon noise ISO 3200) pins the chain black-box: per-channel sRGB
  MAD 0.92 / 0.79 / 0.88, max ≤ 7 — the same sub-1/255 band as the
  noise-free VarDCT fixtures (`round437_noise_feature`). kNoise on
  Modular frames stays precisely refused (feature unwired there).

### Fixed

- Round 437 — the §J.3-for-kModular restoration-filter SPECGAP
  (staged `fdis-errata.md` Part 9) is RESOLVED by the prescribed
  in-crate grid bisection; no behavioural trace was needed:
  - **§9.3 sample domain**: kModular non-XYB frames present Annex J
    with samples normalised to `[0, 1]` (`raw / (2^bps - 1)`; Part 9
    reading N1), keeping the XYB-calibrated `epf_channel_scale` /
    `epf_sigma_for_modular` constants on the scale they were tuned
    for. The as-printed literal reading (raw samples) degenerated the
    EPF to a near-identity.
  - **§9.2 grey mapping**: a 1-channel Grey frame is replicated into
    all three Annex J planes (distances weighted by the full
    `40 + 5 + 3.5` channel-scale sum), selected decisively over the
    grey-in-c0 and grey-as-Y candidates.
  - `grayscale_public_university` reference-decode MAD drops
    **1.00 → 0.2909** (max error 21 → 8); the ratchet tightens to
    0.32. The previously reported "unjustified sigma ≈ ×32 best fit
    at ≈ 0.42" is reproduced exactly by the normalised-domain
    grey-in-c0 grid cell — that fit was the missing domain
    normalisation. The arbitration is CI-gated
    (`round437_modular_epf_posture`), same pattern as the round-393
    §F.2 ramp.

### Changed

- Round 437 — §C.7.1 custom coefficient orders: the Part 8.3 finite
  bisection (staged `fdis-errata.md`) is EXHAUSTED and the machinery
  is now first-class:
  - The frame-level **multi-pass gate is lifted**: `num_passes > 1`
    VarDCT frames are no longer refused up-front — the §C.3.1
    pass-major TOC walk, per-pass §C.7 slices and the §C.8.3
    cross-pass accumulation (round 389) run end to end, and a
    multi-pass stream now decodes or stops only at a real boundary.
  - **`PermStreamConfig`** (`coeff_order`): the §C.3.2
    permutation-stream shape — the per-entry `D[prev_elem]` reading
    (three candidate readings) × the clustered-distribution count
    (8/cap-7 vs 9/cap-8) — has one home shared by the §C.3.1 TOC
    call site and the Listing C.12 `DecodePermutation`; the TOC
    reader now delegates its Lehmer walk to the shared decoder so
    the two call sites cannot drift. A per-thread override feeds the
    bisection harness.
  - **D.3.3 ANS final-state closure enforced** at the end of the
    shared Listing C.12 permutation stream: a state ≠ `0x130000`
    is now a precise loud `InvalidData` at the exact boundary
    instead of a confusing downstream §C.7.2 misparse.
  - Bisection result (fixture `progressive-ac-multipass` + local
    specimens, full-decode + closure oracles): NO grid point closes.
    The shipped default (`GetContext` of the previous value, 8
    distributions, cap 7) is the only in-range walk — a bit-level
    hand-decode of a minimal single-order prefix-coded specimen
    confirms it consumes exactly the prescribed bits — but the §C.7
    layout after a preset's order bundle (or the §C.7.2 prelude) is
    still underdetermined; refined docs-gap filed via the round
    report. `used_orders != 0` streams keep refusing loudly.

### Fixed

- Round 420 — the "multi-group Squeeze residual tail" is CLOSED; it
  was never a group-boundary issue:
  - **Listing I.21 tendency half-tie erratum (refines round 408).**
    The tendency division rounds HALF-AWAY-FROM-ZERO: for the
    unbiased numerator `m = 4A - 3C - B`, `x = sign(m) × ((|m| + 6)
    Idiv 12)`. This agrees with the round-408 biased-floor reading
    everywhere except exact NEGATIVE half-ties (`m ≡ 6 mod 12`,
    ascending branch, e.g. A=49 B=64 C=86 → -10.5 → -11), which is
    precisely where every multi-group Squeeze stream diverged.
    `sq_512` is now **bit-exact** (was MAD 0.27 ratchet).
  - **Listing I.18 in-place inverse-Squeeze pairing**: `r` is
    computed once per step and stays CONSTANT through the c-loop
    (each merge removes `channel[r]`, shifting the next residual
    down into `r`). The old arithmetic advanced the index as if no
    removal happened — unreachable on 1-channel grey pyramids,
    fatal on the 3-channel XYB default parameter sequence (`w1=4
    w2=8 not pair-compatible` hard error on every lossy-modular XYB
    stream). Such streams now decode through the full inverse.
  - **D.4.2 MA-tree size cap**: raised from the old 1024-node
    working cap to the spec bound (`tree.size() <= (1 << 26)`);
    real encoder output (2880-px weighted-predictor Squeeze
    streams) signals global trees past 1024 nodes.
  - **§J.2 EPF weight-sign erratum**: the listing's printed
    `inv_sigma = 4 × (sqrt(0.5) - 1) / sigma` is negative, making
    `Weight()` an INCREASING function of distance — the most
    dissimilar neighbours would get the largest weights,
    contradicting the normative J.3.1 "decreasing function" prose
    three times over. The magnitude `4 × (1 - sqrt(0.5))` is used.

### Added

- Round 420 — coded-domain forward-Squeeze oracle
  (`round420_squeeze_residual_oracle`): the inverse Squeeze is a
  bijection, so forward-transforming a reference decode reconstructs
  the exact coded channel pyramid; comparing it against the decoder's
  pre-inverse Modular image (new `MODULAR_PRE_INVERSE_CAPTURE`
  diagnostic hook) pins every per-group / per-LfGroup residual sample
  bit-exactly. New fixture `sq_2880x320_wp` (2 LfGroups, 12
  PassGroups, all-weighted-predictor > 1024-node tree) is coded-domain
  AND output bit-exact; `sq_512` likewise.
- Round 420 — §J restoration filters wired into the registered
  Modular decode path (Gabor-like transform + EPF on gab /
  `epf_iters > 0` frames, grey riding the Y plane). On the 18181-3
  `grayscale_public_university` conformance stream (lossy Squeeze,
  gab=1, epf_iters=3) the reference-decode MAD drops 1.68 → 1.00;
  the stream's Modular pyramid decode itself is verified fully in
  sync (all 87 modular sub-bitstreams end on the D.3.3 ANS
  final-state invariant). The residual gap is the §J.3-for-kModular
  sample-domain / channel-scale docs-gap (the literal signalled
  sigma makes the EPF a near-identity there; see
  `apply_modular_restoration_filters`).

### Changed

- Internal decode plumbing (Modular / VarDCT / ANS / bundle-parsing
  modules, diagnostic trace hooks, the mid-pipeline
  `decode_vardct_frame` test driver) is now `#[doc(hidden)]` so
  cargo-semver-checks / rustdoc no longer treat internals as public
  API. The stable surface — decode entry points, probes + header
  types, registry surface, and the `container` / `metadata` /
  `metadata_fdis` / `extensions` modules — is unchanged; no
  signatures or behaviour were touched.

### Added

- Round 408 — ICC-bearing streams unblocked end-to-end through the
  Annex B decode; the 18181-3 `grayscale` conformance stream's
  embedded 912-byte GRAY/ADBE profile now decodes with every header
  field matching the reference tooling's report, and a locally
  synthesised digit-heavy profile round-trips **byte-exactly** through
  a real encoder embedding (`round408_icc_grayscale`):
  - **ImageMetadata-tail SPECGAP resolved** (Table A.16): the
    `default_transform` Bool() is unconditional (present even when
    `all_default`), and its printed gating is **inverted** — the bit
    set means "defaults, nothing follows"; `opsin_inverse_matrix` /
    `cw_mask` / the custom upsampling-weight arrays are read when the
    bit is CLEAR. Pinned on every staged fixture (the pre-408 parser
    stopped at `extensions`, mis-framing every `want_icc` stream).
  - **ICC stream start**: `enc_size = U64()` is coded at the very next
    bit after the end of ImageMetadata — there is NO ZeroPadToByte()
    before the ICC stream despite the §B.2 "byte aligned" opener
    (bit 25 on the grayscale conformance stream, an unaligned
    position; the byte-aligned reading mis-frames the stream).
  - **Listing B.1 `IccContext` digit class**: ASCII digits classify
    with '.' and ',' (p = 1); the missing rows sent digits to the
    catch-all class and derailed the entropy decode of any profile
    whose text tags carry digit runs ("Copyright 2000 ...").
  - **Simple prefix code (D.2.1) symbol-length assignment**: with 3
    (and 4, tree-select) symbols, the short code belongs to the FIRST
    symbol as transmitted; only equal-length symbols sort. The old
    sort-all assignment mis-coded any stream whose most-frequent
    symbol was not the numerically smallest.
  - Diagnostics: the metadata-tail gating trace
    (`metadata_fdis::METADATA_TAIL_TRACE`) and the ICC-start trace
    (`icc::ICC_START_TRACE`) — per-field bit accounting across the
    ImageMetadata→ICC boundary.

- Round 408 — §C.7.1 custom coefficient orders (`used_orders != 0`):
  the §C.3.2 `end` field is the **count** of coded Lehmer entries
  (indices `[skip, skip + end)`), not an endpoint — the grayscale
  conformance stream's first permutation codes `end = 0` with
  `skip = 4` ("identity beyond the skipped prefix"), which no
  endpoint reading admits (the two readings coincide at `skip == 0`,
  the only case previously exercised). The frame decode now advances
  past `DecodePermutation()` into §C.7.2, where it still stops with a
  loud error: the permutation stream's exact end position is
  unresolved (the shared-stream ANS final-state invariant fails on
  locally generated `used_orders` streams), so custom-order streams
  remain refused rather than silently misdecoded.

- Round 408 (second block) — Squeeze end-to-end + §C.5.2
  ModularLfGroup: the `grayscale_public_university` conformance stream
  (2880×1620 Modular Squeeze, 2 LF groups) decodes end-to-end (was: a
  hard `Unsupported` at the multi-LfGroup gate), and single-group
  Squeeze streams decode **bit-exact** (`round408_squeeze_multilf`):
  - **§C.5.2 ModularLfGroup**: channels of the partially decoded
    GlobalModular image with `hshift >= 3 && vshift >= 3` decode per
    LF group (8 × group_dim grid), MA-tree stream index
    `1 + num_lf_groups + lf_group_index` (Table D.2), slices copied
    back at the shifted offsets. Group/LF-group channel slices now
    clamp to the channel's own extent (Squeeze sibling channels at
    the same shift differ by one column/row — ceil- vs floor-halved —
    so neither floor- nor ceil-shifting the frame-pixel remainder is
    right for both).
  - **Listing I.19 default Squeeze parameters** (`num_sq == 0`)
    derived from the channel list at transform-application time and
    materialised into the transform (the listing's
    `count = first - last + 1` is a sign typo for `last - first + 1`).
  - **Listing I.21 tendency erratum**: the division is FLOOR, not the
    printed `Idiv` — solving real Squeeze streams' coded residuals
    for the encoder's tendency values pins floor with bias +6 exactly
    (255k+ samples); Idiv agreed on non-negative numerators only,
    which is how the round-406 Idiv reading survived every
    non-Squeeze fixture. Single-group Squeeze is now sample-exact.
  - **Listing D.8 `rleft`**: hard zero in column 0 (not the Listing
    C.15 top fallback used by the main W neighbour).
  - Known remaining tail: multi-GROUP Squeeze streams keep a sporadic
    per-sample residual-decode divergence (~2 % of samples in
    group-scoped residual channels, scattered, not
    boundary-aligned; PRE-EXISTING — round 408 improved the 512×512
    reproducer from MAD 1.02 to 0.27 and the conformance stream from
    undecodable to MAD 1.68). Pinned by MAD/max ratchets.

- Round 406 (second block) — `sunset_logo` conformance stream now
  decodes **bit-exact** on all four channels (was: sub-RMS-40 colour
  deviation), closing the Modular sky-region item the first block
  ratcheted:
  - **sec 5.2 Idiv fix**: the Listing C.16 averaging predictors
    (3 / 10 / 11 / 12 / 13) and the Listing I.21 Squeeze tendency
    function divide with Idiv — "rounded towards zero" — not floor
    division. The two agree on non-negative sums, which is why every
    photographic fixture passed; the generative `sunset_logo` stream
    drives the predictor neighbourhood negative (its sky is a
    procedurally-predicted gradient with near-empty residual
    sections), where `Idiv(-61, 2) = -30` vs floor's `-31`, and its
    MA tree switches predictors on WP `max_error`, so a single 1-code
    slip cascades across the frame. Root-caused by splicing the
    frame's section bytes under a crafted crop-less full-frame header
    (black-box reference decode of the spliced stream as oracle) and
    locating the first divergent sample in decode order.

- Round 406 — ISO/IEC 18181-3 conformance corpus: the Modular
  blending / layering test cases decode end-to-end, four of them
  pinned in CI against black-box reference decodes
  (`round406_conformance_composition`):
  - `alpha_nonpremultiplied` (12-bit) and `alpha_triangles` (9-bit)
    decode **bit-exact** on all four channels;
  - `blendmodes` — the five-frame `Reference[1]` chain covering every
    Table C.8 blend mode (kReplace -> kBlend -> kAdd -> kMul ->
    kAlphaWeightedAdd) — composes to within +-1/4095 of the reference
    (alpha plane exact against the native-depth reference);
  - `sunset_logo` (RCT, 10-bit, orientation 7, two kBlend layers with
    out-of-canvas crops) presents at the correct transposed 924x1386
    extent with a bit-exact alpha plane; the colour channels carry a
    known sub-RMS-40 deviation in the smooth sky region (open Modular
    item, ratcheted).
- **sec A.6 Table A.17 orientation** (`orientation` module): all eight
  Exif-style transforms applied at presentation, after composition;
  SizeHeader dimensions are the sample grid, so orientations 5-8
  present transposed.
- **sec C.2 composition rework** (fixture-measured on the Part 3
  corpus; each item is a real-stream divergence from the FDIS text):
  - the composition state is now **float-domain and unclamped**:
    Modular frames legally decode to out-of-range samples (the
    `blendmodes` base layer carries a negative red plane) and
    over-range kAdd intermediates must survive into later kMul /
    kBlend stages; decoded integer planes are lifted to normalised
    f32 (`DecodedFrame::raw_f32` preserves the pre-clamp values) and
    quantisation happens only at presentation;
  - 9-16-bit (little-endian 2-byte) planes compose with the correct
    `2^bits - 1` denominator (previously byte-planes were assumed,
    which misread every high-bit-depth frame rect);
  - **kAlphaWeightedAdd** weights the colour channels by the frame's
    own `new_alpha` and leaves the alpha channel itself unchanged —
    the FDIS prints a post-blend-alpha weight and a kBlend-style
    alpha rule, both contradicted field-exactly by the conformance
    stream;
  - Table C.7 `clamp` wired through (`FrameComposeMeta::{clamp,
    alpha_clamp}`); the undefined clamp-with-kMul combination errors
    precisely.
- **FrameHeader crop offsets are signed** (`UnpackSigned`, sec 5.2):
  `sunset_logo` codes x0 = 1323 / y0 = 199, which only cohere as
  UnpackSigned values -662 / -100 (both layers then exactly cover the
  1386x924 image). The FDIS reads them unsigned and even asserts
  `x0 + width <= size.width`; treated as an erratum, and `full_frame`
  now tests signed coverage. Frame rects extending beyond the canvas
  are **clipped** per the sec 3.5.1 grid rule instead of rejected.
- **Table C.7 `alpha_channel` / `clamp` presence** is gated on the
  blend mode alone, NOT on `multi_extra`: the FDIS' `multi_extra &&`
  gate desyncs every single-extra-channel stream whose frame uses
  kBlend / kAlphaWeightedAdd / kMul (pinned by exact-cover parses of
  the `blendmodes` five-frame chain and both `sunset_logo` layers).

- Round 393 — flat-content fixture arbitration + alpha blending +
  multi-LfGroup framing:
  - **sec F.3 HfMul erratum candidate (major accuracy fix)**: HfMul is
    the per-varblock quantisation-precision multiplier (sec C.8.3 `qf`)
    and DIVIDES on dequant — the FDIS' literal "multiplied by" blows
    the decoded HF by HfMul^2. Arbitrated externally on the new
    `flat-content-lf-smoothing` fixture (uniform HfMul = 13: MAD
    2.67/2.39/2.42 -> 0.20/0.20/0.20) and confirmed on every staged
    VarDCT fixture — `vardct-256x256-d1` collapses 3.42/1.99/2.10 ->
    0.66/0.47/0.61, closing the long-pinned round-385 "d1 HF accuracy
    tail" (the residual was never in the entropy decode);
  - **sec F.2 adaptive-LF-smoothing ramp (erratum candidate 4)
    RESOLVED**: the corrected `clamp(4*gap - 3, 0, 1)` ramp beats the
    literal `max(0, 3 - 4*gap)` on every channel of the flat-content
    fixture (674/900 interior LF samples at the gap = 0.5 floor where
    the two readings are opposite) and matches ~740 more reference
    pixels exactly; CI-gated by `round393_flat_lf_smoothing`;
  - crate-side instrumentation the #168 fixture notes prescribe:
    per-sample sec F.2 LF trace (`lf_dequant::LF_SMOOTH_TRACE`),
    per-thread literal-ramp arbitration override, and the per-varblock
    decoded quantised HF-coefficient capture
    (`VARDCT_HF_COEFF_CAPTURE`);
  - sec C.2 kBlend / kAlphaWeightedAdd alpha blending in the frame
    composer (premultiplied + straight-alpha branches, post-blend
    alpha semantics, the alpha channel's own `oa + na*(1-oa)` formula,
    full plane-stack Reference slots); the multi-frame walk threads
    `alpha_plane` / `alpha_associated` / `ec_blending_info` through;
  - sec C.3.2 TOC permutations decode over the shared full-D.3 reader
    (cjxl large-image TOC permutations are LZ77-enabled) and sec C.3.3
    offsets follow the permutation-aware `group_offsets`;
  - sec D.3.5 general clustering accepts LZ77-enabled sub-streams
    (nested one-distribution D.3 read, depth-capped);
  - sec C.5 multi-LfGroup VarDCT framing: per-LfGroup LF / DctSelect /
    CfL-tile / Sharpness canvases assemble at frame level, sec F.2
    smoothing runs on the frame-level LF image, group rects tile the
    frame — pinned on the new `large-3072x2048-multigroup` fixture
    (2x1 LF groups, 96 AC groups, permuted TOC) up to the sec C.7.1
    `used_orders != 0` boundary (docs-gap: the C.3.2 permutation
    sub-stream's `end` / context reading needs an external trace).

### Fixed

- Round 393 — sec F.3 HfMul divides (see Added; ratchets tightened:
  round-362 d1 bound 4.5 -> 1.0/255, new flat-content 0.35/255 bound).

- Round 389 — VarDCT frame-level framing to public exposure:
  - multi-group PassGroup framing (sec C.3.1 pass-major slot map,
    sec C.8.1 group-local coordinates via the new `group_rect` views,
    per-section hfp + D.3.3 ANS state re-init) — 12-group
    `large-1024x768-d2` lands at per-pixel XYB MAD 7e-5/1.4e-3/9e-4;
  - multi-pass framing (Table C.1 `hf_pass[num_passes]` slices in the
    HfGlobal slot; per-(pass, group) entropy streams folded by the
    sec C.8.3 cross-pass accumulator);
  - Table A.10 transfer encoding on XYB output (`xyb::TransferEncoder`,
    sRGB/BT.709/gamma/linear) — reference decodes now match by direct
    byte comparison (large-d2 MAD 0.55/0.49/0.33, d3 0.89/0.70/0.95,
    d1 ~3.4);
  - sec C.2 frame composition in `decode_all_frames` (`frame_compose`:
    Reference slots, crop-rect kReplace/kAdd/kMul blending,
    zero-duration presentation rule);
  - real sec C.8.3 `qdc[3]` quantised-LF lookup (lf_thresholds gate
    removed);
  - public-path VarDCT pixels: the rounds-355..385 withhold sentinel is
    retired.

### Fixed

- Round 389 — D.3.5 general clustering no longer mis-rejects valid
  streams via a `num_distributions <= bits_remaining` heuristic.
- Round 389 — the ANS state initialiser is read per PassGroup stream
  (D.3.3), not at the end of the HfGlobal slot.
- Round 389 — FrameHeader `save_before_ct` shares `save_as_reference`'s
  `!is_last` presence gate (fixture-measured; the 2021 FDIS prints a
  bare `frame_type != kLFFrame` condition). Unblocks
  `vardct-256x256-d3`, which previously failed with a bogus
  "name is not valid UTF-8".

## [0.0.12](https://github.com/OxideAV/oxideav-jpegxl/compare/v0.0.11...v0.0.12) - 2026-07-03

### Other

- round-385 README + CHANGELOG rollup
- F.2 adaptive-LF-smoothing factor ramp corrected to clamp(4 x gap - 3, 0, 1)
- Listing I.16 LLF normalisation — LLF is the plain I.2.1 DCT of the LF block
- route the signalled sec C.7.1 coefficient orders into the HF decode
- make the VarDCT XYB capture arm flag per-thread
- wire Annex J filters into the integrated VarDCT path (Gaborish + per-block-sigma EPF)
- Annex G CfL split into Figure 2 branches + LF-factor -128 bias fix
- corrected Listing C.1 LF-multiplier reading — 65536/(m x global_scale x quant_lf)
- splines end-to-end integration test + README/CHANGELOG
- splines §C.4.6 codestream entropy parse (Listing C.3/C.4)
- splines §K.1 Gaussian-brush splat + Spline render (erf)
- splines §K.1 arc-length resampling into unit-spaced samples
- splines §K.1 centripetal Catmull-Rom control-point upsampling
- splines §C.4.6 coefficient math + §K.3 ContinuousIDCT
- multi-frame codestream iteration — decode_all_frames + animation walk
- decode 2024-edition RestorationFilter (Table J.1), unblock animation-3frame first frame
- jpegxl r375: gate undrawn image features (noise/patches/splines) in Modular decode
- jpegxl r375: wire §J restoration filters into the Modular XYB decode path
- jpegxl r372: pin vardct-d1 LF-magnitude divergence as exact 4.0x measurement + HF-isolation localisation
- jpegxl r367: correct vardct-d1 magnitude-bug localisation (DCT64x64, not DCT8x8) + LF→LLF→IDCT DC-preservation invariant
- jpegxl r362: VarDCT reference-divergence harness + magnitude-bug localisation
- jpegxl r355: README — accurate registered-codec decode status
- jpegxl r355: fix LF channel-order swap in integrated VarDCT decode
- jpegxl r355: integrated single-LfGroup VarDCT decode reaches pixels end-to-end
- round-349 (parent-dispatch r349) against ISO/IEC FDIS 18181-1:2021 — wire HfGlobalSection into the integrated VarDCT decode: parse through the full §C.7 section on real bytes
- round-349 (parent-dispatch r349) against ISO/IEC FDIS 18181-1:2021 — HfGlobalSection::decode_context: bridge parsed §C.7.2 histograms → HfHistogramDecodeContext
- round-349 (parent-dispatch r349) against ISO/IEC FDIS 18181-1:2021 — §C.7 HfGlobalSection: chain HfGlobal + HfPass sequence + §C.7.2 histograms on one bit cursor
- round-346 (parent-dispatch r346) against ISO/IEC FDIS 18181-1:2021 — histogram-backed multi-pass per-LfGroup VarDCT decode + reconstruction
- round-343 (parent-dispatch r343) against ISO/IEC FDIS 18181-1:2021 — fused live-entropy per-LfGroup VarDCT reconstruction
- end-to-end non-square VarDCT integration tests + README — six rectangular DCT families reconstruct to spatial samples through the cross-pass walk
- §C.8.3+F.3+I.2 integration — one-call per-LfGroup non-square VarDCT reconstruction from cross-pass accumulated coefficients to spatial residual planes
- round-340 (parent-dispatch r340) against ISO/IEC FDIS 18181-1:2021 — §C.8.3 cross-pass HF coefficient accumulation (per-pass shift[] left-shift + sum) for the multi-pass VarDCT decode walk
- round-336 (parent-dispatch r336) against ISO/IEC FDIS 18181-1:2021 — §J.3.3 VarDCT per-block-sigma EPF driver + sigma<0.3 block-skip
- §J.3.1 three-step EPF iteration driver (constant-sigma)
- round-328 (parent-dispatch r328) against ISO/IEC FDIS 18181-1:2021 — §6.2 right/bottom crop of the padded VarDCT reconstruction (ResidualPlane::crop_to + ChannelResidualPlanes::crop_to)
- round-322 (parent-dispatch r322) against ISO/IEC FDIS 18181-1:2021 — LF-aware per-LfGroup VarDCT three-channel residual-plane reconstruction (§I.2.4 LLF prefix → §I.2.3.2 IDCT, wired into §C.5.4 placement + Annex G CfL)
- round-316 (parent-dispatch r316) against ISO/IEC FDIS 18181-1:2021 — per-block VarDCT LLF-coefficient placement (§I.2.4 natural-order LLF prefix → §I.2.3.2 IDCT)
- refresh to current status, drop per-round changelog cruft

### Other

- round-385 (parent-dispatch r385) against ISO/IEC FDIS 18181-1:2021 — **VarDCT reference divergence root-caused and fixed: four fixture-measured FDIS-reading corrections take `vardct-256x256-d1` from ~99.8 % railed (per-channel MAD ~105–129/255) to sRGB MAD ≈ 3.3 / 1.9 / 2.1 with zero railed pixels and reference-exact XYB frame-means.** Each correction was derived by regressing the in-crate decode against the `djxl` validator's opaque reference PNG inverted through the spec forward-XYB transform (no external implementation source consulted), and each is recorded as an FDIS erratum candidate in the corresponding module doc: **(1) Listing C.1 LF multipliers** — the literal `mXDC = m_x_lf_unscaled / (global_scale × quant_lf)` measures off by exactly `m²/65536` per channel (X 1/256, Y 1/4 exact, B 1 — the default B divisor 256 is the self-reciprocal point, which is why B alone ever validated); the unique three-channel-consistent reading is `mXDC = 65536 / (m_x_lf_unscaled × global_scale × quant_lf)` (`global_scale` is 16.16 fixed-point; the `m_*` F16 values are divisors) — `LfMultipliers::compute`. **(2) Annex G CfL split per Figure 2 + LF-factor bias** — CfL is a coefficient-domain step with distinct branches (`LF → DQ → CfL` with the frame-global `x_factor_lf`/`b_factor_lf` factors applied to the dequantised LF planes before the Listing I.16 LLF composition; `HF → DQ → CfL → IT` with the per-64×64-tile `XFromY`/`BFromY` factors applied to the F.3-dequantised HF grids before the LLF merge + IDCT — exact because every LLF prefix cell of a `DecodedHfBlock` is zero); the previous single spatial CfL applied the HF factors to the LF content, crushing B ~2× on d1 (`BFromY ≈ −40` → `kB_hf ≈ 0.52` vs `kB_lf ≈ 1.0`). The LF factor bias is `x_factor_lf − 128`, not the FDIS' `− 127` (both X and B independently measure one excess `Y/colour_factor` term at the default 128) — `chroma_from_luma::kx_kb_lf`. **(3) Listing I.16 LLF normalisation** — the LLF block is the plain §I.2.1-normalised forward DCT of the LF block; the literal `× ScaleF(cy,bheight,y) × ScaleF(cx,bwidth,x)` reading leaves every LLF AC cell off by exactly `ScaleF(8,64,u)` per axis (and the swapped-argument reading — the exact reciprocal via Listing I.15's identity `ScaleF(N,n,x) × ScaleF(n,N,x) = 1` — overshoots symmetrically); `ScaleF(·,·,0) = 1` under every reading, which is why the round-367 DC-exact invariant held while every AC cell was off — `llf_from_lf`. **(4) F.2 adaptive-LF-smoothing ramp** — the literal `max(0, 3 − 4·gap)` factor keeps a sample only at the `gap = 0.5` floor and fully averages everything with `gap ≥ 0.75`, i.e. smooths real content hardest; the internally-consistent denoiser ramp is `clamp(4·gap − 3, 0, 1)` (average only sub-quantisation-noise deviations, keep content) — measured: the literal reading strips ~8 % of the reference's LLF AC energy. Also landed: **§J filters wired into the integrated VarDCT path** (Gaborish §J.2 + EPF §J.3 with the Listing J.3 per-block sigma built from HfMul/Sharpness via new `epf::derive_vardct_sigma_grid` — HfMul fills each varblock's footprint from the walk); **§C.7.1 signalled coefficient orders routed into the HF decode** (`HfHistogramDecodeContext::set_pass_orders`, wired by `HfGlobalSection::decode_context` from the per-pass `hfp` selections; parsed since round 133 but never consulted — inert on d1, whose `used_orders == 0`); **`VARDCT_XYB_CAPTURE` per-thread diagnostic hook** exposing the cropped pre-§L.2.2 XYB planes. Ratchets: `round362` rewritten from divergence-pin to accuracy gate (railed < 1 %, per-channel mean ±4, MAD < 4.5); new `round385_vardct_xyb_accuracy` (XYB frame-means match reference to channel-scaled tolerances; LF block-mean LSQ scale = 1.0); `round372` rewritten from 4.0×-divergence-pin to fix-pin (Y ratio 1.0 + per-channel LSQ unity); `round12`/`round121`/`round138` closed-form pins updated to the corrected readings. **Remaining (documented) divergence: the entropy-decoded HF coefficient path** (§C.8.3) — per-8×8 HF detail correlates only ~0.1–0.7 with the reference at roughly matching energy; the public `decode_one_frame` continues to withhold VarDCT pixels until that is pinned. Docs-gap: a per-varblock HF-coefficient reference trace for `vardct-256x256-d1` (decoded quantised HF integers per varblock/channel against bit positions) plus a flat-content fixture with per-sample LF traces (to pin the exact F.2 ramp); the staged `trace.txt` carries only section-level totals.

- round-382 (parent-dispatch r382) against ISO/IEC FDIS 18181-1:2021 — **Splines image feature (§C.4.6 decode + §K.3 render), complete self-contained `splines` module.** Built in five spec-cited layers, each independently tested against the FDIS listings: (1) coefficient post-processing — `decode_double_delta` (Listing C.4), `quant_adjust_divisor` + `dequant_dct32` (per-channel DCT32 dequant with `kChannelWeight = {0.0042, 0.075, 0.07, 0.3333}`), `recorrelate_xb` (add `Y × base_correlation_{x,b}` to X/B), and `continuous_idct` (§K.3 `ContinuousIDCT`); (2) `upsample_control_points` — §K.1 centripetal Catmull-Rom control-point upsampling (mirror-extended windows, `√distance` knot spacing, 16 sub-steps); (3) `resample_by_arclength` — §K.1 unit-arc-length resampling into `ArcSample`s carrying the `.arclength` weight `d`; (4) `Spline::render` / `render_splines` — the §K.1 Gaussian brush (`erf`-based per-pixel-cell integration, `s2s = √2·σ`, `maximum_distance = -2·ln(0.1)·σ²`, box clamp, additive XYB splat), with a standard `erf` rational approximation (err ≈1.5e-7); (5) `decode_splines_with` / `decode_splines` — the §C.4.6 codestream parse (Listing C.3: num_splines, quant_adjust, delta-coded start coords, per-spline control points + 4×32 DCT coefficients) over the §D.3 six-distribution ANS stream (`EntropyStream` + `HybridUintState`), factored over an abstract `ReadHybridVarLenUint(ctx)` source for full unit-testability. 25 module unit tests + 3 end-to-end integration tests (`tests/r382_splines.rs`). **Errata note (suspected FDIS typo):** Listing K.1's `ContinuousIDCT` arc parameter `31 × arclength_from_start / arclength` is dimensionally inconsistent — `arclength_from_start ∈ [0,1]` already, so the extra `/ arclength` collapses the DCT32 parameter to ≪1, reducing every channel to its DC coefficient and defeating the 32 encoded coefficients; the internally-consistent reading `t = 31 × arclength_from_start` (normalized arc → DCT32 domain [0,31]) is used. Not yet wired into the registered decode path (needs an f32-XYB plane hand-off at the §C.4 LfGlobal splines section + a spline conformance fixture); the `lf_global.rs` splines rejection remains as the integration hook.
- round-382 (parent-dispatch r382) against ISO/IEC FDIS 18181-1:2021 — multi-frame codestream iteration: `decode_all_frames` / `decode_all_frames_from_codestream` walk the §C.1 frame array (shared prelude + byte-aligned FrameHeader/TOC/section groups, terminated by `is_last`); 2024-edition `RestorationFilter` (Table J.1) decode unblocking the animation-3frame first frame.
- round-375 (parent-dispatch r375) against ISO/IEC FDIS 18181-1:2021 — **drawn-image-feature gate on the registered Modular decode path (§5.2 / Table C.5).** A frame whose `FrameHeader.flags` carries kNoise (`0x01`, §K.4), kPatches (`0x02`, §K.2), or kSplines (`0x10`, §K.3) requires those features to be *drawn* after the restoration filters and before the colour transform (§5.2 decode order: IT → RF → features → colour transform). This crate does not yet render any of them, so emitting pixels would silently drop a visible part of the image — the exact "silent misparse" the crate forbids. New `reject_undrawn_image_features(flags)` helper returns a precise `Error::Unsupported` naming the requested feature(s) in §5.2 draw order (patches → splines → noise) and the raw `flags` value; it is wired into `decode_codestream` for the Modular branch. kUseLfFrame (`0x20`) and kSkipAdaptiveLFSmoothing (`0x80`) carry no separate draw step and are deliberately **not** gated. Three new unit tests cover the no-flag pass-through (incl. the two ungated bits), per-feature rejection, and the combined-flag draw-order listing. None of the committed fixtures set these bits, so every existing pixel-exact decode is unaffected.
- round-375 (parent-dispatch r375) against ISO/IEC FDIS 18181-1:2021 — **§J restoration filters wired into the registered Modular XYB decode path.** The integer→float dequant rescale (Listing L.2.2 preamble, `modular_xyb_rescale`) now produces three explicit XYB float planes that the §J.2 Gabor-like transform (`gaborish::apply_xyb_planes_in_place`, applied when `restoration_filter.gab`) and the §J.3 edge-preserving filter (`epf::apply_epf_iterations` with the §J.3.3 Modular constant sigma `epf_sigma_for_modular`, applied when `epf_iters > 0`) consume **in-place**, before the §L.2.2 inverse XYB colour transform — matching the §5.2 decode order (IT → RF → features → colour transform). `build_rgb_planes_from_xyb` is restructured into three stages (rescale → §J filters → §L.2.2 per-sample) and now takes the frame's `RestorationFilter`. With both flags clear the path is byte-for-byte identical to the pre-filter result (regression-pinned on a non-flat gradient). Two new tests: `xyb_restoration_filters_preserve_flat_field` (the §J.2 unit-sum kernel + §J.3 zero-distance weights both preserve a constant field, so a flat XYB image decodes identically filters-on vs filters-off and yields a spatially-constant RGB plane) and `xyb_filters_off_matches_unfiltered_gradient` (filters-off equals the old single-loop `modular_xyb_to_linear_rgb`). `ImageMetadataFdis::defaults()` promoted to `pub` as a baseline-metadata accessor for tests/tooling. The pure-lossless (non-XYB) pass-through and YCbCr modular paths are untouched, so the bit-exact small-fixture decodes are unaffected.
- round-372 (parent-dispatch r372) against ISO/IEC FDIS 18181-1:2021 — **VarDCT `vardct-256x256-d1` LF-magnitude divergence pinned as an exact *measurement* + HF-isolation localisation.** Rounds 362/367 *inferred* the d1 reconstruction's internal XYB Y plane was "≈ 4.0× too large" from a frame-mean comparison and localised the residual divergence to the LfQuant modular sub-bitstream decode. Round 372 converts that to a measurement: new `round372_vardct_lf_magnitude_ratio` (2 tests) decodes the *real* LfGroup of the committed fixture through the public LF primitives (`LfGroup::read` → `dequant_lf` with the Listing C.1 / F.1 multipliers), and independently inverts the `djxl` reference PNG (the validator's **opaque output** — its source never consulted) through the spec **forward** XYB transform (the default `OpsinInverseMatrix` inverse). The ratio of our dequantised LF **Y-mean** to the reference's forward-XYB Y-mean is **exactly 4.0** (measured: `global_scale = 5111`, `quant_lf = 17`, `extra_precision = 1`, `m_y_lf_unscaled = 512` → `m_y_dc = 0.005893`; decoded `qY` mean ≈ 622 → dequant Y mean ≈ 1.832 vs reference 0.458). The second test pins the Y plane is **shape-correct** — its `/4`-scaled values form a smooth luma-DC field (relative horizontal first-difference < 0.10 of the mean), which rules out a structural mis-decode and isolates the divergence to a scalar 4× on the modular-decoded LF quantities. A controlled HF-isolation experiment this round (env-gated, reverted; not committed) further showed that even with every HF AC coefficient zeroed and Y scaled by the measured 4×, the reconstruction still rails ~74 %: with HF zeroed the per-plane XYB means become Y = 0.458 (**exact** vs reference 0.458), X-mean ≈ 0.009 but with a ±0.5 swing where the reference X ≈ 0, and B ≈ 0.23 (reference 0.47, **≈ 2× undershoot**). So the residual railing is driven by the **X chroma DC plane swing** + the **B plane undershoot**, both the same modular-magnitude family as Y — not an IDCT / §C.5.4 placement / §6.2 crop / §L.2.2 XYB→RGB / chroma-from-luma artefact (`x_from_y`/`kX` are all-zero for this fixture, so the existing spatial HF chroma-from-luma is a no-op on X). **Docs gap (unchanged, now sharper):** pinning the exact per-token divergence inside the LfQuant modular decode requires a per-sample LF reference trace for `vardct-256x256-d1` — decoded `qX/qY/qB` against bit positions, all three channels (the X/B family confirms it is not Y-specific); the staged `trace.txt` carries only section-level bit checkpoints. No `src/` behaviour change this round — deliverable is the committed measurement test that replaces the round-362/367 inference + the X/B-plane sharpening of the localisation.
- round-367 (parent-dispatch r367) against ISO/IEC FDIS 18181-1:2021 — **corrected `vardct-256x256-d1` magnitude-bug localisation + DC-preservation invariant.** Round 362 localised the d1 reconstruction divergence (output rails ~99.8 % of samples; internal XYB Y plane ≈ 4.0× too large) to the coefficient-magnitude path and recorded, as supporting evidence, that the LF "DC passes the spec IDCT with **unit gain** (Annex I.2.1)" — reasoning that implicitly assumed DCT8×8 varblocks. Round 367 inspected the fixture's actual §C.5.4 `DctSelect` grid and found **every one of the 16 varblocks is DCT64×64** (Table C.16 numerical value 18 — 8×8 LF-block units tiling the full 32×32 LF grid), NOT DCT8×8. For DCT64×64 the LF→spatial path is the *non-trivial* §I.2.5 Listing I.16 chain (forward `DCT_2D` of the 8×8 LF samples × `ScaleF(8,64,·)` → §I.2.4 LLF prefix merge → §I.2.3.2 IDCT64×64), so the round-362 "unit-gain" note had to be re-justified for the real transform. New `round367_lf_to_llf_dc_preservation` integration test (2 tests) pins, as a permanent invariant, that this longer chain **does preserve DC magnitude exactly**: a flat LF block of value `V` reconstructs to a flat spatial block of `V` for DCT8×8 / 16×16 / 32×32 / 64×64 / 64×32 / 32×64 / 128×128 / 256×256, with an explicit `V = 1.83` (the measured d1 Y-plane LF mean) DCT64×64 case. Combined with round 362's confirmation that the Listing F.1 dequant, the Table C.12 Quantizer parse, and the Table C.11 `m_*_lf_unscaled` are spec-correct, this **rules out** the §I.2.5 LLF scaling, the §I.2.3.2 IDCT, the §C.5.4 placement, the §6.2 crop and the §L.2.2 XYB→RGB transform — leaving the **LfQuant modular sub-bitstream decode** (the decoded `qX/qY/qB` integers themselves) as the sole remaining suspect, consistent with the round-17 bisect's record that the LF per-sample loop over-consumes bitstream (`round17_d1_bit_trace` now shows 11592 vs the cjxl 11728-bit DC-group budget). Empirically (round-367 diag, since reverted): the d1 Y-channel LF quant samples have mean ≈ 622 / abs-max 826 (a smooth real-photo DC gradient, e.g. first row `[424, 476, 502, 503, …]`), dequantising to mean ≈ 1.83 against the spec-correct `m_y_dc ≈ 0.002946`; the reference inverts to ≈ 0.46, so the `qY` integers themselves are ≈ 4× too large. **Docs gap:** pinning the exact per-token divergence inside the LfQuant modular decode requires a per-sample LF reference trace for `vardct-256x256-d1` (decoded `qX/qY/qB` against bit positions); the staged `trace.txt` only carries section-level bit checkpoints. No `src/` behaviour change this round — deliverable is the corrected localisation + the DC-preservation invariant test.
- round-362 (parent-dispatch r362) against ISO/IEC FDIS 18181-1:2021 — **VarDCT reference-divergence harness + magnitude-bug localisation.** Round 355 left the integrated single-LfGroup VarDCT decode running the whole §C.8.3 → §L.2.2 chain end-to-end but withheld the public pixels because the per-block coefficient scaling was "not yet validated bit-exact against a reference decode" — without committing any reference to validate against. Round 362 commits that missing measurement: `tests/fixtures/vardct_256x256_d1_expected.png` (the opaque output of the `djxl` black-box validator on the existing `vardct_256x256_d1.jxl` fixture — its *source* never consulted) and `round362_vardct_d1_reference_divergence`, which decodes our integrated reconstruction (`decode_vardct_frame_from_codestream`) and pins the divergence at the RGB output level: the reference is an ordinary mid-tone photo (per-channel frame-means R≈127/G≈129/B≈139, <2 % railed) while our output **rails ~99.8 % of samples to 0/255** (MAD ~105–129/255) because the internal XYB magnitude is several times too large and clips through the non-linear Listing L.1 XYB→RGB step. The test is a forward ratchet — when the magnitude fix lands the saturation collapses and the assertion demands tightening toward a true pixel-accuracy gate. **Diagnosis** (traced this round against the reference inverted through the default `OpsinInverseMatrix`, no external source): the divergence is localised to the **coefficient-magnitude path**, NOT the IDCT / §C.5.4 placement / §6.2 crop / §L.2.2 XYB→RGB — each verified spec-conformant by inspection. The Y luma plane is ≈ 4.0× too large in the XYB domain (frame-mean Y ≈ 1.83 vs reference ≈ 0.46); Y carries no chroma-from-luma term (Annex G: `Y = dY`) and its DC passes the spec IDCT with unit gain (Annex I.2.1 `in[k] = out[0] + …`), so this is a clean LF-coefficient magnitude error upstream of the IDCT. The Listing F.1 dequant, the Table C.12 Quantizer parse (`global_scale`/`quant_lf`), and the Table C.11 `m_*_lf_unscaled` were each confirmed spec-conformant, leaving the LfQuant modular sub-bitstream decode as the prime suspect (a power-of-two factor is consistent with the clean 4×, and `lf_group.rs` already records an 11995-vs-11728-bit consumption discrepancy on the LfCoefficients section). The X chroma plane's oversized swing (reference X ≈ 0, ours ±2.6) is the same magnitude family on the X HF coefficients — for this fixture `x_from_y` is all-zero and `base_correlation_x == 0`, so the Annex G `kX` is exactly 0 and the swing is not a CfL artefact. Separately, the round confirmed (against the normative Annex G pipeline diagram: LF→DQ→CfL and HF→DQ→CfL→IT) that CfL is a **coefficient-domain** step applied before the IDCT with distinct LF (`x_factor_lf`) and HF (`XFromY`) factors, whereas the current `apply_chroma_from_luma` runs once on the post-IDCT spatial residual; this is latent for `vardct-256x256-d1` (`kX == 0`, default LF factors) but must be reworked before a multi-correlation fixture decodes correctly. No `src/` behaviour change this round — the deliverable is the committed validator-backed measurement + the localised next-step target. Restoration filters (Gaborish §J.2, EPF §J.3) and the non-empty-`lf_thresholds` `qdc_at` lookup remain pending.
- round-355 (parent-dispatch r355) against ISO/IEC FDIS 18181-1:2021 — **integrated single-LfGroup VarDCT decode reaches pixels.** Rounds 343/346/349 built every primitive of the per-LfGroup HF reconstruction (`reconstruct_lf_group_from_histogram`, `HfGlobalSection`, the §C.8.3 `PerPassHfHeaders`) but `decode_vardct_round13` still bailed `Unsupported` right after the §C.7 parse + Listing F.1/F.2 LF dequant, with the "remaining: §C.8.3 per-pass header reads + `qdc_at` LF lookup + `BlockContextResolver` history" deferral. Round 355 wires that remaining chain together in the integrated path (renamed `decode_vardct_frame`): it reads the §C.8.3 per-pass `hfp` header (`PerPassHfHeaders::read`) at the head of the PassGroup payload (continuing on the same bit cursor past HfGlobal in the single-TOC layout, or on the PassGroup slot reader in the multi-TOC layout), binds the §C.7.2 histograms to it (`HfGlobalSection::decode_context`), builds the `PerPassNonZerosGrids` (sized to the §C.5.4 DctSelect block grid) + the `BlockContextResolver` (over the LfGlobal §I.2.2 `HfBlockContext`) + the F.3 `DequantContext` (default dequant-matrix set + `OpsinInverseMatrix` + `QmScaleFactors::for_frame`), then drives `reconstruct_lf_group_from_histogram` → three XYB residual planes (HF entropy decode → cross-pass accumulate → F.3 dequant → §I.2.4 LLF merge → §I.2.3.2 IDCT → Annex G CfL), §6.2-crops them to the logical frame extent, and converts §L.2.2 inverse-XYB → 8-bit RGB. The integrated `qdc_at` supplies a zero quantised-LF DC triple, exact for any `HfBlockContext` with empty `lf_thresholds` (the §C.13 `block_context` derivation consumes `qdc` *only* through that ladder) — including the `vardct-256x256-d1` fixture's custom `nb_block_ctx=3` bundle; a bundle with non-empty `lf_thresholds` is rejected precisely (the per-varblock LF-DC lookup is the next wiring step). **Pixel-validation gate:** the whole §C.8.3 → §L.2.2 chain now *executes* on a real codestream (producing a shaped 256×256×3 RGB frame, which it never did before), but the per-block HF coefficient scaling is not yet validated bit-exact against a reference decode, so the *public* `decode_one_frame` path withholds the reconstructed pixels — it returns a precise "runs end-to-end but pixels not yet validated" `Error::Unsupported` rather than risk a silent misparse. The new `decode_vardct_frame_from_codestream` test/tool entry returns the reconstruction's pixels. New `round355_vardct_integrated_pipeline` integration tests (public-path end-to-end sentinel + integrated-frame shape: 3 planes, 256×256, stride 256); `round349_hf_global_section_parse` rewritten to the round-355 sentinel + a reconstruction-feeds-pixels assertion. Restoration filters (Gaborish §J.2, EPF §J.3) and the non-empty-`lf_thresholds` `qdc_at` lookup remain the documented next steps.

- round-355 follow-up — **LF channel-order reindex** in the integrated VarDCT path. The LfCoefficients modular sub-bitstream stores the three LF channels in JXL's native XYB *modular* order `(Y, X, B)` (the same "first three channels are Y', X', B'" convention §L.2.2 documents for kModular, per `xyb::modular_xyb_rescale`), whereas `dequant_lf` / `LfDequantOutput` are contractually `[X, Y, B]` (Listing F.1 applies `m_x_dc` to channel 0). `decode_vardct_frame` now maps modular index 1 → X-slot 0 and index 0 → Y-slot 1 (B unchanged), reindexing the quant samples + per-channel widths/heights. The X↔Y swap was latent because no integrated VarDCT path reached the §L.2.2 XYB→RGB step before this round; without the fix the large-magnitude luma plane was dequantised with the X multiplier and fed as chroma, collapsing the whole frame to a single constant colour (R=255,G=0,B=0). After the fix `vardct-256x256-d1` reconstructs to real photo content (82/188/171 distinct values across the R/G/B planes, full 0..255 range). New `round355` non-degeneracy test pins this (>16 distinct values + >64 range per plane). Exact pixels are still not asserted (per-block HF scaling unvalidated), so the public path still withholds them.

- round-349 (parent-dispatch r349) against ISO/IEC FDIS 18181-1:2021 — **§C.7 HfGlobal-section assembly** + integrated-path wiring. The HfGlobal TOC slot of a VarDCT frame (Table C.17 / §C.6) is three contiguous pieces on the same bit cursor with no byte alignment between them: §I.2.4 dequant matrices + §I.2.6 `num_hf_presets` (`HfGlobal::read`) → §C.7.1 `num_hf_presets` `HfPass` coefficient-order bundles (`read_hf_pass_sequence`) → §C.7.2 `495 × num_hf_presets × nb_block_ctx` HF-coefficient histograms (`HfCoefficientHistograms`) + the §C.3.2 ANS-state init (`u(32)`, no-op for prefix). Each primitive existed since rounds 90/133/247 but nothing chained them: `HfGlobal::read` stopped after piece 1 and `decode_vardct_round13` bailed `Unsupported` before pieces 2+3. New `hf_global_section::HfGlobalSection::read` performs all three reads in spec order (threading `nb_block_ctx` from the LfGlobal `HfBlockContext`, §I.2.2), producing a ready-to-decode `HfCoefficientHistograms` (post-`read_ans_state_init`) + the per-preset coefficient orders. `HfGlobalSection::decode_context(&PerPassHfHeaders)` binds those histograms to the per-frame §C.8.3 per-pass `hfp` / `histogram_offset` sequence to produce the `HfHistogramDecodeContext` that `reconstruct_lf_group_from_histogram` walks against — the README-named "construct the HfHistogramDecodeContext (its ANS-state init for ANS-coded histograms)" bridge — cross-validating every `hfp < num_hf_presets`. The integrated VarDCT decode path now parses through the full §C.7 section: `vardct_256x256_d1.jxl` advances past the HfPass + histogram reads to the new post-§C.7 `Unsupported` boundary (remaining: §C.8.3 per-pass header reads + `qdc_at` LF lookup + `BlockContextResolver` history feeding the reconstruction). 5 new `hf_global_section` lib unit tests (end-to-end chain on a 495-dist prefix histogram, cursor-position identity vs piecewise re-read, `nb_block_ctx==0` guard, `decode_context` bind + out-of-range-`hfp` rejection) + 1 new `round349_hf_global_section_parse` integration test pinning the on-real-bytes §C.7 advance.

- round-346 (parent-dispatch r346) against ISO/IEC FDIS 18181-1:2021 — **histogram-backed** multi-pass per-LfGroup VarDCT decode + reconstruction, closing the README-noted "§C.7.2 entropy-histogram materialisation that backs those closures" wiring step. Two new drivers: (1) `HfHistogramDecodeContext::decode_lf_group_multi_pass_three_channels` — the histogram-source sibling of the closure-based `multi_pass_decode::decode_multi_pass_three_channels_with_resolver`. It runs the full §C.8.3 outer-pass loop over the round-260 three-channel varblock walk, threading the per-pass per-channel `PredictedNonZeros` read (Listing C.13, before each varblock) + `NonZeros(x, y)` writeback (the `(raw + num_blocks - 1) Idiv num_blocks` line right after Listing C.14, after each varblock) through `PerPassNonZerosGrids`, and **owns the §C.7.2 entropy-stream routing itself** via the round-252 per-pass `histogram_offset` array — the only entropy input the caller still supplies is the storage-only `qdc_at(p, &vb)` quantised-LF lookup, no `read_non_zeros` / `decode_symbol` closures. (2) `vardct_reconstruct::reconstruct_lf_group_from_histogram` — fuses that decode with the round-340 cross-pass reconstruction (accumulation → F.3 dequant → §I.2.4 LLF merge → §I.2.3.2 IDCT → §C.5.4 placement → Annex G CfL) in one call, the histogram-source sibling of round-343's closure-based `reconstruct_lf_group_from_entropy`. Pass-count cross-validation is layered: `reconstruct_lf_group_from_histogram` rejects `nz.num_passes() != passes.num_passes` up front, and the inner driver independently rejects `nz.num_passes() != ctx.num_passes()` (the histogram-offset table bound) before consuming any stream bytes. Both new drivers delegate to already-tested primitives so the histogram path and the closure path cannot diverge. New `round346_lf_group_multi_pass_histogram` integration test (8 tests) pins: single-pass + two-pass raster/short-circuit + pass-count rejection, `qdc_at` observing the (pass, raster) order, **bit-for-bit identity** of the histogram-backed driver against the closure path wired to an identical histogram context over the same §C.7.2 stream (`coeffs` + `coeffs_read` + `raw` per channel + equal bits consumed), end-to-end 2×2 DCT8×8 flat reconstruction, and `to_bits()`-exact match of the fused one-call histogram path against the explicit decode-then-reconstruct two-call path on a two-pass non-square DCT8×16 frame. 2 new lib unit tests in `multi_pass_hf_histogram_decoder`. 76 test binaries green workspace-wide
- round-343 (parent-dispatch r343) against ISO/IEC FDIS 18181-1:2021 — fused **live-entropy** per-LfGroup VarDCT reconstruction: `vardct_reconstruct::reconstruct_lf_group_from_entropy` runs the §C.8.3 multi-pass entropy decode (`multi_pass_decode::decode_multi_pass_three_channels_with_resolver`, the per-pass / per-varblock / per-channel walk) AND the round-340 cross-pass reconstruction in a single call per LfGroup, closing the README-noted "feed it the live per-pass `DecodedHfBlock` stack from the §C.7.2 entropy stream rather than a caller-supplied one" wiring step. The entropy side is the exact `qdc_at(p, &vb)` / `read_non_zeros(p, c, predicted)` / `decode_symbol(p, c, coeff_ctx)` closure triple the decode driver already takes (so the §C.7.2 histogram array stays a caller concern); the reconstruction inputs (`grid` / `lf` / `dq` / CfL) match `reconstruct_lf_group_cross_pass` verbatim. A `PerPassNonZerosGrids` pass count disagreeing with `Passes.num_passes` is rejected up front, before any entropy work. The fused driver delegates both halves to the already-tested primitives so the two paths cannot diverge. New tests pin: all-zero-entropy single-pass DCT8×8 flat reconstruction, **bit-for-bit identity** (`to_bits()` per sample) of the fused one-call path against the explicit decode-then-reconstruct two-call path, and the pass-count-mismatch rejection. New `round343_from_entropy_reconstruct` integration test drives a 2×2 DCT8×8 grid + a two-pass non-square DCT8×16 frame end to end through the live walk (fused == explicit, bit-exact) and asserts an entropy-side closure error propagates verbatim out of the fused call. 856 lib tests green (3 new) + 3 new integration tests
- round-336 (parent-dispatch r336) against ISO/IEC FDIS 18181-1:2021 — §J.3.3 VarDCT **per-block-sigma** EPF driver: `epf::apply_epf_iterations_per_block_sigma` generalises round-332's constant-sigma `apply_epf_iterations` to the kVarDCT case, where §J.3.3 sets `sigma` from "the values in HfMul and Sharpness (C.5.4) at the coordinates of the 8 × 8 rectangle containing the reference pixel" via Listing J.3. New `epf::SigmaGrid` packs the per-8×8-block Listing J.3 sigma values (`blocks_w × blocks_h`, row-major; `at_pixel(x, y)` maps to block `(x/8, y/8)` with a defensive last-block clamp; constructor rejects wrong length / non-finite / `<= 0` entries since Listing J.3 clamps `sigma >= 1e-4`). New `epf::apply_step_per_block_sigma` is the per-pixel-sigma kernel applier: it looks up each reference pixel's block sigma and either (a) **skips** the pixel — output == input — when the block sigma is `< epf::EPF_SKIP_SIGMA` (0.3; Listing J.3 tail "If sigma < 0.3 for a given varblock, the decoder skips all steps on the pixels of that block"), or (b) filters with `inv_sigma` from that block's sigma. §J.3.1 pass dispatch / scalar sourcing / scratch ping-pong are identical to the constant-sigma driver. New tests pin: SigmaGrid length + non-positive-entry rejection, `at_pixel` block mapping + trailing-block clamp, a **uniform grid reducing bit-exactly to the constant-sigma `apply_epf_iterations`** for iters 1..=3, all-sub-0.3 grid leaving the planes untouched (full skip), a mixed grid passing low-sigma blocks through while filtering the rest, epf_iters==0 no-op, epf_iters>3 rejection, and constant-plane fixed-point. 52 epf tests green (8 new); 73 test binaries green workspace-wide

- round-332 (parent-dispatch r332) against ISO/IEC FDIS 18181-1:2021 — §J.3.1 three-step EPF iteration driver: `epf::apply_epf_iterations` composes the up-to-three §J.3 passes (round-144's `apply_step_13tap` for Step 0, `apply_step_5tap` for Steps 1/2) sequentially with the output of each step feeding the next (§J.3.4 "The output of each step of the filter is used as an input for the following step"), landing the per-frame EPF wiring the round-144 module comment deferred for the **constant-sigma (Modular) case** (§J.3.3 sets `sigma = rf.epf_sigma_for_modular` for every pixel, so the per-varblock Listing J.3 sigma table + the `sigma < 0.3` skip do not apply). Pass dispatch follows §J.3.1: `epf_iters` 0→no-op, 1→Step 1, 2→Steps 1+2, 3→Steps 0+1+2; `epf_iters > 3` rejected as a malformed `u(2)` Table C.9 field. Per-pass scalars sourced per the module's documented Listing J.2 readings — Step 0 `step_multiplier = epf_pass0_sigma_scale` / `zeroflush = epf_pass1_zeroflush` (compressed step 0), Step 1 `step_multiplier = 1.0` / same zeroflush, Step 2 `step_multiplier = epf_pass2_sigma_scale` / `zeroflush = epf_pass2_zeroflush` (compressed step 1); `epf_border_sad_mul` + `epf_channel_scale` thread through every pass. Filters the three XYB planes in place via a scratch-triple ping-pong (each §J.3.4 pass is out-of-place; odd pass count copies the final scratch back). New tests pin: epf_iters==0 identity, constant-plane fixed-point for iters 1..=3, epf_iters>3 + length-mismatch rejection, zero-area no-op, and exact equivalence of the 1-pass / 2-pass driver output against hand-chained `apply_step_5tap` calls (pins ordering + buffer handoff). 821 lib tests green
- round-328 (parent-dispatch r328) against ISO/IEC FDIS 18181-1:2021 — §6.2 right/bottom crop of the padded VarDCT reconstruction: `residual_plane::ResidualPlane::crop_to` + `ChannelResidualPlanes::crop_to`. Rounds 306..322 produced the per-LfGroup XYB residual planes on the **padded block grid** (`width_blocks·8 × height_blocks·8`, `width_blocks = ceil(lf_w / 8)` per §C.5.4), and every reconstruct driver's doc comment ended with "the caller crops to `lf_w × lf_h`" — but no crop primitive existed. §6.2 (Group splitting) is the normative source: "The decoder ensures the decoded image has the dimensions specified in SizeHeader by cropping at the right and bottom as necessary." `crop_to(target_width, target_height)` keeps the top-left rectangle and discards the right/bottom padding (no resampling / edge handling), shrink-only (rejects a target that grows or is zero), with a copy-free fast path when the logical extent is already an exact multiple of 8. `ChannelResidualPlanes::crop_to` applies the same target to all three XYB planes
- round-322 (parent-dispatch r322) against ISO/IEC FDIS 18181-1:2021 — LF-aware per-LfGroup VarDCT three-channel residual-plane reconstruction: `residual_plane::assemble_three_channel_planes_with_lf` + `reconstruct_three_channel_planes_with_lf` wire the round-316 LLF-aware per-block decode into the round-306/309 spatial placement + Annex G chroma-from-luma stack. For each varblock per channel the driver extracts that channel's `cy × cx` LLF block from the LfGroup's dequantised `LfDequantOutput` (via `vardct::compose_lf_to_llf_block` at the varblock's block-grid origin) and threads it into the caller's `decode_with_llf(channel, vb, &llf)` closure (`block_dequant::decode_block_to_residual_with_llf`), so the assembled XYB planes now carry the full LF + HF spatial residual. Mismatched LF channel dims (the subsampled case, which must drive `compose_lf_to_llf_block` per channel) are rejected up front before any decode work
- round-316 (parent-dispatch r316) against ISO/IEC FDIS 18181-1:2021 — per-block VarDCT LLF-coefficient placement: `block_dequant::merge_llf_into_block` folds the LF-derived `cy × cx` LLF (DC) block into the §I.2.4 natural-order low-frequency prefix (top-left cells `(x < cx, y < cy)` of the wide `bwidth × bheight` dequant grid) and `block_dequant::decode_block_to_residual_with_llf` runs the LF-aware per-block decode walk (F.3 dequant → §I.2.4 LLF merge → §I.2.3.2 inverse DCT), the LF-aware counterpart of the round-286 HF-only `decode_block_to_residual`

## [0.0.11](https://github.com/OxideAV/oxideav-jpegxl/compare/v0.0.10...v0.0.11) - 2026-06-15

### Other

- round-309 (parent-dispatch r309) against ISO/IEC FDIS 18181-1:2021 — per-LfGroup VarDCT three-channel residual-plane assembly + Annex G chroma-from-luma
- round-306 (parent-dispatch r306) against ISO/IEC FDIS 18181-1:2021 — per-LfGroup VarDCT residual-plane assembly (§C.5.4 placement + §C.8.3 + Table I.4/§I.2.3 pixel-dims)
- cover non-DCT transforms (Hornuss/DCT2x2/DCT4x4/DCT4x8/DCT8x4/AFV) — round 300
- round-293 (parent-dispatch r293) against ISO/IEC FDIS 18181-1:2021 — extend the per-block VarDCT decode walk to every plain separable-DCT transform (rectangular + DCT64..256 family), lifting the round-286 square-only orientation deferral
- Round 286 — per-block VarDCT decode walk to spatial samples (square DCTs)
- round-281 (parent-dispatch r281) against ISO/IEC FDIS 18181-1:2021 — two §C.8.3 decode-walk prose-conformance fixes: per-varblock channel decode order is Y, X, then B (rounds 221..264 advanced the entropy stream X-first; Listing C.13's (c < 2 ? c ^ 1 : 2) mapping independently corroborates Y-first) + NonZeros(x, y) writeback covers every block of the varblock footprint per the 'for each block in the current varblock' prose (rounds 177..264 wrote only the top-left cell, corrupting PredictedNonZeros reads against continuation cells of multi-cell transforms)
- round-278 (parent-dispatch r278) against ISO/IEC FDIS 18181-1:2021 — FIX the rounds-31..272 noise-64x64-lossless WP pixel divergence: Listing E.2 error2weight Idiv-first operand order + true_errNW column-0 N-fallback, both pinned by the staged wp-trace-sample-194.md; noise-64x64-lossless now byte-exact on all three planes and synth_320 pixel-exact (102400/102400)
- name + pin the WP sub_err reading choice (Annex E.1)
- round-264 (parent-dispatch r264) against ISO/IEC FDIS 18181-1:2021 — HfHistogramDecodeContext::decode_lf_group_three_channels_for_pass bundled per-LfGroup raster-walk three-channel decode driver for one pass
- round-260 (parent-dispatch r260) against ISO/IEC FDIS 18181-1:2021 — HfHistogramDecodeContext::decode_three_channel_varblock_for_pass bundled three-channel per-varblock walk composing the round-255 single-channel decode method three times against the round-214 BlockContextResolver per-channel block_ctx derivation
- round-255 (parent-dispatch r255) against ISO/IEC FDIS 18181-1:2021 — HfHistogramDecodeContext::decode_block_for_pass_transform bundled per-varblock decode method composing the round-90 Listing C.14 state machine with the round-252 per-pass histogram routing
- round-252 (parent-dispatch r252) against ISO/IEC FDIS 18181-1:2021 — multi_pass_hf_histogram_decoder::HfHistogramDecodeContext typed bridge wiring the §C.7.2 entropy stream to the §C.8.3 per-pass histogram_offset routing
- drop release-plz.toml — use release-plz defaults across the workspace
- round-247 (parent-dispatch r247) against ISO/IEC FDIS 18181-1:2021 — §C.7.2 HfCoefficientHistograms wrapper performing the actual EntropyStream::read of the 495 × num_hf_presets × nb_block_ctx clustered-distributions block
- round-238 (parent-dispatch r238) against ISO/IEC FDIS 18181-1:2021 — hf_coeff_histogram_size typed sizing primitive for §C.7.2 + §C.8.3 routing offset
- round-232 (parent-dispatch r232) against ISO/IEC FDIS 18181-1:2021 — per-LfGroup multi-pass HF-header + per-pass histogram_offset routing driver (§C.8.3 first paragraph)
- round-228 (parent-dispatch r228) against ISO/IEC FDIS 18181-1:2021 — per-LfGroup multi-pass three-channel varblock decode driver (§C.8.3 + Table C.6 Passes outer pass loop)
- round-221 (parent-dispatch r221) against ISO/IEC FDIS 18181-1:2021 — three-channel per-LfGroup varblock decode driver (§C.8.3 outer-varblock × inner-X/Y/B sweep)
- round-214 (parent-dispatch r214) against ISO/IEC FDIS 18181-1:2021 — per-LfGroup BlockContext() resolver (§C.8.3 Listing C.13 + §I.2.2 HfBlockContext bundle)
- round-208 (parent-dispatch r208) against ISO/IEC FDIS 18181-1:2021 — per-LfGroup varblock-walk driver (§C.5.4 + §C.8.3)
- round-202 (parent-dispatch r202) against ISO/IEC FDIS 18181-1:2021 — full-row WP state-evolution chain validation across noise-64x64-lossless samples 192..=200
- Hat-2 scrub: replace 'libjxl' decorative-attribution lines with neutral terms
- r195 fix — add serial_test for r195 WP trace tests

### Added

- Round 309 — per-LfGroup VarDCT **three-channel spatial-reconstruction
  layer** (`src/residual_plane.rs`), lifting the round-306 single-channel
  `assemble_channel_plane` to the X / Y / B level and applying Annex G
  chroma-from-luma. New public API: `ChannelResidualPlanes` (the three XYB
  residual planes of one LfGroup, all on the shared padded block grid,
  channel order 0 = X / 1 = Y / 2 = B per Listing C.13, with `x()` / `y()`
  / `b()` / `dims()` accessors); `assemble_three_channel_planes(grid,
  residual_at)` (walks the shared `dct_select::DctSelectGrid` once per
  channel via `assemble_channel_plane`, invoking the caller's
  `residual_at(channel, &vb)` decode closure — in VarDCT mode all three
  channels share one DctSelect grid per §C.5.4, and Annex G CfL "is skipped
  if any channel is subsampled," so the three planes are geometrically
  identical); `apply_chroma_from_luma(planes, x_from_y, b_from_y, cfl)`
  (applies Annex G Listing G.1 in place via the round-138
  `chroma_from_luma::apply_hf_plane_inplace`: `X = dX + kX·Y`,
  `B = dB + kB·Y`, with `(kX, kB)` looked up per the 64×64 tile containing
  the sample; after the call X-plane holds final `X`, B-plane final `B`, Y
  unchanged); and the one-call driver `reconstruct_three_channel_planes(
  grid, x_from_y, b_from_y, cfl, residual_at)` (= assemble + CfL). 9 unit +
  5 integration (`round309_three_channel_residual_plane`, composing the
  real F.3-dequant + I.2.3-IDCT walk across all three channels then the
  real Annex G CfL end-to-end) tests. Lib tests 788 → 797 (+9).
  Pure-control-flow composition primitive — no bit reads, no spec
  re-derivation, no histogram materialisation. Gaborish (Annex J.2) + EPF
  (Annex J.3) run on the returned planes and remain caller-side concerns.
  Source of truth: ISO/IEC FDIS 18181-1:2021 §C.5.4 (DctSelect placement) +
  Annex G (chroma-from-luma, Listing G.1) + §F.3 / §I.2.3 (dequant + IDCT).

- Round 306 — per-LfGroup VarDCT **residual-plane assembly**
  (`src/residual_plane.rs`), the spatial-placement layer directly above
  the round-286/293/300 `block_dequant` per-block decode walk. Walks a
  `dct_select::DctSelectGrid` via `varblock_walk::VarblockWalk` and
  writes each varblock's `R × C` row-major residual block (the
  `block_dequant::decode_block_to_residual` output) into a single-channel
  spatial plane at the varblock's pixel origin `(bx · 8, by · 8)`. New
  public API: `ResidualPlane` (row-major `f32` plane sized to the padded
  block grid `width_blocks·8 × height_blocks·8`, `for_grid` / `get`);
  `block_pixel_dims(t)` (the `(R, C)` pixel shape from
  `idct::dct_pixel_dims` ∪ `non_dct_pixel_dims`, covering every
  `TransformType`); `place_block(plane, vb, block)` (verbatim copy with
  length-mismatch + footprint-spill rejection); and
  `assemble_channel_plane(grid, residual_at)` (raster-order grid walk
  invoking the caller's per-varblock decode closure once per top-left
  cell, continuation cells skipped, residual-`Empty` cell rejected). The
  plane is the padded block grid (no per-edge clamping; caller crops to
  `lf_w × lf_h`). The geometry invariant `C == block_dims().0 · 8` /
  `R == block_dims().1 · 8` is pinned for every transform. The IDCT
  output already carries the LLF/DC contribution (§I.2.5) so no separate
  DC add at placement; chroma-from-luma / Gaborish / EPF run on the
  assembled plane and remain caller-side concerns. 14 unit + 5
  integration (`round306_residual_plane`, composing the real F.3-dequant
  + I.2.3-IDCT walk end-to-end) tests. Lib tests 774 → 788 (+14).
  Pure-control-flow geometry primitive — no bit reads, no spec
  re-derivation, no histogram materialisation. Source of truth:
  ISO/IEC FDIS 18181-1:2021 §C.5.4 (DctSelect placement) + §C.8.3 +
  Table I.4 / §I.2.3 (pixel-dims).

- Round 300 — extend the per-block VarDCT decode walk
  (`src/block_dequant.rs`) to the **non-DCT transforms**: Hornuss,
  DCT2×2, DCT4×4, DCT4×8, DCT8×4, and AFV0..AFV3 — i.e. exactly the set
  for which `idct::non_dct_pixel_dims` returns `Some` (all `8 × 8`).
  This lifts the round-293 deferral. The deferral worried that the
  AFV / DCT2×2 sub-block coefficient extraction "does not reduce to a
  flat identity over an `8 × 8` grid", but per ISO/IEC FDIS 18181-1:2021
  the §I.2.3 sub-block re-mapping happens *inside* the inverse-transform
  dispatch (`idct_afv`, `idct_dct2x2`, …), which the spec applies
  *after* the Annex F.3 dequant. The §F.3 dequant stage is uniform: it
  multiplies each stored coefficient by a multiplier keyed on "the
  channel, the transform type and the coefficient index inside the
  varblock". For every non-DCT transform the varblock is the `8 × 8`
  OrderId-1 grid (`coeff_order::varblock_size_for_order` → `(8, 8)`),
  the dequant matrix is the `8 × 8` slot matrix
  (`weights_matrix_dims_for_slot` → `(8, 8)` for slots 1 / 2 / 3 / 9 /
  10), and the decoded block is already in raster index space
  (`coeffs[natural_order[k]]`, `natural_order[k] = y·bwidth + x`), so
  the per-cell dequant is the identity raster map — exactly as for the
  square / rectangular DCT family, with no orientation subtlety
  (`bwidth == bheight == 8`). `covered_grid_dims` now returns `Some` for
  every `TransformType`; `require_covered`'s `Unsupported` path now only
  guards a hypothetical future variant lacking a pixel-dims mapping.
  +3 lib tests (non-DCT all-zero residual census; non-DCT single-coeff
  per-sample-formula identity; AFV0..AFV3 shared-slot/grid dequant
  equality; chained == manual dequant-then-IDCT for the non-DCT path).
  Lib tests 771 → 774.

- Round 293 — extend the per-block VarDCT decode walk
  (`src/block_dequant.rs`) from the three square plain-DCT transforms
  to **every plain separable-DCT transform**: the rectangular
  DCT16×8 / DCT8×16 / DCT32×8 / DCT8×32 / DCT32×16 / DCT16×32 family and
  the larger DCT64×64 … DCT256×256 family. The round-286 orientation
  deferral is lifted by pinning, against ISO/IEC FDIS 18181-1:2021
  §I.2.4 + Table I.4 + Annex I.2.3.2, that the decoded coefficient grid
  (`varblock_size_for_order` → `(bwidth, bheight)`, `bwidth >= bheight`)
  and the dequant matrix (`weights_matrix_dims_for_slot` →
  `(cols, rows) = (bwidth, bheight)`) share **one** "wide"
  `bwidth × bheight` row-major layout, which is exactly the
  `(short × long)` "spec coefficient layout" `idct_for_transform`
  already consumes. A rectangular transform and its transpose
  (e.g. DCT16×8 / DCT8×16) share one coefficient grid and one dequant
  matrix; they differ only in the pixel orientation `(R, C)` the IDCT
  emits, so the per-cell dequant is the identity and no transpose is
  needed in this stage. New public API `covered_grid_dims(t) ->
  Option<(bwidth, bheight)>` (the full plain-DCT covered set, keyed off
  `dct_pixel_dims`); `covered_square_dim` retained for the square
  subset; `dequant_block_for_transform` / `decode_block_to_residual`
  now accept the whole plain-DCT set. The **non-DCT** transforms
  (Hornuss / DCT2×2 / DCT4×4 / DCT4×8 / DCT8×4 / AFV0..AFV3) stay
  `Error::Unsupported` — their dequant matrix is canonicalised to 8×8
  while their IDCT path is the §I.2.3 dispatch, so the sub-block
  coefficient extraction does not reduce to a flat 8×8 identity.
  +4 unit tests (transpose-pair grid/matrix sharing, full plain-DCT
  covered-set census, rectangular all-zero + pure-DC residuals);
  lib tests 767 → 771.
- Round 286 — first per-block VarDCT decode-walk stage that reaches
  spatial samples (`src/block_dequant.rs`). Chains the §C.8.3 decoded
  quantised-coefficient block through Annex F.3 HF dequantisation and
  the Annex I.2.3.2 inverse DCT for the square plain-DCT transforms
  (DCT8×8 / DCT16×16 / DCT32×32), where the coefficient grid, the
  dequantisation matrix, and the inverse-DCT input all share one
  unambiguous `dim × dim` row-major layout. New public API:
  `dequant_block_for_transform` (Annex F.3 across the whole raster,
  per-cell dequant-matrix entry via `slot_for_transform`),
  `decode_block_to_residual` (dequant → `idct_for_transform`), and
  `covered_square_dim`. Rectangular / non-DCT transforms return
  `Error::Unsupported`, deferred to a follow-up round so their
  coefficient-grid-vs-pixel-block orientation can be pinned
  independently. 11 unit tests; lib tests 756 → 767.

### Fixed

- Round 281 — two §C.8.3 decode-walk prose-conformance fixes against
  ISO/IEC FDIS 18181-1:2021, both affecting the (not-yet-wired)
  VarDCT HF coefficient path. (1) **Per-varblock channel decode
  order is Y, X, then B** — the §C.8.3 prose reads "for each
  varblock it reads channels Y, X, then B"; rounds 221..264 advanced
  the entropy stream X-first. Fixed in
  `block_context_resolver::decode_varblocks_three_channels_with_resolver`
  (round 221; also feeds the round-228 multi-pass and round-232
  HF-header drivers) and
  `HfHistogramDecodeContext::decode_three_channel_varblock_for_pass`
  (round 260; also feeds the round-264 per-LfGroup driver). Output
  arrays stay indexed 0 = X / 1 = Y / 2 = B per Listing C.13's
  "c is the current channel (with 0=X, 1=Y, 2=B)" — only the
  stream-advance order changed. The Listing C.13 `BlockContext()`
  channel mapping `(c < 2 ? c ^ 1 : 2)` (Y → 0, X → 1, B → 2)
  independently corroborates Y-first decode order. (2)
  **`NonZeros(x, y)` writeback covers every block of the varblock**
  — the prose reads "The decoder then computes the NonZeros(x, y)
  field for each block in the current varblock"; rounds 177..264
  wrote only the top-left cell, so a neighbouring varblock's
  `PredictedNonZeros(x, y)` reading a continuation cell of a
  multi-cell transform (e.g. the second row/column of a DCT16×16)
  saw the zero-init sentinel instead of the varblock's
  ceiling-divided value. `NonZerosGrid::update_after_block_for_transform`
  now fills the full `TransformType::block_dims()` footprint
  (rejecting footprints that spill outside the grid); the
  per-channel / per-pass wrappers and every typed driver above them
  inherit the fix. Ordering + footprint tests rewritten to the
  prose readings across `round177` / `round183` / `round190` /
  `round221` / `round228` suites plus the in-module unit tests; new
  rectangular-footprint (DCT16×8 1×2-cell vs DCT8×16 2×1-cell) and
  footprint-spill rejection pins. Tests 1156 → 1159.

- Round 278 — the long-standing `noise-64x64-lossless` Weighted-
  Predictor pixel divergence (rounds 31..272) is FIXED; the fixture
  decodes byte-exact on all three planes and the round-10 `synth_320`
  drift is gone (102400/102400 pixels correct). Two FDIS Annex E
  readings in `modular_fdis::wp_predict`, both pinned by the staged
  behavioural trace
  (`docs/image/jpegxl/fixtures/noise-64x64-lossless/wp-trace-sample-194.md`):
  (1) Listing E.2 `error2weight` performs the inner
  `(1 << 24) Idiv ((err_sum >> shift) + 1)` division FIRST and
  multiplies the truncated quotient by `maxweight` (the FDIS-2021
  parenthesisation) — the trace's 52 full-precision
  `(err_sum, weight)` cells (samples 188..200) all match this
  reading while the previous multiply-first form mismatches 18 of
  them; (2) the `true_errNW` read falls back to `true_errN` when NW
  does not exist (x = 0), matching the H.5.2 NW/NE→N edge rule the
  err_sum accumulator reads already applied — the previous zero
  fallback corrupted every column-0 prediction and produced the
  sample-129 `Δ = -21` state-evolution divergence. Root-caused via a
  from-scratch Annex E state-evolution sweep over the fixture's
  known-correct decoded values across every contested reading knob:
  exactly one combination reproduces all 13 traced samples plus the
  three known row-2 stored true_err cells (737 / -456 / -165), and
  it differs from production only in these two readings. The
  production 8x-domain `sub_err` reading (round 272) is confirmed —
  the literal reading now breaks the fixture at plane[0] sample 68.
  New `error2weight_pub` oracle + `tests/r278_error2weight_trace.rs`
  (3 tests) pin the 52 trace cells and the operand order; 12
  historical divergence-pin tests across 6 files
  (`r32`/`round10`/`r126`/`r195`/`r202`/`r272`) promoted to
  spec/pixel-exact assertions. Tests 1153 → 1156.

### Added

- Round 272 — extracted the Weighted-Predictor post-decode
  `sub_err_i` computation (FDIS Annex E.1 / §H.5.2) into the named
  `modular_fdis::sub_err_for` (8x-domain magnitude-then-round reading,
  used on the decode path) plus a `modular_fdis::sub_err_fdis_literal`
  reference oracle for the literal FDIS-2021 listing reading
  `abs(((prediction_i + 3) >> 3) - true_value)`. New
  `tests/r272_sub_err_reading.rs` (4 tests) pins the reading choice as
  a regression guard: the two readings coincide for every non-negative
  sub-prediction (so both reproduce the `noise-64x64-lossless`
  sample-194 trace value `sub_err = [122, 59, 18, 36]`) but diverge for
  negative sub-predictions; and the production decode path must keep
  `synth_320`'s round-10 drift anchor at PG[0][0] `(y=24, x=14)` — the
  literal reading moves it EARLIER to `(y=11, x=104)` (decodes the
  fixture less far), confirming the 8x-domain reading is the
  bisect-validated one. Round 272 also ruled the `sub_err` reading OUT
  as the cause of the residual `noise-64x64-lossless` sample-129
  `Δ = -21` WP state-evolution divergence (switching readings leaves
  that fixture's divergence profile unchanged).

- Round 264 —
  `multi_pass_hf_histogram_decoder::HfHistogramDecodeContext::decode_lf_group_three_channels_for_pass`
  bundled per-LfGroup raster-walk three-channel decode driver for one
  pass against ISO/IEC FDIS 18181-1:2021 §C.8.3 — one
  `(br, p, grid, resolver, qdc_at, predicted_at)` call walks the
  `DctSelectGrid` in raster order via `VarblockWalk`, invokes the
  caller's per-varblock `qdc_at` + `predicted_at` closures once per
  varblock to read the shared `qdc[3]` triple and the per-channel
  `predicted[3]` triple, then composes the round-260
  `decode_three_channel_varblock_for_pass` bundled three-channel walk
  to yield one `ThreeChannelVarblock` per top-left cell. Returns the
  in-raster-order `Vec<ThreeChannelVarblock>` per the round-221 / 228
  / 260 type alias. The driver owns both the raster walk **and** the
  §C.7.2 entropy-stream routing through the round-252 typed decode
  context — no `read_non_zeros` / `decode_symbol` closures cross the
  boundary, only the storage-only `qdc_at` + `predicted_at` lookups
  do. Per-varblock ordering: `qdc_at` fires before `predicted_at`;
  per-LfGroup ordering: row-major (DctSelectGrid raster). Defensive
  shape: propagates `VarblockWalk::next` errors (residual `Empty`
  cell), closure errors (`qdc_at` aborts before `predicted_at`;
  `predicted_at` error aborts before the inner method runs), and any
  inner `decode_three_channel_varblock_for_pass` error verbatim. On
  closure error the per-varblock cursor halts without advancing the
  BitReader past the failing call. Empty grid (`width × height ==
  0`) yields an empty output vector. 11 unit + 10 integration
  (`round264_lf_group_three_channels_for_pass`) tests pin: 1×1 DCT8×8
  short-circuit; 2×2 / 3×3 uniform raster ordering ((0,0), (1,0),
  (0,1), (1,1) — row-major); per-varblock `qdc → predicted → decode`
  ordering; per-pass offset routing matches round-260 cluster_map
  indexing for both `p = 0` and `p = 1`; mixed-transform grid
  (DCT16×16 single varblock covering 2×2 cells) emits one
  varblock with `coeffs.len() == 256` per channel; out-of-range pass
  index rejected; residual `Empty` cell rejected (VarblockWalk error
  propagated); closure errors (qdc_at / predicted_at) propagated
  without advancing the BitReader past the failing call; round-trip
  with `PerPassHfHeaders::read` driven off a real bitstream
  preserves per-pass histogram offsets across both passes; empty
  grid yields empty vector. Lib tests 742 → 753 (+11).
- Round 260 —
  `multi_pass_hf_histogram_decoder::HfHistogramDecodeContext::decode_three_channel_varblock_for_pass`
  bundled three-channel per-varblock walk against ISO/IEC FDIS
  18181-1:2021 §C.8.3 — one
  `(br, p, vb, resolver, qdc, predicted[3])` call composes the
  round-255 single-channel `decode_block_for_pass_transform` three
  times (channel order X = 0 → Y = 1 → B = 2 per the §C.8.3 listing
  sequence) against the round-214
  `BlockContextResolver::resolve(c, vb, qdc)` per-channel Listing
  C.13 `block_ctx` derivation, returning the per-channel
  `([DecodedHfBlock; 3], [u32; 3])` pair (decoded coefficient bundle
  plus the un-divided `raw_non_zeros` triple the caller threads into
  the per-channel NonZeros-grid bookkeeping). The `nb_block_ctx`
  invariant is read off `resolver.nb_block_ctx()` so the caller does
  not have to pass it separately; the `qdc[3]` triple is shared
  across the three channels per round-221's per-varblock invariant
  (one read, three lookups). Channel ordering is fixed at X → Y → B
  — the §C.7.2 entropy stream advances in that order; an error on Y
  aborts before B reads, so the B-channel ANS state is **not**
  advanced (matching round-221's error-path invariant). Defensive
  shape: propagates any `BlockContextResolver::resolve` error
  (channel `> 2`, `s` out-of-range, threshold-table inconsistency)
  and any `decode_block_for_pass_transform` error (out-of-range
  pass index, `u32`-overflow `ctx + offset`, downstream
  `EntropyStream` error, or `non_zeros > size - num_blocks` cap)
  verbatim. 8 unit + 11 integration
  (`round260_three_channel_varblock_for_pass`) tests pin: DCT8×8 /
  DCT16×16 / DCT16×8 / DCT8×16 / DCT4×4 per-channel short-circuit
  to `raw == [0, 0, 0] → coeffs_read == 0 → all-zero coeffs vector
  of the right length`; per-pass offset routing matches round-252
  cluster_map indexing for both `p = 0` and `p = 1` against a
  2-preset bundle; out-of-range pass index rejected; `u32` overflow
  on `ctx + offset` rejected; BitReader cursor unchanged on a
  short-circuited three-channel block; round-trip with
  `PerPassHfHeaders::read` driven off a real bitstream preserves
  the per-pass histogram offsets across both passes; per-channel
  `block_ctx` values resolved by the `BlockContextResolver` are `<
  nb_block_ctx` (= 15) for the default-table bundle. Lib tests 734
  → 742 (+8).

- Round 255 —
  `multi_pass_hf_histogram_decoder::HfHistogramDecodeContext::decode_block_for_pass_transform`
  bundled per-varblock decode method closing the round-252 deferred
  next-step "per-block raster walk remain caller-side concerns above
  this primitive" against ISO/IEC FDIS 18181-1:2021 §C.8.3 + Listing
  C.13 + Listing C.14. One `(p, t, predicted, block_ctx,
  nb_block_ctx)` call now wires the round-90 Listing C.14 state
  machine (`prev_nonzero[]` tracking, `non_zeros == 0` early-stop,
  `non_zeros > size - num_blocks` defensive cap) against the
  round-252 per-pass histogram routing for one varblock, returning
  the round-90 `DecodedHfBlock` coefficient bundle plus the un-
  divided `raw_non_zeros` for downstream `(raw + num_blocks - 1)
  Idiv num_blocks` NonZeros-grid bookkeeping. The internal walk is a
  single sequential `&mut self` loop because the two underlying
  entry points (`non_zeros_at`, `coefficient_at`) each need `&mut
  self` and therefore can't be wrapped into the round-90
  `read_non_zeros_and_decode_block_for_transform` closure pair —
  this method is the typed bridge. Defensive shape: rejects `p >=
  num_passes`, `ctx + offset > u32::MAX`, and `num_blocks == 0` /
  mismatched natural-order length, all without panicking. 7 unit +
  10 integration (`round255_decode_block_for_pass_transform`) tests
  pin: DCT8×8 / DCT16×16 / DCT16×8 / DCT8×16 / DCT4×4 short-circuit
  to `raw_non_zeros == 0 → coeffs_read == 0 → all-zero coeffs vector
  of the right length`; per-pass offset routing matches round-252
  cluster_map indexing; out-of-range pass index rejected; `u32`
  overflow on `ctx + offset` rejected; BitReader cursor unchanged on
  a short-circuited block; round-trip with `PerPassHfHeaders::read`
  driven off a real bitstream preserves the per-pass histogram
  offsets. Lib tests 727 → 734 (+7).

- Round 252 —
  `multi_pass_hf_histogram_decoder::HfHistogramDecodeContext` typed
  bridge that wires the round-247 `HfCoefficientHistograms` §C.7.2
  entropy stream to the round-232 `PerPassHfHeaders` per-pass
  `(hfp, histogram_offset)` array, closing the round-247 deferred
  next-step (the §C.8.3 per-block decode walk through the freshly-
  read histograms). Public surface against ISO/IEC FDIS 18181-1:2021:
  `HfHistogramDecodeContext::new(histograms, headers)` validates
  per-pass `hfp < histograms.num_hf_presets()` (defensive cross-
  container invariant) + `headers.num_passes() ≥ 1`, then caches the
  per-pass `histogram_offset` array for a single-array-index per-
  symbol path. Three decode entry-points expose the §C.8.3 prose
  shape: (1) `decode_symbol_for_pass(br, p, ctx)` performs the raw
  `D[ctx + histogram_offset(p)]` routing through
  `EntropyStream::decode_symbol`; (2) `non_zeros_at(br, p,
  predicted, block_ctx, nb_block_ctx)` composes
  `pass_group_hf::non_zeros_context` + the per-pass offset routing,
  matching the spec's `D[NonZerosContext(predicted) + offset]` line
  exactly; (3) `coefficient_at(br, p, k, non_zeros, num_blocks,
  size, prev, block_ctx, nb_block_ctx)` composes
  `pass_group_hf::coefficient_context` + the per-pass offset
  routing, matching the spec's `D[CoefficientContext(...) +
  offset]` line, and propagates the `num_blocks == 0` rejection
  without touching the `BitReader`. The `(ctx + offset)` sum is
  computed in `u64` with a defensive `u32` overflow check so the
  spec-permitted parameter maxima (`nb_block_ctx ≤ 256` ×
  `hfp < num_hf_presets ≤ 2^28`) cannot silently truncate. Accessor
  surface: `num_passes()`, `histogram_offset(p)`,
  `per_pass_offsets()` slice. Adds 10 unit tests + 9 integration
  tests (`tests/round252_multi_pass_hf_histogram_decoder.rs`)
  pinning: zero-pass rejection (no decode without passes); per-pass
  `hfp ≥ num_hf_presets` cross-container rejection; per-pass offset
  caching matches `PerPassHfHeaders::histogram_offset` independent
  read; single-symbol prefix decode for `(p, ctx)` matrix consumes
  zero bits and returns 0; out-of-range pass index rejection;
  `u32`-overflow synthetic `histogram_offset` rejection;
  `non_zeros_at` composes cleanly with `non_zeros_context` (cross-
  checked against the standalone helper); `coefficient_at` composes
  cleanly with `coefficient_context` (cross-checked against the
  standalone helper); `num_blocks == 0` rejection propagation does
  not advance the `BitReader`; round-trip with
  `PerPassHfHeaders::read` against a real bitstream (round-232
  derivation) preserves the per-pass offsets. Lib test count
  717 → 727 (+10). Pure-control-flow wiring primitive — no spec
  re-derivation, no ANS state initialisation, no per-block raster
  walk. The per-channel `BlockContext()` history threading, per-
  channel coefficient-order lookup against `hf_pass::HfPass`, and
  the per-block raster walk remain caller-side concerns above this
  primitive.

- Round 247 — `hf_coefficient_histograms::HfCoefficientHistograms`
  typed wrapper closing the round-238 deferred next-step. Performs
  the actual ISO/IEC FDIS 18181-1:2021 §C.7.2 codestream read of the
  `495 × num_hf_presets × nb_block_ctx` clustered-distributions block
  by routing `HfCoefficientHistogramSize::num_distributions()` into
  `modular_fdis::EntropyStream::read` as `num_dist`. Two entry-points:
  `read(br, size)` for a caller-built sizing descriptor, and
  `read_after_hf_pass_sequence(br, num_hf_presets, nb_block_ctx)`
  for the §C.7.1 → §C.7.2 transition convenience (constructs the
  sizing descriptor inline so a caller that has just walked
  `hf_pass::read_hf_pass_sequence` can drive the §C.7.2 step against
  the same `BitReader` without a separate constructor call). ANS
  state initialisation is deferred to `read_ans_state_init` per the
  round-3 2024-spec correction (the `u(32)` initialiser is read
  between the prelude and the first symbol decode); forwarded
  straight through to `EntropyStream::read_ans_state_init`. Defensive
  `usize`-cap guard on `num_distributions()` rejects 32-bit overflow
  before the `EntropyStream::read` call. Sizing accessors
  (`num_distributions`, `offset_for_hfp`, `num_hf_presets`,
  `nb_block_ctx`) forward through the underlying
  `HfCoefficientHistogramSize`. `entropy_mut()` exposes the
  underlying stream for the downstream §C.8.3 per-block decode loop.
  Adds 7 unit tests + 6 integration tests
  (`tests/round247_hf_coefficient_histograms.rs`). Lib test count
  710 → 717 (+7). Pure wiring primitive — the per-block decode walk
  through the freshly-read histograms (Listing C.13 contexts already
  landed by rounds 90 / 214 / 221 / 228 / 232) remains the next
  deferred step.

- Round 238 — `hf_coeff_histogram_size::HfCoefficientHistogramSize`
  typed sizing primitive for the §C.7.2 HF coefficient histogram
  block. Encapsulates the spec line "Let `nb_block_ctx` be equal to
  `max(block_ctx_map)+1`. The decoder reads a histogram with
  `495 × num_hf_presets × nb_block_ctx` clustered distributions D
  from the codestream as specified in D.3." behind a single typed
  constructor pair (`new(num_hf_presets, nb_block_ctx)` and
  `from_block_ctx_map(map, num_hf_presets)`), plus accessors
  `per_preset()` (`495 × nb_block_ctx`), `num_distributions()`
  (`495 × num_hf_presets × nb_block_ctx` — the §C.7.2 total),
  and `offset_for_hfp(hfp)` (`495 × nb_block_ctx × hfp` — the
  §C.8.3 per-pass routing offset, with `hfp < num_hf_presets`
  range check). Spec constant published as
  `PER_PRESET_PER_BLOCK_CTX = 495`. Defensive zero-input guards
  reject `num_hf_presets == 0`, `nb_block_ctx == 0`, and empty
  `block_ctx_map`. The duplicated `495u64 * num_hf_presets *
  nb_block_ctx` and `495u64 * nb_block_ctx * hfp` arithmetic in
  `hf_pass::HfPass::read` and `pass_group_hf::PassGroupHfHeader::read`
  is now routed through the primitive so the spec constant has one
  home and the per-pass offset shares its `nb_block_ctx` factor
  with the §C.7.2 read-size derivation. Sizing-only — the actual
  §C.7.2 `EntropyStream::read(br, num_distributions)` call against
  the clustered-distributions block remains the deferred next step.
  Adds 5 unit tests + 6 integration tests
  (`tests/round238_hf_coeff_histogram_size.rs`). Lib test count
  705 → 710 (+5). Pure refactor; no wire-format change. (§C.7.2
  entropy-stream read itself remains a deferred next step.)

- Round 232 — `multi_pass_hf_header::PerPassHfHeaders` +
  `decode_multi_pass_with_hf_headers` per-LfGroup multi-pass driver
  with per-pass `hfp` reads + per-pass `histogram_offset` routing
  (FDIS §C.8.3 first paragraph). New `multi_pass_hf_header` module
  wraps the round-228
  [`multi_pass_decode::decode_multi_pass_three_channels_with_resolver`]
  driver with the §C.8.3 first-paragraph per-pass header read
  `hfp = u(ceil(log2(num_hf_presets)))` and the derived
  `histogram_offset = 495 × nb_block_ctx × hfp` the spec writes as
  the `offset` term in `D[NonZerosContext(...) + offset]` and
  `D[CoefficientContext(...) + offset]`. `PerPassHfHeaders::read(br,
  num_passes, num_hf_presets, nb_block_ctx)` consumes the
  per-pass header sequence by invoking the round-90
  [`pass_group_hf::PassGroupHfHeader::read`] once per pass;
  `from_headers` builds the container from a pre-built `Vec`.
  Accessors expose per-pass `hfp` + `histogram_offset` + a
  `PassHfDigest` snapshot. The new driver
  `decode_multi_pass_with_hf_headers` mirrors the round-228 signature
  with two augmented closure shapes
  `read_non_zeros(p, channel, predicted, histogram_offset)` /
  `decode_symbol(p, channel, coeff_ctx, histogram_offset)` — the
  per-pass histogram_offset is pre-resolved once per pass before the
  inner per-varblock walk so the closure body sees a constant offset
  across each pass's per-channel calls. Pass count is taken from
  `headers.num_passes()` and verified against `nz.num_passes()`
  (mismatch returns `Error::InvalidData`). The companion
  `read_and_decode_multi_pass_with_hf_headers` reads the per-pass
  header sequence inline from a `BitReader` and invokes the driver
  in one call — the entry-point a future round wiring the §C.7.2
  entropy histogram bundle (#799 DOCS-GAP) into a per-pass
  `EntropyStream` will use. 16 unit + 12 integration
  (`round232_multi_pass_hf_header`) tests pin: per-pass header read
  with `num_hf_presets ∈ {1, 2, 4, 8}` (single-preset zero-bit fast
  path, two-preset one-bit-per-pass, four-preset two-bits-per-pass,
  eight-preset three-bits-per-pass with 15 bits across 5 passes);
  digest round-trip through bits LSB-first; `hfp = 0` always yielding
  `histogram_offset = 0` regardless of `nb_block_ctx`;
  `histogram_offset` scaling with `nb_block_ctx` (495 × 100 =
  49500); `get` / `histogram_offset` / `hfp` out-of-range errors;
  zero-passes degenerate case yielding an empty container;
  `PassGroupHfHeader::read` `num_hf_presets == 0` rejection
  propagating through `PerPassHfHeaders::read`; the driver routing
  the per-pass offset uniformly across all three channels (X / Y / B)
  within a pass; both `read_non_zeros` and `decode_symbol` closures
  receiving the matching per-pass offset (378 = 2 × 3 × 63
  decode_symbol calls covering the full DCT8×8 `k ∈ [num_blocks,
  size)` sweep); per-pass error propagation (pass-1 closure failure
  aborts the outer driver); `num_passes` mismatch
  (`headers.num_passes() != nz.num_passes()`) rejected pre-walk;
  pass-distinct `qdc_at` closure invocation preserving the round-228
  per-pass `qdc[3]` propagation; mixed transform `DCT16×8 + 2
  DCT8×8` layout consistency across passes with distinct per-pass
  offsets; inline `read_and_decode_multi_pass_with_hf_headers`
  end-to-end (header bits consumed exactly, decode walk runs, output
  shape matches); inline-read error path (empty BitReader yields a
  proper `Error::InvalidData` from `read_bit`); per-pass-header
  offsets-threaded-through-both-closures invariant verifying
  `decode_symbol` calls observe the same per-pass offset as
  `read_non_zeros` across the 2-pass × 3-channel sweep. Lib tests
  689 → 705 (+16). Pure-control-flow primitive in the same shape as
  round-89 [`dct_quant_weights`], round-95 [`hf_dequant`], round-121
  [`llf_from_lf`], round-138 [`chroma_from_luma`], round-141
  [`gaborish`], round-144 [`epf`], round-147 [`afv::afv_idct`],
  round-159 / 164 [`pass_group_hf`], round-177 [`non_zeros_grid`],
  round-183 [`per_channel_non_zeros`], round-190
  [`per_pass_non_zeros`], round-208 [`varblock_walk`], round-214
  [`block_context_resolver`], round-221's three-channel driver, and
  round-228's multi-pass driver — no bit reads beyond the per-pass
  `hfp` u-read defined by the spec line, no spec re-derivation, no
  histogram materialisation, no ANS state setup. A future round
  wiring §C.7.2 histograms + per-pass [`hf_pass::HfPass`] selection
  (the `select_pass(passes)` method on `PassGroupHfHeader` already
  performs the per-pass coefficient-order lookup) can drop this
  driver in as the per-LfGroup multi-pass HF-header + histogram-
  routing control-flow layer.

- Round 228 — `multi_pass_decode::decode_multi_pass_three_channels_with_resolver`
  per-LfGroup multi-pass three-channel varblock decode driver (FDIS
  §C.8.3 + Table C.6 `Passes`). New `multi_pass_decode` module lifts
  the round-221 single-pass three-channel driver into an outer
  per-pass loop that iterates `p ∈ [0, num_passes)`, gathering per-
  pass [`block_context_resolver::ThreeChannelVarblock`] vectors in
  pass order — `out[p][i]` is the `i`-th varblock (raster order)
  decoded in pass `p`. The driver reads `num_passes` off
  `nz.num_passes()` (the
  [`per_pass_non_zeros::PerPassNonZerosGrids`] container is the
  authoritative pass-count source), walks the
  [`dct_select::DctSelectGrid`] once per pass, invokes the caller's
  `qdc_at(p, &vb)` closure once per varblock per pass (so the
  closure may read from a per-pass quantised-LF buffer if the
  upstream signal evolves between passes), and threads each
  `(p, c)` call through
  [`per_pass_non_zeros::PerPassNonZerosGrids::decode_block_at_for_pass_channel`].
  The per-pass per-channel `NonZeros(x, y)` bookkeeping is already
  isolated by `p` (round-190 invariant), so the caller does not have
  to clear state between passes. The `read_non_zeros(p, channel,
  predicted)` / `decode_symbol(p, channel, coeff_ctx)` closures take
  the pass index as their first argument so the caller can route
  each call to the matching per-pass per-channel histogram without
  rebinding closures for each pass. The new
  `MultiPassThreeChannelOutput` type alias names the per-LfGroup
  output shape; the new `count_decoded_blocks(grid, num_passes)`
  helper returns `num_passes × count_varblocks(grid)` for callers
  that need to size a downstream coefficient buffer ahead of time
  (defensive u64 overflow check on the multiplication). 14 unit +
  12 integration (`round228_multi_pass_decode`) tests pin: single-
  pass single-DCT8×8 parity with the round-221 inner driver; 4×4
  DCT8×8 grid (16 varblocks) preserving raster order in a single
  pass; two-pass 2×2 raster-order per-pass walk; per-pass `qdc`
  closure invocation count (3 passes × 4 varblocks = 12 calls, not
  36); three-pass per-channel routing isolation with pass-distinct
  raw_non_zeros values landing on per-pass writeback cells without
  cross-pass leakage; pass error aborts remaining passes (the
  outer Vec is discarded on error); pass-0 inner error aborts
  before pass-1 starts (pass-1 closure never called); per-pass
  predicted invariant (`PredictedNonZeros(0, 0) = 32` across every
  pass + channel); per-pass `qdc[3]` value propagation through the
  outer loop; mixed-transform (`DCT16×8 + 2 DCT8×8`) layout
  consistency across passes; pass-1 channel routing read from
  pass-1 histogram; `count_decoded_blocks` helper covers
  `num_passes ∈ {0, 1, 2, 5, u32::MAX}`; DCT16×16 single-block
  single-pass pass-through; integration coverage of pass-index
  threading through both `read_non_zeros` and `decode_symbol`
  closures; inner-driver mid-varblock error (pass 1, X-channel
  decode_symbol failure) propagating through the outer loop.
  Lib tests 675 → 689 (+14). Pure-control-flow primitive in the
  round-89 / 95 / 121 / 138 / 141 / 144 / 147 / 159 / 164 / 177 /
  183 / 190 / 208 / 214 / 221 family; no bit reads, no spec re-
  derivation, no histogram materialisation. The follow-up §C.7.2
  histogram array (#799 DOCS-GAP) + per-pass `hfp` selection +
  per-channel `BlockContext()` history threading still apply
  unchanged — round 228 is purely the outer-loop control-flow
  layer above the round-221 inner three-channel driver.

- Round 221 — `block_context_resolver::decode_varblocks_three_channels_with_resolver`
  three-channel per-LfGroup varblock decode driver (FDIS §C.8.3
  prose ordering: outer varblock raster, inner X / Y / B channel
  sweep). Walks the `dct_select::DctSelectGrid` once; computes the
  shared `qdc[3]` triple once per varblock; invokes
  `BlockContextResolver::resolve` three times against that shared
  `qdc` (channel order 0 = X → 1 = Y → 2 = B); routes each `(p, c)`
  call through
  `per_pass_non_zeros::PerPassNonZerosGrids::decode_block_at_for_pass_channel`.
  Return is `Vec<ThreeChannelVarblock>` = per-varblock
  `(Varblock, [DecodedHfBlock; 3], [u32; 3])` triples in raster
  order; per-channel ANS closures are
  `read_non_zeros(channel, predicted)` and
  `decode_symbol(channel, coeff_ctx)` so the caller routes
  per-channel histograms inside one closure pair. The new
  `ThreeChannelVarblock` type alias names the per-varblock output
  triple. 11 unit + 12 integration
  (`round221_three_channel_resolver`) tests pin: single-DCT8×8 with
  3 per-channel decodes per varblock; 4×4 DCT8×8 grid (16 varblocks)
  preserving raster order; single DCT16×16 (1 varblock); qdc
  closure invoked exactly once per varblock (= 4 calls for 4
  varblocks, NOT 12); strict X / Y / B channel order at each
  `read_non_zeros` / `decode_symbol` call site; per-channel
  non_zeros writeback at `(0, c, 0, 0)` with distinct per-channel
  raw counts (10 / 20 / 30); per-pass routing (pass = 1 isolated
  from pass = 0); qdc error aborts before any per-channel reads;
  X-channel error aborts before Y + B reads; mixed-transform
  `DCT16×8 + 2 DCT8×8` placement preserved; custom `HfBlockContext`
  (qf_threshold = 5) round-trip; DCT16×16 `num_blocks = 4`
  per-channel non_zeros = 4 → 4 decode_symbol calls
  + `(4 + 3) / 4 = 1` stored.
- Round 214 — `block_context_resolver` module (per-LfGroup
  `BlockContext()` resolver, FDIS §C.8.3 Listing C.13 + §I.2.2
  `HfBlockContext` bundle). Exposes the borrow-based
  `BlockContextResolver::new(&HfBlockContext)` wrapper with a
  per-varblock `resolve(channel, &Varblock, qdc) -> Result<u32>`
  lookup (applies `order_id_for_transform` for `s`, threads
  `hf_mul` as `qf`, forwards `qdc[3]` + the LfGlobal
  `qf_thresholds` / `lf_thresholds` / `block_ctx_map` to the
  round-159 `pass_group_hf::block_context` formula) plus
  `decode_varblocks_with_resolver(grid, nz, p, c, &resolver,
  qdc_at, read_non_zeros, decode_symbol)` driver that pairs the
  round-208 `VarblockWalk` raster-order iterator with the
  round-190 `PerPassNonZerosGrids::decode_block_at_for_pass_channel`
  per-block primitive. The resolver eliminates the four-argument
  `(qf_thresholds, lf_thresholds, block_ctx_map, nb_block_ctx)`
  boilerplate at every per-varblock callsite. 14 unit + 12
  integration (`round214_block_context_resolver`) tests pin:
  borrow accessor + `nb_block_ctx` default-15 pass-through;
  default-branch `(c=0, s=0)` / `(c=1, s=0)` / `(c=2, s=0)`
  DCT8×8 → `block_ctx_map[{13, 0, 26}]` = `{7, 0, 7}`; DCT16×16 /
  DCT32×32 / DCT16×8 / DCT8×16 / Hornuss order-id mapping;
  default-branch invariance to `qdc` and `hf_mul` (empty
  thresholds collapse those knobs); custom-branch
  `qf_threshold` perturbation; driver pass-through on
  single-DCT8×8 / raster-order 2×2 DCT8×8 / single-DCT16×16
  grids; `qdc_at` closure called once per varblock in walk
  order; closure-error propagation. Lib tests 650 → 664 (+14).
  Pure-control-flow primitive in the round-89 / 95 / 121 / 138 /
  141 / 144 / 147 / 159 / 164 / 177 / 183 / 190 / 208 family; no
  bit reads, no spec re-derivation, no histogram materialisation.

- Round 208 — `varblock_walk` module (per-LfGroup varblock-walk
  driver, FDIS §C.5.4 + §C.8.3). Exposes the `Varblock` descriptor
  (`{x, y, transform, hf_mul}`), the borrow-based `VarblockWalk`
  raster-order iterator over a `dct_select::DctSelectGrid` (skips
  Continuation cells; residual Empty cell errors cleanly), the
  `count_varblocks` cell-scan helper, and the typed per-pass
  per-channel driver `decode_varblocks_for_pass_channel` that
  walks the grid + invokes the caller's `block_ctx_for_varblock`
  closure (Listing C.13 `BlockContext()` lookup) + threads each
  varblock through
  `per_pass_non_zeros::PerPassNonZerosGrids::decode_block_at_for_pass_channel`.
  Returns the in-raster-order `Vec<(Varblock, DecodedHfBlock,
  raw_non_zeros)>` triple. 14 unit + 12 integration
  (`round208_varblock_walk`) tests pin single-DCT8×8 / raster-order
  4×4 / DCT16×16-covers-2×2 / mixed-transform placement order /
  count-vs-walk parity / residual-Empty error / all-Continuation
  tolerance / hf_mul top-left read / typed driver per-pass
  per-channel routing isolation / closure-error propagation /
  DCT16×16 typed-driver pass-through / multi-varblock distinct
  hf_mul. Lib tests 636 → 650 (+14). Pure-control-flow primitive
  in the round-89 / 95 / 121 / 138 / 141 / 144 / 147 / 159 / 164 /
  177 / 183 / 190 family; no bit reads, no spec re-derivation, no
  histogram materialisation.

- Round 202 — `tests/r202_wp_row3_chain.rs` (7 tests) widens the
  round-191 / round-195 weighted-predictor diagnostic from a
  one-sample pin into a full-row chain across `noise-64x64-lossless`
  samples 192..=200, validating the production WP state against the
  trace doc's surrounding-sample context table
  (`wp-trace-sample-194.md` lines 130-168). New finding: the WP
  divergence is already large at sample 192 (`Δ pred8 = -50`,
  `Δ stored = -50`), before the round-191-pinned `Δ pred8 = +8` at
  sample 194. Tests pin in-row + cross-row read chains, sample 192's
  left-border zeroing, sample 194's cross-row reads, and the
  production decoded value `v(194) = 35`.

## [0.0.10](https://github.com/OxideAV/oxideav-jpegxl/compare/v0.0.9...v0.0.10) - 2026-05-30

### Other

- round-191 (parent-dispatch r191) against ISO/IEC FDIS 18181-1:2021 — Annex E / §H.5.2 Weighted-Predictor oracle test driven by clean-room behavioural trace at noise-64x64-lossless sample 194
- round-190 (parent-dispatch r190) against ISO/IEC FDIS 18181-1:2021 — typed per-pass NonZeros(x, y) grid container above the round-183 per-channel primitive
- round-183 (parent-dispatch r183) against ISO/IEC FDIS 18181-1:2021 — typed per-channel NonZeros(x, y) grid container layered above round-177 single-channel primitive
- round-177 (parent-dispatch r177) against ISO/IEC FDIS 18181-1:2021 — typed NonZeros(x, y) grid bookkeeping + per-varblock decode driver
- round-164 (parent-dispatch r164) against ISO/IEC FDIS 18181-1:2021 — TransformType-driven entry points for the §C.8.3 per-block HF coefficient decode loop
- round-159 (parent-dispatch r159) against ISO/IEC FDIS 18181-1:2021 — §C.8.3 per-block HF coefficient decode loop scaffolding (Listings C.13 + C.14)
- round-150 (parent-dispatch r150) against ISO/IEC FDIS 18181-1:2021 — Annex I.2.3.8 Listing I.13 Inverse AFV transform wired into idct dispatch
- round-147 (parent-dispatch r147) against ISO/IEC FDIS 18181-1:2021 — Annex I.2.2 AFV basis + AFV_IDCT pure-math primitive (Listings I.5 + I.6)
- round-144 (parent-dispatch r144) against ISO/IEC FDIS 18181-1:2021 — Annex J.3 edge-preserving-filter pure-math primitive
- round-141 (parent-dispatch r141) against ISO/IEC FDIS 18181-1:2021 — Annex J.2 Gabor-like-transform pure-math primitive
- round-138 (parent-dispatch r138) against ISO/IEC FDIS 18181-1:2021 — Annex G Chroma-from-Luma pure-math primitive (Listing G.1)
- round-133 (parent-dispatch r133) against ISO/IEC FDIS 18181-1:2021 — §C.7.1 DecodePermutation() for used_orders != 0
- Round 129: per-varblock LF→LLF composition glue (§I.2.5 plumbing)
- Round 126: WP deep-trace plumbing + sample-194 hand-derivation
- round-121 (parent-dispatch r121) against ISO/IEC FDIS 18181-1:2021 — §I.2.5 LLF-from-LF pure-math step (Listings I.15 + I.16)
- round-95 (parent-dispatch r95) against ISO/IEC FDIS 18181-1:2021 — §F.3 HF dequantisation pure-math step
- round-90 (parent-dispatch r90) against ISO/IEC 18181-1:2021 FDIS — HfPass + PassGroup HF structural parsers
- round-89 (parent-dispatch r89) against ISO/IEC 18181-1:2024 — GetDCTQuantWeights + Table I.6 default dequantization-matrix materialisation
- rewrite lf_dequant comment to remove libjxl numeric-defaults citation
- round-77 fixup — inline animation-3frame fixture under crate-local tests/fixtures/
- round-77 (parent-dispatch r17) against ISO/IEC 18181-1:2024 — animation-3frame SPECDIFF audit harness
- round-32 (parent-dispatch r17) against ISO/IEC 18181-1:2024 — noise-64x64-lossless pixel-divergence bisected to WP at first predictor=6 sample with WW/NN both in-image; fix deferred pending libjxl-WP behavioural trace
- round-31 (parent-dispatch r16) against ISO/IEC 18181-1:2024 — §F.3 zero-pad uniformly applied to single-TOC-entry LfGlobal fast path
- round-30 (parent-dispatch r15) against ISO/IEC 18181-1:2024 — bit-depth-16 RGB pixel-correct + 16-bit LE plane-pack convention
- round-29 (parent-dispatch r14) against ISO/IEC 18181-1:2024 — alpha-64x64 RGBA pixel-correct + ISOBMFF FF 0A strip
- round-28 (parent-dispatch r13) against ISO/IEC 18181-1:2024 — non-DCT IDCT helpers (Annex I.9.3..I.9.7)
- round-27 (parent-dispatch r12) against ISO/IEC 18181-1:2024 — IDCT dispatch (Annex I.2.1 + I.2.2 Listing I.4)
- round-26 (parent-dispatch r11) against ISO/IEC 18181-1:2024 — Annex L colour transforms (XYB inverse + YCbCr inverse)
- round-25 (Auditor mode) against ISO/IEC 18181-1:2024 — d1 LfCoefficients per-sample rich-state range dump 22..=79
- round-24 (Auditor mode) against ISO/IEC 18181-1:2024 — d1 per-cluster D[] byte trace + per-call alias-mapping invariant audit
- round-23 (Auditor mode) against ISO/IEC 18181-1:2024 — d1 leaf-pick property dump at Y' sample 22 + WP y=0 boundary audit
- round-22 (Auditor mode) against ISO/IEC 18181-1:2024 — d1 lf_quant sample dump + WP rounding bias toggle
- round-21 (Auditor mode) against ISO/IEC 18181-1:2024 — d1 per-cluster distribution + alias-table self-map audit
- round-20 followup — refresh round-19 trace eprintln with corrected DC_GROUP budget
- round-20 (Auditor pivot) against ISO/IEC 18181-1:2024 — DC_GROUP boundary recount + ANS-final-state oracle
- round-19 (Auditor mode) — d1 cluster + ANS state evolution audit
- round-18 (Auditor mode) against ISO/IEC 18181-1:2024 — per-token bit accounting trace + drift narrowed

### Added

- **Round 191 (2021-FDIS) — Annex E / §H.5.2 Weighted-Predictor
  oracle test driven by clean-room behavioural trace at sample 194 of
  `noise-64x64-lossless`.** New `tests/r191_wp_trace_oracle.rs` (5
  tests) and new `pub fn modular_fdis::wp_predict_pub` test wrapper
  around the production `wp_predict`. The oracle consumes the
  `docs/image/jpegxl/fixtures/noise-64x64-lossless/wp-trace-sample-194.md`
  trace (provenance recorded alongside as `wp-trace-provenance.md`),
  which records the FDIS-conformant per-listing intermediates an
  instrumented reference decoder produces at the
  `(channel 0, x=2, y=3)` divergence point bisected in rounds 31..126:
  - `r191_wp_predict_matches_trace_at_sample_194` — drives the
    production `wp_predict` with the trace's `WpState`/`Neighbours`
    inputs; asserts the four sub-predictions `[1248, 747, 420, 559]`,
    the final pre-round prediction `709`, and `max_error = 737` all
    reproduce exactly. **Result: PASS** — proves Annex E.2 Listings
    E.1 (sub-predictions), E.2 (`err_sum_i` + `error2weight`), E.3
    (weighted sum + same-sign clamp), and E.4 (`max_error`) are
    spec-correct in `wp_predict`, isolating the still-unfixed
    sample-194 wp_pred8 = 717 vs trace 709 off-by-8 divergence to
    **upstream state evolution** (`set_true_err` / `set_sub_err`
    calls fired across samples 0..193) rather than the predictor
    arithmetic itself.
  - `r191_trace_err_sum_self_consistency` — pure-arithmetic sanity
    check on the trace's `sub_err_{i,N/NE/NW}` table summing to the
    reported `err_sum_i` (`[438, 330, 416, 240]`).
  - `r191_trace_weights_match_error2weight` — hand-derives the
    trace's `weight_i = [495694, 599189, 474830, 825112]` from
    FDIS-literal `error2weight(err_sum_i, wp_w_i)`; documents a
    1-unit inner-Idiv-vs-multiplication-first discrepancy with the
    production reading that does NOT affect sample 194's shifted
    weights (both readings give `[3, 4, 3, 6]` after the Listing E.3
    `>> sh` step).
  - `r191_trace_prediction_matches_listing_e3` — independent
    hand-derivation of `prediction = 709` from Listing E.3 inputs,
    including verification that the same-sign clamp predicate fires
    but is a no-op (pre-clamp 709 ∈ [min(W,N,NE)=584, max(W,N,NE)=
    1232]).
  - `r191_pin_state_evolution_gap` — pins the production-vs-trace
    delta as a roadmap for the next round's bisect: Δ te_w = +21,
    Δ te_nw = -21 (symmetric pair → likely a single upstream
    defect), Δ wp_pred8 = +8 in 8x scale = +1 in un-shifted pixel
    space (matches `r126_first_divergence_scan` dec=35 vs exp=34).
  Spec citations and provenance attestation embedded in the test
  module docstring; references the in-repo FDIS §E.1-E.4 line
  numbers and the trace doc's stated `prediction − true_value`
  sign convention. Trace doc is the newly-staged
  `docs/image/jpegxl/fixtures/noise-64x64-lossless/wp-trace-*.md`
  pair landed alongside this round (tasks #820 + #1077). Issues #6,
  #64, #799.

- **Round 190 (2021-FDIS) — typed per-pass `NonZeros(x, y)` grid
  container (FDIS §C.8.3 + Listing C.13 per-pass keying).** New
  `per_pass_non_zeros` module that owns one
  `per_channel_non_zeros::PerChannelNonZerosGrids` per pass index
  `p ∈ [0, num_passes)`, layered above the round-183 per-channel
  container. A VarDCT frame is decoded in `num_passes` ordered passes
  (declared in `FrameHeader.passes.num_passes`); each pass scans every
  `PassGroup` once and §C.8.3 specifies that within a pass each
  channel of each varblock maintains its own `NonZeros(x, y)` state.
  Between passes the per-channel bookkeeping is reset because the
  per-pass histogram is selected by `hfp` from the per-pass `HfPass`
  array — a different pass uses a different histogram and the
  prediction recurrence is keyed against the current pass's own
  coefficient counts. The new module captures the per-pass routing
  layer above round 183's per-channel routing layer:
  - `PerPassNonZerosGrids::new(pass_dims: &[&[(u32, u32)]]) -> Result<Self>`
    — per-pass per-channel `(width, height)` slice, validated
    entry-by-entry via `PerChannelNonZerosGrids::new` (zero / oversize
    dims rejected per channel; empty pass-list rejected).
  - `PerPassNonZerosGrids::new_uniform(num_passes, num_channels, width,
    height) -> Result<Self>` — convenience builder for the
    uniform-per-pass case.
  - `PerPassNonZerosGrids::{num_passes, pass, pass_mut, predicted, get,
    set, update_after_block, update_after_block_for_transform}` —
    per-pass routing accessors; out-of-range `p` errors cleanly.
  - `PerPassNonZerosGrids::decode_block_at_for_pass_channel(p, c, x, y,
    t, block_ctx, nb_block_ctx, read_non_zeros, decode_symbol)
    -> Result<(DecodedHfBlock, u32)>` — typed per-pass per-channel
    driver that wraps the round-183
    `PerChannelNonZerosGrids::decode_block_at_for_channel` with pass
    routing. Caller pre-computes `block_ctx` via
    `pass_group_hf::block_context` with the matching `c`; the
    container is a pure storage + routing primitive and does not
    re-derive `pass_group_hf::block_context` nor materialise the
    per-pass histogram.
  - Per-pass per-channel shapes are independent — ragged per-pass
    channel counts are tolerated.

  41 new tests (28 unit in `per_pass_non_zeros::tests` + 13 integration
  in `tests/round190_per_pass_non_zeros.rs`) pin: empty-pass-list /
  zero-channel-pass / zero-dim rejection; two-pass chroma-subsampled
  construction; `new_uniform` convenience; out-of-range pass index
  errors on every accessor (8 paths); `PredictedNonZeros(0, 0) = 32`
  on every (pass, channel); per-pass write isolation; per-pass
  `predicted` propagation reads back each pass's own history (not
  another pass's); per-pass `update_after_block_for_transform`
  dispatch (raw `non_zeros = 17` → `{17, 5, 2}` at DCT8×8 / DCT16×16 /
  DCT32×32 on three independent passes); per-pass
  `decode_block_at_for_pass_channel` routing; two-pass three-channel
  raster walk at `(0, 0)` / `(1, 0)` with distinct `[4, 8, 12]` /
  `[3, 6, 9]` per-pass per-channel `raw_non_zeros` sequences preserves
  cross-pass isolation; ragged per-pass channel counts (one-channel
  DC-only preview followed by three-channel main); `u32::MAX`
  no-panic saturating-add chain through the per-pass route. Lib
  tests 608 → 636 (+28).

- **Round 183 (2021-FDIS) — typed per-channel `NonZeros(x, y)` grid
  container (FDIS §C.8.3 + Listing C.13 channel-keying).** New
  `per_channel_non_zeros` module that owns one
  `non_zeros_grid::NonZerosGrid` per channel, layered above the
  round-177 single-channel primitive. Listing C.13's
  `BlockContext()` factors `c` into `(c < 2 ? c ^ 1 : 2) × 13 + s`,
  so the `NonZeros(x, y)` bookkeeping is keyed per-channel because
  chroma subsampling + `TransformType` heterogeneity means each
  channel's varblock-grid shape can differ:
  - `PerChannelNonZerosGrids::new(dims: &[(u32, u32)]) -> Result<Self>`
    — per-channel `(width, height)` slice, validated entry-by-entry
    via `NonZerosGrid::new` (zero / `> 65535` dims rejected; empty
    slice rejected).
  - `PerChannelNonZerosGrids::new_uniform(num_channels, width,
    height) -> Result<Self>` — convenience builder for the
    unsubsampled 4:4:4-style container.
  - `PerChannelNonZerosGrids::{num_channels, grid, grid_mut,
    predicted, get, set, update_after_block,
    update_after_block_for_transform}` — per-channel routing
    accessors; out-of-range `c` errors cleanly.
  - `PerChannelNonZerosGrids::decode_block_at_for_channel(c, x, y,
    t, block_ctx, nb_block_ctx, read_non_zeros, decode_symbol)
    -> Result<(DecodedHfBlock, u32)>` — typed per-channel driver
    that wraps the round-177 `non_zeros_grid::decode_block_at`
    with channel routing. Caller pre-computes `block_ctx` via
    `pass_group_hf::block_context` with the matching `c`; the
    container is a pure storage + routing primitive.
  - `DEFAULT_NUM_CHANNELS = 3` — the YCbCr / XYB canonical channel
    count.

  36 new tests (24 unit in `per_channel_non_zeros::tests` + 12
  integration in `tests/round183_per_channel_non_zeros.rs`) pin:
  empty-channel-list rejection; zero-dim / oversize-dim rejection
  on any channel; three-channel chroma-subsampled construction at
  `[(16, 16), (8, 8), (8, 8)]`; `new_uniform` convenience;
  out-of-range channel index errors on every accessor (8 paths);
  `PredictedNonZeros(0, 0) = 32` on every channel; per-channel
  write isolation; per-channel `predicted` horizontal chain on a
  seeded channel-1 grid; `update_after_block_for_transform`
  dispatch (raw `non_zeros = 17` → `{17, 5, 2}` at DCT8×8 /
  DCT16×16 / DCT32×32 on three independent channels);
  `decode_block_at_for_channel` routes the round-177 typed driver
  per channel; post-update cell feeds the next-position predicted
  value back per-channel; OOB `(x, y)` past the per-channel grid
  errors cleanly; a two-step three-channel raster walk at
  `(0, 0)` / `(1, 0)` with distinct `[4, 12, 20]` /
  `[6, 18, 30]` per-channel raw_non_zeros sequences preserves
  cross-channel isolation.

  Lib tests 584 → 608 (+24). Pure-control-flow primitive in the
  same shape as round-89 `dct_quant_weights`, round-95
  `hf_dequant`, round-121 `llf_from_lf`, round-138
  `chroma_from_luma`, round-141 `gaborish`, round-144 `epf`,
  round-147 `afv_idct`, round-159 / 164 `pass_group_hf`, and
  round-177 `non_zeros_grid` — no bit reads, no spec
  re-derivation. A future round wiring §C.7.2 entropy histograms
  (#799 DOCS-GAP) + the per-LfGroup varblock-shape grid +
  per-channel `BlockContext()` history can drop these helpers in
  as the per-channel step without re-deriving any Listing C.13 /
  C.14 formulae.
- **Round 177 (2021-FDIS) — typed `NonZeros(x, y)` grid bookkeeping +
  per-varblock decode driver (FDIS §C.8.3 + Listing C.13 prelude +
  Listing C.14 post-prose).** New `non_zeros_grid` module bridging
  round 159 `pass_group_hf::predicted_non_zeros` (the four-branch
  `PredictedNonZeros(x, y)` recurrence) with round 164
  `pass_group_hf::read_non_zeros_and_decode_block_for_transform`
  (the `TransformType`-driven per-block coefficient loop):
  - `NonZerosGrid::new(width, height) -> Result<Self>` — rectangular
    varblock-grid storage of `NonZeros(x, y)` cells. Defensive
    rejection of zero dims + dims `> 65535`.
  - `NonZerosGrid::{get, set, width, height, cells}` — accessors.
  - `NonZerosGrid::predicted(x, y) -> Result<u32>` — delegates to
    `pass_group_hf::predicted_non_zeros` against
    `|xx, yy| self.get(xx, yy).unwrap_or(0)`.
  - `NonZerosGrid::update_after_block(x, y, non_zeros, num_blocks)
    -> Result<u32>` — FDIS post-Listing-C.14 prose formula
    `(non_zeros + num_blocks - 1) Idiv num_blocks` (ceiling-divide
    identity, `saturating_add` at `u32::MAX`).
  - `NonZerosGrid::update_after_block_for_transform(x, y, non_zeros,
    t)` — `num_blocks` from `pass_group_hf::transform_block_params`.
  - `non_zeros_grid::decode_block_at(grid, x, y, t, block_ctx,
    nb_block_ctx, read_non_zeros, decode_symbol) -> Result<
    (DecodedHfBlock, u32)>` — typed per-varblock driver: computes
    `predicted`, invokes
    `read_non_zeros_and_decode_block_for_transform`, then calls
    `update_after_block_for_transform` before returning the
    `(DecodedHfBlock, raw_non_zeros)` pair.

  35 new tests (23 unit in `non_zeros_grid::tests` + 12 integration
  in `tests/round177_non_zeros_grid.rs`) pin: defensive rejection
  of zero / oversize (`> 65535`) dims and out-of-range `(x, y)`;
  zero-init cells; `PredictedNonZeros(0, 0) = 32` across a sweep
  of grid shapes; the y == 0 and x == 0 border-recurrence branches
  via horizontal / vertical raster chains; the interior
  `(above + left + 1) >> 1` average (odd-sum rounding); the
  `predicted_non_zeros` helper agreement byte-for-byte on a seeded
  3×3 grid; the post-Listing-C.14 ceiling-divide formula at
  `num_blocks ∈ {1, 4, 16}` (DCT8×8 / DCT16×16 / DCT32×32 — the
  `TransformType` dispatch reduces a raw `non_zeros = 17` to
  `{17, 5, 2}` at the three shapes); the typed driver's
  `predicted = 32` at the origin routes through the `predicted >=
  8` `NonZerosContext` branch (`ctx = block_ctx + nb_block_ctx ×
  (4 + 32 Idiv 2) = 67` at `(block_ctx, nb_block_ctx) = (7, 3)`);
  `decode_block_at` reads back `(0, 0)`'s post-update cell when
  invoked at `(1, 0)`; OOB positions error cleanly; per-channel
  independence (two grids of the same shape evolve
  independently); row-major `cells()` layout pinned at `[0, 10,
  20, 30]` after writing `(1,0)=10`, `(0,1)=20`, `(1,1)=30` on a
  2×2 grid; and pathological `u32::MAX` does not panic.

  Lib tests 561 → 584 (+23). Pure-control-flow primitive in the
  same shape as round-89 `dct_quant_weights`, round-95
  `hf_dequant`, round-121 `llf_from_lf`, round-138
  `chroma_from_luma`, round-141 `gaborish`, round-144 `epf`,
  round-147 `afv_idct`, and round-159 / 164 `pass_group_hf` — no
  bit reads, no spec re-derivation. A future round wiring §C.7.2
  entropy histograms (#799 DOCS-GAP) + the per-LfGroup
  varblock-shape grid + per-channel `BlockContext()` history can
  drop these helpers in as the per-varblock-position step without
  re-deriving any Listing C.13 / C.14 formulae.
- **Round 164 (2021-FDIS) — `TransformType`-driven entry points for
  the §C.8.3 per-block HF coefficient decode loop (DCT16×16 /
  DCT16×8 / DCT32×32 dimensions pinned end-to-end).** New public API
  in `pass_group_hf`:
  - `transform_block_params(t: TransformType) -> (num_blocks, size)`
    — §I.2.4 opening paragraph + Listing C.14: `num_blocks =
    (bwidth / 8) × (bheight / 8)`, `size = bwidth × bheight`.
  - `decode_block_coefficients_for_transform(t, initial_non_zeros,
    block_ctx, nb_block_ctx, decode_symbol)` — typed wrapper that
    derives `(num_blocks, size, natural_order)` from `t` (via
    [`coeff_order::order_id_for_transform`] +
    [`coeff_order::natural_coeff_order`]) and reduces to the
    round-159 `decode_block_coefficients`.
  - `read_non_zeros_and_decode_block_for_transform(t, predicted,
    block_ctx, nb_block_ctx, read_non_zeros, decode_symbol)` —
    analogous typed wrapper around
    `read_non_zeros_and_decode_block`.
  20 new tests (8 unit in `pass_group_hf::tests` + 12 integration
  in `tests/round164_dct16x16_block_coefficient_loop.rs`) pin the
  `(num_blocks, size)` derivation for every Table C.16 transform
  (every entry satisfies `num_blocks * 64 == size`); the DCT16×16
  `prev` threshold at `non_zeros == 17` (= size/16 + 1); the typed
  entry point at DCT8×8 reduces to the raw entry point; the typed
  entry point at DCT16×16 walks `(num_blocks=4, size=256)` for
  all-zero / single-non-zero / three-consecutive / full-density
  (252 reads) cases with coefficients landing at
  `natural_coeff_order(Id2)[4..]`; the typed and raw entry points
  agree byte-for-byte on a mixed `[2, 0, 4, 0, 0, 6]` sequence;
  `read_non_zeros_and_decode_block_for_transform` threads the
  `NonZerosContext` value through the first closure; the rectangular
  DCT16×8 / DCT8×16 collapse to the same per-block outcome (they
  share OrderId::Id4); defensive rejection of `initial_non_zeros >
  size - num_blocks` (= 252 max for DCT16×16); and one DCT32×32
  smoke-test at `(num_blocks=16, size=1024)`. Lib tests 553 → 561
  (+8). Pure-typed wrapper layer: no new bit reads, no spec
  re-derivation — the round-159 module note ("the primitive itself
  is shape-agnostic and ready for the larger variable-block sizes
  once their parameterisation lands") is now exercised from the
  caller-facing API.
- **Round 159 (2021-FDIS) — §C.8.3 per-block HF coefficient decode
  loop scaffolding (Listing C.13 + Listing C.14).** New public API in
  `pass_group_hf`:
  - `prev_for_context(k, num_blocks, size, non_zeros, prev_nonzero)`
    — Listing C.14 verbatim (`k == num_blocks ? (non_zeros > size /
    16 ? 1 : 0) : (prev_nonzero(k - 1) ? 1 : 0)`).
  - `DecodedHfBlock { coeffs, remaining_non_zeros, coeffs_read }` —
    return bundle for the per-block primitive.
  - `decode_block_coefficients(natural_order, num_blocks, size,
    initial_non_zeros, block_ctx, nb_block_ctx, decode_symbol)` —
    Listing C.14's per-block raster-order loop with the §C.8.3
    "stop when non_zeros reaches 0" early-exit, `UnpackSigned`
    application, and `natural_order[k]` placement. The
    `decode_symbol: FnMut(ctx) -> Result<u32>` closure abstracts
    over the (still un-landed) §C.7.2 entropy histograms — a real
    consumer wraps `EntropyStream` + `HybridUintState` + the
    per-group `histogram_offset`; tests can hand-roll a symbol
    sequence.
  - `read_non_zeros_and_decode_block(.., predicted, .., read_non_zeros,
    decode_symbol)` — convenience wrapper that issues the
    `D[NonZerosContext(predicted) + offset]` read via the first
    closure and drives `decode_block_coefficients` with the result.
    Returns `(DecodedHfBlock, non_zeros)` so the caller can update
    its NonZeros-grid bookkeeping per `NonZeros(x, y) = (non_zeros
    + num_blocks - 1) Idiv num_blocks`.

  Bounded scope: DCT8×8 alone — `num_blocks = 1`, `size = 64`,
  `OrderId::Id0` natural-coefficient order (the simplest case that
  exercises the full state machine). The primitive itself is
  shape-agnostic; the larger variable-block sizes (DCT16×16,
  DCT32×32, AFV0..3, …) need their `num_blocks` / `size` parameters
  threaded through the varblock driver above this primitive.

  11 new unit tests (`pass_group_hf::tests::*`) + 11 integration
  tests (`round159_block_coefficient_loop`) cover: all-zero block
  (no symbol reads); single non-zero at the first HF slot (one
  read, `UnpackSigned(1) = -1` at `natural_order[1]`); three
  consecutive non-zeros (loop stops after three reads); full
  density (63 reads, LLF cell untouched); the size/16 threshold
  for `prev` (crossover at `non_zeros == 5` for DCT8×8); the
  "previous coefficient is zero / non-zero" flag tracking through
  the loop's history; defensive rejection of malformed
  natural-order vectors, zero `num_blocks`, and over-large
  `initial_non_zeros`; closure-threaded end-to-end smoke through
  `read_non_zeros_and_decode_block`. Lib tests 538 → 553 (+15).

  Pure-math / pure-control-flow primitive in the same shape as
  round-89 `dct_quant_weights`, round-95 `hf_dequant`, round-121
  `llf_from_lf`, round-138 `chroma_from_luma`, round-141
  `gaborish`, round-144 `epf`, and round-147 `afv_idct` — a future
  round wiring §C.7.2 histograms into the per-pass entropy stream
  can drop this primitive in as the per-block loop body without
  re-deriving any C.13 / C.14 formulae. The §C.7.2 entropy
  histogram decode (#799 DOCS-GAP), the per-channel (Y / X / B)
  `non_zeros` read in the varblock driver above this primitive,
  the per-pass NonZeros-grid update, and the per-varblock
  `BlockContext()` derivation remain follow-up work for subsequent
  rounds.

- **Round 150 (2021-FDIS) — Annex I.2.3.8 / Listing I.13 Inverse AFV
  transform composition (`idct::idct_afv`).** Composes the round-147
  `crate::afv::afv_idct` pure-math primitive (Listings I.5 + I.6)
  with two `idct_2d` calls (one at 4×4, one at 4×8) per the
  three-sub-block decomposition of Listing I.13 — yielding the
  full 8×8 sample buffer for `TransformType::Afv0..Afv3`. With
  this wiring the `idct::idct_for_transform` dispatcher routes
  `Afv0..Afv3` to `idct_afv` instead of returning
  `Err(Unsupported)`; all 10 non-DCT branches of Table I.4 are now
  pure-math-complete (Hornuss / DCT2×2 / DCT4×4 / DCT8×4 / DCT4×8
  + AFV0..AFV3). Each AFV variant's sub-block placement is
  controlled by `flip_x = n & 1` / `flip_y = n >> 1` (§I.2.3.8);
  the AFV sub-block additionally mirrors its read coordinates
  (`flip_x == 1 ? 3 - ix : ix` and the iy dual) per the inner
  loop of Listing I.13. Seven new property-style tests cover:
  rejection of non-AFV transforms / wrong lengths; all-zero
  input → all-zero output for all four variants; DC-only input
  → constant `c(0,0)` output (the three DC patches `(c00+c01+c10)
  × 4`, `c00-c01+c10`, `c00-c01` collapse to `4·1`, `1`, `1`
  respectively, with each sub-block's IDCT mapping a DC-only
  cell to a constant sub-block since AFVBasis row 0 = `[0.25;
  16]` and `IDCT_2D` DC-only is constant); dense-AC input →
  every cell written; AFV0↔AFV1 x-axis flip swaps the AFV
  sub-block column reads; AFV0↔AFV2 y-axis flip swaps the 4×8
  sub-block y-band placement; linearity. Test-count delta:
  `+7` (531 → 538).

  **FDIS typo documented in module docs.** Listing I.13's final
  source line reads `samples_4×4(ix, iy)` but the inner loop
  iterates `ix ∈ [0..8)` and `samples_4×4` only has columns
  `0..3`, while the immediately preceding line computes
  `samples_4×8 = IDCT_2D(coeffs_4×8)`. Implementation reads from
  `samples_4×8` per context; the typo is now annotated alongside
  the existing four Annex D / D.3 typos in the project
  FDIS-typo memory.

- **Round 147 (2021-FDIS) — Annex I.2.2 AFV basis + `AFV_IDCT`
  pure-math primitive (Listings I.5 + I.6, p. 76).** New
  `src/afv.rs` module transcribes the orthonormal `AFVBasis[16][16]`
  table from Listing I.5 verbatim and the Listing I.6 cell-sum
  `samples[i] = sum_j coefficients[j] × AFVBasis[j][i]`. Public
  API:
  - `AFV_CELL_LEN: usize = 16` — the §I.2.2 4×4-as-flat-16 cell.
  - `AFV_BASIS: [[f32; 16]; 16]` — verbatim Listing I.5.
  - `afv_idct(coefficients: &[f32]) -> Result<[f32; 16]>` —
    Listing I.6.

  The 256-float transcription is independently verified at the
  table level: row-0 = `[0.25; 16]` (Listing I.5 line 1); row-4 =
  two non-zero entries at columns 1 and 4, both at ±`1/sqrt(2)`,
  zero elsewhere (Listing I.5 line 5); per-row L2 unit-norm
  (orthonormality diagonal); pairwise zero inner product
  (orthonormality off-diagonal); `afv_idct` is linear; one-hot
  coefficient input recovers `AFVBasis[j]` row-for-row;
  `||samples||_2 == ||coefficients||_2` (L2 conservation, an
  orthonormal-basis property). A single transcription typo in any
  of the 256 entries would fail at least one orthonormality sum.

  10 new unit tests + 9 integration tests
  (`round147_afv_idct`); lib tests 521 → 531. Pure-math primitive
  in the same shape as round-89 `dct_quant_weights`, round-95
  `hf_dequant`, round-121 `llf_from_lf`, round-138
  `chroma_from_luma`, round-141 `gaborish`, and round-144 `epf` —
  a future round wiring §I.2.3.8 Inverse AFV transform (Listing
  I.13) into `idct_for_transform` can drop this helper in without
  re-deriving any I.5 / I.6 cells. The Listing I.13 composition
  (the `coeffs_afv` corner-load, the two `IDCT_2D` 4×4 / 4×8
  sub-blocks, the `flip_x` / `flip_y` AFVn flip) remains
  follow-up work because it depends on `idct_2d` for non-square
  blocks plus the AFVn dispatch wiring; the §I.2.2 arithmetic
  core landed in this round unblocks that follow-up.

- **Round 144 (2021-FDIS) — Annex J.3 "Edge-preserving filter"
  pure-math primitive (pages 85–87).** New `src/epf.rs` module
  transcribes the four §J.3 listings as a self-contained pure-math
  primitive: given a triple of three-channel f32 planes (the output
  of round-141 Gaborish on the §I.2.5 + Annex G chain), per-call
  scalar parameters (sigma, step_multiplier, zeroflush,
  position_multiplier_border, channel_scale), and a
  [`frame_header::RestorationFilter`] (Table C.9) for
  `epf_quant_mul` / `epf_sharp_lut[..]` / `epf_sigma_for_modular`,
  this module returns the per-pass output planes Listing J.4
  prescribes. Public API:
  - `distance_step_0_and_1(x, y, b, w, h, x, y, cx, cy, scale)` —
    Listing J.1 `DistanceStep0and1` (the five-pixel cross-shape
    three-channel scaled L1 distance for passes 0 and 1).
  - `distance_step_2(...)` — Listing J.1 `DistanceStep2` (the
    single-sample three-channel scaled L1 distance for pass 2,
    under the literal `(ix, iy) == (0, 0)` reading of the free-
    variable bug — see DOCS-GAP).
  - `weight(distance, inv_sigma, position_multiplier, zeroflush)`
    — Listing J.2 `Weight()` decreasing-function-of-distance
    kernel with the `v <= zeroflush` cutoff.
  - `inv_sigma_for_pass(step_multiplier, sigma)` — Listing J.2's
    pre-computed `step_multiplier × 4 × (sqrt(0.5) - 1) / sigma`
    factor (rejects non-finite or non-positive sigma).
  - `vardct_sigma_from_listing_j3(quantization_width, sharpness,
    &rf)` — Listing J.3's per-varblock sigma derivation with the
    `max(1e-4, ..)` clamp; the modular-mode branch uses
    `rf.epf_sigma_for_modular` directly.
  - `is_border_position(x, y)` — Listing J.2's "either coordinate
    of the reference sample is 0 or 7 IMod 8" predicate driving
    the per-pixel `epf_border_sad_mul` selection.
  - `apply_step_5tap(Pass::Pass1 | Pass::Pass2, ..)` — Listing
    J.4's 5-tap cross-shape kernel pass (passes 1 and 2); the
    distance metric is selected by the `Pass` discriminant.
  - `apply_step_13tap(..)` — Listing J.4's 13-tap diamond kernel
    pass 0 (always using `DistanceStep0and1`).
  - `Pass` — enum picking Pass0 / Pass1 / Pass2 for the dispatch.

  §6.5 Mirror1D boundary handling is reused verbatim from
  round-141 `gaborish::mirror1d`. 36 new unit tests + 12 new
  integration tests (`round144_epf`) pin self-distance-is-zero on
  constant planes for both metrics, per-channel-scale linearity,
  offset symmetry for `DistanceStep0and1`, `DistanceStep2` hand-
  derived spatially-varying-plane case
  (`x:1×40 + y:2×5 + b:0×3.5 = 50`), `Weight()` zero-distance
  returns 1.0 / zeroflush cutoff / position-multiplier scaling,
  Listing J.3 sigma at default `rf` sharpness 0 → 1e-4 clamp and
  sharpness 7 → full quant, the `is_border_position` 8×8 grid
  layout, constant-plane invariance across all three passes, and
  the zero-channel-scale collapse to the uniform mean on a centre
  impulse. Lib tests 485 → 521. Pure-math primitive in the same
  shape as round-89 `dct_quant_weights`, round-95 `hf_dequant`,
  round-121 `llf_from_lf`, round-138 `chroma_from_luma`, and
  round-141 `gaborish` — a future round wiring §J.3 into the
  per-frame restoration-filter pipeline can drop these helpers in
  without re-deriving any of the J.1/J.2/J.3/J.4 listings. The
  per-frame loop (calling each pass for each varblock under the
  right `epf_iters` / per-block sigma / position-multiplier
  conditions with output of pass `i` feeding pass `i+1`), the
  `sigma < 0.3` skip-the-block path, and the `epf_iters > 0` skip
  remain caller responsibilities (deferred to follow-up rounds).
  DOCS-GAP observed in FDIS Listing J.1 `DistanceStep2` (free
  `ix`/`iy` variables — adopted `(ix, iy) == (0, 0)`) and Listing
  J.2 `step_multiplier` array (missing comma between
  `epf_pass0_sigma_scale` and `1`); both surfaced in the
  module-level rustdoc with the adopted reading and rationale, and
  the public API sidesteps the indexing ambiguity by accepting
  `step_multiplier: f32` directly so the wiring round can pick the
  resolution without an API churn.

- **Round 141 (2021-FDIS / 2024-spec) — Annex J.2 "Gabor-like
  transform" pure-math primitive (page 85).** New `src/gaborish.rs`
  module transcribes FDIS §J.2 verbatim: given a per-channel plane
  of f32 samples (the output of §I.2.5 LLF/HF reconstruction + the
  round-138 Annex G chroma-from-luma chain) and the per-channel
  `gab_C_weight1` / `gab_C_weight2` weights carried by
  [`frame_header::RestorationFilter`] (Table C.9), the module applies
  the spec's symmetric 3×3 convolution `(centre = 1, edges = w1,
  corners = w2)`, rescaled uniformly so the nine kernel entries
  sum to 1, with §6.5 `Mirror1D` boundary handling on
  out-of-image references. Public API: `mirror1d(coord, size)`
  (Listing 6.1 iterative form), `sample_mirror(plane, w, h, x, y)`
  (direct §6.5 fetch), `gab_kernel(w1, w2) -> [f32; 9]`
  (materialised normalized kernel in row-major order), `apply_channel`
  (out-of-place per-channel convolution with an interior fast path
  + edge-mirror fallback), `apply_channel_in_place` (single-buffer
  scratch convenience), and `apply_xyb_planes_in_place(x, y, b, w,
  h, &rf)` (the three-channel XYB-pipeline convenience using
  `rf.gab_x_weight*` / `gab_y_weight*` / `gab_b_weight*`). 23 new
  unit tests + 10 new integration tests (`round141_gaborish`) pin
  Mirror1D's identity / first-reflection / single-row collapse
  cases, the default-weight kernel sum-to-one and centre-tap
  (`≈ 0.586`) values, the four-edge / four-corner kernel symmetry,
  identity-kernel pass-through, constant-plane invariance, the
  per-channel impulse response on a 3×3 plane, linearity of the
  convolution operator, single-row mirror-collapse, and the
  per-channel dispatch through `apply_xyb_planes_in_place`. Lib
  tests 462 → 485. This is a pure-math primitive in the same shape
  as round-89 `dct_quant_weights`, round-95 `hf_dequant`, round-121
  `llf_from_lf`, and round-138 `chroma_from_luma`: it lands the
  bit-exact arithmetic so a future round wiring §J.2 into the
  per-frame restoration-filter pipeline can drop it in without
  re-deriving the kernel or the mirror semantics. Does NOT
  implement §J.3 (edge-preserving filter) and does NOT honour the
  `rf.gab` skip — both are the caller's responsibility.

- **Round 138 (2021-FDIS / 2024-spec) — Annex G "Chroma from luma"
  pure-math primitive (Listing G.1).** New `src/chroma_from_luma.rs`
  module transcribes FDIS Annex G (page 73) verbatim: given the
  per-frame [`lf_global::LfChannelCorrelation`] bundle (§C.4.4) and,
  for HF coefficients, the per-64×64-tile factor samples from
  [`lf_group::HfMetadata`]'s `x_from_y` / `b_from_y` channels
  (§C.5.4), the module computes the CfL multipliers `(kX, kB)` and
  applies the Listing G.1 reconstruction `X = dX + kX × Y`,
  `B = dB + kB × Y`, `Y = dY` per sample. Public API:
  `kx_kb_raw(base_x, base_b, colour_factor, x_factor, b_factor)`
  (Listing G.1 lines 1-2), `kx_kb_lf(cfl)` (LF derivation
  `x_factor = x_factor_lf - 127`, `b_factor = b_factor_lf - 127`),
  `kx_kb_hf(cfl, x_factor_hf, b_factor_hf)` (HF derivation from the
  64×64-tile factor sample), `apply_sample` / `apply_lf_sample` /
  `apply_hf_sample` for the per-sample reconstruction, and the
  plane-level `apply_lf_plane_inplace(dx, dy, db, cfl)` (constant
  per-frame `(kX, kB)`) + `apply_hf_plane_inplace(dx, dy, db, w, h,
  x_from_y, b_from_y, cfl)` (per-`tile_x=x/64`/`tile_y=y/64`
  lookup, with a per-tile `(kX, kB)` cache). 20 new unit tests + 11
  new integration tests (`round138_chroma_from_luma`) pin the
  default-bundle multipliers (`kX = 1/84`, `kB = 1 + 1/84`), the
  Y-identity line, the round-trip against the encoder-side
  decorrelation `dX = X - kX × Y`, multi-tile HF plane lookup
  (128×64 → 2 tiles wide, 65×65 → 4 tiles via `div_ceil`), and the
  defensive `colour_factor == 0` rejection on both LF and HF paths.
  Lib tests 442 → 462. This is a pure-math primitive in the same
  shape as round-89 `dct_quant_weights`, round-95 `hf_dequant`, and
  round-121 `llf_from_lf`: it lands the bit-exact arithmetic so a
  future round wiring §F.3 + Annex G into the per-LfGroup VarDCT
  pipeline can drop it in without re-deriving any G.1 formulae.
  Does not handle subsampled chroma (Annex G excludes that case
  outright) and does not drive the per-LfGroup loop (deferred).

- **Round 133 (2021-FDIS / 2024-spec) — §C.7.1 `DecodePermutation()`
  for `used_orders != 0`.** `HfPass::read` now handles the
  non-natural coefficient-order path of Listing C.12: the shared
  "8 clustered distributions D" are read once into a
  `modular_fdis::EntropyStream` (`num_dist = 8`) with its ANS state
  initialised, then each set `used_orders` bit runs the §C.3.2
  Lehmer-code permutation against that same stream. New public
  `coeff_order::decode_permutation_from_stream(br, entropy, hybrid,
  size, skip)` factors the §C.3.2 procedure generically (the same
  algorithm the TOC `permuted_toc` path uses); §C.7.1 supplies
  `size = coefficient_count(order)` and `skip = size / 64`, yielding
  `order[i] = natural_coeff_order[nat_ord_perm[i]]`. `HfPass::read`
  no longer returns `Error::Unsupported` for `used_orders != 0`.
  Adds `get_context` + `lehmer_to_permutation` unit coverage and
  rewrites the two former `hf_pass` `Unsupported` tests to assert the
  stream-read path is now taken.

- **Round 129 (2021-FDIS / 2024-spec) — per-varblock LF→LLF
  composition glue (§I.2.5 plumbing).** Three new public functions
  in `vardct` that compose the round-121
  [`llf_from_lf::llf_from_lf`] pure-math step with a single
  channel's dequantised LF samples for a single varblock placement:

  * `vardct::extract_lf_subblock(lf_samples, lf_width, lf_height,
    bx, by, t)` — extracts the `cy × cx` LF sub-block at varblock
    origin `(bx, by)` in row-major order, per FDIS §I.2.5 prose
    "the corresponding X/8 × Y/8 samples from the dequantized LF
    image". Returns `Err(InvalidData)` on dim-mismatch, origin
    overflow, or varblock extending past the LF grid (defensive
    bounds-checking before the indexing).
  * `vardct::compose_lf_to_llf_block(lf_samples, lf_width,
    lf_height, bx, by, t)` — `extract_lf_subblock` + `llf_from_lf`
    in one call, returning the `cy × cx` LLF coefficient block of
    the top-left of an HF varblock.
  * `vardct::compose_lf_to_llf_block_3ch(&LfDequantOutput, bx, by,
    t)` — convenience wrapper that invokes the per-channel helper
    once for each of the three colour channels (X, Y, B) when no
    channel is subsampled (the common case where §F.2 adaptive LF
    smoothing applied); rejects mismatched per-channel dims with a
    clear `InvalidData` message pointing the caller at the
    per-channel `compose_lf_to_llf_block` for the subsampled case.

  24 new tests (15 unit in `src/vardct.rs` + 9 integration in
  `tests/round129_compose_lf_to_llf.rs`). Covers DCT8×8 / DCT16×16
  / DCT32×32 squares, all six DCT16×8-class rectangles (DCT16×8,
  DCT8×16, DCT32×8, DCT8×32, DCT32×16, DCT16×32), the nine non-DCT
  pass-through transforms (Hornuss / DCT2×2 / DCT4×4 / DCT4×8 /
  DCT8×4 / AFV0..AFV3), every kind of out-of-bounds varblock
  placement (x-only, y-only, both, and DCT32×32 at the only
  fitting origin), `LfDequantOutput` subsampling rejection, and
  byte-exact agreement with the hand-derivable `dc * ScaleF(cy,
  bheight, 0) * ScaleF(cx, bwidth, 0)` formula for every
  rectangular transform on a constant input.

  This is the **geometry glue** between rounds 12/13 (per-LfGroup
  LF dequant + smoothing) and rounds 91+/95 (HF coefficient ANS
  decode + HF dequantisation). A future round wiring the §F.x
  pipeline into `decode_codestream` can drop these helpers in as
  the per-varblock loop body without re-deriving any LF→LLF
  geometry or §I.2.5 prose mechanics. Total lib tests: 422 → 437
  (+15); total integration test files: 41 → 42 (+1).

  Round 129 also intentionally **does not** chase the
  `noise-64x64-lossless` sample-194 wp_pred8 = 717 vs spec
  divergence: the trace doc retired 2026-05-06 still has no
  replacement in `docs/image/jpegxl/` per the `project_jpegxl_
  pixel_blocked` memory note (DOCS-GAP unchanged across r126 and
  r129). The deep-trace plumbing from r126 remains the stable
  baseline for the future Specifier round.

- **Round 126 (2021-FDIS) — Self-correcting WP deep-trace plumbing
  + sample-194 hand-derivation against Listings E.1/E.2/E.3.** New
  `WP_DEEP_TRACE` + `WP_DEEP_TRACE_ARMED` thread-locals in
  `modular_fdis` capture the 20-entry intermediate snapshot
  (`subpred[0..4]`, `err_sum[0..4]`, post-shift `weight_shifted[0..4]`,
  `sum_weights_pre`, `log_weight`, `sh`, `sum_weights_post`, `nn8`,
  `ww8`, `pred_pre_clamp`, `clamped_flag`) for the trace-target
  sample. The existing `LEAF_PICK_TRACE_WP` only exposes
  `(te_w, te_n, te_nw, te_ne, w8, n8, nw8, ne8, wp_pred8,
  max_error)` — round 126 fills in the missing nn8/ww8 + Listing
  E.1/E.2/E.3 internals so a by-hand FDIS re-derivation against
  pinned ground-truth is possible.

  New test `tests/r126_wp_intermediates_at_194.rs` (~150 lines,
  2 tests + a docstring with the full hand-derivation). Pins:
  `wp_pred8 = 717` at the `noise-64x64-lossless` sample 194
  (y=3, x=2, channel 0); the 20-entry deep trace; the 3-plane
  first-divergence scan vs `expected.png`. The hand-derivation
  in the module docstring proves that NEITHER the subpred[3]
  sign knob NOR the `s_init - 1` knob (the two FDIS-vs-current
  deviations round 32 swept independently) can produce a
  prediction in `[709..716]` from the captured neighbour state.
  The fix must come from somewhere else — most likely a
  state-evolution bug in `sub_err` or a `WpHeader` parameter
  mismatch. Round 126 also tried the FDIS-literal sub_err
  formula (`abs(((p_i + 3) >> 3) - true_value)` per FDIS line
  6832 vs the legacy `(abs(p_i - tv*8) + 3) >> 3`); the noise
  fixture's `wp_pred8` at sample 194 was unchanged, but the
  synth_320 drift-bisect fixture regressed (first drift moved
  from y=24,x=14 to y=11,x=104), so the change is reverted in
  this round and parked for the docs-collaborator behavioural
  trace promised in `project_jpegxl_pixel_blocked`.

  Net deliverable: deeper diagnostic plumbing + a stable pinned
  baseline for the next round to compare hypotheses against.
  Seven small lossless fixtures + synth_320 baselines untouched;
  the noise fixture's plane[0] first-mismatch boundary remains
  at linear index 194 (`dec=35` vs `exp=34`).

- **Round 121 (2021-FDIS / 2024-spec) — §I.2.5 LLF-from-LF
  pure-math step (Listings I.15 + I.16)**. New `src/llf_from_lf.rs`
  (~500 LOC + 28 unit tests + 16 integration tests in
  `tests/round121_llf_from_lf.rs`) lands the bridge from §F.2's
  dequantised+smoothed LF samples into the top-left LLF coefficient
  block of each HF varblock — the step the trailing prose of
  §F.2 hands off to §I.2.7 (renumbered §I.2.5 in the 2021 FDIS).
  
  Public API: `scale_i8(n, u)`, `scale_d8(n, u)`, `scale_i(n, u)`,
  `scale_d(n, u)`, `scale_c(n_big, n_small, x)`,
  `scale_f(n_big, n_small, x)` (FDIS Listing I.15 closed-form
  helpers); `dct_1d(input) -> Result<Vec<f32>>` (FDIS §I.2.1
  forward 1-D DCT, sizes 1..=32); `dct_2d(samples, rows, cols) ->
  Result<Vec<f32>>` (§I.2.2 Listing I.3 forward 2-D DCT, algorithmic
  inverse of [`idct::idct_2d`]); `llf_dims(t) -> (u32, u32)`
  (LF-block dims per `TransformType`); `llf_from_lf(input, t) ->
  Result<Vec<f32>>` (Listing I.16 verbatim, including the non-DCT
  pass-through cases for Hornuss / DCT2×2 / DCT4×4 / DCT4×8 /
  DCT8×4 / AFV0..3).
  
  44 new tests pin: (a) the Listing I.15 closed forms — I8(8, 0)
  = sqrt(0.5)/2, D8 = 1/(N·I8), the N=8 branch of I/D, C(N, N, x)
  = 1, C reciprocal-on-swap, ScaleF(1, 8, 0) = 1.0 (DCT8×8 corner
  identity), (b) the §I.2.1 1-D forward DCT formula via the
  unit-impulse closed form and the constant-signal DC-only result,
  (c) byte-exact LLF blocks for DCT8×8 (single-cell identity),
  DCT16×16 with both constant-block and impulse-block inputs
  (`out[y·2+x] = 0.25 · SF(2,16,y) · SF(2,16,x)`),
  DCT16×8 / DCT8×16 rectangular paths, DCT32×32 dimension
  contract, and the non-DCT pass-through across all nine
  single-8×8-block transforms.
  
  `dct_2d` ↔ `idct::idct_2d` round-trip verified at 4×4 to f32
  epsilon, confirming the forward DCT is the precise algorithmic
  inverse of the round-12 IDCT.

- **Round 95 (2021-FDIS / 2024-spec) — §F.3 HF dequantisation
  pure-math step**. New `src/hf_dequant.rs` (~310 LOC + 13 unit
  tests) implements the FDIS p. 72 Annex F.3 HF coefficient
  dequantisation formula verbatim: Listing F.2 bias-adjust
  (`*= quant_bias[c]` for `|q| <= 1`, `-= quant_bias_numerator /
  quant` otherwise), per-block `HfMul` multiplier, per-channel
  `0.8^(x_qm_scale - 2)` / `0.8^(b_qm_scale - 2)` factor (Y
  channel exempt), and the §C.6.2 per-`(channel,
  transform_type, coeff_index)` dequant-matrix entry from the
  round-89 `dct_quant_weights::DequantMatrixSet`.

  Public API: `bias_adjust(quant: i32, channel: usize, oim:
  &OpsinInverseMatrix) -> f32`, `QmScaleFactors::for_frame(&FrameHeader)`,
  `QmScaleFactors::for_channel(channel) -> f32`,
  `dequant_hf_coefficient(quant, channel, hf_mul,
  dequant_matrix_entry, oim, qm) -> f32`,
  `dequant_hf_pre_matrix(...)` (partial product helper).

  10 new integration tests
  (`tests/round35_hf_dequant.rs`) pin Listing F.2 branch
  boundaries (zero, ±1, |q|>1 subtractive bias sign-preservation),
  the FDIS default `quant_bias_numerator = 0.145` fixed-point
  `quant=2 → 1.9275`, the `0.8^(u(3) - 2)` exponent sweep, and
  the cross-module composition against
  `materialise_default_dequant_set()` for X / Y channels at the
  DCT8×8 corner cell. Y channel verified to skip the qm-scale
  factor; X channel under default `x_qm_scale = 3` verified to
  pick up a 0.8 factor.

  Made `FrameHeader::default_with` `pub(crate)` (was private) so
  the new `hf_dequant` unit tests can construct a default
  `FrameHeader` without going through bit-stream parsing.

  Round 95 lands the bit-exact F.3 arithmetic so the future
  round that wires the per-block ANS coefficient decode (the
  round-90 followup blocked on the shared 8-cluster ANS stream
  + §C.7.2 histograms) can drop the integer ANS reader on top
  without re-deriving any formulae. CfL (Annex G) and IDCT
  (Annex I.2) still chain afterwards.

- **Round 90 (2021-FDIS / 2024-spec) — HfPass + PassGroup HF
  structural parsers**. Three new modules surface the §C.7.1 /
  §C.7.2 HfPass bundle and the §C.8.3 PassGroup HF entry-points,
  preparing the HF coefficient decode pipeline for the per-block
  ANS-stream wiring scheduled for round 91+.

  New `src/coeff_order.rs` (~430 LOC + 12 tests): §I.2.4 natural
  coefficient ordering for every `OrderId` 0..=12 (Table I.1).
  Builds the `LLF` prefix sorted by `y × bwidth + x` followed by
  the `HF` tail sorted by `(key1, key2)` per Listing I.14. Public
  API: `OrderId`, `varblock_size_for_order`, `natural_coeff_order`,
  `coefficient_count`, `order_id_for_transform`,
  `COEFFICIENTS_PER_ORDER`.

  New `src/hf_pass.rs` (~290 LOC + 7 tests): §C.7.1 Listing C.12
  parser. Reads `used_orders = U32(Val(0x5F), Val(0x13), Val(0),
  Bits(13))`. The `used_orders == 0` fast path materialises all 13
  natural orders directly per the listing's `else` branch.
  `used_orders != 0` returns `Error::Unsupported` — the permutation
  reads need the shared 8-cluster ANS stream that §C.7.2 histograms
  also feed; wiring that shared stream is round-91 work. Exposes
  `num_histogram_distributions = 495 × num_hf_presets ×
  nb_block_ctx` so the next round knows the §C.7.2 read count
  up-front. Also exposes `read_hf_pass_sequence` for the per-pass
  loop.

  New `src/pass_group_hf.rs` (~460 LOC + 18 tests): §C.8.3 first
  line + Listing C.13. Reads `hfp = u(ceil(log2(num_hf_presets)))`,
  validates `hfp < num_hf_presets`, computes
  `histogram_offset = 495 × nb_block_ctx × hfp`. Verbatim
  transcriptions of `block_context`, `non_zeros_context`,
  `coefficient_context`, `predicted_non_zeros`, plus the two
  64-element `CoeffFreqContext` / `CoeffNumNonzeroContext` ladder
  tables as `pub const` arrays. The actual per-block ANS
  coefficient decode loop defers to a later round (it requires the
  shared per-pass ANS stream from §C.7.2).

  New integration suite `tests/round34_hf_pass_pass_group_hf.rs`
  (12 tests) exercises the typed surface end-to-end at the
  structural level — HfPass `used_orders == 0` parse + all 13
  natural orders, §C.8.3 hfp range checks, BlockContext default-
  map paths, NonZerosContext continuity at the
  `predicted == 8` boundary, CoefficientContext with the listed
  ladder constants, PredictedNonZeros four-arm dispatch table.

  Test delta: +49 tests (332 → 381 lib tests; new integration
  suite contributes 12 more). No fixture-level pixel decode
  changes; the seven small lossless fixtures continue to decode
  pixel-correct, and the two committed VarDCT fixtures still hit
  their existing round-13 deferral gate (next round's HF dequant
  + per-block decode flips that gate).

  Spec gap: none new. Listing C.12 / Listing C.13 / Listing I.14
  / Table I.1 are unambiguous on the round-90 contract scope.

  Followups (round 91+): (a) shared per-pass 8-cluster ANS stream
  init, (b) `used_orders != 0` DecodePermutation reads, (c)
  §C.7.2 histogram read (495 × num_hf_presets × nb_block_ctx
  clustered distributions), (d) per-block coefficient decode loop
  per the C.8.3 prose right after Listing C.13, (e) §F.3 HF
  dequantisation gluing the round-89 dequant matrices to the
  newly decoded coefficients.

- **Round 89 (2024-spec) — `GetDCTQuantWeights` + Table I.6 default
  dequantization-matrix materialisation** (parent-dispatch r89). New
  `src/dct_quant_weights.rs` (~1k LOC + tests) transcribes the
  ISO/IEC 18181-1:2024 §I.2.4 / §I.2.5 + Table I.4 + Table I.6
  listing block from page 58-60 of the published core PDF:

  - `mult(v)` — spec `Mult` piecewise function
    (`1+v if v > 0 else 1/(1-v)`).
  - `interpolate(pos, max, bands)` — spec `Interpolate` with the
    2024 corrected `A * pow(B/A, frac_index)` form. Includes
    defensive clamping when `pos == max` (would otherwise index
    past `bands.size() - 1`).
  - `compute_dct_weights(params, x_dim, y_dim)` — spec
    `GetDCTQuantWeights` per the post-typo-fix 2024 listing
    (bands loop closes BEFORE the weights matrix double-loop,
    correcting the FDIS 2021 PDF's nested-loop bug).
  - `materialise_weights_for_dct_select(bundle, channel, X, Y)` —
    per-mode (DCT, DCT4, DCT2, Hornuss, DCT4x8, AFV)
    weights-matrix dispatch per §I.2.4 page 58 prose +
    Listing C.11 for AFV.
  - `materialise_dequant_for_channel(bundle, channel, X, Y)` —
    element-wise reciprocal of the weights matrix per
    §I.2.4 last paragraph. Validates the
    "no non-positive or infinity" spec invariant.
  - `materialise_default_dequant_set()` — the full 17-slot ×
    3-channel default set per Table I.6 (page 60),
    transcribed verbatim including the `SeqA` / `SeqB` /
    `SeqC` abbreviated sequences from the spec footnote and
    the `dct4x4_params` constant for slots 3 (DCT4×4) and 10
    (AFV).
  - `weights_matrix_dims_for_slot(slot)` — Table I.4 page 57
    dimensions lookup (0..=16).
  - `slot_for_transform(t)` — `TransformType` (Table C.16
    0..=26) → Table I.4 slot (0..=16) mapping; multiple
    transforms share a slot (e.g. DCT16×8 and DCT8×16 both
    map to slot 6).

  Test count: 26 new tests (15 unit tests in
  `src/dct_quant_weights.rs` + 11 integration tests in
  `tests/round33_dct_quant_weights.rs`). Every cell of every
  channel of every default slot is verified positive-finite per
  the §I.2.4 invariant. Spot-checks include:
  - DCT8×8 slot 0 channel 0 (0,0) cell = 1 / 3150.0 (reciprocal of
    Table I.6 row-0 head).
  - Hornuss slot 1 (0,0) cell = 1.0 (spec sets weights(0,0) = 1).
  - AFV slot 10 8×8 fully populated (Listing C.11 covers all 64
    cells across the freqs interpolation + weights4x8 + weights4x4
    fills).

  Spec-listing typo notes (recorded in module doc-comment):
  - FDIS 2021 PDF Listing C.10 has the `for (y, x) { ... }`
    weights double-loop INSIDE the `for (i = 1; i < len; i++)`
    bands loop — would compute the matrix `len - 1` times. The
    2024 published edition (`docs/image/jpegxl/
    ISO_IEC_18181-1-JPEG-XL-Core-2024.pdf` page 58) corrects this.
    Module follows the 2024 form.
  - 2024 `Interpolate` drops `len` (uses `bands.size()`) and
    writes `pow(B / A, frac_index)` instead of FDIS 2021's
    `A * (B / A)^frac_index`. Mathematically identical.

  SPECGAP recorded: DCT2 cell (0, 0) is not assigned by the spec
  listing block (page 58). Implementation fills it with
  `params(c, 0)` (same value used for `i == 0` neighbours) so the
  dequant reciprocal is finite. The 6-rectangle assignments cover
  62 of 64 cells, plus (1, 1); (0, 0) is the only unmentioned
  position. Recommend a spec clarification.

  Unblocks: downstream HF coefficient dequantisation per §F.3 on
  the HfGlobal `u(1) == 1` default-encoding fast path. The
  non-default branch's `RAW` encoding mode still requires a
  modular sub-bitstream decode (deferred to round 90+ alongside
  the §F.3 wiring).

  Spec citations: ISO/IEC 18181-1:2024 page 58 (Listing for
  `Interpolate` / `Mult` / `GetDCTQuantWeights`), page 59
  (Listing C.11 AFV weights + per-mode prose), page 60
  (Table I.6 default matrix parameters), page 57 (Table I.4
  weights-matrix dimensions). Cross-referenced against ISO/IEC
  FDIS 18181-1:2021 PDF (extractable) Listing C.10 / Table C.18
  / Table C.20 (the 2021 equivalents).

  Fixture count remains 7 pixel-correct lossless small fixtures
  (no change — round 89 is upstream of the pixel-decode flow;
  HfGlobal default-encoding parsing remains unchanged in
  behaviour).

- **Round 77 (2024-spec) — animation-3frame SPECDIFF audit + docs
  citation.** Two new audit-grade integration tests
  (`tests/r77_animation_3frame_specdiff.rs`) characterise the
  `docs/image/jpegxl/fixtures/animation-3frame/input.jxl` fixture
  (cjxl 0.12.0, 78 B, 3 RGB Regular Modular frames of 32×32 with
  `have_animation = 1`). The probe-level path is correct
  (`probe_fdis` recovers SizeHeader + ImageMetadata with
  `have_animation = true` + AnimationHeader populated); the
  decode-level path remains blocked on a real spec-edition split
  between ISO/IEC 18181-1:**2021** FDIS Table C.9 (which our
  `RestorationFilter::read` follows; no leading `all_default`
  field) and the published **2024** Table J.1 (which prepends an
  `all_default Bool()` to the bundle plus a `u(32)` "(ignored)"
  field after `epf_channel_scale`). Bit-trace bisect (recorded in
  the test file's module docs):
  - The two-bit RF SPECDIFF lifts our FrameHeader bit count from
    39 to 40 for the animation fixture, which lets `permuted_toc
    + pu0` correctly land the TOC entry U32 at byte 11 of the
    codestream; that read yields `entry value = 16`, matching the
    libjxl trace's `total_bytes = 16`.
  - The seven currently-pixel-correct lossless fixtures were
    encoded by cjxl 0.11.1 against the 2021 FDIS layout and do
    NOT include the leading `all_default` bit; landing the
    2024-Table-J.1 fix straightforwardly breaks
    `alpha-64x64.jxl`. The audit recommendation (recorded in the
    test docs) is to re-encode the seven fixtures with cjxl
    0.12.0+ before applying the 2024-spec fix uniformly. This is
    a docs-collaborator follow-up — there is no codestream-level
    edition tag, so a single-pass parser cannot dispatch between
    the two RF layouts without a heuristic.
  - Spec citations: ISO/IEC 18181-1:2024 Table J.1
    (`docs/image/jpegxl/ISO_IEC_18181-1-JPEG-XL-Core-2024.pdf`
    page 70) and ISO/IEC FDIS 18181-1:2021 Table C.9
    (pdftotext-extractable lines 4088-4101). Trace fixture at
    `docs/image/jpegxl/fixtures/animation-3frame/trace.txt`.

  Fixture count remains 7 pixel-correct lossless small fixtures
  (no change). Test count grows by 2 (audit harness).

### Changed

- **Round 32 (2024-spec) — `noise-64x64-lossless` pixel-divergence
  bisected to the Self-correcting weighted predictor at the first
  `y >= 2, x >= 2` sample whose `predictor == 6`; root cause
  localised, fix deferred pending a libjxl-trace doc that this
  workspace does not yet ship.** The fixture count therefore stays
  at 7 pixel-correct lossless fixtures (status quo). No source-file
  semantic changes this round; the diagnostic harness used to
  bisect was removed before commit and the regression set remains
  green.

  Round 31 left the noise fixture as a "decodes without EOF, but
  pixels diverge from expected.png starting at plane[0] sample
  194" follow-up. Round 32 reproduced that divergence and pinned
  it down further:

  - The first divergence is at plane[0] (y=3, x=2) — the FIRST
    sample whose predictor is `6 (Self-correcting)` and which has
    the full set of WP neighbours `N, W, NW, NE, NN, WW` populated
    (i.e. `y >= 2 && x >= 2`). The prior `predictor == 6` samples
    in rows `y = 0` and `y = 1` all decoded pixel-correct because
    their WP path takes the `NN does not exist → NN = N`
    fall-back. Two `predictor == 6` samples on row `y = 2` also
    decoded correctly because `WW = W` was used (the bug requires
    `WW ≠ W`, i.e. `x >= 2`).
  - At sample 194 the WP machinery produces `wp_pred8 = 717`
    (Listing E.3 weighted sum). The spec rounding `(wp_pred8 + 3)
    >> 3` then yields `p = 90`, giving `v = diff + p = -55 + 90
    = 35` — but `expected.png` says `34`. So `wp_pred8` is 1 too
    high modulo the rounding (any value in `[709..716]` would give
    `p = 89` and thence `v = 34`). The MA-tree leaf, the decoded
    token, the diff `-55`, and `wp_max_error` all match what the
    neighbour state legitimately implies — the discrepancy is
    purely in the WP weighted sum.
  - Bisected against `WP_ROUND_BIAS ∈ {0..=7}`, `s_init ∈
    {(sum_weights >> 1) - 1, (sum_weights >> 1), sum_weights, 0}`,
    the `subpred[3]` sign (FDIS `N + …` vs. round-3 code `N - …`),
    and the clamp condition (`<= 0` vs `>= 0`). Every alternative
    either re-introduces an EARLIER divergence (samples 68, 79,
    142) on the noise fixture, OR breaks one of the seven
    currently-pixel-correct lossless fixtures. So the bug is NOT
    in any of the dimensions our spec text exposes a knob for.
  - Suspected residual root cause: a subtle interaction between
    the FDIS `error2weight` formula's outer `>> shift` step (only
    in the 2024 published edition and the round-3 code; absent
    from FDIS 2021 literal text), the four sub-predictor weights,
    and the final `s × ((1 << 24) Idiv sum_weights) >> 24`
    division. Most likely the libjxl reference uses an `s_init`
    formula that depends on the **shifted** vs **unshifted**
    `sum_weights` in a way the FDIS spec text does not disclose.
    Resolving this needs either (a) a behavioural trace of the
    libjxl WP path on the noise fixture at sample 194 captured by
    the docs collaborator, or (b) the docs collaborator's
    promised `docs/image/jpegxl/libjxl-trace-reverse-engineering.md`
    section on §H.5.2 Sub-predictions (referenced in the
    `project_jpegxl_pixel_blocked` memory note, but the file does
    not yet exist in `docs/image/jpegxl/`).

  Round-32 scope therefore closes with the bisect finding above
  recorded and the regression set green. No `.gitignore` / Cargo
  changes; no API surface deltas. The §F.3 zero-pad fix from
  round 31 stays in place and `noise-64x64-lossless` continues to
  decode-complete (just with non-byte-exact pixels).

  Spec citations: FDIS Annex E.1 (Sub-predictions, Listing E.1),
  E.2 (Prediction weights, Listing E.2), E.3 (Prediction, Listing
  E.3), and Table H.3 row `predictor == 6` (`(prediction + 3)
  >> 3`).

### Added

- **Round 31 (2024-spec) — §F.3 zero-pad uniformly applied to the
  single-TOC-entry LfGlobal fast path; noise-64x64-lossless now
  decodes without EOF** (parent-dispatch "r16" option A). One
  narrow `src/lib.rs::decode_codestream` delta:

  - Pre-round-31, when `num_groups == 1 && passes == 1 &&
    toc.entries.len() == 1`, the decoder routed `LfGlobal::read`
    through the non-padding main `BitReader` (`pad_eof_with_zeros
    == false`). The other LfGlobal path already used
    `BitReader::new_section` (which implements FDIS §F.3's
    section-bit-budget + zero-pad rule). For six of the seven small
    lossless fixtures the entire LfGlobal section had enough
    trailing slack that the read never touched the padding region;
    `noise-64x64-lossless` (`cjxl -d 0 -e 7`, 64×64 high-entropy RGB
    Modular, MA tree `nodes=167 leaves=84`) does NOT — its
    per-pixel ANS / hybrid-uint refill loop on the final samples
    reaches a few bits past the byte budget that the spec says must
    read as zero. Pre-round-31 the non-padding reader errored
    instead → `InvalidData("unexpected end of JXL bitstream")`.

  - The fix collapses both LfGlobal-read branches into one path
    that always uses `BitReader::new_section` against the
    `toc`-declared section byte range. This makes the single-section
    fast path bit-for-bit equivalent to the multi-section path on
    its real-data prefix, and applies §F.3 zero-pad uniformly.

  Spec citation: FDIS §F.3 first paragraph — "When decoding a
  section, no more bits are read from the codestream than 8 times
  the byte size indicated in the TOC; if fewer bits are read, then
  the remaining bits of the section all have the value zero."

  Test added: `tests/r31_noise_lossless.rs` with two cases —
  `noise_64x64_lossless_decodes_without_eof_error` (locks the
  shape of the post-fix `VideoFrame`: 3 RGB planes, stride=64,
  data.len()=4096 each) and `pre_round31_seven_lossless_fixtures_
  still_decode` (regression sentinel: the seven pre-round-31
  fixtures all decode successfully under the unified path).
  Committed fixture pair under `tests/fixtures/`:
  `noise_64x64_lossless.jxl` (13 505 B) +
  `noise_64x64_lossless_expected.png` (12 505 B, 8-bit RGB PNG).

  Known limitation NOT fixed this round: while
  `noise-64x64-lossless` now decode-completes (vs hard-EOF), the
  produced pixels are not yet byte-identical to `expected.png`.
  The first divergence is plane[0] (R) at (2, 3) — i.e. samples
  0..193 of plane 0 match, and from sample 194 on ~98 % of samples
  diverge. The divergence point is deterministic and well within
  the section's real-byte budget, so the §F.3 fix is independent
  of the residual pixel-divergence. Suspected root cause: a
  latent state-evolution bug in either the MA-tree leaf decode
  with `num_contexts > 16` (the leaf-stream `EntropyStream`'s
  cluster_map is 84 → 3 clusters here, vs ≤ 6 → ≤ 4 in every
  other lossless fixture), the Self-correcting WP state on
  high-entropy neighbour history, or the hybrid-uint extra-bits
  path for large `n_extra` values. Deferred to round 32 — needs
  the round-24-style per-cluster trace replayed against the
  cleanroom Python reference at ~30 distinct bit positions across
  the 108 kbit symbol stream.

  Docs gap noted: `docs/image/jpegxl-cleanroom/reference-impl/`
  (referenced in the round-31 brief as the place to bisect
  against) does not yet exist; the round-30 deferral note pointed
  at it as a future bisect target. The §F.3 fix landed without
  needing it — pure spec-text bisect against FDIS §F.3 was
  sufficient. The reference-impl directory would still be useful
  for the residual pixel-divergence bisect; ask the docs
  collaborator to populate it for round 32.

- **Round 30 (2024-spec) — bit-depth-16 RGB pixel-correct decode +
  16-bit LE plane-pack convention** (parent-dispatch "r15" option A).
  Lifts the fixture count from 6 to 7 by adding `bit-depth-16`
  (`docs/image/jpegxl/fixtures/bit-depth-16/input.jxl`, 421 B,
  64×64 RGB lossless Modular at `bits_per_sample = 16`) and
  documents the wider-than-8-bit pack convention forced on us by
  `oxideav-core` 0.1.x's bit-depth-less `VideoPlane`.

  Two narrow `src/lib.rs::decode_codestream` deltas:

  1. **Bit-depth gate widened.** The pre-round-30 hard reject
     `metadata.bit_depth.bits_per_sample != 8` now accepts
     `bps ∈ 1..=16`. The XYB and YCbCr branches (FDIS Annex L.2.2 /
     L.3) still hard-require `bps == 8` because their dequantisation
     lattice is calibrated against the 8-bit output range — a
     specific `Error::Unsupported("jxl decoder (round 30): XYB
     high-bit-depth (bps={...}) deferred")` now precedes the
     transform call. Float (`float_sample == true`) and `bps > 16`
     remain unsupported.

  2. **Pass-through plane pack dispatches on `bps`.** The previous
     loop unconditionally clamped each `i32` sample to `[0, 255]`
     and pushed one byte per sample with `stride == width`. The
     new loop:
     - `bps ≤ 8` — unchanged: 1 byte/sample, `stride == width`,
       sample clamped to `[0, 2^bps - 1]`.
     - `9 ≤ bps ≤ 16` — 2 bytes/sample **little-endian**,
       `stride == width × 2`, sample clamped to `[0, 2^bps - 1]`,
       packed via `u16::to_le_bytes`.

     The LE-pack choice is documented in
     `crates/oxideav-jpegxl/README.md` under "Plane byte layout"
     (new section) so that downstream consumers (`cli-convert` /
     etc.) know how to reinterpret a wide plane as `&[u16]`. PNG's
     RFC 2083 §2.1 ships big-endian 16-bit samples; we deliberately
     pick LE so a `bytemuck::cast_slice::<u8, u16>` on a
     little-endian host is a zero-cost view (vs forcing a per-sample
     swap).

  Test count: `tests/round30_bit_depth_16.rs` adds 3 tests
  (`bit_depth_16_rgb_pixel_correct_vs_expected_png` — full 64×64×3
  16-bit byte-for-byte match against the committed
  `bit_depth_16_expected.png`;
  `bit_depth_16_le_pack_convention_self_consistent` — invariant
  check on stride/length/round-trip;
  `pre_round30_8bit_fixtures_still_byte_packed` — regression
  sentinel for the four pre-existing 8-bit byte-packed fixtures).
  Committed fixture pair under `tests/fixtures/`:
  `bit_depth_16.jxl` (421 B) + `bit_depth_16_expected.png`
  (375 B, 16-bit RGB PNG).

  Cross-checked against `djxl v0.11.1` as a black-box oracle (PPM
  output → byteswap BE→LE → byte-equal to our planes). Crate now
  decodes 7 small lossless Modular fixtures pixel-correct vs
  `expected.png` (was 6): pixel-1x1, gray-64x64,
  gradient-64x64-lossless, palette-32x32, grey_8x8_lossless,
  alpha-64x64, **bit-depth-16**.

  Spec citations: FDIS Annex A.6 + Table A.22
  (`bit_depth.bits_per_sample` bundle), Annex G.1.3 (Modular
  channel-order rule — colour channels share the global
  `bits_per_sample`, no per-channel bit-depth split for kModular
  RGB), PNG RFC 2083 §2.1 (PNG ships 16-bit big-endian, so our
  reference-PNG read uses `u16::from_be_bytes`).

  Docs gaps identified probing adjacent fixtures during round 30:
  `noise-64x64-lossless` (13.5 KB, `nodes=167 leaves=84` per
  trace.txt) still fails inside `LfGlobal::read` with "unexpected
  end of JXL bitstream" — large MA-tree decode path likely
  mis-computes a hybrid-uint extra-bits count for a high-context
  leaf; deferred to round 31. `vardct-256x256-d1` / `d3` and
  `noise-feature-256x256` fixtures all hit independent VarDCT
  pipeline gaps and are unrelated to round 30.

- **Round 29 (2024-spec) — alpha-64x64 RGBA pixel-correct decode +
  ISOBMFF signature-strip fix** (parent-dispatch "r14" option A).
  Two narrow lib-level fixes in `src/lib.rs::decode_one_frame` /
  `decode_codestream` unblock the docs cleanroom `alpha-64x64`
  4-channel Modular lossless fixture (`docs/image/jpegxl/fixtures/
  alpha-64x64/input.jxl`, 86 B) for pixel-exact decode against the
  committed `expected.png` (8-bit RGBA, 64×64):

  1. **ISOBMFF `FF 0A` strip.** The jxlc/jxlp box payload IS a JXL
     codestream and therefore begins with the 2-byte `FF 0A`
     codestream signature (FDIS Annex B.1). The RawCodestream branch
     already stripped those 2 bytes before handing off to
     `decode_codestream`; the ISOBMFF branch did NOT. The result was
     a 16-bit misalignment at the `SizeHeader::read` parse that
     cascaded into apparently-unrelated downstream failures
     (`bit-depth-16` tripped `JXL permutation: LZ77-enabled TOC
     sub-stream not supported` because the TOC `permuted` flag bit
     parsed as 1 instead of 0). Now the ISOBMFF branch validates the
     `FF 0A` prefix and strips it symmetric with the raw path. A new
     unit test wraps `gradient-64x64-lossless` in a minimal ISOBMFF
     (signature + ftyp + jxlc) and asserts plane-by-plane equality
     vs. the raw decode (`tests/round29_alpha_rgba_pixel.rs::
     isobmff_wraps_raw_codestream_decodes_identically`).

  2. **Extra-channel mapping.** The post-Modular channel-count check
     `n_chans != expected_chans` rejected RGBA Modular frames
     because the Modular decoder lays out colour and extra channels
     in a flat array of length `expected_chans + num_extra_channels`
     (FDIS Annex G.1.3 colour-then-extras channel-order rule). The
     check now also accepts the with-extras length and emits a
     trailing VideoFrame plane per extra channel. For
     `alpha-64x64` this maps directly to 4 RGBA planes; for
     hypothetical multi-extra fixtures (depth, spot colour, …) the
     same path extends N-ways. The XYB-encoded / YCbCr branches are
     unchanged — those still require exactly 3 colour channels and
     fall through if extras are present (round-30+ work).

  Test count: `tests/round29_alpha_rgba_pixel.rs` adds 3 tests
  (`alpha_64x64_rgba_pixel_correct_vs_expected_png` — full 64×64×4
  byte-for-byte match; `five_pre_round29_fixtures_still_pass` —
  regression sentinel for pixel-1x1 / gray-64x64 / gradient-64x64 /
  palette-32x32 / grey_8x8_lossless; `isobmff_wraps_raw_codestream_
  decodes_identically` — synthetic ISOBMFF wrap of
  gradient-64x64). Committed fixture pair under `tests/fixtures/`:
  `alpha_64x64.jxl` (86 B) + `alpha_64x64_expected.png` (283 B).

  Crate now decodes 6 small lossless Modular fixtures pixel-correct
  vs `expected.png` (was 5): pixel-1x1, gray-64x64,
  gradient-64x64-lossless, palette-32x32, grey_8x8_lossless,
  **alpha-64x64**.

  Spec citations: FDIS Annex B.1 (codestream signature),
  Annex G.1.3 (channel order), Annex A.6 + A.9 + Table A.22
  (ImageMetadata + ExtraChannelInfo).

  Docs gaps identified probing adjacent fixtures: `bit-depth-16`
  (421 B) reaches the 8-bit-only post-Modular check (decoder needs
  a 16-bit output-pack path before VideoFrame mapping — deferred);
  `noise-64x64-lossless` (13.5 KB) fails inside LfGlobal with
  "unexpected end of JXL bitstream" suggesting the high-entropy
  random-RGB MA tree exercises a code path not yet covered
  (deferred).

- **Round 28 (2024-spec) — non-DCT IDCT helpers** (parent-dispatch
  "r13" item 3). Extends `src/idct.rs` with five new public helpers
  that complete the IDCT surface for the non-DCT TransformType
  variants:

  - `aux_idct_2x2(block, S)` — Annex I.9.3 Hadamard-style butterfly on
    the top-left `S × S` cells of an 8×8 buffer (`S ∈ {1, 2, 4, 8}`).
  - `idct_dct2x2(coefficients)` — Annex I.9.3 closing recipe (chained
    `aux_idct_2x2` calls at S=2, 4, 8).
  - `idct_dct4x4(coefficients)` — Annex I.9.4: per-2×2-quadrant 4×4
    IDCT_2D over interleaved coefficient cells with a DC patch from
    `aux_idct_2x2(coefficients, 2)`.
  - `idct_hornuss(coefficients)` — Annex I.9.5: per-quadrant
    block-LF + residual-sum centre cell + neighbour-fill + corner
    corrective.
  - `idct_dct8x4(coefficients)` — Annex I.9.6: column-major Hadamard
    pair into two 4×8 (rows × cols) IDCT_2D halves tiled into rows
    `[0..4)` and `[4..8)` of the 8×8 output.
  - `idct_dct4x8(coefficients)` — Annex I.9.7: dual of `dct8x4`,
    row-major Hadamard pair into two 4×8 halves tiled by row.

  `idct_for_transform(t, coefficients)` now dispatches `Hornuss`,
  `Dct2x2`, `Dct4x4`, `Dct8x4`, `Dct4x8` to the dedicated helpers in
  addition to the 18 plain-DCT variants from r12. `Afv0..Afv3` continue
  to return `Err(Unsupported)` pending an independently verified
  256-entry `AFVBasis` table (deferred to a later round to avoid a
  high-risk OCR transcription).

  New helper `non_dct_pixel_dims(t)` returns `Some((8, 8))` for the
  nine non-DCT TransformType variants and `None` for plain-DCT — the
  output of all five new helpers is always an 8×8 row-major buffer
  (length 64), matching the closing entries of Listings I.9.3..I.9.8.

  Test count: lib `idct::tests` 36 → 57 (+21 new — 8 covering
  `aux_idct_2x2` validation/butterfly/preserve/DC, 6 covering DC-only
  + per-quadrant correctness for the five helpers, 5 covering length
  validation, 2 covering `non_dct_pixel_dims`); integration tests
  +5 in new `tests/round13_non_dct_idct.rs` plus 1 updated
  assertion in `tests/round12_idct_dispatch.rs` (renamed
  `idct_for_transform_non_dct_transforms_return_unsupported` →
  `idct_for_transform_afv_only_unsupported_after_round_13`,
  reflecting that only the AFV variants remain unsupported).

  Spec-gap notes inline in the module documentation enumerate the OCR
  transcription work deferred for AFVBasis.

- **Round 27 (2024-spec) — IDCT dispatch** (parent-dispatch "r12" item
  5). New `src/idct.rs` (~470 LOC including tests) wires the
  spec-conformant 1-D inverse DCT (FDIS Annex I.2.1) for power-of-two
  sizes `s ∈ {1, 2, 4, 8, 16, 32, 64, 128, 256}` and the 2-D inverse
  DCT (Annex I.2.2 Listing I.4) handling rectangular `R × C` blocks.

  Three public entry points: `idct_1d(input)` for the bare 1-D form,
  `idct_2d(coefficients, output_rows, output_cols)` for the 2-D form
  taking coefficients in the spec's `(short × long)` row-major natural-
  ordering layout (Annex I.2.4) and returning samples in `(R × C)`
  row-major, and `idct_for_transform(t, coefficients)` which dispatches
  on a `dct_select::TransformType` to the appropriate 2-D IDCT for the
  18 plain-DCT transform types in Table C.16 (DCT8x8, DCT16x16,
  DCT32x32, DCT16x8, DCT8x16, DCT32x8, DCT8x32, DCT32x16, DCT16x32,
  DCT64x64, DCT64x32, DCT32x64, DCT128x128, DCT128x64, DCT64x128,
  DCT256x256, DCT256x128, DCT128x256). The 9 non-DCT transforms
  (Hornuss, DCT2x2, DCT4x4, DCT4x8, DCT8x4, AFV0..AFV3) — Listings
  I.7..I.13 — return `Err(Unsupported)` and are deferred to round 13+.

  Companion helper `dct_pixel_dims(t)` returns the `(rows, cols)`
  output shape for plain-DCT TransformType variants and `None` for the
  non-DCT transforms.

  31 lib unit tests in `idct::tests` (1-D length validation, DC-only
  consistency for all 9 supported sizes, 1-D round-trip via private
  forward DCT oracle for sizes 8/16/32/64, 1-D AC[1] hand-computed
  spec-formula reference, 2-D length / shape validation, 2-D DC-only
  consistency for 12 DCT block sizes, 2-D round-trip via 2-D forward
  oracle for 8x8/16x8/8x16/16x16/32x32, dispatch validation for
  DCT8x8/16x16/32x32/8x16/16x8 + every non-DCT TransformType returning
  Unsupported, dct_pixel_dims completeness for both branches); 5
  integration tests in `tests/round12_idct_dispatch.rs` (1-D DC-only
  for all sizes, 2-D DC-only for every plain-DCT block size,
  Unsupported sentinel for every non-DCT transform, 2-D round-trip for
  asymmetric 8x16 and 16x8 via inline forward oracle, five-fixture
  Modular regression sentinel). Total test count 345 → 381 (+36 net).

  No new fixture coverage — the IDCT lands as a callable primitive that
  round 13's PassGroup HF coefficient decode + F.3 dequantisation will
  feed. The legacy `vardct::idct1d_8` and `vardct::idct2d_8x8` (round 8
  scaffold, scaled-orthonormal IDCT) are kept untouched for backward
  compatibility but are NOT spec-conformant; new HF-decode wiring will
  call through `idct::idct_for_transform` exclusively.

- **Round 26 (2024-spec) — Annex L colour transforms** (parent-dispatch
  "r11"). New `src/xyb.rs` (~210 LOC) transcribes FDIS §L.2.2 inverse
  XYB → linear RGB and §L.3 inverse YCbCr → RGB verbatim from the
  ISO/IEC 18181-1:2024 spec text. Three public entry points:
  `inverse_xyb_to_rgb(x, y, b, oim, tone_mapping)`,
  `inverse_ycbcr_to_rgb(cb, y, cr)`, and the convenience composite
  `modular_xyb_to_linear_rgb(y_prime, x_prime, b_prime, lf_dequant,
  oim, tone_mapping)` which folds in the §L.2.2 preamble step
  (`X = X' * m_x_lf_unscaled`, `Y = Y' * m_y_lf_unscaled`,
  `B = (B' + Y') * m_b_lf_unscaled`). Helper `linear_rgb_to_u8`
  clamps + rounds the linear `[0, 1]` output to 8 bits.

  Wired into `decode_codestream` modular output stage: when
  `metadata.xyb_encoded == true` AND `colour_encoding.colour_space ==
  Rgb` (3 colour channels), the per-channel pass-through is replaced
  with `build_rgb_planes_from_xyb` which walks every pixel through
  the inverse transform. Symmetric `build_rgb_planes_from_ycbcr`
  branch handles `frame_header.do_ycbcr == true`. The original
  pass-through path is preserved for the common case
  (xyb_encoded=false AND do_ycbcr=false) so all five small lossless
  fixtures continue to pixel-correct decode.

  9 unit tests in `xyb::tests` (DC zero-input, spec-listing
  hand-computed reproduction, intensity_target linear scaling,
  modular preamble multiplier check, YCbCr neutral / red-dominant,
  linear→u8 clamping, X-sign-flip symmetry); 6 integration tests
  in `tests/round11_xyb_inverse.rs` (forward-→-inverse round-trip
  for neutral grey AND saturated red using a hand-computed Cramer's-
  rule matrix inversion of `oim.inv_mat`, YCbCr neutral, u8
  quantisation reference values, end-to-end zero-input modular wrapper,
  and five-fixture pass-through regression sentinel). Total test count
  345 → 362 (+17 net: 9 lib + 6 integration + 2 from earlier round-21
  recount).

  No fixture decoded that didn't decode before — round 11 lays the
  colour-transform foundation, but no modular-XYB or modular-YCbCr
  fixture is currently committed (cjxl encodes photo-content XYB
  inputs as VarDCT by default; the rare modular-XYB path needs a
  hand-built minimal trace, deferred to round 12+ or a docs-
  collaborator commission). The two committed VarDCT fixtures
  (`vardct_256x256_d1.jxl`, `vardct_256x256_d3.jxl`) still terminate
  at the round-13 "round 14+: HF subband decode + IDCT not yet wired"
  Unsupported.

  SPECGAP documented in `xyb::linear_rgb_to_u8` doc comment: §L.2.2
  outputs linear-domain RGB (NOTE in spec) but the spec doesn't
  prescribe a gamma encoding step before display — strict conformance
  defers gamma application to a downstream colour-management consumer.
  The crate emits linear bytes (clamp + scale by 255 + round); spec
  callers needing sRGB-encoded bytes should apply sRGB transfer
  themselves.

  Wall respected: spec PDF (Annex L pages 82-84 read directly), no
  external library source consulted, no `libjxl-trace-reverse-
  engineering.md` (retired). OpsinInverseMatrix defaults already
  transcribed in `metadata_fdis::OpsinInverseMatrix::default()`
  (round-2) from FDIS Table L.1 independently; the new module
  consumes those constants without re-reading the table. Test count
  362, fmt + clippy clean against 1.95 toolchain.

- **Round 24 (2024-spec, Auditor mode)** — pursued round-23 candidates
  (1) per-cluster ANS distribution byte-trace for clusters 0+1 and
  (2) per-call alias-mapping invariant audit. Result: **both paths
  falsified**. Cluster 0 (19 nonzero entries) and cluster 1 (23
  nonzero entries) both sum to 4096; the alias table built from each
  D[] routes probability mass to symbols identically to the declared
  D[] (per-symbol routed-mass divergence = 0 for both clusters);
  across the FULL 3072-call ANS trace the spec C.3.2
  `(symbol, offset) = AliasMapping(state & 0xFFF)` invariant holds
  bit-for-bit when checked against either cluster 0 or cluster 1's
  alias table (0 hard violations; 288 ambiguous calls where both
  clusters yield the same `(symbol, offset, prob)`). Per-call state
  arithmetic `state = prob * (state >> 12) + offset` also reproduces
  the trace exactly. Cluster usage breakdown: c0=1755 calls,
  c1=1317 calls, unknown=0 (no cross-talk into HFMetadata clusters
  2/3/4). The d1 ANS final-state delta of `0x21914271 -
  0x00130000 ≈ 562M` is therefore NOT caused by a per-cluster D[]
  shape mismatch, alias-table self-map / Vose-pump bug,
  alias-mapping lookup bug, per-call state-arithmetic bug, or
  cluster-routing leakage. Round 25 candidates: (1) D[]-vs-cjxl
  reference comparison (a single mismatched count would be the
  smoking gun), (2) leaf-pick + cluster-routing audit at samples
  beyond sample 22 up to sample 79 (where r23's first ctx-flip was
  observed), (3) HFMetadata stream-boundary cross-talk audit. New
  diagnostic `tests/round24_d1_disttrace.rs` (Auditor mode, never
  asserts) with two tests:
  `d1_per_cluster_distribution_byte_trace_round_24` (path 1) and
  `d1_per_call_alias_mapping_invariant_round_24` (path 2). Full
  audit notes in `crates/oxideav-jpegxl/round24-d1-disttrace.md`.
  Test count 343 → 345 (+2).

- **Round 22 (2024-spec, Auditor mode)** — pursued round-21 candidates
  (a) `lf_quant` first-256-sample dump per channel and (c) WP `(p+3)>>3`
  rounding bias toggle on the d1 `LfCoefficients` sub-bitstream. Result:
  WP-rounding-bias bug class **falsified**. Added a runtime atomic
  `WP_ROUND_BIAS` (default 3, spec-conformant per ISO/IEC 18181-1:2024
  Table H.3 + FDIS-2021 Listing C.16) so the auditor can sweep biases
  without recompile. Sweeps recorded post-decode ANS final state for
  bias ∈ {0, 3, 4, 7}: 0 → 0x0042cd42 (|Δ|=3 132 738), 3 → 0x21914271
  (|Δ|=561 922 673, spec), 4 → 0x00fd721e (|Δ|=15 364 638), 7 →
  0x001214ac (|Δ|=60 244). All four miss the §D.3.3 sentinel
  `0x00130000`; the +7 bias being closest proves the variation is
  ANS-chain noise from leaf-flip cascades, not a true rounding bug.
  Per-channel `lf_quant` dump (Y'/X'/B', 1024 samples each, 32×32) shows
  smooth low-frequency shape with sane stats (Y' mean=468 min=326
  max=644; X' mean=14 min=−125 max=135; B' mean=41 min=−49 max=123),
  consistent with a real-image fixture and **proving the per-sample
  decode loop is producing plausible data — not garbage**. WP+3 vs +4
  diverges first at Y' sample 22 (row 0, col 22), localising the actual
  bug to a specific MA-tree leaf-flip at that sample. New diagnostic
  `tests/round22_d1_sample_dump.rs` (Auditor mode, never asserts) dumps
  both the `lf_quant` table and the bias-sweep final states; full audit
  notes in `crates/oxideav-jpegxl/round22-d1-sampledump.md`. Test count
  337 → 338 (+1).

- **Round 21 (2024-spec, Auditor mode)** — pursued round-20 candidates
  (1) per-cluster distribution decode bisect and (2) alias-table
  self-map branch audit on the d1 `LfCoefficients` sub-bitstream.
  Result: both paths falsified. The 5 per-cluster ANS distributions
  (clusters 0..4) all sum to 4096 with sane shapes (cluster sizes
  19/23/5/2/2 nonzero entries out of 64); cluster 1's full 64-entry
  alias table reconciles with the round-19 bit-faithful trace at calls
  #0 and #1. Critically, **none of the five clusters has any `D[i] ==
  bucket_size` entry**, so the alias-table self-map branch (round-3
  fix territory) is not triggered for d1. Documented one strict-spec
  divergence in `AliasTable::build` (`else` vs spec's `else if
  (cutoffs[i] < bucket_size)`) that has zero observational effect on
  d1 — hand-tracing the equal-bucket path confirms output-equivalent
  behaviour. New diagnostic `tests/round21_d1_dist_alias_dump.rs`
  (Auditor mode, never asserts) captures per-cluster `(cfg, D, alias)`
  triples + cluster-1 full alias dump as evidence; full bisect notes
  in `crates/oxideav-jpegxl/round21-d1-distbisect.md`. Test count
  336 → 337 (+1).

- **Round 20 (2024-spec, Auditor mode)** — re-interpreted cjxl
  `JXL_TRACE` output's `bits_consumed` field as section-local (not
  cumulative file position), invalidating the round-17/18/19 claim of a
  267-bit overshoot in `LfCoefficients`. Empirical proof: in the same
  trace, `AC_GLOBAL_END bits_consumed=307` while `DC_GLOBAL_END=1026`,
  so `307 < 1026` precludes a cumulative reading. With the corrected
  interpretation `DC_GROUP` is 12754 bits (not 11728), `LfCoefficients`
  fits well within the budget, and `HfMetadata`'s slot is 759 bits.

  Identified a stronger oracle for the actual divergence: per FDIS
  D.3.3, the ANS state must equal `0x00130000` after the final symbol
  in any stream. Wired `LATEST_ANS_STATE` / `LATEST_ANS_CALL_COUNT`
  thread-locals (in `src/ans/symbol.rs`) so a test can read the
  post-decode state without holding the per-stream `MaTreeFdis` clone.
  On d1's `LfCoefficients` the final state is `0x21914271` after 3072
  decode_symbol calls — proving a structural decode divergence (wrong
  per-cluster distribution, wrong alias mapping, wrong sample count, or
  wrong read in the per-sample loop). The state never reaches the
  sentinel within 3072 calls, so it's not a sample-count off-by-one.

  Lifted the previous 30-call cap on `STATE_TRACE_BUF` so end-of-stream
  bisects over multi-thousand-sample LF channels are tractable. Five
  new tests in `tests/round20_d1_*.rs`. See
  `crates/oxideav-jpegxl/round20-d1-hfmeta.md` for the full audit and
  the round-21 candidate ranking.

- **Round 19 (2024-spec, Auditor mode)** — extended the per-token
  trace ring with `(ctx, cluster, ans_refill_bits)` and added a
  `STATE_TRACE_BUF` recording the first 30 ANS state transitions for
  spot-checking against raw codestream bits. New
  `AnsDecoder::decode_symbol_with_refill` reports refill-bit cost. New
  `tests/round19_d1_cluster.rs` drives d1 LfCoefficients under the
  extended trace and emits per-cluster / per-ctx histograms plus a
  diagnostic eprintln on the leaf-stream `EntropyStream::read` prelude
  bit count. Findings: prelude is bit-exact (602 bits matching cjxl's
  `num_contexts=16 num_histograms=5 log_alpha_size=6`), cluster_map is
  bit-exact (16 → 5 distinct clusters), state transitions are
  bit-faithful to raw codestream. The 267-bit overshoot remains
  unexplained; deferred to round 20 with cjxl `--debug` per-call
  bit-position trace as the proposed next-step. See
  `crates/oxideav-jpegxl/round19-d1-cluster.md` for the full audit.

## [0.0.9](https://github.com/OxideAV/oxideav-jpegxl/compare/v0.0.8...v0.0.9) - 2026-05-08

### Other

- round-17 (Auditor mode) against ISO/IEC 18181-1:2024 — d1 bit-position-drift bisect
- round-16 against ISO/IEC 18181-1:2024 — HfMetadata nested transforms (FDIS §C.5.4 + §C.9.4)
- round-15 against ISO/IEC 18181-1:2024 — GlobalModular zero-channel ModularHeader gating + single-TOC-entry section chaining (unblocks d1 past LfGlobal)
- round-14 against ISO/IEC 18181-1:2024 — HfBlockContext custom branch + HfGlobal §I.2.4 dequant-matrix encoding-modes parse
- round-13 against ISO/IEC 18181-1:2024 — DctSelect derivation + HfGlobal + VarDCT pipeline wiring
- round-12 against ISO/IEC 18181-1:2024 — F.1 LF dequant + F.2 adaptive smoothing + G.2.4 HfMetadata
- round-11 against ISO/IEC 18181-1:2024 — LF subband decode (Annex G.2.2 / I.2 / FDIS C.5.3)
- round-10 against ISO/IEC 18181-1:2024 — synth_320 drift bisected to PG[0][0] decode #3087 + C.3.3 lz_dist_ctx spec fix
- round-9 against ISO/IEC 18181-1:2024 — synth_320 0-byte PassGroup blocker resolved via three concurrent fixes
- round-8 against ISO/IEC 18181-1:2024 — C.2.5 SPECGAP partial resolution + VarDCT scaffold
- round-7 against ISO/IEC 18181-1:2024 — four-piece refactor wiring multi-group decode infrastructure (Annex G.1.3 + G.4.2)
- round-6 against ISO/IEC 18181-1:2024 — Annex E.4 ICC profile decode + LfGroup/PassGroup type scaffolding
- round-5 against ISO/IEC 18181-1:2024 — RFC 7932 §3.5 Kraft early-stop fix; grey_8x8_lossless pixel-correct
- round-4 against ISO/IEC 18181-1:2024 — three independent decoder bugs fixed; gradient + palette + gray pixel-correct vs expected.png
- round-3 against ISO/IEC 18181-1:2024 — bit-alignment + alias-mapping fixes
- copy docs fixtures into tests/fixtures/ for CI self-containment
- round-2 against ISO/IEC 18181-1:2024 — inverse transforms + WP predictor
- round-1 against ISO/IEC 18181-1:2024 — Modular pixel decode end-to-end
- clippy 1.95: unusual_byte_groupings + vec_init_then_push fixes

### Added

- **Round 18 (2024-spec, Auditor mode)** — per-token bit accounting
  trace inside `HybridUintConfig::read_uint` (gated behind a public
  `TRACE_ENABLED` atomic switch in `src/ans/hybrid_config.rs`) and
  `tests/round18_d1_per_token.rs` exercising it on the d1 LfCoefficients
  decode. The trace records `(split_exponent, msb_in_token,
  lsb_in_token, token, n_extra_bits, value)` per call so that future
  rounds can pinpoint the still-open 267-bit drift documented in
  `round17-d1-bisect.md`.

  Findings (full analysis in `round18-d1-per-token.md`):

  - All 3072 LfCoefficients sample decodes hit a single hybrid-uint
    config `(split_exp=4, msb=1, lsb=2)` with **821 extra-bits** total
    (avg 0.267 / call) — well within the spec's expected per-token
    accounting per FDIS Listing D.6, which **rules out the round-17
    PRIMARY hypothesis** (per-token extra-bits drift).
  - The remaining 11104 sample-loop bits decompose into 32 (ANS state
    init) + 16 × 694 (ANS refills). 22.6 % refill rate is plausible
    per-symbol but high in aggregate: the bug is in **ANS state
    evolution**, not extra-bits or the prelude (the cjxl-traced
    `bits=602` leaf-stream prelude bound is satisfied — our
    GlobalModular ends at the cjxl-expected bit 1026 exactly).
  - A trial revert of the round-3 conditional alias-mapping deviation
    (returning `pos` instead of `offsets[i] + pos` in the not-in-redirect
    branch) reduces d1's LfCoefficients consumption from 11 995 →
    11 654 bits (within 74 of cjxl's 11 728 LfGroup TOTAL) but breaks
    `gray-64x64.jxl` with `unexpected end of JXL bitstream`. Analytical
    proof in the bisect doc shows the deviation IS correct against the
    encoder for both fixtures, so the bug is elsewhere — round-19 should
    extend the trace with cluster-index per call to verify whether the
    cluster_map for the leaf-level stream is being computed correctly.
  - All 5 small lossless fixtures + every round-11..17 sentinel test
    stays green. New `d1_per_token_trace_round_18` test joins the
    existing 329-test suite (now 330 tests, +1 net).

- **Round 17 (2024-spec, Auditor mode)** — d1 bit-position-drift bisect.
  Round 16 left the d1 fixture surfacing
  `InvalidData("JXL Modular Squeeze: end 40 >= channel count 4")`
  and hypothesised an upstream bit-position drift in LfGlobal or
  LfCoefficients. Round 17 confirms the drift via a step-by-step
  bit-cursor walk through the LfGlobal/LfGroup decode, captured by the
  new `tests/round17_d1_bit_trace.rs` diagnostic test.

  Findings (full analysis in `round17-d1-bisect.md`):

  - Our `LfGlobal::read` ends at codestream-relative bit **1026**, which
    matches the cjxl ground-truth trace at
    `docs/image/jpegxl/fixtures/vardct-256x256-d1/trace.txt`
    (DC_GLOBAL_END=1026) **exactly**. LfGlobal is NOT the drift site.
  - Our `LfCoefficients::read` consumes **11995 bits** for 3072 LF
    samples — but the cjxl trace says the entire LfGroup bundle (=
    LfCoefficients + ModularLfGroup + HfMetadata) is **11728 bits**
    (DC_GROUP_END=12754). LfCoefficients alone is 267 bits **over** the
    whole LfGroup budget, which means the per-channel decode is reading
    ~2.3 bits more per sample than the spec demands.
  - The decoded LF coefficient values look plausible (smooth gradient
    in ch0, small chroma variation in ch1/ch2), suggesting the entropy
    decoder produces "real" tokens but consumes too many trailing
    extra bits per token.
  - Round-16 hypothesis ranked HfBlockContext custom branch HIGH; round
    17 RULES THAT OUT (HfBlockContext consumed 87 bits for the smallest
    legal custom path, and LfGlobal ended at the cjxl-expected bit
    boundary).

  **Round-18 candidate** (deferred, not landed in r17):
  `crates/oxideav-jpegxl/src/modular_fdis.rs::decode_uint_in_with_dist`
  hybrid-uint extra-bits accounting on the global-tree-reused leaf
  entropy stream. Either `HybridUintConfig` is mis-read in
  `EntropyStream::read` (prelude bug) or a stray post-token
  `u(extra_bits)` is being read on the wrong gate
  (per-token bug).

  No code-path fix landed in round 17 (Auditor mode: ship diagnostic
  evidence + r18 candidate only). Test count: 328 → 329 (+1: new
  d1 bit-trace diagnostic). Five small lossless fixtures + round-11..16
  sentinels remain green.

- **Round 16 (2024-spec)** — HfMetadata nested transforms (FDIS §C.5.4
  + §C.9.4) — the four-channel HfMetadata sub-bitstream now parses
  `nb_transforms` + `TransformInfo[]` and applies the inverse
  transforms in reverse bitstream order to recover the four-channel
  base layout `[XFromY, BFromY, BlockInfo, Sharpness]`.

  Round 15 closed two stacked bugs (GlobalModular ModularHeader N=0
  gate + single-TOC-entry section chaining), exposing the round-12
  HfMetadata deferral on the d1 fixture: `nb_transforms > 0` errored
  out as `"transforms inside HF metadata sub-bitstream not yet
  supported (round 13+)"`. Round 16 wires the parse:

  - `HfMetadata::read` now takes the `metadata: &ImageMetadataFdis`
    bundle (forwarded from `LfGroup::read`) so the inverse Palette
    transform can read `bit_depth.bits_per_sample` for delta-palette
    prediction.
  - The four-channel HfMetadata baseline is fed through
    `apply_transforms_to_channel_layout` (mirroring
    `GlobalModular::read`) so the inner per-channel decode operates on
    the post-transform list.
  - After `decode_channels_at_stream`, `apply_inverse_transforms` is
    invoked with the same `transforms` list so RCT / Palette / Squeeze
    are undone and the four-channel baseline is recovered. The decoded
    `nb_blocks` and per-channel widths/heights are validated against
    the §C.5.4 baseline before being returned.

  Acceptance: the d1 (`vardct_256x256_d1.jxl`) fixture now reaches a
  strictly-later blocker — its HfMetadata sub-bitstream emits an
  explicit Squeeze whose `SqueezeParam.begin_c` references channels
  beyond the four-channel baseline (`begin_c=39` on the very first
  step), and `apply_transforms_to_channel_layout`'s
  `begin_c + num_c <= channel_count` invariant fires with
  `Error::InvalidData("JXL Modular Squeeze: end 40 >= channel count
  4")`. That's the round-17 candidate to investigate (suspected
  upstream bit-position drift in LfGlobal or LfCoefficients). Round-16
  sentinel test (`round16_hfmeta_transforms.rs`) asserts the d1
  progression and the five small lossless fixtures stay
  regression-free.

- **Round 15 (2024-spec)** — GlobalModular zero-channel ModularHeader
  gating (FDIS §C.9.1 last sentence) + single-TOC-entry section chaining
  for the VarDCT pipeline. Unblocks the d1 fixture past the LfGlobal
  boundary.

  Round-14 left the d1 (`vardct_256x256_d1.jxl`) fixture stuck on
  `JXL TransformId: invalid value 3`. Round-15 root-causes + fixes two
  consecutive bugs:

  1. **GlobalModular ModularHeader gating** (`global_modular` module) —
     `GlobalModular::read` was unconditionally reading the inner
     ModularHeader (`use_global_tree`, `WPHeader`, `nb_transforms`,
     `TransformInfo[]`) even when the channel count was zero.
     Bit-position trace of d1 confirmed the libjxl reference decoder
     ends LfGlobal at the bit where our code starts reading
     `inner_use_global_tree` — i.e. the entire ModularHeader is gated
     by `N > 0` per FDIS §C.9.1 ("In the trivial case where N is zero,
     the decoder takes no action."). Fix: skip the inner ModularHeader
     when `derive_channel_descs` returns an empty list (the typical
     VarDCT-without-extras case).

  2. **Single-TOC-entry section chaining** (`decode_vardct_round13`) —
     when `num_groups == 1 && num_passes == 1`, F.3.1 says the TOC has
     a single entry containing all sections concatenated bit-aligned
     without byte alignment between them. `decode_vardct_round13` was
     slicing each TOC slot into its own byte range, which only works
     for multi-entry TOCs. Fix: when `toc.entries.len() == 1`, chain
     `LfGlobal::read` → `LfGroup::read` → `HfGlobal::read` on a
     shared `BitReader`.

  Acceptance: `vardct_256x256_d1.jxl` now reaches the HfMetadata
  transforms-inside-HF-metadata round-13+ deferral message instead of
  failing in LfGlobal. Round-15 sentinel test
  (`round15_d1_past_global_modular.rs`) asserts the d1 progression and
  the five small lossless fixtures stay regression-free.

- **Round 14 (2024-spec)** — HfBlockContext non-default-table branch
  (§I.2.2 custom encoding) + HfGlobal §I.2.4 dequant-matrix
  `encoding_mode` parse (Listing C.10 / Table I.5).

  Two pre-flight pieces for round-15+ HF coefficient decode:

  1. **HfBlockContext non-default branch** (`lf_global` module) —
     `u(1) == 0` now drives:
     - per-channel `nb_lf_thr[i] = u(4)` followed by
       `nb_lf_thr[i]` thresholds via
       `t = UnpackSigned(ReadThreshold())` where
       `ReadThreshold = U32(u(4), 16+u(8), 272+u(16), 65808+u(32))`,
     - `nb_qf_thr = u(4)` followed by `qf_thresholds[i] = 1 + U32(u(2), 4+u(3), 12+u(5), 44+u(8))`,
     - `bsize = 39 * (nb_qf_thr+1) * Π (nb_lf_thr[i]+1)` with the
       spec invariant `bsize ≤ 39 * 64`,
     - `block_ctx_map = ReadBlockCtxMap()` — re-uses the existing
       C.2.2 clustering decoder with `num_dist = bsize`; `bsize == 1`
       short-circuits to `[0]` (no bits read) per C.2.2's `num_dist == 1`
       skip rule. `num_clusters ≤ 16` invariant enforced.
     The `vardct_256x256_d1.jxl` fixture progresses past LfGlobal as
     a result.

  2. **HfGlobal C.6.2 dequant-matrix non-default-encoding parse**
     (`hf_global` module) — `u(1) == 0` now drives 17 sets of:
     `encoding_mode = u(3)` validated against Table I.5's per-slot
     valid-index list, then per-mode parameters per Listing C.10:
     - **Library (0)** — no params.
     - **Hornuss (1)** — 3×3 F16 matrix, all elements ×64.
     - **DCT2 (2)** — 3×6 F16 matrix, all elements ×64.
     - **DCT4 (3)** — 3×2 F16 matrix (col 0 ×64) + `ReadDctParams()`.
     - **DCT4x8 (4)** — 3×1 F16 matrix + `ReadDctParams()`.
     - **AFV (5)** — 3×9 F16 matrix (cols 0..5 ×64) + 2× `ReadDctParams()`
       (the second is the `dct4x4_params`).
     - **DCT (6)** — `ReadDctParams()` only.
     - **RAW (7)** — defers to round 15+ (modular sub-bitstream of
       quant-matrix shape requires the IDCT consumer to define the
       Table H.4 stream_index).
     `ReadDctParams()` reads `num_params = u(4) + 1`, then a 3×num_params
     F16 matrix with col-0 ×64.

  Acceptance: 5 new unit tests for HfBlockContext + 6 new for HfGlobal,
  plus `tests/round14_hf_global_dequant.rs` with 3 integration tests
  asserting the d1 fixture is past the HfBlockContext blocker. Round 11
  + 12 + 13 sentinels remain green; 5 small lossless fixtures still
  decode.

- **Round 13 (2024-spec)** — DctSelect / HfMul derivation from
  BlockInfo (FDIS C.5.4 prose + Table C.16) + HfGlobal default-fast-
  path (C.6) + VarDCT pipeline wiring of round-12's F.1 LF dequant +
  F.2 adaptive smoothing.

  Three pieces tighten the VarDCT decode path so round-12's
  unit-tested F.1 / F.2 work actually runs on real codestreams:

  1. **DctSelect / HfMul derivation** (`dct_select` module) — walks
     each column of the per-LfGroup `BlockInfo` channel decoded in
     round 12, looks up the transform type in Table C.16's 27-entry
     table, and places the varblock at the next-empty 8×8 cell of
     the LfGroup's block grid (raster order, top-left first as per
     C.5.4 prose). `HfMul = 1 + mul` is computed and stored at the
     varblock top-left only. Continuation cells track the interior
     of multi-block varblocks.

  2. **HfGlobal C.6 default-fast-path** (`hf_global` module) — reads
     the `u(1)` dequant-default flag (when `1`, all 17 matrix slots
     take their default encoding from C.6.3) and the
     `num_hf_presets - 1 = u(ceil(log2(num_groups)))` field per
     C.6.4. The non-default-encoding branch (per-matrix
     `encoding_mode = u(3)` + Listing C.7 `ReadDctParams()`) returns
     `Error::Unsupported` until round 14+.

  3. **VarDCT pipeline wiring** (`decode_vardct_round13` in
     `lib.rs`) — the top-level `decode_one_frame` no longer rejects
     VarDCT codestreams at the round-8 scaffold gate. Instead, for
     `num_lf_groups == 1 && num_passes == 1`, it now drives:
     LfGlobal → LfGroup (LfCoefficients + HfMetadata) → DctSelect
     derivation → HfGlobal → F.1 LF dequantisation (Listing F.1
     `mXDC = m_x_lf_unscaled / (global_scale × quant_lf)` with
     `1 << extra_precision` divide) → F.2 adaptive smoothing (when
     `kSkipAdaptiveLFSmoothing` is clear and no channel is
     subsampled). The pipeline returns `Error::Unsupported` with a
     "round 14+: HF subband decode + IDCT not yet wired" message
     AFTER all round-12 work has run on the real input.

  Acceptance: 25 new unit tests covering Table C.16 indexing +
  block_dims, DctSelect placement scenarios (DCT8×8, DCT16×16,
  DCT32×32, DCT8×16, mixed grids, overflow, underflow), HfGlobal
  default-fast-path with various `num_groups`, and 5 round-13
  integration tests including round-trip parsing of two real
  cjxl-encoded VarDCT fixtures (`vardct_256x256_d1.jxl`,
  `vardct_256x256_d3.jxl`, copied in-tree from
  `docs/image/jpegxl/fixtures/`). Both VarDCT fixtures now reach the
  round-13 pipeline (no longer hit the round-8 scaffold gate). All 5
  small lossless Modular fixtures stay regression-free.

- **Round 11 (2024-spec)** — LF subband decode (Annex G.2.2 / I.2 /
  FDIS C.5.3).

  Three pieces wire the LF subband path:

  1. **LfGlobal VarDCT bundles** — `Quantizer` (§C.4.3:
     `global_scale` + `quant_lf` U32 fields driving Listing C.1's
     `mXDC = m_x_lf_unscaled / (global_scale × quant_lf)`),
     `LfChannelCorrelation` (§C.4.4: `colour_factor`,
     `base_correlation_x`, `base_correlation_b`, `x_factor_lf`,
     `b_factor_lf`) and `HfBlockContext` (§C.8.4 default-table
     fast path: `u(1) == 1` → 39-element default `block_ctx_map`,
     `nb_block_ctx = 15`). The non-default-table HfBlockContext
     branch (per-LF/qf thresholds + clustering map) is round-12+.

  2. **GlobalModular zero-channel acceptance** — `GlobalModular::read`
     now accepts the empty-`descs` case (the common VarDCT path
     without extra channels), consuming the inner `ModularHeader`
     (`use_global_tree`, `WPHeader`, `nb_transforms`) but skipping
     the MA-tree + per-cluster distribution decode per FDIS C.9.1
     last sentence. New `MaTreeFdis::empty_shell` constructor.

  3. **LfGroup + LfCoefficients** — `LfCoefficients::read` reads
     `extra_precision = u(2)`, builds a 3-channel `ChannelDesc`
     list of dims `ceil(group_w/8) × ceil(group_h/8)` (optionally
     right-shifted by `frame_header.jpeg_upsampling[c]` per channel),
     and drives `decode_channels_at_stream` with `stream_index =
     1 + lf_group_index` per Table H.4. `LfGroup::read` composes
     ModularLfGroup (G.2.3 — empty-channel-list case only in
     round 11) with LfCoefficients. HfMetadata (G.2.4) still defers.

  Acceptance fixture: a hand-built minimal VarDCT bitstream — no
  cjxl dependency, encoded directly from spec listings — covering
  an 8×8 frame with 1×1 LF coefficient channels, MA tree of one
  Zero-predictor leaf, prefix-code symbol stream with
  `alphabet_size=1` per cluster (so every decoded LF coefficient
  is 0). The fixture parses through `LfGlobal::read` →
  `LfGroup::read` → `LfCoefficients::read` end-to-end. Test:
  `lf_group::tests::round11_lfgroup_minimal_vardct_one_block_parses`.

  Five small lossless modular fixtures (pixel_1x1, gray_64x64,
  gradient_64x64, palette_32x32, grey_8x8) remain pixel-correct
  vs `expected.png` (sentinel: `tests/round11_lf_subband.rs`).

  **Not yet wired** (round-12+ candidates, in dependency order):
  Listing F.1 LF dequant (multiply by `mXDC/mYDC/mBDC`, divide by
  `1 << extra_precision`); adaptive LF smoothing (FDIS F.2);
  HfMetadata (G.2.4: `nb_blocks` + XFromY/BFromY/BlockInfo/
  Sharpness modular sub-bitstream + DctSelect/HfMul reconstruction);
  HfGlobal HfPass[num_passes] (Annex G.3 Table G.4); PassGroup HF
  (G.4.3: clustered ANS over 495 × num_hf_presets × nb_block_ctx
  distributions, coefficient order, per-block dequant); inverse
  DCT dispatch across non-8×8 block sizes (16×8, 8×16, 16×16,
  32×32, 64×64, DCT4, DCT8×4, IDENTITY, AFV — only 8×8 is wired);
  Chroma-from-Luma (Annex G); Gaborish smoothing
  (RestorationFilter.gab_*); EPF (RestorationFilter.epf_*).

- **Round 10 (2024-spec)** — synth_320 edge-group drift bisection
  + LZ77 distance-context spec-conformance fix.

  **First-mismatch bisect** — instrumented per-decode tracing of the
  `synth_320` PG[0][0] sub-bitstream pinpoints the divergence at
  decode #3087 (frame coords y=24, x=14). State 0x9CA780 alias-maps
  to symbol 30 (a low-prob entry: `D[30] = 1` of the cluster-0 ANS
  distribution). The decode forces a state refill plus extra bits,
  consuming 21 more bits than were available in the 9-byte
  `PassGroup[0][0]` slot — falling into §F.3 zero-padded territory
  and producing a garbage token (192) instead of the encoded
  literal. djxl's bit-correct decode of the same fixture stays
  within the 9-byte slot, so our state evolution must diverge from
  djxl's somewhere between decodes #1 and #3087. Per-group decode
  log + per-group transform layout + ANS state init are all
  verified spec-correct. Diagnostic data captured: cluster-0 dist
  has nz=`[(0, 4092), (2, 1), (27, 1), (30, 1), (32, 1)]`,
  cluster-1 dist has nz=`[(2, 4090), (14, 2), (17, 4)]`,
  `log_alphabet_size=6` (table_size 64), tree node[0] decides on
  `property[15] > -3`. None of the obvious round-10 root-cause
  candidates match the symptom: LZ77 is not enabled in the symbol
  stream (so `lz_dist_ctx` cannot be the culprit; `dist_multiplier`
  for PG[0][0] is `128` per H.3 and unused without LZ77); WP per-
  channel state is reset per group (since PG[0][0] is the first
  group, this is moot for the immediate symptom); per-group
  transform layout is empty for PG[0][0] (only edge groups carry
  transforms); channel index threading is identical between
  GlobalModular and per-PassGroup paths. Round-11 will need a
  finer-grained bisect — most likely a state-by-state diff against
  djxl's `--debug` mode (gated on building djxl from source, which
  is forbidden in the implementer round; deferring to an Auditor
  round) or an alternative reference like the JPEG XL conformance
  test suite's lossless-grey traces.

  **C.1 + C.3.3 `lz_dist_ctx` correction** — per the spec, when
  `lz77.enabled` the codestream sets `lz_dist_ctx = num_dist++`
  (one extra context reserved AT THE END of the cluster mapping)
  and the LZ77 distance token in `DecodeHybridVarLenUint`'s LZ77
  branch is read against `D[clusters[lz_dist_ctx]]` — i.e. the
  dedicated last context, not the same per-symbol leaf context as
  the literal token. Round 9's `decode_uint_in` and
  `decode_uint_in_with_dist` passed the leaf context for both the
  literal token and the LZ77 distance token, which is a
  spec-conformance bug that would distort every LZ77 copy
  whenever an encoder emits one. Fixed by deriving
  `lz_dist_ctx = cluster_map.len() - 1` when `lz77.enabled` and
  threading it to `HybridUintState::decode`'s `ctx_lz` parameter.
  No fixture change for synth_320 (its symbol stream uses
  `lz77.enabled=false`); the fix is forward-looking for fixtures
  that DO trigger LZ77.

  **Status** — synth_320 still decodes to ~21k of 102400 pixels
  matching the expected `(y + x) & 0xFF` gradient (the first 24
  rows of PG[0][0] and PG[0][1] are pixel-correct, then drift
  starts at exactly y=24, x=14 where state 0x9CA780 hits low-
  prob symbol 30). All five small lossless fixtures still pixel-
  correct (255 tests pass).

- **Round 9 (2024-spec)** — synth_320 0-byte PassGroup blocker
  resolved via two underlying fixes plus per-group transforms support.

  **§F.3.1 unconditional HfGlobal slot fix** — the 2024 spec lists
  `HfGlobal` UNCONDITIONALLY in the TOC bullet list (not gated on
  `encoding == kVarDCT`); per NOTE 1, the slot is empty (0-byte) for
  `encoding == kModular`. Round 8's `num_toc_entries` /
  `Toc::read` skipped HfGlobal for kModular, off-by-oning every
  PassGroup index in multi-group kModular frames. The synth_320
  fixture (320×320 grey, num_groups=9) actually has 12 TOC entries
  (1 LfGlobal + 1 LfGroup + 1 HfGlobal + 9 PassGroup), not 11; the
  apparent "0-byte PassGroup[0][0]" was the HfGlobal slot reading.
  Also: `HfPass[num_passes]` is part of the `HfGlobal` section per
  Annex G.3 Table G.4 — it does NOT contribute additional TOC
  entries (round 8 had counted both, double-incorrect).

  **§F.3 first-paragraph zero-padding sub-reader** — "When decoding
  a section, no more bits are read from the codestream than 8 times
  the byte size indicated in the TOC; if fewer bits are read, then
  the remaining bits of the section all have the value zero." Round
  8's `BitReader` errored on EOF for section sub-readers, breaking
  PassGroup ANS decodes whose modular sub-bitstream legitimately
  consumes fewer real bits than the section's byte size (the missing
  bits are guaranteed by the spec to be zero). Added
  `BitReader::new_section` which pads EOF reads with zero values for
  per-TOC-section sub-readers (LfGlobal / LfGroup / HfGlobal /
  PassGroup); the legacy `BitReader::new` keeps the strict EOF for
  whole-codestream parsing so malformed top-level structures still
  error early.

  **Per-PassGroup transforms (Annex H.6 inside G.4.2)** — observed
  in cjxl 0.11.1's synth_320 edge groups: the encoder emits a
  per-group Palette transform (`begin_c=0, num_c=1, nb_colours=191`)
  for the 64-pixel-wide column-2 / row-2 groups, which is
  spec-legal per Table H.1 (every modular sub-bitstream has its own
  `transform[nb_transforms]` field). `decode_modular_group_into`
  now applies the transform layout adjustment to the per-group
  channel descs, decodes against the adjusted descs, and applies
  the inverse transforms LOCALLY before copying samples back into
  the parent image. `apply_transforms_to_channel_layout` is now
  `pub` so the per-group reuse path doesn't duplicate the table.
  A new `tests/round9_synth_320_toc.rs` integration test confirms
  the TOC layout is parsed correctly (12 entries, slot 2 is
  HfGlobal not PG[0][0]) and that the first 6 rows of the first
  two group columns decode pixel-for-pixel against the expected
  `(y + x) & 0xFF` gradient.

  **Status** — synth_320 reaches end-of-frame without erroring and
  about 21k of 102400 pixels match the expected gradient; the
  remaining ~80k pixels drift mid-decode in the smaller edge groups
  (PG[0][2,5,6,7,8] = 64-pixel-wide / 64-pixel-tall sections).
  Suspected residual issue: ANS state nuance specific to the F.3
  zero-padded tail or per-group WP / property bookkeeping that
  doesn't surface against the round-4 small fixtures (single-group,
  single-channel, no padding pressure on the ANS state). Full
  pixel-correctness is round-10 work.

- **Round 8 (2024-spec)** — two themes: round-7 SPECGAP partial
  resolution + VarDCT scaffolding.

  **Theme 1: ANS distribution C.2.5 SPECGAP (interpretation C, partial)**
  - `src/ans/distribution.rs` — `read_distribution` now returns
    `(D, log_eff)` instead of just `D`; `log_eff` is the effective
    log_alphabet_size for downstream alias-table sizing. For the
    common case (alphabet_size <= table_size) `log_eff` equals the
    signalled `log_alphabet_size`. For the SPECGAP case
    (alphabet_size > table_size), the logcounts loop iterates
    `min(alphabet_size, table_size)` entries; the encoder's
    advertised wider alphabet is treated as a soft cap because
    empirically cjxl 0.11.1 only serialises `table_size` per-symbol
    entries. Interpretations A (grow D to a power-of-2 >=
    alphabet_size) and B (drop writes at i >= table_size) were both
    tried and rejected — see the module-level docstring on
    `read_distribution` for the full rationale.
  - `src/ans/cluster.rs`, `src/modular_fdis.rs`, `src/toc.rs` —
    callers updated to consume the `(D, log_eff)` tuple and pass
    `log_eff` to `AliasTable::build`.
  - The synth_320 fixture's LfGlobal section now parses cleanly
    past the round-7 SPECGAP error, but PassGroup decode is blocked
    at a separate post-LfGlobal blocker (cjxl emits a 0-byte
    PassGroup[0][0] slot which contradicts the spec's per-group
    "all groups carry data per pass" rule). That secondary blocker
    is round-9+ work; the synth_320 fixture is left in
    `tests/fixtures/synth_320_grey/` unconsumed by tests pending
    that round.

  **Theme 2: VarDCT scaffolding**
  - New `src/vardct.rs` module: structural recognition of a
    VarDCT-encoded codestream + IDCT-II primitives for the smallest
    block size (8×8). `recognise_vardct_codestream(fh, metadata)`
    validates the round-8 envelope (single LF group, single pass,
    no extra channels, Grey/RGB colour) and returns a
    `VarDctScaffold` geometry record. `idct1d_8` and `idct2d_8x8`
    implement the spec's inverse DCT-II formula directly (O(N²),
    audit-friendly; faster Lee-style decompositions land alongside
    LF/HF subband decode in round 9+).
  - `src/lib.rs` — `decode_codestream`'s encoding gate now special-
    cases `Encoding::VarDct` to invoke
    `vardct::recognise_vardct_codestream` and emit a VarDCT-specific
    `Error::Unsupported` message rather than the generic round-7
    one.
  - End-to-end VarDCT pixel decode (LF subband decode, HF subband
    decode, dequant, inverse transform dispatch across block sizes
    8×8/8×16/16×8/16×16/32×32/64×64/DCT4/DCT8/IDENTITY/AFV,
    Chroma-from-Luma, Gaborish smoothing, EPF) is round-9+ work.

  **Tests**
  - `tests/round8_vardct_scaffold.rs` — verifies the 5 small
    lossless fixtures still pixel-correct (regression sentinel
    against the `(D, log_eff)` tuple refactor) plus VarDCT
    primitive sanity checks.
  - `src/ans/distribution.rs` — new
    `branch3_alphabet_size_above_table_size_is_truncated` sentinel
    test for the SPECGAP truncation behaviour.

- **Round 7 (2024-spec)** — four-piece refactor wiring the GlobalModular
  partial-decode path to per-PassGroup decode + post-PassGroup inverse
  transforms (Annex G.1.3 last paragraph + G.4.2). The orchestration
  is in place; pixel-correct decode of the committed multi-group
  fixture is blocked at a documented spec-vs-reference SPECGAP (cjxl
  0.11.1's multi-group ANS streams emit `alphabet_size > table_size`
  for log_alpha=5, which the spec text in C.2.5 implies should be
  rejected). Round-8 will resolve the SPECGAP once docs collaborator
  clarifies the alphabet cap.
  - **`src/global_modular.rs`** — `GlobalModular::read` now obeys
    G.1.3's "stops decoding at channels exceeding `group_dim`" rule.
    Channels too large for GlobalModular are zero-filled placeholders
    and `fully_decoded = false`; the bundle stashes
    `nb_meta_channels`, `transforms`, and `global_tree` for the
    per-PassGroup decode to consume. New
    `apply_inverse_transforms(image, transforms, bit_depth)` is the
    transform pass that the multi-group path invokes AFTER all
    PassGroups complete (G.4.2 last paragraph).
  - **`src/modular_fdis.rs`** — new public
    `decode_channels_at_stream(br, descs, tree, wp, stream_index)`
    threads the Table H.4 stream-index property through the channel-
    decode loop (the legacy `decode_channels` is a thin wrapper that
    passes `stream_index = 0`). `MaTreeFdis::cloned_with_fresh_state`
    lets per-section sub-bitstreams reuse the global tree's static
    shape + clustered distributions while reading a fresh ANS state
    init for each section (per H.2's "global MA tree and its clustered
    distributions are used as decoded from the GlobalModular section").
    `MaTreeFdis`, `EntropyStream`, `ClusterEntropy`, `HybridUintState`,
    `AnsDecoder` all gain `Clone`.
  - **`src/pass_group.rs`** —
    `decode_modular_group_into(br, fh, lf_global, pass_idx, group_idx)`
    decodes one PassGroup's modular sub-bitstream. The contributing-
    channel filter implements G.4.2's criterion (channel exceeds
    group_dim, hshift<3 OR vshift<3, minshift<=min(hshift,vshift)<
    maxshift, not already decoded). The decoded samples are copied
    back into `lf_global.global_modular.image` at the rectangle
    derived from the group's frame-coordinates origin shifted by
    hshift/vshift. `compute_pass_shift_range` now takes `num_passes`
    and models an implicit `n=num_ds` final-resolution entry that the
    spec text omits (documented SPECGAP — without it, single-pass
    frames would have minshift=maxshift=3 and decode no modular data).
  - **`src/toc.rs`** — TOC entries of value 0 are now accepted (an
    empty LfGroup or PassGroup section is legal when no channel
    matches that section's filter). Round 6 over-strictly rejected
    `entry == 0`.
  - **`src/ans/cluster.rs`** — `read_general_clustering` now handles
    the prefix-coded sub-stream branch (the simple-clustering path
    covered by the round-2..6 fixtures avoided this branch
    altogether).
  - **`src/lib.rs`** — `decode_codestream` reads each TOC slot as a
    fresh sub-bitstream-bounded `BitReader`, dispatches LfGlobal
    (slot 0), then iterates `pass_idx × group_idx` PassGroups (slots
    `1 + num_lf_groups + p*num_groups + g`), then applies inverse
    transforms over the assembled image. Single-group / single-pass
    frames continue to use the round-3..6 fast path so the five
    pixel-correct lossless fixtures remain regression-free.
  - **`tests/fixtures/synth_320_grey/`** — a 320×320 grey gradient
    encoded by cjxl 0.11.1 (`-d 0 -m 1 -e 1 -g 0 -R 0`) producing a
    9-group multi-group lossless modular fixture. Committed for round-8
    once the SPECGAP above is resolved.

- **Round 6 (2024-spec)** — Annex E.4 ICC profile decode + LfGroup /
  PassGroup type scaffolding.
  - **`src/icc.rs`** — full ICC profile decoder per Annex E.4. Reads
    `enc_size = U64()`, then 41 pre-clustered distributions (the
    existing `EntropyStream::read(br, 41)` infrastructure built for
    Modular), then `enc_size` bytes via `DecodeHybridVarLenUint`
    driven by the `IccContext(i, prev_byte, prev_prev_byte)`
    41-context function from E.4.1. The encoded byte stream is split
    into `output_size` (Varint) + `commands_size` (Varint) prefix +
    command stream + data stream, then walked through E.4.3 (header
    with predicted-byte ladder), E.4.4 (tag list with 21-tagcode
    switch + previous_tagstart / previous_tagsize accumulation), and
    E.4.5 (main content with command set 1 / 2 / 3 / 4 / 10 / 16-23
    + Nth-order predictor at orders 0/1/2). 14 unit tests
    (round-trip helpers + spec-listing edge cases incl. the example
    "shuffle of (1,2,3,4,5,6,7) at width 2 → (1,5,2,6,3,7,4)").
  - **`src/lf_group.rs`** — Annex G.2 type scaffolding. `LfGroup`
    bundle (Table G.3) + `LfCoefficients` (G.2.2 — VarDCT only) +
    `ModularLfGroup` (G.2.3 — always present) + `HfMetadata` (G.2.4).
    Per-LfGroup decode itself is round-7 work; the parser stub
    returns `Error::Unsupported` with a precise round-7 follow-up
    message. `ModularLfGroup::rect_for_index` does compute the
    per-LfGroup pixel rectangle in frame coordinates.
  - **`src/pass_group.rs`** — Annex G.4 type scaffolding. `PassGroup`
    bundle (Table G.5) + `ModularGroupData` (G.4.2). Per-PassGroup
    decode is round-7 work; `ModularGroupData::rect_for_index`
    computes per-group pixel rectangles. Plus
    `compute_pass_shift_range(pass_index, downsample, last_pass)`
    implementing the `(minshift, maxshift)` recurrence from the
    G.4.2 first paragraph: pass 0 starts at maxshift=3, subsequent
    passes inherit maxshift = previous pass's minshift; minshift
    comes from the smallest `log2(downsample[n])` over `n` with
    `last_pass[n] == p`, falling back to maxshift if no match.
  - **`lib::decode_codestream`** — when
    `metadata.colour_encoding.want_icc == true` the bit reader is
    now correctly advanced past the ICC stream via
    `icc::decode_encoded_icc_stream` + `icc::reconstruct_icc_profile`,
    instead of erroring with "Annex B ICC stream not yet wired". A
    minimal ICC.1 sanity check verifies the "acsp" magic at offset
    36; the decoded bytes are not propagated to `VideoFrame`
    (`oxideav_core::VideoFrame` has no ICC slot in 0.1.x).
    Multi-LfGroup / multi-group / multi-pass / VarDCT frames now
    fail with precise round-7-targeting error messages instead of
    the generic "TOC with N entries" rejection.

### Round-6 acceptance

- All 5 currently-pixel-correct fixtures still decode pixel-correct
  vs `expected.png`: pixel-1x1, gray-64x64, gradient-64x64-lossless,
  palette-32x32, grey_8x8_lossless. (No regression of the
  five-round single-group decode path.)
- 32 new unit tests (14 ICC + 8 LfGroup + 10 PassGroup); total test
  count goes from 211 to 243.
- `cargo clippy --all-targets -- -D warnings` clean.
- `cargo fmt --check` clean.

### Round-6 deferred (round-7 candidates)

- LfGroup / PassGroup actual decode wiring: blocked on four
  coordinated changes — GlobalModular `nb_meta_channels`-aware
  partial decode (G.1.3 last paragraph), `stream_index` threading
  through `decode_channels` (Table H.4 property 1), TOC permutation
  awareness, and inverse-transform application timing (post-PassGroup
  per G.4.2 last sentence). These four are too coupled to ship
  individually without regressing the five pixel-correct fixtures.
- Multi-group lossless modular fixture: docs corpus has no fixture
  in this category (the smallest multi-group fixture
  `large-1024x768-d2` is VarDCT). Round 7 should produce one via
  `cjxl input.png output.jxl -d 0 -e 7` against a 256×256+ lossless
  PNG and commit it to `tests/fixtures/`.
- ICC bytes propagation to `oxideav_core::VideoFrame`: the parsed
  ICC profile is currently discarded after sanity-check because
  there's no `VideoFrame::icc_profile` slot in `oxideav-core 0.1`.
  Round 8+ work should be coordinated with an `oxideav-core` minor
  release that adds the slot.
- XYB inverse transform (§C.5 / §K): deferred — no XYB fixture in
  current pixel-correct corpus. Synthetic XYB fixture would require
  encoder support which doesn't exist in this crate.

### SPECGAP entries (round 6)

None new. The Annex E.4 ICC pseudocode in the 2024 published edition
is complete and unambiguous; no round-7 SPECGAP pivot is required
for it.

- **Round 5 (2024-spec)** — RFC 7932 §3.5 prefix-code histogram Kraft
  early-stop fix; `grey_8x8_lossless.jxl` (cjxl 0.11.1, 180-byte
  emit) now decodes pixel-correct (all 64 bytes equal 128 as
  expected for a constant-grey PGM input).
  - **Root cause** — `read_complex_prefix` decoded all `count`
    code-lengths regardless of whether the running Kraft sum had
    already reached `1 << 15`. cjxl 0.11.1 emits histograms whose
    Kraft saturates mid-stream (specifically the cluster[1] histogram
    at bit 299..549 of the grey_8x8 fixture: 251 lengths reach
    Kraft = 32768 exactly; the remaining 6 lengths must be treated
    as implicit zeros per RFC 7932 §3.5).
  - **Fix** — track a running Kraft sum inside the lengths loop;
    once it reaches `1 << 15`, break early and rely on the initial
    `vec![0u32; alphabet_size]` to leave the trailing entries as
    implicit zeros. Repeat-16 (re-emit previous non-zero length) is
    also instrumented to short-circuit when its replication crosses
    the Kraft boundary.
  - **Bisect** — `tests/round5_grey_8x8_cluster_bisect.rs` walks the
    symbol-stream prelude bit-by-bit, decoding each cluster's prefix
    histogram and printing the clcl array, the Kraft sum, and the
    per-symbol code-length array. Cluster 1 was the failing one;
    the round-4 trace stopped at bit 563 with Kraft=32832 (64 over
    budget). `src/ans/prefix.rs` exposes a public `diagnose_complex_prefix`
    entry point that captures partial state even on failure.
  - **New API surface** — `read_prefix_code_traced` /
    `read_complex_prefix_traced` / `diagnose_complex_prefix` /
    `ClclTrace` are public so future bisect tests can reproduce the
    same per-cluster step-by-step trace without copy-paste.

- **Round 4 (2024-spec)** — three independent decoder bugs fixed; all
  three previously-blocked single-group docs fixtures
  (`gradient-64x64-lossless.jxl`, `palette-32x32.jxl`, plus the round-3
  baseline `gray-64x64.jxl`) now decode pixel-correct against their
  committed `expected.png` references via a new full-image PNG-decoder
  comparison harness (`tests/round4_pixel_correctness.rs`).
  - **2024-spec C.3.3 `ReadUint` formula fix** — round 3 computed the
    extra-bits count as `n = split_exponent + ((token - split) >>
    (msb + lsb))` but spec C.3.3 says
    `n = (split_exponent - msb_in_token - lsb_in_token) +
    ((token - split) >> (msb + lsb))`. The missing `- msb - lsb`
    inflated `n` by `(msb + lsb)` extra bits per above-split token,
    which is the root cause of "12× bits/token" over-consumption that
    blocked `gradient-64x64` and `palette-32x32` in round 3.
    `HybridUintConfig::read_uint` now uses the spec formula; the
    in-tree `encode_uint` round-trip helper was likewise updated to
    keep the existing round-trip unit tests passing.
  - **2024-spec H.5.2 Self-correcting predictor — three sign / formula
    fixes**:
    1. `subpred[3]` had `n8.wrapping_add(...)` in round 3; spec listing
       reads `subpred[3] = N3 - (...)`. Sign flipped to
       `wrapping_sub`.
    2. `error2weight` was missing the trailing `>> shift`. Spec:
       `4 + ((maxweight * ((1<<24) Idiv ((err_sum >> shift) + 1))) >> shift)`.
       The missing outer shift inflated weights non-uniformly across
       sub-predictors when their shifts differ, producing wrong
       sub-predictor mixing.
    3. `s = (sum_weights >> 1) - 1` per spec; round 3 omitted the
       `- 1`.
  - **2024-spec H.5.1 `err[i]` formula fix** — round 3 stored
    `abs(((subpred[i] + 3) >> 3) - true_value)`; spec is
    `(abs(subpred[i] - (true_value << 3)) + 3) >> 3`. These differ in
    rounding, producing wrong sub_err values that propagate to
    downstream WP weights.
  - **2024-spec H.5.2 sub_err edge cases** — when N or NW does not
    exist for the `err_sum[i]` neighbour gathering, spec says use 0
    (for N, W, WW) or N's value (for NW, NE). Round 3 used 0 for all
    out-of-range neighbours; corrected to use N's err for NW at
    column 0.
  - **2024-spec H.5.2 rightmost-column carry** — spec adds
    `err[i]_W` to `err_sum[i]` when `x == width - 1`. Round 3
    omitted this. Now applied via an explicit branch.
  - **2024-spec H.5 / H.4 max_error semantics** — round 3 used the
    PREVIOUS sample's max_error for property 15 of the CURRENT
    sample. Spec calls `wp_predict` first to get max_error for the
    current sample, then uses that as `property[15]` for the MA-tree
    decision. Restructured `decode_channels` to call WP up-front,
    use the result for both property 15 and (if the leaf picks
    predictor 6) the prediction value.
  - **`tests/round4_pixel_correctness.rs`** — full-image PNG-backed
    pixel-correctness harness (4 fixtures: `pixel-1x1`,
    `gray-64x64`, `gradient-64x64-lossless`, `palette-32x32`) plus
    a manual `palette_invasive_pixel_decode` diagnostic that walks
    decode_channels token-by-token printing bit positions, kept for
    round-5 work.
  - **`png` dev-dependency** (`png = "0.18"`) — pulled only by the
    test harness; no codec-semantics overlap with JPEG XL itself.
- **Round 3 (2024-spec)** — bit-alignment fix at the GlobalModular →
  inner-Modular boundary + ANS alias-mapping conditional-offset fix.
  After this round, `gray-64x64.jxl` decodes pixel-correct against
  its committed `expected.png` reference (gradient pattern
  `pixel(x, y) = ((x + y) * 2) & 0xff`, first scanline `0, 2, 4, …`).
  - **2024-spec C.3.2 (ANS state init position)** — round 1+2 read
    the ANS `u(32)` state initialiser EAGERLY at end of the entropy
    stream prelude inside `EntropyStream::read`. Empirical bisect
    against `cjxl 0.12.0` traces shows the state init is emitted
    AFTER the inner Modular sub-bitstream's ModularHeader (i.e.
    after `use_global_tree` / `WPHeader` / `nb_transforms` /
    `transforms`) and IMMEDIATELY before the first symbol decode.
    Round 3 splits the prelude reading from the state init reading
    via a new `EntropyStream::read_ans_state_init` method, which
    `decode_channels` invokes just before the first per-pixel
    `DecodeHybridVarLenUint` call. Position confirmed by tracing
    inner_use_global_tree against the expected `1` bit in cjxl's
    bytestream: bit 199 (gray-64x64), bit 338 (gradient-64x64),
    bit 359 (palette-32x32) all read `1` (true) once the state init
    is deferred — they were reading `0` (false) when the state init
    was eager.
  - **2024-spec C.2.6 (alias mapping conditional offset)** — round 1
    `AliasTable::lookup` always returned `offset = offsets[i] + pos`,
    but spec C.2.6 makes the formula CONDITIONAL on whether
    `pos >= cutoffs[i]`: in the "stays in own bucket" branch the
    offset is just `pos` (no `+ offsets[i]`). The unconditional
    formula caused incorrect ANS state evolution and triggered
    extra `u(16)` refills that ran the bitreader past EOF on
    small ANS-path fixtures. Round 3 adds the conditional.
  - **`gray-64x64.jxl` pixel-correct end-to-end** — first lossless
    Modular fixture > 1×1 to decode without EOF. Output checked
    against the gradient pattern in `docs/image/jpegxl/fixtures/
    gray-64x64/expected.png` first 16 pixels (0, 2, 4, …, 30) +
    histogram (min=0 max=252 mean=126.0).
  - **Diagnostic tooling**: `tests/round3_bit_alignment_bisect.rs`
    — eight tests (4 manual bisects + 4 production-path walks)
    that print bit positions at every spec milestone for the four
    target fixtures, with cross-reference comments against trace.
- **Round 2 (2024-spec)** — Inverse Modular transforms (Annex H.6) +
  full Self-correcting predictor (Annex H.5) + 2024-spec-correctness
  fixes for the entropy stream prelude (Annex C.2.1) and CLCL prefix
  decode (RFC 7932 §3.5), built additively on round 1's pixel-1x1
  pixel-correct decode.
  - **`modular_fdis::inverse_palette` (Annex H.6.4)** — full inverse
    palette transform incl. delta-palette via the verbatim
    `K_DELTA_PALETTE[72][3]` table (transcribed from FDIS Listing
    L.6), implicit colour extrapolation via the bitdepth-scaled
    formulas, and per-channel re-expansion from a single index
    channel + meta-channel palette to `num_c` colour channels.
  - **`modular_fdis::inverse_rct` (Annex H.6.3)** — all 6 RCT type
    modes (`type ∈ [0, 6]`) × 6 permutations = 42 `rct_type` codes,
    incl. the YCgCo branch (type==6) that uses the 4-step inverse.
    Channel triple `(A, B, C)` re-mapped to `(V[0], V[1], V[2])` via
    spec-formula permutations.
  - **`modular_fdis::horiz_isqueeze` / `vert_isqueeze` (Annex H.6.2)**
    — pair-merge inverse Squeeze step with the spec's `tendency()`
    function. Default-params (empty `squeeze_params`) defers to a
    later round.
  - **`global_modular::apply_transforms_to_channel_layout`** now
    handles Squeeze layout (channel dim halving + residu-channel
    insertion at `r + c - begin`).
  - **`global_modular`** applies inverse transforms in REVERSE order
    after `decode_channels` per H.6's "from last to first" rule,
    instead of erroring out as in round 1.
  - **`modular_fdis::WpState` + `wp_predict` (Annex H.5)** — full
    Self-correcting predictor with `true_err`, `sub_err[0..4]`
    per-channel arrays, 4 sub-predictor weights, and the H.5.2
    `error2weight` clamping. State updates after every sample
    decode regardless of whether predictor 6 was selected (so future
    predictor-6 calls see correct history).
  - **`modular_fdis::get_properties`** now wires `property[15]` to
    the WP `max_error` value (round 1 left it at 0).
  - **2024-spec C.2.1 fix in `ans::cluster::read_general_clustering`**:
    `use_prefix_code` ↔ `log_alphabet_size` mapping was reversed
    (round 1 fixed `EntropyStream::read` but missed the same swap
    in the cluster sub-stream).
  - **RFC 7932 §3.5 CLCL prefix-decode fix**: the 6-symbol
    code-length-code lookup interprets codewords as "bits parsed
    right to left" — the rightmost char of each codeword is the
    FIRST bit read. This is equivalent to LSB-first packing with
    no bit-reversal (round 1 incorrectly bit-reversed, breaking
    every fixture using complex-prefix codes).
  - **`bitreader::pu0` is now lenient** — does not enforce zero
    padding bits before byte boundaries. cjxl 0.12.0 emits non-zero
    padding on small fixtures (gradient-64x64, palette-32x32) at
    the metadata→frame_header alignment; the 2024 spec's text says
    the zero-padding is "for validity" only, not a decode-time
    requirement, and `djxl` accepts the same streams.
  - **`metadata_fdis::ImageMetadataFdis::read` tail dropped** — the
    FDIS-2021 `default_transform` Bool + `cw_mask` u(3) +
    per-mask F16 weight arrays were over-reading by 4-5 bits
    relative to libjxl's actual stream consumption. Round 2 leaves
    these at their defaults (`default_transform=true, cw_mask=0`)
    and SPECGAPs the exact gating condition.
  - **3 new soft fixture tests** (`r2_gradient_decode_attempt`,
    `r2_palette_decode_attempt`, `r2_gray_docs_decode_attempt`)
    against the docs/image/jpegxl/fixtures/ corpus. These currently
    fail at GlobalModular entropy stream prelude alignment in the
    complex-prefix path but the inverse-transform infrastructure
    they would feed is verified by unit tests.
  - **`pixel-1x1.jxl` regression-free** — the 1×1 RGB lossless
    acceptance fixture from round 1 still decodes to R=255 G=0 B=0.

- **Round 1 (2024-spec)** — Modular sub-bitstream pixel decode
  end-to-end against the final ISO/IEC 18181-1:2024 core spec (Annex
  H), built on top of the round-1..3 baseline:
  - `modular_fdis::evaluate_tree` walks decision-node MA trees per
    H.4.1, replacing the round-3 single-leaf-only restriction.
  - `modular_fdis::get_properties` computes the 16 base properties
    of Table H.4 plus per-previous-channel properties (4 each for
    every channel with matching dims/shifts).
  - `modular_fdis::Neighbours` materialises the 7 prediction
    neighbours per Table H.2 with the H.3 edge-case fallbacks.
  - `modular_fdis::predict` covers Table H.3 predictors 0-5 + 7-13;
    predictor 6 (Self-correcting) is implemented for the trivial
    (0, 0) origin case (returns 0 — full WP defers to round 2).
  - `modular_fdis::TransformInfo` + `TransformId` parses the H.7
    bundle for `nb_transforms > 0`; channel-list adjustment for
    Palette is applied; inverse Palette / Squeeze application defers
    to round 2 with a clean `Error::Unsupported` exit point.
  - `decode_codestream` accepts RGB images (3 channels) in addition
    to Grey, producing 3 / 1 plane VideoFrames respectively.
  - `pixel-1x1.jxl` (1×1 RGB lossless, 22 B fixture from
    `docs/image/jpegxl/fixtures/pixel-1x1/`) now decodes
    pixel-correct: R=255, G=0, B=0 (matches `expected.png`).
  - Black-box validator test for `djxl` confirms the binary decodes
    the same `gray-64x64` fixture; we never read djxl/cjxl source.
- **FDIS-2021 spec typo #5 documented and corrected**: D.3.1's
  `use_prefix_code` ↔ `log_alphabet_size` mapping was swapped in the
  FDIS 2021 text (`if use_prefix_code is 1 → log_alphabet_size = 5 +
  u(2)`); the 2024-published edition (C.2.1) reverses it (prefix →
  15, ANS → 5+u(2)) which matches the libjxl reference output
  observed via cjxl/djxl. The implementation in
  `modular_fdis::EntropyStream::read` now follows the 2024 reading.

### Removed

- **Decoder rounds 7-11 + encoder rounds 1-6 RETIRED 2026-05-08** under
  fruits-of-poisonous-tree. The `OxideAV/docs` repository retired
  `image/jpegxl/libjxl-trace-reverse-engineering.md` (the 792-line
  behavioural-trace writeup) on 2026-05-06 (commit `d732002`); the
  retire reasoning applies to any code authored by an agent that read
  that doc, even when no source was literally quoted. This crate's
  master was reset to `9d79695` (round-3 LfGlobal + GlobalModular +
  Modular sub-bitstream wiring, 2026-05-01) — the last commit before
  the retired trace doc landed in `OxideAV/docs` (`8931c26`,
  2026-05-02 22:55). The pre-retirement history is preserved on the
  `old` branch for forensics.
  - **Retired decoder commits**: `403f256` (round 7 — typo #6/#7 +
    MA-tree decodes), `06b4d00` (modular pre-check scope),
    `d49e583` (round 8 — prefix early-terminate),
    `ba225c2` / `1217a08` / `1540102` / `7827d96` / `52b1cfb` /
    `8258cdc` / `a2419a6` (round 9 — typo #8 + instrumentation),
    `ab5f94a` (round 10 — kRCT/kPalette/kSqueeze parsing + dispatch),
    `2e41c1d` (round 11 — Appendix B four-range index partition).
  - **Retired encoder commits**: `a53e041` / `198f9e4` / `5f35de8` /
    `f83a6d8` / `0c9b9d8` / `88f05ee` / `6215efc` / `39b2e73` /
    `dd8be6e` / `65195e5` / `1925527` / `fedb620` / `9804c79` (encoder
    rounds 1-6 — independent codec surface but authored within the
    same trace-doc-contaminated session window).
  - **Retired infrastructure commits**: `4f1b6bd` (CI workflow
    centralisation), `9a8b33d` (standalone-friendly registry feature),
    `2cb9943` (register_containers extension lookup), `dd68816`
    (register entry-point unification), `cde6f6a` (auto-register
    macro), `e4ea5b7` (`make_decoder` → `first_decoder` rename),
    `852ac81` (re-export `__oxideav_entry`), `9d3e999` (drop linkme
    dep). Re-applicable in non-narrative plumbing rounds later.
  - **Retired crates.io versions** (yank pending): v0.0.5 (published
    2026-05-04), v0.0.6 (2026-05-04), v0.0.7 (2026-05-05). Tags
    v0.0.5 / v0.0.6 / v0.0.7 deleted from `origin`. Version bumped
    0.0.4 → 0.0.8 in this commit to skip the yanked range.
  - **Forward path**: a strict-isolation `docs/image/jpegxl-cleanroom/`
    workspace with the four-role layout (Specifier / Extractor /
    Implementer / Auditor) — Specifier wall: ISO/IEC 18181-1 FDIS +
    18181-3 conformance corpus only, no libjxl source ever. Modelled
    after `docs/video/msmpeg4/`, `docs/video/magicyuv/`,
    `docs/audio/tta-cleanroom/`. Until that workspace exists, this
    crate ships only the round-1..3 ANS + headers + LfGlobal +
    GlobalModular wiring; no further decoder rounds will land.

### Changed

- API shim for the post-retire workspace: `register(ctx: &mut RuntimeContext)`
  + `register_codecs(reg: &mut CodecRegistry)` + `oxideav_core::register!`
  macro call (current registration pattern); the round-1..3 test that
  used `reg.make_decoder` now uses `ctx.codecs.first_decoder` to match
  the post-rename `oxideav-core` API.

### Added

- New `ans` module implementing the FDIS 18181-1:2021 Annex D entropy
  layer (round 1 of the committee-draft → FDIS migration). Submodules:
  - `ans::prefix` — Brotli (RFC 7932) §3.4 simple + §3.5 complex
    prefix codes, used by the `use_prefix_code == 1` histogram path
    of D.3.1.
  - `ans::alias` — alias-mapping table init + lookup (D.3.2,
    Listings D.1 + D.2). Implements Vose's alias method with the
    spec PDF's u/o/i variable typo corrected.
  - `ans::symbol` — 32-bit-state ANS reverse decoder (D.3.3,
    Listing D.3) including the `0x130000` end-of-stream check.
  - `ans::distribution` — ANS distribution decoder (D.3.4,
    Listing D.4) with the verbatim 128 × 2 `kLogCountLut` lookup
    table transcribed from p. 64 of the FDIS PDF.
  - `ans::cluster` — distribution clustering simple-path + the
    inverse move-to-front transform (D.3.5, Listing D.5).
  - `ans::hybrid` — hybrid-integer LZ77 decode driver (D.3.6,
    Listing D.6) with the verbatim 120 × 2 `kSpecialDistances`
    lookup table transcribed from p. 66 of the FDIS PDF, plus a
    1 MiB sliding window per stream.
  - `ans::hybrid_config` — `HybridUintConfig` decode + `ReadUint`
    (D.3.7, Listing D.7).
  Every allocation is bounded against the input length; the
  module ships 45 self-contained unit tests covering hand-built
  bitstreams from each spec listing plus four malicious-input
  cases (oversized log_alphabet_size, oversized alphabet, huge
  hybrid token, huge prefix-code alphabet).
  The committee-draft `abrac` / `begabrac` / `matree` / `modular`
  pipeline and the registered `make_decoder` are intentionally
  untouched — round 2 will wire the new ANS coder behind a
  FrameHeader + TOC entry point.
- `BitReader` gains `peek_bits(n)` / `advance_bits(n)` / `bits_remaining()`
  / `read_u8_value()` to support the ANS distribution decoder
  (D.3.4 reads `u(7)` for the kLogCountLut key without advancing,
  then advances by the table-derived step count).

- Modular sub-bitstream channel decoder per the 2019 committee draft
  (`arxiv-1908.03565v2`, Annexes C.9 + D.7), a stepping stone toward
  full FDIS 18181-1 support. New modules:
  - `abrac` — bit-level adaptive range coder (D.7).
  - `begabrac` — bounded-Exp-Golomb integer coder over a known signed
    range, layered on `abrac` (D.7.1).
  - `matree` — meta-adaptive decision tree that picks a per-context
    BEGABRAC for each pixel (D.7.2 / D.7.3).
  - `predictors` — five named pixel predictors (Zero, Average,
    Gradient, Left, Top) from C.9.3.1.
  - `modular` — channel-header parser plus the per-pixel property +
    predictor + entropy decode loop, exposed as
    `modular::decode_single_channel`.
  - `BitReader` gains `pu0()` (zero-padded byte align), `pu()`
    (byte-align value), `read_varint()` (A.3.1.5), and a `data()`
    accessor used by entropy coders that switch from bits to bytes.
- DoS-hardening of the Modular decode path against malformed
  channel headers and adversarial entropy streams:
  - `Channel::try_new` refuses dimensions larger than
    `MAX_CHANNEL_DIM` (32 768) per side or pixel counts above
    `MAX_CHANNEL_PIXELS` (256 M); the bitstream-driven entry point
    `decode_single_channel` now uses `try_new` so a forged
    width/height pair returns `InvalidData` instead of asking the
    allocator for terabytes.
  - `MaTree::decode` caps the bit-depth `n` at `MAX_VALUE_BIT_DEPTH`
    (32) so a pathological caller can't make each leaf BEGABRAC
    allocate gigabytes of mantissa context.
  - `decode_subtree` caps the total node count at
    `MAX_MA_TREE_NODES` (1 << 20) and recursion depth at
    `MAX_MA_TREE_DEPTH` (1024), preventing both heap exhaustion and
    stack overflow when the entropy stream keeps emitting "decision
    node" instead of "leaf".
- Regression tests for the hardening above, including a
  hand-crafted 1 M × 1 M channel-header fixture that asserts
  `decode_single_channel` rejects with `InvalidData` rather than
  allocating.

### Changed

- Crate description updated to mention the Modular sub-bitstream
  decode now landed (committee-draft path).
- Doc-comment in `lib.rs` updated to reflect the new module layout
  and the remaining gap toward FDIS 18181-1 (FrameHeader/TOC,
  Squeeze, VarDCT, ANS-based entropy).

### Removed

- `SPEC_BLOCKED.md`: the ISO/IEC 18181-1 normative spec (committee
  draft + FDIS) is now present in `docs/image/jpegxl/`, so the
  block is lifted. Migration to the FDIS layout (ANS entropy,
  FrameHeader, TOC, ImageMetadata FDIS shape) is tracked as the
  next round of work, not a block.

## [0.0.4](https://github.com/OxideAV/oxideav-jpegxl/compare/v0.0.3...v0.0.4) - 2026-04-25

### Other

- drop oxideav-codec/oxideav-container shims, import from oxideav-core
- drop Cargo.lock — this crate is a library
- bump oxideav-core / oxideav-codec dep examples to "0.1"
- bump to oxideav-core 0.1.1 + codec 0.1.1
- migrate register() to CodecInfo builder
- bump oxideav-core + oxideav-codec deps to "0.1"
