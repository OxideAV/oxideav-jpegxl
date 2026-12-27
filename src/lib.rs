//! JPEG XL (JXL) decoder.
//!
//! The stable surface is the image-crate contract at the crate root
//! (`IMAGE_CRATE_API.md`): [`probe`], [`info`], [`decode`],
//! [`decode_with`], [`decode_rgb8`] / [`decode_rgba8`], [`decode_all`],
//! [`decode_from`], the always-`Unsupported` `encode*` family (the crate
//! is decoder-only), the [`JxlImage`] record and [`DecodeOptions`] /
//! [`EncodeOptions`] / [`JxlError`]. With the default-on `registry`
//! feature the `registry` module adds the `oxideav-core` adapter
//! (`register`, `make_decoder`, the `VideoFrame` bridge). Everything
//! below the contract is decode plumbing, `#[doc(hidden)]` where it is
//! `pub` for the fixture suite and fuzz targets. The remainder of this
//! page is the round-by-round construction log.
//!
//! JPEG XL is ISO/IEC 18181 (final specification 2022). It supersedes
//! classic JPEG with a modal design that separates a "VarDCT" path
//! (variable-size DCT + LF/HF subbands, quality-competitive with AVIF
//! and modern JPEG) from a "Modular" path (grid-of-pixels predictor +
//! MA-tree range coder, strong at lossless + non-photo material).
//!
//! This crate currently ships:
//!
//! * Container + signature detection for both JXL wrappings:
//!   raw codestream (`FF 0A`) and ISOBMFF-wrapped
//!   (`00 00 00 0C 4A 58 4C 20 0D 0A 87 0A`), including extraction of
//!   the codestream from `jxlc` / `jxlp` boxes.
//! * An LSB-first [`bitreader::BitReader`] matching the reference
//!   bit packing used by the codestream.
//! * Parsing of the codestream preamble: [`metadata::SizeHeader`] and the
//!   [`metadata::ImageMetadata`] fields up to `num_extra_channels`
//!   (bit depth, orientation, preview/animation flags). Fuller
//!   ColorEncoding + ToneMapping decoding is deferred.
//! * Modular sub-bitstream pixel decode (per the 2019 committee draft,
//!   Annexes C.9 + D.7), made of:
//!   - [`abrac::Abrac`] — the bit-level adaptive range coder (D.7);
//!   - [`begabrac::Begabrac`] — bounded-Exp-Golomb integer coder over a
//!     known signed range (D.7.1);
//!   - [`matree::MaTree`] — the meta-adaptive decision tree that picks
//!     a per-context BEGABRAC for each pixel (D.7.2 / D.7.3);
//!   - [`predictors`] — the five named pixel predictors (Zero, Average,
//!     Gradient, Left, Top) from C.9.3.1;
//!   - [`modular`] — the channel header parser plus the per-pixel
//!     property + predictor + entropy decode loop.
//!
//! The integrated registered decoder is not yet wired: the registered
//! `make_decoder` reports [`Error::Unsupported`] because the surrounding
//! codestream framing (FrameHeader + TOC + frame-byte alignment) is not
//! yet wired to the per-channel path. Programs that only need
//! probe-level information (dimensions, bit depth) should call
//! [`info`] directly; programs that want to drive the per-channel
//! Modular decode end-to-end should instantiate
//! [`modular::decode_single_channel`] against a hand-built fixture
//! (unit tests in `modular` show the expected wire format).
//!
//! Follow-up work (tracked for the eventual landing PR):
//!
//! * GlobalModular wiring (C.4.8) so the FDIS path can actually drive
//!   the Modular sub-bitstream end-to-end.
//! * Squeeze inverse transform (I.3) for multi-resolution Modular
//!   images.
//! * VarDCT-path decoder (variable-size DCT + LF/HF, Chroma-from-Luma,
//!   Gaborish smoothing, EPF) — out of scope for this round.
//! * MABrotli / MAANS entropy coders (the 2019 committee draft's
//!   `entropy_coder` ∈ {1, 2}); only MABEGABRAC (`entropy_coder == 0`)
//!   is implemented today.
//!
//! ## FDIS 18181-1:2021 layer
//!
//! In addition to the committee-draft pipeline above, the FDIS layer
//! is being built up additively across rounds:
//!
//! * Round 1: [`ans`] — FDIS Annex D entropy decoder (prefix codes,
//!   ANS, distribution clustering, hybrid integer coding).
//! * Round 2: [`extensions`] — A.5 Extensions; [`metadata_fdis`] —
//!   full A.6 ImageMetadata refresh including ColorEncoding,
//!   ToneMapping, ExtraChannelInfo, AnimationHeader, OpsinInverseMatrix,
//!   PreviewHeader; [`frame_header`] — C.2 FrameHeader bundle including
//!   Passes, BlendingInfo, RestorationFilter; [`toc`] — C.3 TOC with
//!   Lehmer-code permutation decoder driven by the round-1 ANS layer;
//!   [`ans::cluster::read_general_clustering`] — D.3.5 general path.
//! * Round 3 (planned): GlobalModular wiring + cjxl fixture decode.
//!
//! ## Round-1 (2024-spec) status (this commit)
//!
//! `make_decoder` returns a live decoder (`JxlDecoder`) that handles
//! the simplest end-to-end Modular bitstreams:
//!
//! * Raw codestream OR ISOBMFF wrapping.
//! * Grey (1 plane) OR RGB (3 planes), 8 bits per sample (integer).
//! * Single-group, single-pass frame (`num_groups == 1 &&
//!   num_passes == 1`).
//! * `nb_transforms` arbitrary at the *parse* level (TransformInfo
//!   bundles per H.7 are decoded for any nb_transforms > 0); inverse
//!   application of Palette / Squeeze defers to round 2 with a clean
//!   `Error::Unsupported` exit point. RCT (no channel-list change)
//!   passes through the layout step.
//! * Multi-leaf MA tree evaluated end-to-end (decision-node
//!   `property[k] > value` traversal per H.4.1).
//! * `use_global_tree` is honoured.
//! * No Patches / Splines / NoiseParameters — those are LfGlobal
//!   features round 2 will land alongside the VarDCT path.
//! * No ICC profile (Annex E.4).
//! * Predictor 6 (Annex H.5 Self-correcting) only resolved at the
//!   (0, 0) origin; full WP defers to round 2.
//!
//! The acceptance fixture for round 1 is `pixel-1x1.jxl` (1×1 RGB
//! lossless, 22 B): decodes to R=255 G=0 B=0 matching its
//! `expected.png`.
//!
//! Anything outside this envelope returns
//! [`Error::Unsupported`](crate::error::Error::Unsupported) at the
//! relevant gate point. Wider coverage (VarDCT, Squeeze inverse,
//! Palette inverse, ICC, full WP predictor 6) lands in round 2+.
//!
//! ## Round-6 (2024-spec) additions
//!
//! * **Annex E.4 ICC profile decode** ([`icc`]): the 7-state-equivalent
//!   entropy-coded ICC byte stream (41 pre-clustered distributions +
//!   `IccContext(i, b1, b2)` 41-context function) is decoded into the
//!   final ICC profile bytes per E.4.3 (header), E.4.4 (tag list) and
//!   E.4.5 (main content). When `metadata.colour_encoding.want_icc ==
//!   true` the bit-position is now correctly advanced past the ICC
//!   stream rather than failing with `Error::Unsupported` outright;
//!   the decoded bytes are validated for the "acsp" magic at offset 36
//!   (since round 469 they are surfaced as `JxlImage::metadata.icc`).
//! * **G.2 LfGroup / G.4 PassGroup type scaffolding** ([`lf_group`],
//!   [`pass_group`]): typed bundles + per-group rectangle geometry +
//!   `(minshift, maxshift)` computation per pass. Per-LfGroup and
//!   per-PassGroup decode itself is not yet wired (round-7 follow-up
//!   gated on the GlobalModular `nb_meta_channels`-aware refactor —
//!   see `lf_group` crate-level docs).
//! * Multi-LfGroup / multi-group / multi-pass / VarDCT frames fail
//!   with precise round-7-targeting error messages instead of the
//!   round-3 generic "TOC with N entries" rejection.
//!
//! ## Round-7 (2024-spec) additions
//!
//! Four-piece refactor coordinating the GlobalModular partial-decode
//! path with per-PassGroup decode + post-PassGroup transforms (Annex
//! G.1.3 last paragraph + G.4.2):
//!
//! * **Partial GlobalModular** — [`global_modular::GlobalModular::read`]
//!   stops decoding at any non-meta channel exceeding `group_dim`
//!   (G.1.3 last paragraph). Such channels are zero-filled placeholders
//!   in `image.channels` until per-PassGroup decode fills them.
//! * **`stream_index` threading** —
//!   [`modular_fdis::decode_channels_at_stream`] takes the stream index
//!   from Table H.4: `0` for GlobalModular,
//!   `1 + 3*num_lf_groups + 17 + num_groups * pass_idx + group_idx` for
//!   ModularGroup. Threaded through `get_properties` so the MA tree's
//!   `property[1] > value` decisions select the correct per-section
//!   leaf.
//! * **TOC layout + empty entries** — [`toc::Toc::read`] now accepts
//!   zero-size entries (e.g. an empty LfGroup or PassGroup section is
//!   legal when no channel matches that section's filter). The
//!   `decode_codestream` consumer addresses sections by their TOC
//!   offsets (computed from the entry running sum), with permutation
//!   already handled in the round-2 TOC reader.
//! * **Post-PassGroup transforms** —
//!   [`global_modular::apply_inverse_transforms`] is invoked AFTER all
//!   PassGroups complete (G.4.2 last paragraph), not inside
//!   `GlobalModular::read`, so the inverse transform sees the
//!   fully-assembled image rather than a half-decoded one.
//!
//! Per-PassGroup decode is in
//! [`pass_group::decode_modular_group_into`]; the
//! `(minshift, maxshift)` computation in [`pass_group::compute_pass_shift_range`]
//! models an implicit `n=num_ds` final-resolution entry that the
//! printed spec text omits but whose absence would make single-pass
//! frames decode no modular data (documented SPECGAP).
//!
//! **Round-7 SPECGAP** — cjxl 0.11.1 emits multi-group lossless modular
//! fixtures where the per-cluster ANS distribution's `alphabet_size`
//! exceeds `1 << log_alphabet_size` (specifically: alphabet_size=33
//! against table_size=32 when `log_alphabet_size = 5 + u(2) = 5`). The
//! 2024 spec text in C.2.5 is silent on the cap (the introductory
//! paragraph describes D as a `1 << log_alphabet_size`-element array
//! but the listing's alphabet_size-iterating loop can exceed it).
//!
//! ## Round-8 (2024-spec) additions
//!
//! Two themes:
//!
//! 1. **C.2.5 SPECGAP partial resolution** ([`ans::distribution`]):
//!    [`ans::distribution::read_distribution`] now returns
//!    `(D, log_eff)` where `log_eff` is the effective log_alphabet_size
//!    for downstream alias-table sizing. Round 8 picks
//!    "interpretation C": iterate the logcounts loop for
//!    `min(alphabet_size, table_size)` entries, treating the
//!    bitstream's signalled `alphabet_size > table_size` as a
//!    soft cap (the encoder advertises a wider alphabet but only
//!    serialises `table_size` per-symbol entries). Empirically
//!    validated by parsing the LfGlobal section of
//!    `tests/fixtures/synth_320_grey/synth_320.jxl` cleanly past
//!    the round-7 SPECGAP error. Interpretations A (grow D to
//!    accommodate alphabet_size) and B (drop writes at i >=
//!    table_size, accumulate total_count only over stored entries)
//!    were both tried and rejected — see [`ans::distribution`]
//!    crate docs for the comparison. The synth_320 fixture is
//!    still NOT decoded end-to-end: a separate post-LfGlobal blocker
//!    appears (cjxl emits a 0-byte `PassGroup[0][0]` slot which
//!    contradicts the spec's "all groups carry data per pass"
//!    rule); that is round-9+ work.
//!
//! 2. **VarDCT scaffold** ([`vardct`]): the FrameHeader's
//!    `encoding == kVarDCT` path is now structurally recognised
//!    rather than rejected with a generic `Error::Unsupported`.
//!    The module exposes
//!    [`vardct::recognise_vardct_codestream`] which validates the
//!    round-8 envelope (single LF group, single pass, no extra
//!    channels, Grey or RGB colour space) and returns a
//!    [`vardct::VarDctScaffold`] geometry record. The IDCT-II
//!    primitive for the 8x8 block size ([`vardct::idct1d_8`] +
//!    [`vardct::idct2d_8x8`]) is also wired with unit tests. End-
//!    to-end VarDCT pixel decode (LF subband, HF subband, dequant,
//!    inverse transform dispatch across block sizes 8x8 / 8x16 /
//!    16x8 / 16x16 / 32x32 / 64x64 / DCT4 / IDENTITY / AFV,
//!    Chroma-from-Luma, Gaborish smoothing, EPF) is round-9+
//!    work.
//!
//! ## Round-9 (2024-spec) additions
//!
//! Three concurrent fixes that together unblock the synth_320 fixture
//! (multi-group lossless grey, 320×320, num_groups=9):
//!
//! 1. **§F.3.1 HfGlobal slot is unconditional** — the 2024 spec
//!    bullets list `HfGlobal` for every TOC, with NOTE 1 calling out
//!    that the slot is 0-byte for `encoding == kModular`. Round 8's
//!    `num_toc_entries` / [`toc::Toc::read`] gated HfGlobal on
//!    `encoding == kVarDCT`, off-by-oning every PassGroup index in
//!    multi-group kModular frames. Also: `HfPass[num_passes]` is part
//!    of the `HfGlobal` section per Annex G.3 Table G.4 — round 8 had
//!    incorrectly counted it as separate TOC entries. With both off-
//!    by-ones fixed, synth_320's TOC reads as 12 entries
//!    `[33, 0, 0, 9, 20, 7, 20, 9, 24, 7, 23, 7]` (slot 2 is the 0-
//!    byte HfGlobal, not `PG[0][0]`).
//!
//! 2. **§F.3 first-paragraph zero-padding** — "When decoding a
//!    section, no more bits are read from the codestream than 8 times
//!    the byte size indicated in the TOC; if fewer bits are read,
//!    then the remaining bits of the section all have the value
//!    zero." Round 8's [`bitreader::BitReader`] errored on EOF for
//!    section sub-readers, breaking PassGroup ANS decodes whose
//!    modular sub-bitstreams consumed fewer real bits than the
//!    TOC-stated section size. Round 9 adds
//!    [`bitreader::BitReader::new_section`] which returns 0 for any
//!    read past the end of the section data; the legacy
//!    [`bitreader::BitReader::new`] preserves strict EOF for whole-
//!    codestream parsing.
//!
//! 3. **Per-PassGroup transforms (Annex H.6 inside G.4.2)** —
//!    observed in cjxl 0.11.1's synth_320 edge groups: the encoder
//!    emits a per-group Palette transform (`begin_c=0, num_c=1,
//!    nb_colours=191`) for the 64-pixel-wide column-2 / row-2 groups.
//!    [`pass_group::decode_modular_group_into`] now applies the
//!    transform layout adjustment to the per-group channel descs,
//!    decodes against the adjusted descs, and applies the inverse
//!    transforms LOCALLY before copying samples back into the parent
//!    image. [`global_modular::apply_transforms_to_channel_layout`]
//!    is now `pub` so the per-group reuse path doesn't duplicate the
//!    table.
//!
//! **Round-9 status** — synth_320 reaches end-of-frame without
//! erroring and ~21k of 102400 pixels match the expected
//! `(y + x) & 0xFF` gradient (the first 6 rows across the first two
//! group columns); the remaining pixels drift mid-decode in the
//! smaller edge groups. Full pixel-correctness is round-10 work
//! (suspected residual: ANS state nuance specific to F.3 zero-
//! padded tail OR per-group WP bookkeeping). All five small
//! lossless fixtures still pixel-correct vs round 4's
//! `expected.png`.
//!
//! ## Round-10 (2024-spec) additions
//!
//! Two themes:
//!
//! 1. **C.1 + C.3.3 `lz_dist_ctx` spec-conformance fix** —
//!    `modular_fdis::decode_uint_in` and `decode_uint_in_with_dist`
//!    previously passed the per-symbol leaf context for both the
//!    literal token AND the LZ77 distance token, which contradicts
//!    the spec's "the LZ77 distance token is read using
//!    `D[clusters[lz_dist_ctx]]`" with `lz_dist_ctx = num_dist`
//!    (the dedicated extra context the codestream reserves whenever
//!    `lz77.enabled`). When LZ77 fires, that bug would distort
//!    every copy. Fixed: derive `lz_dist_ctx = cluster_map.len() -
//!    1` from the post-prelude state of the `EntropyStream` and
//!    thread it to `HybridUintState::decode`'s `ctx_lz` argument.
//!    No-op for fixtures whose symbol stream has `lz77.enabled =
//!    false` (synth_320 included).
//!
//! 2. **synth_320 edge-group drift bisect** — instrumented per-
//!    decode tracing pinpoints the first mismatch at `PG[0][0]`
//!    decode #3087 (frame coords y=24, x=14). State 0x9CA780
//!    alias-maps to symbol 30 (cluster 0's low-prob `D[30] = 1`
//!    entry), forcing an ANS refill plus extra bits that
//!    over-consume 21 bits beyond the 9-byte slot. Bisect ruled
//!    out: per-PassGroup transform layout (`PG[0][0]` carries no
//!    transforms; only edge groups do); LZ77 path (off in the
//!    symbol stream); per-channel WP state reset (`PG[0][0]` is the
//!    first group); cluster_map / `dist_multiplier` derivation
//!    (matches H.3). Round-11+ work will need a finer state-by-
//!    state diff against djxl `--debug` (deferred to an Auditor
//!    round) since the implementer wall bars djxl source / the
//!    reference-decoder-trace doc.
//!
//! **Round-10 status** — synth_320 still decodes ~21k of 102400
//! pixels matching the gradient (first 24 rows of `PG[0][0]` and
//! `PG[0][1]` are pixel-correct; drift begins at y=24, x=14). All
//! five small lossless fixtures still pixel-correct.
//!
//! ## Round-11 (2024-spec) additions
//!
//! Three pieces wire LF subband decode (Annex G.2.2 / I.2):
//!
//! 1. **LfGlobal VarDCT bundles** ([`lf_global`]):
//!    [`lf_global::Quantizer`] (FDIS C.4.3 — `global_scale` +
//!    `quant_lf`) drives LF dequant per Listing C.1.
//!    [`lf_global::LfChannelCorrelation`] (C.4.4) carries the CfL
//!    factors used by Annex G to reconstruct X/B from dY (default
//!    `colour_factor=84`, `base_correlation_x=0.0`,
//!    `base_correlation_b=1.0`). [`lf_global::HfBlockContext`]
//!    (C.8.4) implements only the `u(1)==1` default-table fast path
//!    in round 11; the per-LF-threshold / qf-threshold / clustering-
//!    map branch returns `Error::Unsupported`. With these bundles
//!    wired, `LfGlobal::read` advances correctly past the VarDCT-only
//!    region of the LfGlobal slot rather than rejecting outright.
//!
//! 2. **GlobalModular zero-channel acceptance**
//!    ([`global_modular`]): `GlobalModular::read` previously rejected
//!    any frame where `derive_channel_descs` returned 0 channels (the
//!    common VarDCT-without-extras case). Round 11 accepts the empty
//!    case: the inner ModularHeader (`use_global_tree`, `WPHeader`,
//!    `nb_transforms`) is still consumed, but the MA-tree and per-
//!    cluster distribution decode are skipped per FDIS C.9.1 last
//!    sentence ("In the trivial case where N is zero, the decoder
//!    takes no action.").
//!
//! 3. **LfGroup + LfCoefficients** ([`lf_group`]):
//!    [`lf_group::LfCoefficients::read`] reads `extra_precision = u(2)`
//!    per FDIS C.5.3, builds the per-LfGroup channel layout (3 LF
//!    channels of `ceil(group_w/8) × ceil(group_h/8)` samples,
//!    optionally further right-shifted by `frame_header.jpeg_upsampling`
//!    on chroma planes), then drives a Modular sub-bitstream with
//!    `stream_index = 1 + lf_group_index` per Table H.4.
//!    [`lf_group::LfGroup::read`] composes ModularLfGroup (G.2.3 —
//!    round-11 only handles the empty-channel-list case for now)
//!    with LfCoefficients. HfMetadata (G.2.4) is round-12+ work.
//!
//! Acceptance fixture: hand-built minimal VarDCT bitstream — no cjxl
//! dependency, encoded directly from spec listings — covering an
//! 8×8 frame with 1×1 LF coefficient channels, MA tree of one
//! Zero-predictor leaf, and prefix-code symbol stream with
//! alphabet_size=1 (so every decoded LF coefficient is 0). The
//! fixture parses through `LfGlobal::read` → `LfGroup::read` →
//! `LfCoefficients::read` end-to-end. Test:
//! `lf_group::tests::round11_lfgroup_minimal_vardct_one_block_parses`.
//!
//! All five small lossless fixtures stay pixel-correct (see
//! `tests/round11_lf_subband.rs`).
//!
//! ## Round-13 (2024-spec) additions
//!
//! Three pieces tighten the VarDCT pipeline so round-12's unit-tested
//! F.1 / F.2 work actually runs on real codestreams:
//!
//! 1. **DctSelect / HfMul derivation from BlockInfo** ([`dct_select`]):
//!    walks each column of the per-LfGroup BlockInfo channel decoded
//!    in round 12, looks up the transform type in Table C.16, and
//!    places the varblock at the next-empty 8×8 cell of the LfGroup's
//!    block grid (raster order). HfMul is computed as `1 + mul`. The
//!    27-entry transform-type table is committed verbatim with
//!    per-entry `(block_cols, block_rows)` from the FDIS spec.
//!
//! 2. **HfGlobal C.6 default-fast-path** ([`hf_global`]): reads the
//!    `u(1)` dequant-default flag and the `num_hf_presets - 1 =
//!    u(ceil(log2(num_groups)))` field. The non-default-encoding
//!    branch (per-matrix `encoding_mode = u(3)` + Listing C.7
//!    `ReadDctParams()`) returns `Error::Unsupported` until round 14+
//!    wires the full table.
//!
//! 3. **VarDCT pipeline wiring** (`decode_vardct_round13`): the
//!    top-level `decode_one_frame` no longer rejects VarDCT
//!    codestreams at the round-8 scaffold gate. Instead, for
//!    `num_lf_groups == 1 && num_passes == 1`, it now drives:
//!    LfGlobal → LfGroup (LfCoefficients + HfMetadata) → DctSelect
//!    derivation → HfGlobal → F.1 LF dequantisation → F.2 adaptive
//!    smoothing (when not skipped). The round-13 pipeline returns
//!    `Error::Unsupported` with a "round 14+: HF subband decode +
//!    IDCT not yet wired" message AFTER all round-12 work has run on
//!    the real input.
//!
//! Round-13 status — five small lossless Modular fixtures stay
//! pixel-correct; both VarDCT fixtures (`vardct_256x256_d1.jxl` and
//! `vardct_256x256_d3.jxl`, copied from `docs/image/jpegxl/fixtures/`)
//! reach the round-13 pipeline (no longer hit the round-8 scaffold
//! gate).
//!
//! Round-14 candidates (in dependency order):
//!
//! * HfBlockContext non-default-table branch (per-LF thresholds + qf
//!   thresholds + clustering map), required for any cjxl-encoded VarDCT
//!   fixture that doesn't take the `u(1)=1` default-table fast path.
//! * HfGlobal C.6.2 dequant-matrix encoding modes (Listing C.7) +
//!   Listing C.10 `GetDCTQuantWeights` for per-DctSelect dequant
//!   matrices.
//! * HfPass C.7.1 coefficient orders (`used_orders` 13-bit mask,
//!   `DecodePermutation`) + C.7.2 histograms (495 × num_hf_presets ×
//!   nb_block_ctx clustered distributions).
//! * PassGroup HF coefficients C.8.3: per-block `hfp =
//!   u(ceil(log2(num_hf_presets)))` + clustered ANS coeff decode +
//!   F.3 HF dequantisation (Listing F.2 + per-channel scale +
//!   per-DctSelect dequant matrix multiply).
//! * Inverse DCT dispatch across block sizes (8×8 IDCT wired round 8;
//!   8×16 / 16×8 / 16×16 / 32×32 / 64×64 / DCT4 / DCT4×8 / DCT8×4 /
//!   IDENTITY / AFV remain).
//! * Listing I.5 LLF-from-downsampled-LF composition (the bridge from
//!   F.2-smoothed LF samples to varblock LF coefficients) — pure-math
//!   step landed round 121 as [`llf_from_lf`] (FDIS Listings I.15 +
//!   I.16). Still pending: per-LfGroup wiring that drives the
//!   per-varblock invocation from the [`pass_group_hf`] coefficient
//!   buffer.
//! * Chroma-from-Luma (Annex G), Gaborish (Annex J?), EPF.
//!
//! ## Round-16 (2024-spec) additions
//!
//! [`lf_group::HfMetadata::read`] now wires nested transforms (FDIS
//! §C.5.4 + §C.9.4): the four-channel HfMetadata sub-bitstream parses
//! `nb_transforms` + `TransformInfo[]` exactly like the GlobalModular
//! section, applies the transform-rewritten channel layout via
//! [`global_modular::apply_transforms_to_channel_layout`] before the
//! inner per-channel decode, then walks
//! [`global_modular::apply_inverse_transforms`] in reverse bitstream
//! order to recover the four-channel base layout
//! `[XFromY, BFromY, BlockInfo, Sharpness]`.
//!
//! Round-15 left the d1 fixture stuck on the round-12 deferral inside
//! `HfMetadata::read` (`nb_transforms > 0` errored with "transforms
//! inside HF metadata sub-bitstream not yet supported"). With round 16
//! the parse succeeds; the d1 fixture surfaces a strictly-later
//! blocker — its HfMetadata Squeeze step references channels beyond
//! the four-channel baseline (`begin_c=39` on step 0), tripping the
//! `apply_transforms_to_channel_layout` channel-count invariant.
//! That's the round-17 candidate (suspected upstream bit-position
//! drift in LfGlobal or LfCoefficients).
//!
//! `HfMetadata::read` and `LfGroup::read` now both take a
//! `&ImageMetadataFdis` argument so the inverse Palette transform can
//! read `bit_depth.bits_per_sample` for delta-palette prediction.
//!
//! ## Round-26 (2024-spec) — Annex L colour transforms
//!
//! Parent-dispatch "r11". New [`xyb`] module transcribes FDIS §L.2.2
//! inverse XYB → linear RGB and §L.3 inverse YCbCr → RGB verbatim
//! from the ISO/IEC 18181-1:2024 PDF. Three public entry points:
//! [`xyb::inverse_xyb_to_rgb`], [`xyb::inverse_ycbcr_to_rgb`], and
//! the convenience composite [`xyb::modular_xyb_to_linear_rgb`]
//! (§L.2.2 preamble + inverse XYB in one call).
//!
//! Wired into `decode_codestream` modular output stage: when
//! `metadata.xyb_encoded == true` and `colour_encoding.colour_space`
//! is `Rgb`, the per-channel pass-through is replaced with
//! `build_rgb_planes_from_xyb`; symmetric branch for
//! `frame_header.do_ycbcr == true`. Pre-round-26 pass-through path
//! preserved for `xyb_encoded == false && do_ycbcr == false` modular
//! frames so the five small lossless fixtures stay pixel-correct.
//!
//! Round-26 SPECGAP, RESOLVED round 389: the §L.2 closing paragraph
//! has the decoder convert the linear §L.2.2 RGB "to the colour space
//! described in the image metadata" — i.e. the signalled Table A.10
//! transfer function applies before integer quantisation. The XYB
//! output stages now route through [`xyb::TransferEncoder`]
//! (sRGB / BT.709 / gamma / linear; PQ / DCI / HLG rejected
//! precisely); the earlier linear-bytes reading left every XYB
//! fixture uniformly dark (MAD ≈ 70/255) against reference decodes.
//!
//! ## Round-27 (2024-spec) — IDCT dispatch
//!
//! Parent-dispatch "r12" item (5). New [`idct`] module wires the
//! spec-conformant 1-D inverse DCT for power-of-two sizes
//! `s ∈ {1, 2, 4, 8, 16, 32, 64, 128, 256}` (FDIS Annex I.2.1) and
//! the 2-D inverse DCT (Annex I.2.2 Listing I.4) for rectangular
//! `R × C` blocks. Three public entry points: [`idct::idct_1d`],
//! [`idct::idct_2d`] (taking coefficients in spec `(short × long)`
//! row-major natural-ordering layout per Annex I.2.4 and returning
//! `(R × C)` row-major samples), and [`idct::idct_for_transform`]
//! which dispatches on a [`dct_select::TransformType`] to the 2-D
//! IDCT for the 18 plain-DCT block sizes in Table C.16.
//!
//! The 9 non-DCT transforms (Hornuss, DCT2x2, DCT4x4, DCT4x8,
//! DCT8x4, AFV0..AFV3) — Listings I.7..I.13 — return
//! `Err(Unsupported)` from [`idct::idct_for_transform`] and are
//! deferred to round 28+ alongside HF coefficient decode + F.3
//! dequantisation. The legacy [`vardct::idct1d_8`] /
//! [`vardct::idct2d_8x8`] (round-8 scaffold, scaled-orthonormal
//! IDCT) are retained for backward compatibility but are NOT
//! spec-conformant; new HF-decode wiring will call through
//! [`idct::idct_for_transform`] exclusively.

// Internal decode plumbing (Modular / VarDCT / ANS / bundle parsing):
// `pub` so integration tests and fuzz targets can drive each stage, but
// NOT part of the crate's stable API surface — `#[doc(hidden)]` keeps
// cargo-semver-checks (and rustdoc) from treating internals as public.
//
// The stable surface is: the crate-root contract (`probe` / `info` /
// `decode*` / `encode*` + `JxlImage` and friends), the depth probes
// (`headers` / `probe_fdis` + their header types), the `registry`
// surface (`register` / `register_codecs` / `make_decoder` /
// `make_encoder` / `CODEC_ID_STR`), and the `container` / `metadata` /
// `metadata_fdis` / `extensions` / `jpeg_reconstruct` modules whose
// types appear in those signatures.
#[doc(hidden)] // internal: committee-draft bit-level range coder (D.7)
pub mod abrac;
#[doc(hidden)] // internal: AFV transform primitives
pub mod afv;
#[doc(hidden)] // internal: FDIS Annex D entropy decoder plumbing
pub mod ans;
#[doc(hidden)] // internal: committee-draft bounded-Exp-Golomb coder (D.7.1)
pub mod begabrac;
#[doc(hidden)] // internal: LSB-first bitstream reader plumbing
pub mod bitreader;
#[doc(hidden)] // internal: LSB-first bitstream writer (encoder plumbing)
pub mod bitwriter;
#[doc(hidden)] // internal: VarDCT block-context resolution
pub mod block_context_resolver;
#[doc(hidden)] // internal: per-block dequantisation
pub mod block_dequant;
#[doc(hidden)] // internal: chroma-from-luma reconstruction
pub mod chroma_from_luma;
#[doc(hidden)] // internal: HF coefficient-order decode (C.7.1)
pub mod coeff_order;
pub mod container;
#[doc(hidden)] // internal: multi-pass cross-pass coefficient accumulation
pub mod cross_pass;
#[doc(hidden)] // internal: DCT dequant weight tables (Listing C.10)
pub mod dct_quant_weights;
#[doc(hidden)] // internal: Table C.16 transform-type / varblock placement
pub mod dct_select;
#[cfg(feature = "registry")]
pub mod demux;
#[doc(hidden)] // internal: edge-preserving filter (J.3)
pub mod epf;
pub mod extensions;
#[doc(hidden)] // internal: §C.2 frame composition / blending state
pub mod frame_compose;
#[doc(hidden)] // internal: C.2 FrameHeader bundle parsing
pub mod frame_header;
#[doc(hidden)] // internal: Gaborish smoothing (J.2)
pub mod gaborish;
#[doc(hidden)] // internal: GlobalModular section decode (C.4.8 / G.1.3)
pub mod global_modular;
#[doc(hidden)] // internal: per-group rectangle geometry
pub mod group_rect;
#[doc(hidden)] // internal: HF histogram sizing helper
pub mod hf_coeff_histogram_size;
#[doc(hidden)] // internal: C.7.2 HF coefficient histograms
pub mod hf_coefficient_histograms;
#[doc(hidden)] // internal: F.3 HF dequantisation
pub mod hf_dequant;
#[doc(hidden)] // internal: C.6 HfGlobal bundle parsing
pub mod hf_global;
#[doc(hidden)] // internal: §C.7 HfGlobal-section assembly
pub mod hf_global_section;
#[doc(hidden)] // internal: C.7 HfPass coefficient orders
pub mod hf_pass;
#[doc(hidden)] // internal: Annex E.4 entropy-coded ICC stream decode
pub mod icc;
#[doc(hidden)] // internal: Annex I.2 inverse DCT primitives
pub mod idct;
/// ISO/IEC 18181-2 §9.11 JPEG Bitstream Reconstruction Data (`jbrd`).
pub mod jpeg_bitstream;
pub(crate) mod jpeg_pixels;
/// ISO/IEC 18181-2 Annex A JPEG bitstream reconstruction.
pub mod jpeg_reconstruct;
#[doc(hidden)] // internal: F.1 LF dequantisation + F.2 smoothing
pub mod lf_dequant;
#[doc(hidden)] // internal: C.4 LfGlobal bundle parsing
pub mod lf_global;
#[doc(hidden)] // internal: G.2 LfGroup section decode
pub mod lf_group;
#[doc(hidden)] // internal: Listings I.15/I.16 LLF-from-LF composition
pub mod llf_from_lf;
#[doc(hidden)] // internal: committee-draft meta-adaptive tree (D.7.2)
pub mod matree;
pub mod metadata;
pub mod metadata_fdis;
#[doc(hidden)] // internal: committee-draft Modular channel decode (C.9)
pub mod modular;
#[doc(hidden)] // internal: FDIS Modular sub-bitstream decode (Annex H)
pub mod modular_fdis;
#[doc(hidden)] // internal: multi-pass decode driver
pub mod multi_pass_decode;
#[doc(hidden)] // internal: multi-pass HF header parsing
pub mod multi_pass_hf_header;
#[doc(hidden)] // internal: multi-pass HF histogram decoding
pub mod multi_pass_hf_histogram_decoder;
#[doc(hidden)] // internal: §C.4.7 + §K.4 noise feature (round 437)
pub mod noise;
#[doc(hidden)] // internal: per-varblock non-zeros bookkeeping grid
pub mod non_zeros_grid;
#[doc(hidden)] // internal: §A.6 orientation transform (Table A.17)
pub mod orientation;
#[doc(hidden)] // internal: G.4 PassGroup Modular section decode
pub mod pass_group;
#[doc(hidden)] // internal: C.8.3 PassGroup HF coefficient decode
pub mod pass_group_hf;
pub mod patches;
#[doc(hidden)] // internal: per-channel non-zeros state
pub mod per_channel_non_zeros;
#[doc(hidden)] // internal: per-pass non-zeros state
pub mod per_pass_non_zeros;
#[doc(hidden)] // internal: C.9.3.1 pixel predictors
pub mod predictors;
#[doc(hidden)] // internal: residual-plane crop/accumulate helpers
pub mod residual_plane;
#[doc(hidden)] // internal: Annex K spline parse + render
pub mod splines;
#[doc(hidden)] // internal: C.3 TOC + Lehmer permutation decode
pub mod toc;
#[doc(hidden)] // internal: varblock raster walk
pub mod varblock_walk;
#[doc(hidden)] // internal: round-8 VarDCT scaffold + legacy 8x8 IDCT
pub mod vardct;
#[doc(hidden)] // internal: VarDCT LfGroup reconstruction drivers
pub mod vardct_reconstruct;
#[doc(hidden)] // internal: Annex L colour transforms (XYB / YCbCr)
pub mod xyb;

mod enc_dct;
mod enc_patches;
mod enc_source;
mod enc_transforms;
#[doc(hidden)] // internal: Modular codestream writer plumbing
pub mod encoder;
#[doc(hidden)] // internal: prefix-code entropy writer plumbing
pub mod entropy_write;
mod modular_enc;
mod par;
mod sample_store;
mod vardct_enc;

mod api;
pub mod error;
pub mod image;
pub mod layer;
pub mod options;
#[cfg(feature = "registry")]
pub mod registry;

#[allow(deprecated)]
pub use api::detect;
pub use api::{
    AnimationInfo, Frame, ImageInfo, decode, decode_all, decode_all_with, decode_from, decode_rgb8,
    decode_rgba8, decode_with, encode, encode_all, encode_rgb8, encode_rgba8, encode_to, headers,
    info, probe,
};
pub use container::{Signature, extract_codestream};
pub use error::{Error, JxlError, Result};
#[doc(hidden)]
pub use image::RawFrame;
pub use image::{
    ColorInfo, ColorRange, JxlImage, JxlPixelFormat, Metadata, PixelFormat, Plane, RgbImage,
    RgbaImage,
};
pub use metadata::{BitDepth, Headers, ImageMetadata, SizeHeader, parse_headers};
pub use options::{DecodeOptions, Effort, EncodeOptions};
#[cfg(feature = "registry")]
#[doc(hidden)]
pub use registry::__oxideav_entry;
#[cfg(feature = "registry")]
#[allow(deprecated)]
pub use registry::{decode_all_frames, decode_one_frame, decode_vardct_frame_from_codestream};
#[cfg(feature = "registry")]
pub use registry::{make_decoder, make_encoder, register, register_codecs, register_containers};

use crate::bitreader::BitReader;
use crate::frame_header::{FrameDecodeParams, FrameHeader, RfEdition};
use crate::lf_global::LfGlobal;
use crate::metadata_fdis::{ColourSpace, ImageMetadataFdis, SizeHeaderFdis};
use crate::sample_store::SampleStore;
use crate::toc::Toc;

/// Public codec id string. Matches the aggregator feature name `jpegxl`.
pub const CODEC_ID_STR: &str = "jpegxl";

/// Decode the ICC stream (Annex E.4) at the current bit position and
/// return the resulting ICC profile bytes.
///
/// The caller has already verified that
/// `metadata.colour_encoding.want_icc == true`. Round 6 wires the
/// decode end-to-end; the returned bytes are valid per E.4.3..E.4.5 if
/// `Ok`. The function also performs a minimal ICC.1 sanity check —
/// for outputs >= 40 bytes the magic "acsp" must be at offset 36 —
/// because the predicted-header rule in E.4.3 forces those bytes when
/// the encoded delta is zero, but a malformed delta could shift them.
fn decode_icc_stream_at(br: &mut BitReader<'_>) -> Result<Vec<u8>> {
    let encoded = icc::decode_encoded_icc_stream(br)?;
    let profile = icc::reconstruct_icc_profile(&encoded)?;
    if profile.len() >= 40 && &profile[36..40] != b"acsp" {
        return Err(Error::InvalidData(format!(
            "JXL ICC: decoded profile lacks 'acsp' magic at offset 36 (got {:02X?})",
            &profile[36..40]
        )));
    }
    Ok(profile)
}

/// A JXL input with its container stripped: the codestream bytes
/// **after** the two `FF 0A` signature bytes, plus the parsed 18181-2
/// box model when the input was ISOBMFF-wrapped.
pub(crate) struct Opened<'a> {
    pub signature: container::Signature,
    pub codestream: std::borrow::Cow<'a, [u8]>,
    pub file: Option<container::JxlFile<'a>>,
}

/// Detect the wrapping and expose the codestream (§B.1 / 18181-2 §9.3).
pub(crate) fn open(input: &[u8]) -> Result<Opened<'_>> {
    use std::borrow::Cow;
    let signature = container::detect(input)
        .ok_or_else(|| Error::InvalidData("jxl decoder: no JXL signature".into()))?;
    match signature {
        container::Signature::RawCodestream => Ok(Opened {
            signature,
            codestream: Cow::Borrowed(&input[2..]),
            file: None,
        }),
        container::Signature::Isobmff => {
            // The jxlc/jxlp box payload concatenation is itself a JXL
            // codestream and therefore begins with the 2-byte `FF 0A`
            // codestream signature (FDIS Annex B.1). Strip it so the
            // header parse starts on the SizeHeader bits exactly as for
            // a raw codestream.
            let mut file = container::JxlFile::parse(input)?;
            let cs = std::mem::replace(&mut file.codestream, Cow::Borrowed(&[]));
            if cs.len() < 2 || cs[0] != 0xFF || cs[1] != 0x0A {
                return Err(Error::InvalidData(
                    "JXL ISOBMFF: jxlc/jxlp payload missing FF 0A codestream signature".into(),
                ));
            }
            let codestream = match cs {
                Cow::Borrowed(b) => Cow::Borrowed(&b[2..]),
                Cow::Owned(mut v) => {
                    v.drain(..2);
                    Cow::Owned(v)
                }
            };
            Ok(Opened {
                signature,
                codestream,
                file: Some(file),
            })
        }
    }
}

/// The codestream prelude: §A.3 SizeHeader, §A.6 ImageMetadata, the
/// optional Annex B ICC stream (decoded bytes kept) and the byte offset
/// of the first FrameHeader.
pub(crate) struct Prelude {
    pub size: SizeHeaderFdis,
    pub metadata: ImageMetadataFdis,
    pub icc: Option<Vec<u8>>,
    pub frames_offset: usize,
    /// Annex M profile level: the container's `jxll` box, 5 otherwise
    /// ("unless signalled otherwise, … level 5").
    pub level: u8,
}

/// Read the prelude of a stripped codestream (see [`open`]) recording
/// the container-signalled profile level (`Opened::level`).
pub(crate) fn read_prelude_at_level(codestream: &[u8], level: u8) -> Result<Prelude> {
    let (br, size, metadata, icc) = read_codestream_prelude(codestream)?;
    Ok(Prelude {
        size,
        metadata,
        icc,
        frames_offset: br.bytes_consumed(),
        level,
    })
}

impl Opened<'_> {
    /// The Annex M profile level the container signals (5 when raw or
    /// when the `jxll` box is absent).
    pub(crate) fn level(&self) -> u8 {
        self.file.as_ref().map(|f| f.level).unwrap_or(5)
    }
}

/// How [`decode_sequence`] walks the frame array.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SequenceMode {
    /// The first frame that is part of the image (Table C.3
    /// kReferenceOnly frames are decoded into the `Reference[…]` slots
    /// and skipped), as decoded — no §C.2 composition — with the Table
    /// A.17 orientation applied. The historical `decode_one_frame`
    /// semantics.
    FirstFrame,
    /// Every *presented* frame (`duration > 0 || is_last`), composed
    /// onto the image canvas per §C.2 and oriented. The historical
    /// `decode_all_frames` semantics.
    Coalesced,
    /// [`SequenceMode::Coalesced`] stopping after the first presented
    /// frame — the contract `decode`.
    FirstPresented,
    /// Every frame of the array (presented or not, kReferenceOnly
    /// excluded) as decoded: frame-rectangle geometry, no composition,
    /// no orientation; `x0` / `y0` give the sample-grid offset.
    Layers,
    /// One layer per presented frame, each with the record fields of
    /// [`layer::LayerRecord`]: the frame's own samples at its own
    /// rectangle where the record model can draw them, the changed
    /// rectangle of the composed picture otherwise (see [`layer`]).
    PresentedLayers,
}

/// One frame out of [`decode_sequence`] with its framing.
pub(crate) struct SequenceFrame {
    pub frame: RawFrame,
    /// Storage width of the samples in `frame` (1 or 2 bytes).
    pub bytes_per_sample: usize,
    /// FrameHeader `duration` in animation ticks (0 when not animated).
    pub duration: u32,
    /// Position in the frame array (kReferenceOnly frames count).
    pub index: u32,
    /// Crop offset in sample-grid space (`Layers` mode; 0 otherwise).
    pub x0: i32,
    pub y0: i32,
    /// Whether the frame is presented (`duration > 0 || is_last`).
    pub presented: bool,
    /// Blending and disposal of the layer
    /// ([`SequenceMode::PresentedLayers`] only).
    pub layer: Option<(layer::LayerBlend, layer::LayerDispose)>,
}

/// The frame-array walk result.
pub(crate) struct Sequence {
    pub frames: Vec<SequenceFrame>,
}

/// Header-only frame-array walk: FrameHeader + TOC of every frame, no
/// section decode.
pub(crate) struct FrameWalk {
    /// Frames that would be presented (`duration > 0 || is_last`,
    /// kReferenceOnly excluded).
    pub presented: u32,
    /// FrameHeader `duration` (animation ticks) of each presented
    /// frame, in frame-array order — one entry per frame `decode_all`
    /// returns. Consumed by the framework demuxer.
    #[cfg_attr(not(feature = "registry"), allow(dead_code))]
    pub durations: Vec<u32>,
    /// Byte offset just past the `is_last` frame.
    pub end_offset: usize,
}

/// The FrameHeader parse parameters (§C.2 conditions) a prelude implies.
pub(crate) fn frame_params(prelude: &Prelude) -> FrameDecodeParams {
    let size = &prelude.size;
    let metadata = &prelude.metadata;
    FrameDecodeParams {
        xyb_encoded: metadata.xyb_encoded,
        num_extra_channels: metadata.num_extra_channels,
        have_animation: metadata.have_animation,
        have_animation_timecodes: metadata
            .animation
            .map(|a| a.have_timecodes)
            .unwrap_or(false),
        image_width: size.width,
        image_height: size.height,
    }
}

/// Count the frames of the array by parsing each FrameHeader + TOC and
/// skipping the TOC-declared section bytes (§C.3.1 / §6.3). Costs a few
/// hundred bits per frame; no pixels are decoded.
pub(crate) fn walk_frame_headers(codestream: &[u8], prelude: &Prelude) -> Result<FrameWalk> {
    let fh_params = frame_params(prelude);
    let mut offset = prelude.frames_offset;
    let mut total = 0u32;
    let mut presented = 0u32;
    let mut durations = Vec::new();
    let max_frames = codestream.len().max(1);
    loop {
        if offset >= codestream.len() {
            return Err(Error::InvalidData(
                "jxl decoder: frame array ended before an is_last frame".into(),
            ));
        }
        let frame_slice = &codestream[offset..];
        let mut br = BitReader::new(frame_slice);
        let (fh, toc) = read_frame_header_and_toc(&mut br, &fh_params, frame_slice)?;
        let body: usize = toc.entries.iter().map(|&e| e as usize).sum();
        let next_rel = br.bytes_consumed().saturating_add(body);
        total = total.saturating_add(1);
        if fh.frame_type != crate::frame_header::FrameType::ReferenceOnly
            && (fh.duration > 0 || fh.is_last)
        {
            presented = presented.saturating_add(1);
            durations.push(fh.duration);
        }
        if fh.is_last {
            return Ok(FrameWalk {
                presented,
                durations,
                end_offset: offset.saturating_add(next_rel).min(codestream.len()),
            });
        }
        if next_rel == 0 {
            return Err(Error::InvalidData(
                "jxl decoder: frame array made no forward progress (zero-length frame)".into(),
            ));
        }
        offset = offset.saturating_add(next_rel);
        if total as usize > max_frames {
            return Err(Error::InvalidData(
                "jxl decoder: frame array exceeds codestream-length bound".into(),
            ));
        }
    }
}

/// Decode the first frame of a JXL input (raw codestream or
/// ISOBMFF-wrapped) as per-channel planes.
///
/// Internal driver shared by the contract [`decode`] and the deprecated
/// registry wrapper `decode_one_frame`; integration tests pin pixels
/// through it. Not stable API — use [`decode`].
#[doc(hidden)]
pub fn decode_planar(input: &[u8], pts: Option<i64>) -> Result<RawFrame> {
    let opened = open(input)?;
    let prelude = read_prelude_at_level(&opened.codestream, opened.level())?;
    let mut seq = decode_sequence(&opened.codestream, &prelude, pts, SequenceMode::FirstFrame)?;
    match seq.frames.pop() {
        Some(f) => Ok(f.frame),
        None => Err(Error::InvalidData(
            "jxl decoder: frame array ended before a presentable frame".into(),
        )),
    }
}

/// Decode every presented frame of a JXL input (raw codestream or
/// ISOBMFF-wrapped), §C.2-composed, as per-channel planes.
///
/// Internal driver shared by the contract [`decode_all`] and the
/// deprecated registry wrapper `decode_all_frames`. Not stable API —
/// use [`decode_all`].
#[doc(hidden)]
pub fn decode_all_planar(input: &[u8], pts: Option<i64>) -> Result<Vec<RawFrame>> {
    let opened = open(input)?;
    let prelude = read_prelude_at_level(&opened.codestream, opened.level())?;
    let seq = decode_sequence(&opened.codestream, &prelude, pts, SequenceMode::Coalesced)?;
    Ok(seq.frames.into_iter().map(|f| f.frame).collect())
}

/// Frame-array loop shared by every decode entry point. Reads frames
/// from `prelude.frames_offset` until the one flagged `is_last` (or the
/// first presentable frame in [`SequenceMode::FirstFrame`]).
///
/// A JXL codestream may carry more than one frame (§C.1): the codestream
/// prelude (SizeHeader / ImageMetadata / ICC) is read once, then frames
/// follow back-to-back, each a byte-aligned FrameHeader + TOC + section
/// array. The array ends at the frame whose FrameHeader sets `is_last`
/// (§C.2). This is the framing that drives animation: the 3-frame
/// `animation-3frame` fixture, for example, carries three Regular frames
/// with `is_last = 0, 0, 1`. `pts` is applied to the first frame only;
/// subsequent frames carry `None`.
pub(crate) fn decode_sequence(
    codestream: &[u8],
    prelude: &Prelude,
    pts: Option<i64>,
    mode: SequenceMode,
) -> Result<Sequence> {
    let size = &prelude.size;
    let metadata = &prelude.metadata;
    // Each frame gets a fresh reader positioned at its own byte offset
    // (frames are byte-aligned per §6.3, so a byte offset uniquely
    // identifies a frame boundary). The prelude only supplies the first
    // frame's start offset.
    let mut offset = prelude.frames_offset;

    let mut frames: Vec<SequenceFrame> = Vec::new();
    // A conservative bound on the number of frames: no frame is smaller
    // than a FrameHeader, so the codestream byte length caps the count.
    // This guards against a malformed `is_last`-never-set stream.
    let max_frames = codestream.len().max(1);
    let mut frame_pts = pts;
    let store = sample_store(metadata)?;
    let bytes = store.bytes();
    // §C.2 composition state: the Reference[…] slots + image-sized
    // canvas the per-frame BlendingInfo composes against (coalesced
    // mode only).
    let mut compose_state = if matches!(
        mode,
        SequenceMode::Coalesced | SequenceMode::FirstPresented | SequenceMode::PresentedLayers
    ) {
        Some(frame_compose::ComposeState::new_with_store(
            size.width as usize,
            size.height as usize,
            store,
        )?)
    } else {
        None
    };
    // Layer mode: which canvas every Reference[] slot holds, the
    // picture shown last and where its layer sits in `frames`.
    let mut layers = (mode == SequenceMode::PresentedLayers)
        .then(|| layer::LayerTracker::new(size.width, size.height));
    let mut shown_canvas: Option<RawFrame> = None;
    let mut shown_at: Option<usize> = None;
    // §C.2 / §K.2 pre-CT `Reference[…]` slots — recorded by frames with
    // `save_as_reference != 0 && save_before_ct` (kReferenceOnly patch
    // sources foremost), consumed by the §K.2 patch renderer.
    let mut refs = crate::patches::ReferenceFrames::default();
    let mut index = 0u32;
    loop {
        if offset >= codestream.len() {
            return Err(Error::InvalidData(if mode == SequenceMode::FirstFrame {
                "jxl decoder: frame array ended before a presentable frame".into()
            } else {
                "jxl decoder: frame array ended before an is_last frame".into()
            }));
        }
        // Each frame reads from a sub-slice starting at its own byte
        // boundary; `decode_frame_body` reports the *next* frame offset
        // relative to that sub-slice, so we add `offset` back to get an
        // absolute codestream offset.
        let frame_slice = &codestream[offset..];
        let mut br = BitReader::new(frame_slice);
        let mut decoded = decode_frame_body(
            &mut br,
            frame_slice,
            size,
            metadata,
            frame_pts,
            &refs,
            prelude.level,
        )?;
        let is_last = decoded.is_last;
        let next_rel = decoded.next_frame_offset;
        let this_index = index;
        index = index.saturating_add(1);
        // §C.2 pre-CT reference recording (the slot index is
        // `save_as_reference`; `decode_frame_body` only produces the
        // snapshot when the frame requested recording).
        if let Some(pre) = decoded.pre_ct.take() {
            refs.slots[decoded.compose.save_as_reference as usize] = Some(pre);
        }
        // Table C.3 kReferenceOnly: "Frame will only be used as a
        // source for Patches. Is not itself part of the image" — no
        // composition, no presentation.
        if decoded.frame_type == crate::frame_header::FrameType::ReferenceOnly {
            if is_last {
                return Err(Error::InvalidData(if mode == SequenceMode::FirstFrame {
                    "jxl decoder: kReferenceOnly frame ends the frame array".into()
                } else {
                    "jxl decoder: kReferenceOnly frame flagged is_last".into()
                }));
            }
            if next_rel == 0 {
                return Err(Error::InvalidData(
                    "jxl decoder: frame array made no forward progress (zero-length frame)".into(),
                ));
            }
            offset = offset.saturating_add(next_rel);
            if index as usize > max_frames {
                return Err(Error::InvalidData(
                    "jxl decoder: frame array exceeds codestream-length bound".into(),
                ));
            }
            continue;
        }
        let duration = decoded.compose.duration;
        let presented = duration > 0 || is_last;
        match mode {
            SequenceMode::FirstFrame => {
                let fb = decoded.bytes_per_sample;
                frames.push(SequenceFrame {
                    frame: orientation::apply_orientation(decoded.frame, metadata.orientation, fb)?,
                    bytes_per_sample: fb,
                    duration,
                    index: this_index,
                    x0: 0,
                    y0: 0,
                    presented,
                    layer: None,
                });
                return Ok(Sequence { frames });
            }
            SequenceMode::Layers => {
                frames.push(SequenceFrame {
                    bytes_per_sample: decoded.bytes_per_sample,
                    frame: decoded.frame,
                    duration,
                    index: this_index,
                    x0: decoded.compose.x0,
                    y0: decoded.compose.y0,
                    presented,
                    layer: None,
                });
            }
            SequenceMode::PresentedLayers => {
                let state = compose_state
                    .as_mut()
                    .expect("layer mode always carries a compose state");
                let tracker = layers.as_mut().expect("layer mode carries a tracker");
                let (meta, fw, fh) = compose_meta_of(&decoded, bytes);
                let (cw, ch) = (size.width as usize, size.height as usize);
                let composed = compose_decoded(state, &decoded, &meta, fw, fh)?;
                let replaces = meta.mode == frame_header::BlendMode::Replace
                    && (meta.alpha_plane.is_none()
                        || meta.alpha_mode == frame_header::BlendMode::Replace);
                let facts = layer::LayerFacts {
                    source: meta.source as usize,
                    resets_canvas: meta.resets_canvas(fw, fh, cw, ch),
                    can_reference: meta.can_reference(),
                    save_slot: meta.save_as_reference as usize,
                    saved_before_ct: meta.save_before_ct,
                    rect: layer::clip_rect(
                        meta.x0,
                        meta.y0,
                        fw as u32,
                        fh as u32,
                        size.width,
                        size.height,
                    ),
                    presented,
                    blend: layer_blend_of(&meta, metadata, &decoded.frame)
                        .filter(|_| metadata.orientation <= 1),
                    clears: !presented
                        && replaces
                        && decoded
                            .frame
                            .planes
                            .iter()
                            .all(|p| p.data.iter().all(|&b| b == 0)),
                };
                let (verdict, dispose) = tracker.step(&facts);
                if let (Some(at), Some(d)) = (shown_at, dispose) {
                    frames[at].layer = frames[at].layer.map(|(b, _)| (b, d));
                }
                let out = match verdict {
                    layer::LayerVerdict::Hidden => None,
                    layer::LayerVerdict::Own(blend) => {
                        let mut own = decoded.frame;
                        own.pts = composed.pts;
                        Some((own, decoded.bytes_per_sample, meta.x0, meta.y0, blend))
                    }
                    layer::LayerVerdict::Composite if metadata.orientation > 1 => {
                        // The whole picture, oriented: a rectangle of
                        // the sample grid has no place on the oriented
                        // canvas the stream declares.
                        tracker.composite_rect((0, 0, size.width, size.height));
                        Some((
                            orientation::apply_orientation(
                                composed.clone(),
                                metadata.orientation,
                                bytes,
                            )?,
                            bytes,
                            0,
                            0,
                            layer::LayerBlend::Source,
                        ))
                    }
                    layer::LayerVerdict::Composite => {
                        let rect = changed_rect(shown_canvas.as_ref(), &composed, cw, ch, bytes);
                        tracker.composite_rect(rect);
                        Some((
                            crop_planes(&composed, rect, bytes),
                            bytes,
                            rect.0 as i32,
                            rect.1 as i32,
                            layer::LayerBlend::Source,
                        ))
                    }
                };
                if let Some((frame, bytes_per_sample, x0, y0, blend)) = out {
                    shown_at = Some(frames.len());
                    shown_canvas = Some(composed);
                    frames.push(SequenceFrame {
                        frame,
                        bytes_per_sample,
                        duration,
                        index: this_index,
                        x0,
                        y0,
                        presented: true,
                        layer: Some((blend, layer::LayerDispose::None)),
                    });
                }
            }
            SequenceMode::Coalesced | SequenceMode::FirstPresented => {
                let state = compose_state
                    .as_mut()
                    .expect("coalesced mode always carries a compose state");
                // §C.2 composition: blend the decoded frame over
                // Reference[source] (crop rectangles update the source
                // frame's rect; full-frame kReplace passes through;
                // kBlend / kAlphaWeightedAdd consume the frame's alpha
                // plane) and record Reference[save_as_reference] when
                // requested. A frame with fewer than 3 planes (a grey
                // Modular image) that replaces the whole canvas and is
                // not recorded is the picture as it is.
                let (meta, fw, fh) = compose_meta_of(&decoded, bytes);
                let plain = decoded.frame.planes.len() < 3
                    && meta.resets_canvas(fw, fh, size.width as usize, size.height as usize)
                    && !meta.can_reference();
                let composed = if plain {
                    decoded.frame
                } else {
                    compose_decoded(state, &decoded, &meta, fw, fh)?
                };
                // Presentation rule (§C.2): a zero-duration non-last
                // frame is composed but not presented. Presented frames
                // get the §A.6 orientation transform (Table A.17) — the
                // last step before hand-off; all decode/composition
                // geometry above runs in sample-grid space.
                if presented {
                    frames.push(SequenceFrame {
                        frame: orientation::apply_orientation(
                            composed,
                            metadata.orientation,
                            bytes,
                        )?,
                        bytes_per_sample: bytes,
                        duration,
                        index: this_index,
                        x0: 0,
                        y0: 0,
                        presented: true,
                        layer: None,
                    });
                    if mode == SequenceMode::FirstPresented {
                        return Ok(Sequence { frames });
                    }
                }
            }
        }
        frame_pts = None;
        if is_last {
            return Ok(Sequence { frames });
        }
        if next_rel == 0 {
            return Err(Error::InvalidData(
                "jxl decoder: frame array made no forward progress (zero-length frame)".into(),
            ));
        }
        offset = offset.saturating_add(next_rel);
        if index as usize > max_frames {
            return Err(Error::InvalidData(
                "jxl decoder: frame array exceeds codestream-length bound".into(),
            ));
        }
    }
}

/// The §C.2 composition fields of a decoded frame as the composer
/// takes them, and the frame's own width and height in samples. The
/// alpha plane index counts the frame's real colour planes (one for a
/// grey Modular frame), and is dropped when the frame does not carry
/// that plane.
fn compose_meta_of(
    decoded: &DecodedFrame,
    bytes: usize,
) -> (frame_compose::FrameComposeMeta, usize, usize) {
    let planes = &decoded.frame.planes;
    let mut meta = decoded.compose;
    let n_colour = if planes.len() >= 3 { 3 } else { 1 };
    meta.alpha_plane = meta
        .alpha_plane
        .map(|a| a - 3 + n_colour)
        .filter(|&a| a < planes.len());
    let stride = planes.first().map_or(0, |p| p.stride);
    let fw = stride / bytes.max(1);
    let fh = planes
        .first()
        .and_then(|p| p.data.len().checked_div(stride))
        .unwrap_or(0);
    (meta, fw, fh)
}

/// Blend one decoded frame onto the canvas (see
/// [`frame_compose::ComposeState`]).
fn compose_decoded(
    state: &mut frame_compose::ComposeState,
    decoded: &DecodedFrame,
    meta: &frame_compose::FrameComposeMeta,
    fw: usize,
    fh: usize,
) -> Result<RawFrame> {
    let planes = &decoded.frame.planes;
    if planes.is_empty() {
        return Err(Error::InvalidData(
            "jxl decoder: frame decoded to no plane".into(),
        ));
    }
    state.set_colour_planes(if planes.len() >= 3 { 3 } else { 1 })?;
    // Prefer the unclamped float planes when the decode path preserved
    // them (Modular pass-through): out-of-range samples are meaningful
    // blend inputs.
    match &decoded.raw_f32 {
        Some(raw) if raw.len() == planes.len() => {
            let mut out = state.compose_planes(raw, fw, fh, meta)?;
            out.pts = decoded.frame.pts;
            Ok(out)
        }
        _ => state.compose(&decoded.frame, meta),
    }
}

/// The record blending that draws a frame's own samples the way the
/// file blends them: `kReplace` on colour and alpha is a replacement,
/// straight-alpha `kBlend` on both is an overlay; anything else has no
/// record form. The alpha in question is the one the packed output
/// carries — the first alpha extra channel.
fn layer_blend_of(
    meta: &frame_compose::FrameComposeMeta,
    metadata: &ImageMetadataFdis,
    frame: &RawFrame,
) -> Option<layer::LayerBlend> {
    use frame_header::BlendMode;
    let n_colour = if frame.planes.len() >= 3 { 3 } else { 1 };
    let out_alpha = metadata
        .extra_channel_info
        .iter()
        .position(|ec| ec.kind == crate::metadata_fdis::ExtraChannelType::Alpha)
        .map(|k| n_colour + k)
        .filter(|&a| a < frame.planes.len());
    match (meta.mode, out_alpha) {
        (BlendMode::Replace, None) => Some(layer::LayerBlend::Source),
        (BlendMode::Replace, Some(_))
            if meta.alpha_plane == out_alpha && meta.alpha_mode == BlendMode::Replace =>
        {
            Some(layer::LayerBlend::Source)
        }
        (BlendMode::Blend, Some(_))
            if meta.alpha_plane == out_alpha
                && meta.alpha_mode == BlendMode::Blend
                && !meta.alpha_associated =>
        {
            Some(layer::LayerBlend::Over)
        }
        _ => None,
    }
}

/// The smallest rectangle outside which `now` equals `before` (an
/// empty canvas when `None`), every plane compared; one sample at the
/// origin when nothing differs.
fn changed_rect(
    before: Option<&RawFrame>,
    now: &RawFrame,
    width: usize,
    height: usize,
    bytes: usize,
) -> layer::CanvasRect {
    let before = before.filter(|b| {
        b.planes.len() == now.planes.len()
            && b.planes
                .iter()
                .zip(&now.planes)
                .all(|(a, n)| a.stride == n.stride && a.data.len() == n.data.len())
    });
    let (mut x0, mut y0, mut x1, mut y1) = (width, height, 0usize, 0usize);
    for (c, plane) in now.planes.iter().enumerate() {
        let row_bytes = width * bytes;
        if plane.stride < row_bytes {
            continue;
        }
        for y in 0..height.min(plane.data.len() / plane.stride.max(1)) {
            let row = &plane.data[y * plane.stride..y * plane.stride + row_bytes];
            let (first, last) = match before {
                Some(b) => {
                    let old = &b.planes[c].data[y * plane.stride..y * plane.stride + row_bytes];
                    if row == old {
                        continue;
                    }
                    (
                        row.iter().zip(old).position(|(a, b)| a != b),
                        row.iter().zip(old).rposition(|(a, b)| a != b),
                    )
                }
                None => (
                    row.iter().position(|&v| v != 0),
                    row.iter().rposition(|&v| v != 0),
                ),
            };
            if let (Some(first), Some(last)) = (first, last) {
                x0 = x0.min(first / bytes);
                x1 = x1.max(last / bytes + 1);
                y0 = y0.min(y);
                y1 = y1.max(y + 1);
            }
        }
    }
    if x1 <= x0 || y1 <= y0 {
        return (0, 0, 1, 1);
    }
    (x0 as u32, y0 as u32, (x1 - x0) as u32, (y1 - y0) as u32)
}

/// The planes of `frame` cut to `rect`.
fn crop_planes(frame: &RawFrame, rect: layer::CanvasRect, bytes: usize) -> RawFrame {
    let (x, y, w, h) = (
        rect.0 as usize,
        rect.1 as usize,
        rect.2 as usize,
        rect.3 as usize,
    );
    RawFrame {
        pts: frame.pts,
        planes: frame
            .planes
            .iter()
            .map(|p| {
                let mut data = Vec::with_capacity(w * h * bytes);
                for row in y..y + h {
                    let at = row * p.stride + x * bytes;
                    data.extend_from_slice(&p.data[at..at + w * bytes]);
                }
                image::Plane {
                    stride: w * bytes,
                    data,
                }
            })
            .collect(),
    }
}

/// Validate that a parsed [`Toc`] is self-consistent with the bytes
/// remaining after the FrameHeader + TOC. Used by the edition-resolution
/// trial parse: a wrong RestorationFilter edition shifts the bit cursor
/// so the TOC entries parse as garbage (typically a single 0-byte entry
/// or a sum that overruns the codestream). A TOC that (a) declares a
/// non-zero total and (b) fits within the remaining codestream bytes is
/// accepted as the correct edition.
fn toc_is_self_consistent(br_after_toc: &BitReader<'_>, toc: &Toc, codestream_len: usize) -> bool {
    let frame_data_start = br_after_toc.bytes_consumed();
    if frame_data_start > codestream_len {
        return false;
    }
    let remaining = (codestream_len - frame_data_start) as u64;
    let total: u64 = toc.entries.iter().map(|&e| e as u64).sum();
    // A live frame always has a strictly positive byte body (even the
    // smallest single-section frame carries the LfGlobal prelude), and
    // the declared body must fit in the codestream.
    total > 0 && total <= remaining
}

/// Parse FrameHeader + TOC, resolving which RestorationFilter table
/// edition (§C.2 → Table J.1 vs Table C.9) the codestream uses.
///
/// The codestream carries no explicit edition tag. We trial-parse the
/// current published edition (2024, [`RfEdition::V2024`]) first: on a
/// clean parse whose TOC is self-consistent with the remaining bytes we
/// commit it. If the 2024 parse errors or yields an inconsistent TOC we
/// retry the 2021 layout ([`RfEdition::V2021`]). The winning reader
/// position is written back into `br`.
pub(crate) fn read_frame_header_and_toc(
    br: &mut BitReader<'_>,
    fh_params: &FrameDecodeParams,
    codestream: &[u8],
) -> Result<(FrameHeader, Toc)> {
    for edition in [RfEdition::V2024, RfEdition::V2021] {
        let mut trial = br.clone();
        let fh = match FrameHeader::read_with_edition(&mut trial, fh_params, edition) {
            Ok(fh) => fh,
            Err(_) => continue,
        };
        let toc = match Toc::read(&mut trial, &fh) {
            Ok(toc) => toc,
            Err(_) => continue,
        };
        if toc_is_self_consistent(&trial, &toc, codestream.len()) {
            *br = trial;
            return Ok((fh, toc));
        }
    }
    // Neither edition produced a self-consistent TOC. Surface the 2024
    // (current-edition) parse error verbatim so the failure is precise.
    let fh = FrameHeader::read_with_edition(br, fh_params, RfEdition::V2024)?;
    let toc = Toc::read(br, &fh)?;
    Ok((fh, toc))
}

/// A single decoded frame plus the framing metadata a multi-frame loop
/// needs: whether it was the codestream's last frame, and the byte
/// offset (within the codestream) at which the next frame's FrameHeader
/// begins (byte-aligned per FDIS §6.3).
struct DecodedFrame {
    frame: RawFrame,
    /// Storage width of the frame's samples: 1 byte for every 8-bit
    /// path (VarDCT reconstructs to 8 bits whatever the declared depth,
    /// and the XYB / YCbCr Modular paths are 8-bit only), 2 bytes
    /// (little-endian) for the deeper Modular pass-through.
    bytes_per_sample: usize,
    is_last: bool,
    next_frame_offset: usize,
    /// §C.2 composition fields the multi-frame walk feeds to
    /// [`frame_compose::ComposeState::compose`].
    compose: frame_compose::FrameComposeMeta,
    /// The frame's planes as normalised **unclamped** `f32` samples
    /// (1.0 = `2^bits − 1`), when the decode path preserves them —
    /// Modular samples may legally lie outside the integer range and
    /// the §C.2 blend arithmetic needs those values un-truncated (the
    /// `blendmodes` conformance stream's base layer carries a negative
    /// red plane). `None` on paths that only produce clamped output;
    /// the composer then lifts the integer planes instead.
    raw_f32: Option<Vec<Vec<f32>>>,
    /// FrameHeader `frame_type` (Table C.3) — the multi-frame walk
    /// skips composition and presentation for kReferenceOnly frames
    /// ("only used as a source for Patches. Is not itself part of the
    /// image").
    frame_type: crate::frame_header::FrameType,
    /// The §C.2 pre-colour-transform recording, when the frame asked
    /// for `save_as_reference != 0 && save_before_ct` (or has no colour
    /// transform, where the two domains coincide). The walk stores it
    /// into the `Reference[save_as_reference]` slot the §K.2 patch
    /// renderer reads.
    pre_ct: Option<crate::patches::PreCtFrame>,
}

/// Read the codestream prelude that precedes the frame array: SizeHeader
/// (§A.3), ImageMetadata (§A.6), the optional ICC stream (§E.4), and the
/// byte-align (§6.3). Returns a [`BitReader`] positioned at the first
/// FrameHeader plus the parsed `size` / `metadata` and the decoded ICC
/// profile bytes when the colour encoding carries one.
fn read_codestream_prelude(
    codestream: &[u8],
) -> Result<(
    BitReader<'_>,
    SizeHeaderFdis,
    ImageMetadataFdis,
    Option<Vec<u8>>,
)> {
    let mut br = BitReader::new(codestream);

    // 1. SizeHeader (FDIS A.3).
    let size = SizeHeaderFdis::read(&mut br)?;

    // 2. ImageMetadata (FDIS A.6).
    let metadata = ImageMetadataFdis::read(&mut br)?;

    // 3. ICC profile (Annex B / E.4-2024 numbering). The decoded ICC
    //    bytes are validated (must contain "acsp" magic at offset 36 if
    //    length >= 40) and surfaced as `JxlImage::metadata.icc`. The
    //    decode also (a) advances the bit reader past the ICC stream so
    //    subsequent FrameHeader / TOC parsing finds the right bit
    //    offset, and (b) gives a direct `Error::InvalidData` if the
    //    codestream's ICC stream is malformed.
    //
    //    Round 408: `enc_size` is coded at the very next bit after the
    //    end of ImageMetadata — there is NO ZeroPadToByte() before the
    //    ICC stream, despite FDIS §B.2's "the bitstream is byte
    //    aligned" opener (empirically pinned on the 18181-3 grayscale
    //    conformance stream; see `icc::IccStartTrace`). The pre-408
    //    failure on that stream was the ImageMetadata TAIL mis-count
    //    (Table A.16 `default_transform` gating — see
    //    `ImageMetadataFdis::read`), which shifted `enc_size` by one
    //    bit and mis-framed everything after it.
    let icc = if metadata.colour_encoding.want_icc {
        Some(decode_icc_stream_at(&mut br)?)
    } else {
        None
    };

    // 4. Byte-align before frame data per FDIS 6.3.
    br.pu0()?;

    Ok((br, size, metadata, icc))
}

/// Decode one frame whose FrameHeader begins at `br`'s current
/// (byte-aligned) position. `codestream` is the full codestream slice
/// `br` reads from; `size` / `metadata` come from the shared prelude.
///
/// Returns the frame plus its framing metadata (`is_last`, next frame
/// offset) so a multi-frame loop can continue past it.
fn decode_frame_body(
    br: &mut BitReader<'_>,
    codestream: &[u8],
    size: &SizeHeaderFdis,
    metadata: &ImageMetadataFdis,
    pts: Option<i64>,
    refs: &crate::patches::ReferenceFrames,
    level: u8,
) -> Result<DecodedFrame> {
    // 5. FrameHeader (FDIS C.2).
    let fh_params = FrameDecodeParams {
        xyb_encoded: metadata.xyb_encoded,
        num_extra_channels: metadata.num_extra_channels,
        have_animation: metadata.have_animation,
        have_animation_timecodes: metadata
            .animation
            .map(|a| a.have_timecodes)
            .unwrap_or(false),
        image_width: size.width,
        image_height: size.height,
    };
    // 5b. Resolve the RestorationFilter table edition (§C.2 → Table J.1
    //     vs Table C.9) and parse FrameHeader + TOC together. The
    //     codestream carries no explicit edition tag, so we trial-parse
    //     the current-edition (2024) layout first and accept it if the
    //     resulting TOC is self-consistent with the remaining codestream
    //     bytes; otherwise we fall back to the 2021 layout. The winning
    //     reader position is committed back into `br`.
    let (fh, toc) = read_frame_header_and_toc(br, &fh_params, codestream)?;

    // Compute the framing metadata up front: `br` is positioned at the
    // first section (byte-aligned) and the per-section decode below only
    // reads through sliced sub-readers, never advancing `br` further.
    // The next frame's FrameHeader therefore begins at the current byte
    // offset plus the TOC-declared total frame byte length (each section
    // is byte-sized so the sum is already byte-aligned, §C.3.1 / §6.3).
    let is_last = fh.is_last;
    let frame_start_byte = br.bytes_consumed();
    let total_frame_len: usize = toc.entries.iter().map(|&e| e as usize).sum();
    let next_frame_offset = frame_start_byte.saturating_add(total_frame_len);

    // §C.2 composition fields for the multi-frame walk (Table C.7
    // blending + crop offsets + reference recording + presentation).
    // The alpha channel for kBlend / kAlphaWeightedAdd is the extra
    // channel with index `blending_info.alpha_channel` (Table C.7;
    // defaults to 0 when only one extra channel exists). Extra
    // channels follow the three colour planes in the decoded frame
    // (Annex G.1.3 channel order), so its plane index is
    // `3 + alpha_channel`; the multi-frame walk clears the field when
    // the decoded frame doesn't actually carry that plane.
    let alpha_ec = fh.blending_info.alpha_channel as usize;
    let alpha_info = metadata
        .extra_channel_info
        .get(alpha_ec)
        .filter(|ec| matches!(ec.kind, crate::metadata_fdis::ExtraChannelType::Alpha));
    let compose_meta = frame_compose::FrameComposeMeta {
        x0: fh.x0,
        y0: fh.y0,
        mode: fh.blending_info.mode,
        source: fh.blending_info.source,
        save_as_reference: fh.save_as_reference,
        save_before_ct: fh.save_before_ct,
        duration: fh.duration,
        is_last,
        alpha_plane: alpha_info.map(|_| 3 + alpha_ec),
        alpha_associated: alpha_info.map(|ec| ec.alpha_associated).unwrap_or(false),
        alpha_mode: fh
            .ec_blending_info
            .get(alpha_ec)
            .map(|b| b.mode)
            .unwrap_or(frame_header::BlendMode::Replace),
        clamp: fh.blending_info.clamp,
        alpha_clamp: fh
            .ec_blending_info
            .get(alpha_ec)
            .map(|b| b.clamp)
            .unwrap_or(false),
    };

    // 7. Single-group frames have a single TOC entry containing all
    //    frame data. Round 6 only handled that case; round 7 wires
    //    multi-group via per-section bit readers, with inverse
    //    transforms applied AFTER all PassGroups complete (G.4.2).
    let num_groups = fh.num_groups();
    let num_lf_groups = fh.num_lf_groups();
    // Round 393: the VarDCT path assembles multi-LfGroup frames at the
    // frame level (§C.5 tiling in `decode_vardct_frame`); round 408
    // adds the Modular per-LfGroup walk (§C.5.2 ModularLfGroup) so
    // multi-LfGroup Modular frames (> 2048 px, e.g. the
    // grayscale_public_university conformance stream) decode too.
    // Diagnostic on unhandled features. Round 13 wires LfGlobal +
    // LfGroup (incl. LfCoefficients + HfMetadata) + HfGlobal + F.1 LF
    // dequant + F.2 adaptive smoothing into the VarDCT pipeline. End-
    // to-end pixel decode (HF coefficient subband + IDCT dispatch +
    // CfL + restoration filters) is round-14+ work — the fast path
    // below errors with a precise round-14 message AFTER consuming
    // the LfGlobal/LfGroup/HfGlobal sections + computing the
    // dequantised LF samples per Listing F.1 + applying F.2 smoothing
    // when `kSkipAdaptiveLFSmoothing == 0`.
    if fh.encoding == crate::frame_header::Encoding::VarDct && fh.do_ycbcr {
        // A JPEG-recompressed frame (`do_YCbCr`; the JPEG's quantized
        // coefficients on the JPEG's sampling lattices, RAW quant
        // tables): the exact integer coefficient decode that Annex A
        // reconstruction pins byte-exact, then the JPEG sample
        // pipeline (dequant + 10918-1 IDCT per channel on its own
        // lattice, J.2 chroma upsampling, §L.3 inverse YCbCr) — see
        // `jpeg_pixels`. The §J restoration filters are off on every
        // transcode frame (there is nothing to reproduce).
        if fh.save_as_reference != 0 && fh.save_before_ct {
            return Err(Error::Unsupported(
                "jxl decoder: pre-colour-transform reference recording of a YCbCr VarDCT \
                 frame is not wired"
                    .into(),
            ));
        }
        if fh.restoration_filter.gab || fh.restoration_filter.epf_iters > 0 {
            return Err(Error::Unsupported(
                "jxl decoder: restoration filters on a YCbCr VarDCT (JPEG transcode) frame".into(),
            ));
        }
        reject_undrawn_image_features(fh.flags)?;
        let frame_data_start = br.bytes_consumed();
        let frame_bytes = codestream.get(frame_data_start..).ok_or_else(|| {
            Error::InvalidData("JXL decoder: frame data start past codestream end".into())
        })?;
        let tc = crate::jpeg_reconstruct::decode_transcoded_frame(
            &fh,
            &toc,
            metadata,
            frame_bytes,
            fh.width,
            fh.height,
            None,
        )?;
        let planes = crate::jpeg_pixels::planes_from_coefficients(&tc, fh.width, fh.height)?;
        let grey = metadata.colour_encoding.colour_space == crate::metadata_fdis::ColourSpace::Grey;
        let frame = if grey {
            planes.into_luma_frame(pts)
        } else {
            planes.to_rgb_frame(pts)?
        };
        let store = sample_store(metadata)?;
        return Ok(DecodedFrame {
            bytes_per_sample: store.bytes(),
            frame: planes_from_8bit(frame, store),
            is_last,
            next_frame_offset,
            compose: compose_meta,
            raw_f32: None,
            frame_type: fh.frame_type,
            pre_ct: None,
        });
    }
    if fh.encoding == crate::frame_header::Encoding::VarDct {
        let scaffold = crate::vardct::recognise_vardct_codestream(&fh, metadata)?;
        // The integrated VarDCT decode (`decode_vardct_frame`) runs the
        // whole §C.8.3 HF-entropy → F.3 dequant → IDCT → CfL → §6.2
        // crop → §J filters → §L.2.2 XYB→RGB chain. Genuine parse
        // errors (malformed sections, an unhandled sub-case) propagate
        // verbatim.
        //
        // Round 389 lifted the rounds-355–385 public-path pixel
        // withhold: the reconstruction is now validated against three
        // reference decodes (direct sRGB byte comparison) —
        // `large-1024x768-d2` multi-group MAD 0.55/0.49/0.33,
        // `vardct-256x256-d3` MAD 0.89/0.70/0.95, and
        // `vardct-256x256-d1` MAD ≈ 3.4 (the strongest-HF fixture; the
        // residual HF tail is a known open item pinned by the round-362
        // ratchet). Sub-cases the decoder cannot yet frame (multi-pass,
        // multi-LfGroup, non-empty lf_thresholds) still surface a
        // precise `Error::Unsupported` from `decode_vardct_frame`
        // instead of pixels.
        let want_pre_ct = fh.save_as_reference != 0 && fh.save_before_ct;
        let (frame, pre_ct) = decode_vardct_frame_with_refs(
            &fh,
            metadata,
            &toc,
            br,
            scaffold,
            pts,
            refs,
            want_pre_ct,
        )?;
        return Ok(DecodedFrame {
            bytes_per_sample: sample_store(metadata)?.bytes(),
            frame,
            is_last,
            next_frame_offset,
            compose: compose_meta,
            raw_f32: None,
            frame_type: fh.frame_type,
            pre_ct,
        });
    }
    if fh.encoding != crate::frame_header::Encoding::Modular {
        return Err(Error::Unsupported(format!(
            "jxl decoder: encoding {:?} not supported",
            fh.encoding
        )));
    }
    if fh.width == 0 || fh.height == 0 {
        return Err(Error::InvalidData("jxl decoder: zero-dim frame".into()));
    }

    // FDIS §5.2 / Table C.5: when the FrameHeader `flags` bitfield
    // carries kNoise / kPatches / kSplines, the decoder must draw those
    // image features (Annex K.4 / K.2 / K.3) *after* the restoration
    // filters, in that listed order, before the colour transform.
    // Patches and splines render on the Modular paths below (round
    // 441); kNoise on Modular frames is still unwired — reject
    // precisely rather than emit pixels with the feature silently
    // omitted (the "no silent misparse" contract).
    reject_undrawn_image_features(
        fh.flags & !(crate::frame_header::flags::PATCHES | crate::frame_header::flags::SPLINES),
    )?;
    // §C.2 pre-CT reference recording: requested explicitly via
    // `save_before_ct`, or implied when the frame has no colour
    // transform at all (the two domains coincide — recording it lets
    // patches consume references from lossless Modular chains).
    let has_ct = metadata.xyb_encoded || fh.do_ycbcr;
    let want_pre_ct = fh.save_as_reference != 0 && (fh.save_before_ct || !has_ct);

    // Map TOC entries to byte ranges (post-permutation order). Each
    // section starts byte-aligned and runs `entries[i]` bytes. The
    // bit reader is currently aligned to a byte (TOC consumed); the
    // first section begins at the current byte offset.
    let frame_data_start = br.bytes_consumed();
    let codestream_data = br.data();
    if frame_data_start > codestream_data.len() {
        return Err(Error::InvalidData(
            "JXL decoder: frame data start past codestream end".into(),
        ));
    }
    let frame_bytes = &codestream_data[frame_data_start..];
    // Validate total length against TOC sum.
    let total_frame_len: u64 = toc.entries.iter().map(|&e| e as u64).sum();
    if total_frame_len > frame_bytes.len() as u64 {
        return Err(Error::InvalidData(format!(
            "JXL decoder: TOC declares {total_frame_len} frame bytes but only {} remaining",
            frame_bytes.len()
        )));
    }
    // Compute per-section start offsets in the *bitstream* order from
    // the running sum. The TOC permutation has already been applied to
    // `entries` and `group_offsets` so they're in the order the spec
    // says the sections appear on the wire (LfGlobal first, etc.).
    let mut section_starts: Vec<usize> = Vec::with_capacity(toc.entries.len());
    let mut acc: u64 = 0;
    for &e in &toc.entries {
        section_starts.push(acc as usize);
        acc = acc.saturating_add(e as u64);
    }
    let section_byte_range = |idx: usize| -> Result<&[u8]> {
        // A hostile header can make the slot layout (groups, LF groups,
        // passes) disagree with the entry count the TOC was read with
        // (round 477 fuzz: a one-entry TOC on a frame whose channels
        // were not fully decoded in GlobalModular): a typed error, not
        // an index panic.
        let (Some(&start), Some(&len)) = (section_starts.get(idx), toc.entries.get(idx)) else {
            return Err(Error::InvalidData(format!(
                "JXL decoder: section slot {idx} beyond the {}-entry TOC",
                toc.entries.len()
            )));
        };
        let len = len as usize;
        let end = start + len;
        if end > frame_bytes.len() {
            return Err(Error::InvalidData(format!(
                "JXL decoder: section {idx} byte range [{start}..{end}) exceeds frame bytes ({})",
                frame_bytes.len()
            )));
        }
        Ok(&frame_bytes[start..end])
    };

    // Slot index helpers per ISO/IEC 18181-1:2024 §F.3.1 TOC layout
    // (round-9 fix: HfGlobal slot is unconditional, 0-byte for
    // kModular; HfPass is part of HfGlobal, NOT separate slots):
    //   slot 0       — LfGlobal
    //   slots 1..1+num_lf_groups — LfGroup[*]
    //   slot 1+num_lf_groups — HfGlobal (0-byte for kModular)
    //   slots 2+num_lf_groups + p*num_groups + g — PassGroup[p][g]
    let lf_global_slot = 0usize;
    let lf_group_slot = |lf_group_idx: u64| -> usize { 1 + lf_group_idx as usize };
    let hf_global_slot = 1 + num_lf_groups as usize;
    let pass_group_slot = |pass_idx: u32, group_idx: u32| -> usize {
        2 + num_lf_groups as usize + (pass_idx as u64 * num_groups + group_idx as u64) as usize
    };

    // 8. LfGlobal (slot 0) — read the GlobalModular prelude. For images
    //    where every channel fits in group_dim, this fully populates
    //    `lf_global.global_modular.image`. Otherwise the larger
    //    channels are zero-filled placeholders that PassGroups fill.
    //
    // Round-31 (parent-dispatch r16, noise-64x64-lossless unblock):
    //   The single-TOC-entry case still constitutes a section per
    //   FDIS §F.3: "no more bits are read from the codestream than 8
    //   times the byte size indicated in the TOC; if fewer bits are
    //   read, then the remaining bits of the section all have the
    //   value zero." High-entropy modular fixtures (e.g. `cjxl -e 7`
    //   noise) can leave the ANS / hybrid-uint refill loop trying to
    //   read past the last byte by a few bits — those reads must
    //   return zero, not error. Pre-round-31 the fast path used the
    //   non-padding main reader and rejected the `cjxl -e 7` noise
    //   fixture with `unexpected end of JXL bitstream` mid-pixel
    //   decode. Now every LfGlobal read goes through a section reader
    //   sliced to the TOC-declared length so the §F.3 zero-pad rule
    //   applies uniformly to single-TOC-entry frames and multi-TOC
    //   frames alike.
    let lf_global_bytes = section_byte_range(lf_global_slot)?;
    let mut lf_global = {
        let mut lf_br = BitReader::new_section(lf_global_bytes);
        LfGlobal::read_with_level(&mut lf_br, &fh, metadata, level)?
    };

    // 8b. LfGroups (slots 1..1+num_lf_groups) — §C.5.2 ModularLfGroup:
    //     channels of the partially decoded GlobalModular image with
    //     hshift >= 3 && vshift >= 3 (Squeeze residue on > 2048 px
    //     images) decode per-LfGroup, each slice covering the LF-group
    //     rectangle right-shifted by the channel's shifts. When no
    //     channel matches (every staged single-LfGroup fixture) the
    //     sub-bitstream is empty and the slot is skipped.
    if !lf_global.global_modular.fully_decoded || num_lf_groups > 1 {
        for lf_group_idx in 0..(num_lf_groups as u32) {
            let slot = lf_group_slot(lf_group_idx as u64);
            let lg_bytes = section_byte_range(slot)?;
            let mut lg_br = BitReader::new_section(lg_bytes);
            crate::pass_group::decode_modular_lf_group_into(
                &mut lg_br,
                &fh,
                &mut lf_global,
                lf_group_idx,
            )?;
        }
    }

    // 8c. PassGroups (slots 1+num_lf_groups + p*num_groups + g) —
    //     decode each per-pass per-group modular sub-bitstream and
    //     copy samples back into `lf_global.global_modular.image`.
    if !lf_global.global_modular.fully_decoded || num_groups > 1 || fh.passes.num_passes > 1 {
        // Groups of a pass only read the shared global state: decode
        // them on the caller's worker budget, paste in group order.
        let workers = crate::par::decode_threads();
        for pass_idx in 0..fh.passes.num_passes {
            let mut group_bytes = Vec::with_capacity(num_groups as usize);
            for group_idx in 0..(num_groups as u32) {
                group_bytes.push(section_byte_range(pass_group_slot(pass_idx, group_idx))?);
            }
            // A batch of groups at a time, so only that many decoded
            // groups are held next to the frame's image.
            let batch = workers.max(1) * 2;
            let fh_ref = &fh;
            for (b, chunk) in group_bytes.chunks(batch).enumerate() {
                let shared = &lf_global;
                let first = b * batch;
                let decoded = crate::par::par_map(workers, chunk.to_vec(), |k, bytes| {
                    let mut pg_br = BitReader::new_section(bytes);
                    crate::pass_group::decode_modular_group(
                        &mut pg_br,
                        fh_ref,
                        shared,
                        pass_idx,
                        (first + k) as u32,
                    )
                });
                for pixels in decoded {
                    if let Some(pixels) = pixels? {
                        crate::pass_group::paste_modular_group(&pixels, &mut lf_global)?;
                    }
                }
            }
        }
        // After all PassGroups complete, apply inverse transforms over
        // the now fully-assembled GlobalModular image (G.4.2 last
        // paragraph).
        let bit_depth = metadata.bit_depth.bits_per_sample.max(1);
        let transforms = lf_global.global_modular.transforms.clone();
        if MODULAR_PRE_INVERSE_CAPTURE_ARMED.with(|c| c.get()) {
            MODULAR_PRE_INVERSE_CAPTURE.with(|s| {
                *s.borrow_mut() = Some((
                    lf_global.global_modular.image.descs.clone(),
                    lf_global.global_modular.image.channels.clone(),
                    transforms.clone(),
                ));
            });
            MODULAR_PRE_INVERSE_CAPTURE_INFO.with(|s| {
                *s.borrow_mut() = Some(format!(
                    "restoration_filter: {:?}\nwp_header: {:?}\nglobal_tree_present: {} inner_used_global_tree: {}\nlz77: {:?}\ntree: {}",
                    fh.restoration_filter,
                    lf_global.global_modular.wp_header,
                    lf_global.global_modular.global_tree_present,
                    lf_global.global_modular.inner_used_global_tree,
                    lf_global
                        .global_modular
                        .global_tree
                        .as_ref()
                        .map(|t| t.entropy.lz77),
                    lf_global
                        .global_modular
                        .global_tree
                        .as_ref()
                        .map(|t| t.debug_summary())
                        .unwrap_or_else(|| "<none>".into()),
                ));
            });
        }
        crate::global_modular::apply_inverse_transforms(
            &mut lf_global.global_modular.image,
            &transforms,
            bit_depth,
        )?;
    }
    let _ = hf_global_slot; // round-10+ VarDCT consumer; for kModular the slot is 0-byte

    // 9. Map the decoded modular image to a RawFrame.
    //
    // Round-1 (2024-spec) supports:
    //   - Grey colour_space (single channel, 1 plane)
    //   - RGB colour_space (3 channels → 3 planes in R/G/B order)
    //   - 8-bit integer bit depth
    //
    // Round-11 (2024-spec) adds: kModular + `metadata.xyb_encoded == true`
    // path through Annex L.2.2 inverse XYB → linear RGB; and the
    // `frame_header.do_ycbcr == true` path through Annex L.3 inverse
    // YCbCr → RGB. Both paths land 3-channel RGB output (Grey colour
    // encoding remains a 1-channel pass-through).
    //
    // Other colour spaces (CMYK, etc.) and float bit depths fall in
    // later rounds.
    // The sample storage: integers of 1..=16 bits (one byte per
    // sample through 8 bits, two little-endian bytes above), or
    // binary32 for floating-point samples (D.3.5: the Modular integers
    // are then the bit patterns of the values).
    let store = sample_store(metadata)?;
    let img = lf_global.global_modular.image;
    let n_chans = img.channels.len();
    let expected_chans = match metadata.colour_encoding.colour_space {
        // C.4.8: the modular colour-channel count is 1 only for
        // `!do_YCbCr && !xyb_encoded && colour_space == kGrey`; an
        // xyb_encoded frame ALWAYS carries the three (Y', X', B')
        // channels even when the signalled colour space is Grey.
        ColourSpace::Grey if !metadata.xyb_encoded && !fh.do_ycbcr => 1,
        ColourSpace::Grey => 3,
        ColourSpace::Rgb => 3,
        _ => {
            return Err(Error::Unsupported(format!(
                "jxl decoder (round 1): colour_space {:?} not supported (Grey/RGB only)",
                metadata.colour_encoding.colour_space
            )));
        }
    };
    // Round 29 (parent-dispatch r14) extends the channel-count contract:
    // a kModular frame may carry `expected_chans` colour channels plus
    // `metadata.num_extra_channels` extra channels (alpha, depth, …).
    // The Modular decoder produces them as a flat channel array in
    // colour-then-extras order (FDIS Annex G.1.3 "channel order" rule).
    let n_extra = metadata.num_extra_channels as usize;
    let expected_with_extras = expected_chans + n_extra;
    if n_chans != expected_chans && n_chans != expected_with_extras {
        return Err(Error::Unsupported(format!(
            "jxl decoder (round 29): {} channels but colour_space wants {} (with {} extra channels = {})",
            n_chans, expected_chans, n_extra, expected_with_extras
        )));
    }

    // Round-11 inverse colour transform decision. The decoded modular
    // image's first three channels are reinterpreted per Annex L:
    //   * `metadata.xyb_encoded` true → §L.2.2 inverse XYB → linear RGB
    //     (channel order on input: Y', X', B').
    //   * `frame_header.do_ycbcr` true (xyb_encoded must be false per
    //     §L.1) → §L.3 inverse YCbCr → RGB (channel order: Cb, Y, Cr).
    //   * else → channels are already in colour_encoding's space; pass
    //     through (round-1 behaviour).
    if expected_chans == 3 && metadata.xyb_encoded {
        let (mut planes, pre_ct) = build_rgb_planes_from_xyb(
            &img,
            &lf_global.lf_dequant,
            metadata,
            &fh.restoration_filter,
            ModularXybFeatures {
                flags: fh.flags,
                patches: lf_global.patches.as_deref(),
                splines: lf_global.splines.as_deref(),
                refs,
                want_pre_ct,
            },
        )?;
        // Extra channels ride behind the three colour planes, in the
        // same storage.
        for (i, ch) in img.channels.iter().enumerate().skip(3) {
            let (w, h) = (img.descs[i].width as usize, img.descs[i].height as usize);
            planes.push(extra_channel_plane(ch, i - 3, metadata, store, w, h)?);
        }
        if metadata.colour_encoding.colour_space == ColourSpace::Grey && n_chans == 3 {
            // Grey output from an xyb_encoded frame: the §L.2.2
            // inverse XYB produces (R, G, B); for kGrey the single
            // output plane is the GREEN channel (the luminance-carrier
            // of the opsin matrix — R = G = B for genuinely grey
            // content up to quantisation), wire-arbitrated pixel-wise
            // against the black-box reference decode of the committed
            // grey lossy-Modular fixture. With extra channels the
            // three planes stay, as on the VarDCT path: the packer
            // picks the green one and finds the extras behind them.
            planes.truncate(2);
            planes.swap_remove(0);
        }
        return Ok(DecodedFrame {
            bytes_per_sample: store.bytes(),
            frame: RawFrame { pts, planes },
            is_last,
            next_frame_offset,
            compose: compose_meta,
            raw_f32: None,
            frame_type: fh.frame_type,
            pre_ct,
        });
    }
    if expected_chans == 3 && fh.do_ycbcr {
        if store != (SampleStore::Int { bits: 8 }) {
            return Err(Error::Unsupported(format!(
                "jxl decoder (round 30): YCbCr high-bit-depth (bps={}) deferred",
                metadata.bit_depth.bits_per_sample
            )));
        }
        if (fh.flags & (crate::frame_header::flags::PATCHES | crate::frame_header::flags::SPLINES))
            != 0
        {
            return Err(Error::Unsupported(
                "jxl decoder: patches/splines on a YCbCr Modular frame are not wired \
                 (no specimen exercises the §L.3 pre-CT feature domain)"
                    .into(),
            ));
        }
        let planes = build_rgb_planes_from_ycbcr(&img)?;
        return Ok(DecodedFrame {
            bytes_per_sample: 1,
            frame: RawFrame { pts, planes },
            is_last,
            next_frame_offset,
            compose: compose_meta,
            raw_f32: None,
            frame_type: fh.frame_type,
            pre_ct: None,
        });
    }

    // Pass-through path: each channel becomes a plane (no colour
    // conversion). Pre-round-11 behaviour, retained for the five
    // small lossless fixtures and any non-XYB / non-YCbCr modular
    // image. Round 30 (2024-spec) extends the per-sample pack rule:
    //
    //   bps  ≤ 8 → 1 byte/sample, plane stride == width;
    //   9 ≤ bps ≤ 16 → 2 bytes/sample, little-endian, plane stride
    //                  == width × 2.
    //
    // Choice of LE pack: PNG ships its 16-bit samples big-endian
    // (RFC 2083 §2.1) whereas the JXL ImageMetadata bit-depth field
    // is endian-agnostic; we therefore pick LE so a downstream
    // consumer can treat each plane as a `&[u16]` after a
    // `bytemuck::cast_slice` or `<u16>::from_le_bytes` step on a
    // little-endian host without a swap. The convention is
    // documented in this crate's README under "Plane byte layout".
    if let SampleStore::Float = store {
        // D.3.5: the integers are the bit patterns of floating-point
        // values (one sign bit, `exp_bits` exponent bits, the rest
        // mantissa). The restoration filters and the image features
        // work on float planes, which a bit pattern is not: a stream
        // asking for them here has no specimen and no stated meaning.
        if fh.restoration_filter.gab
            || fh.restoration_filter.epf_iters > 0
            || (fh.flags
                & (crate::frame_header::flags::PATCHES | crate::frame_header::flags::SPLINES))
                != 0
        {
            return Err(Error::Unsupported(
                "jxl decoder: restoration filters / image features on a floating-point \
                 Modular frame without a colour transform"
                    .into(),
            ));
        }
        let colour_depth = metadata.bit_depth;
        let raw_f32: Vec<Vec<f32>> = img
            .channels
            .iter()
            .enumerate()
            .map(|(i, ch)| {
                // An extra channel is read by its own BitDepth.
                let depth = if i < expected_chans {
                    colour_depth
                } else {
                    metadata
                        .extra_channel_info
                        .get(i - expected_chans)
                        .map(|ec| ec.bit_depth)
                        .unwrap_or(colour_depth)
                };
                if depth.float_sample {
                    ch.iter()
                        .map(|&v| {
                            crate::sample_store::float_from_bits(
                                v,
                                depth.bits_per_sample,
                                depth.exp_bits,
                            )
                        })
                        .collect()
                } else {
                    let max = ((1u64 << depth.bits_per_sample.clamp(1, 31)) - 1) as f32;
                    ch.iter().map(|&v| v as f32 / max).collect()
                }
            })
            .collect();
        let pre_ct = if want_pre_ct {
            Some(crate::patches::PreCtFrame {
                width: img.descs[0].width as usize,
                height: img.descs[0].height as usize,
                planes: raw_f32.clone(),
            })
        } else {
            None
        };
        let planes: Vec<Plane> = raw_f32
            .iter()
            .zip(&img.descs)
            .map(|(plane, desc)| {
                let mut data = Vec::with_capacity(plane.len() * 4);
                for v in plane {
                    data.extend_from_slice(&v.to_le_bytes());
                }
                Plane {
                    stride: desc.width as usize * 4,
                    data,
                }
            })
            .collect();
        return Ok(DecodedFrame {
            bytes_per_sample: 4,
            frame: RawFrame { pts, planes },
            is_last,
            next_frame_offset,
            compose: compose_meta,
            raw_f32: Some(raw_f32),
            frame_type: fh.frame_type,
            pre_ct,
        });
    }
    let bps = metadata.bit_depth.bits_per_sample;
    let max_sample: i32 = (1i32 << bps) - 1;
    // §J restoration filters on the Modular pass-through path
    // (round 420): when the frame header signals the Gabor-like
    // transform and/or the edge-preserving filter, they apply to the
    // colour channels of the assembled frame BEFORE output
    // quantisation — the 18181-3 `grayscale_public_university`
    // conformance stream (lossy Squeeze, gab=1, epf_iters=3) is the
    // staged pin. Extra channels (alpha, depth, ...) are not
    // filtered.
    let mut img = img;
    if fh.restoration_filter.gab || fh.restoration_filter.epf_iters > 0 {
        apply_modular_restoration_filters(
            &mut img,
            expected_chans,
            &fh.restoration_filter,
            max_sample,
        )?;
    }
    // Unclamped float planes for §C.2 composition: Modular samples may
    // legally lie outside [0, 2^bps - 1] and the blend arithmetic
    // needs them un-truncated (see `DecodedFrame::raw_f32`).
    let inv_max = 1.0f32 / max_sample as f32;
    let mut raw_f32: Vec<Vec<f32>> = img
        .channels
        .iter()
        .map(|ch| ch.iter().map(|&v| v as f32 * inv_max).collect())
        .collect();

    // §K.2 patches on the integer pass-through path (round 441): the
    // frame has no colour transform, so the pre-CT feature domain is
    // the decoded samples themselves, normalised to `[0, 1]` (the same
    // normalisation raw_f32 and the §C.2 composer use, and the Part 9
    // reading the §J.3 kModular EPF posture arbitrated). The blended
    // colour channels are written back as rounded integers for the
    // packed output; raw_f32 keeps the unclamped float values.
    if (fh.flags & crate::frame_header::flags::PATCHES) != 0 {
        let patches = lf_global.patches.as_deref().ok_or_else(|| {
            Error::InvalidData(
                "jxl decoder: kPatches flag set but LfGlobal carried no patch dictionary".into(),
            )
        })?;
        let w = img.descs[0].width as usize;
        let h = img.descs[0].height as usize;
        {
            let mut color: Vec<&mut [f32]> = raw_f32
                .iter_mut()
                .take(expected_chans)
                .map(|p| p.as_mut_slice())
                .collect();
            crate::patches::render_patches(patches, refs, &mut color, w, h)?;
        }
        for (ch, plane) in img
            .channels
            .iter_mut()
            .zip(raw_f32.iter())
            .take(expected_chans)
        {
            for (v, &f) in ch.iter_mut().zip(plane.iter()) {
                *v = (f * max_sample as f32).round() as i32;
            }
        }
    }
    if (fh.flags & crate::frame_header::flags::SPLINES) != 0 {
        // The §K.3 spline coefficients are XYB-channel quantities; on a
        // frame with no XYB transform the rendering domain is
        // underdetermined and no specimen exercises it.
        return Err(Error::Unsupported(
            "jxl decoder: splines on a non-XYB Modular frame are not wired (the §K.3 \
             coefficients are XYB-domain; no specimen exercises this combination)"
                .into(),
        ));
    }
    let img = img;
    let raw_f32 = raw_f32;

    // §C.2 pre-CT reference recording on the no-colour-transform path:
    // the pre-CT and output domains coincide; record the normalised
    // (post-filter, post-feature) planes.
    let pre_ct = if want_pre_ct {
        Some(crate::patches::PreCtFrame {
            width: img.descs[0].width as usize,
            height: img.descs[0].height as usize,
            planes: raw_f32.clone(),
        })
    } else {
        None
    };
    let mut planes: Vec<Plane> = Vec::with_capacity(n_chans);
    for (i, ch_data) in img.channels.iter().enumerate() {
        let desc = img.descs[i];
        let w = desc.width as usize;
        let h = desc.height as usize;
        let plane = if bps <= 8 {
            let mut bytes = Vec::with_capacity(w * h);
            for &v in ch_data.iter() {
                bytes.push(v.clamp(0, max_sample) as u8);
            }
            Plane {
                stride: w,
                data: bytes,
            }
        } else {
            let mut bytes = Vec::with_capacity(w * h * 2);
            for &v in ch_data.iter() {
                let s = v.clamp(0, max_sample) as u16;
                bytes.extend_from_slice(&s.to_le_bytes());
            }
            Plane {
                stride: w * 2,
                data: bytes,
            }
        };
        planes.push(plane);
        // Sanity check height while we're here.
        let expected_len = if bps <= 8 { w * h } else { w * h * 2 };
        debug_assert_eq!(planes[i].data.len(), expected_len);
    }
    Ok(DecodedFrame {
        bytes_per_sample: if bps <= 8 { 1 } else { 2 },
        frame: RawFrame { pts, planes },
        is_last,
        next_frame_offset,
        compose: compose_meta,
        raw_f32: Some(raw_f32),
        frame_type: fh.frame_type,
        pre_ct,
    })
}

/// Reject a frame whose `FrameHeader.flags` (FDIS Table C.5) requests
/// an image feature this decoder does not yet draw — kNoise (§K.4),
/// kPatches (§K.2), or kSplines (§K.3). Per the §5.2 decode order these
/// features are rendered *after* the restoration filters and before the
/// colour transform; emitting pixels without them would silently drop a
/// visible part of the image, which the crate's "no silent misparse"
/// contract forbids. `kUseLfFrame` (0x20) and `kSkipAdaptiveLFSmoothing`
/// (0x80) carry no separate draw step and are handled by the LF
/// pipeline, so they are not gated here.
///
/// Returns `Ok(())` when none of the three drawn-feature bits are set.
fn reject_undrawn_image_features(frame_flags: u64) -> Result<()> {
    use crate::frame_header::flags;
    let drawn = frame_flags & (flags::NOISE | flags::PATCHES | flags::SPLINES);
    if drawn == 0 {
        return Ok(());
    }
    let mut names: Vec<&str> = Vec::new();
    if frame_flags & flags::PATCHES != 0 {
        names.push("patches (K.2)");
    }
    if frame_flags & flags::SPLINES != 0 {
        names.push("splines (K.3)");
    }
    if frame_flags & flags::NOISE != 0 {
        names.push("noise (K.4)");
    }
    Err(Error::Unsupported(format!(
        "jxl Modular decoder: frame requests image feature(s) {} (FrameHeader.flags = {:#x}) \
         that are drawn after restoration filters per §5.2 — not yet rendered, so the decoder \
         withholds pixels rather than emit them with the feature silently omitted",
        names.join(" + "),
        frame_flags
    )))
}

/// Convert a 3-channel decoded modular image whose channels carry
/// `(Y', X', B')` XYB-domain integer samples into an `R G B` plane
/// triple (per §L.2.2). All three channels must share the same
/// dimensions; the output planes are byte-stride packed at the same
/// width × height.
///
/// `rf` is the frame's `RestorationFilter` (FDIS Table C.9). When
/// `rf.gab` and/or `rf.epf_iters > 0`, the §J.2 Gabor-like transform
/// and §J.3 edge-preserving filter are applied to the float XYB planes
/// **in the XYB sample domain** — i.e. after the integer→float dequant
/// rescale (Listing L.2.2 preamble) but before the inverse XYB colour
/// transform — matching the decode order pinned in §5.2 (IT → RF →
/// features → colour transform). For a Modular frame the EPF degree of
/// smoothing is the constant `rf.epf_sigma_for_modular` (§J.3.3: "set
/// to rf.epf_sigma_for_modular" for non-kVarDCT frames).
/// Image-feature inputs of the Modular XYB output path (round 441):
/// the frame's feature flags, the LfGlobal dictionaries, the pre-CT
/// reference slots, and the `save_before_ct` snapshot request.
struct ModularXybFeatures<'a> {
    flags: u64,
    patches: Option<&'a [crate::patches::Patch]>,
    splines: Option<&'a [crate::splines::Spline]>,
    refs: &'a crate::patches::ReferenceFrames,
    want_pre_ct: bool,
}

fn build_rgb_planes_from_xyb(
    img: &crate::modular_fdis::ModularImage,
    lf_dequant: &crate::lf_global::LfChannelDequantization,
    metadata: &ImageMetadataFdis,
    rf: &crate::frame_header::RestorationFilter,
    features: ModularXybFeatures<'_>,
) -> Result<(Vec<Plane>, Option<crate::patches::PreCtFrame>)> {
    // The first three channels are Y', X', B'; extra channels follow
    // and are the caller's.
    if img.channels.len() < 3 {
        return Err(Error::InvalidData(format!(
            "JXL XYB inverse: expected 3 channels (Y', X', B'), got {}",
            img.channels.len()
        )));
    }
    let desc0 = img.descs[0];
    for (i, d) in img.descs.iter().enumerate().take(3) {
        if d.width != desc0.width || d.height != desc0.height {
            return Err(Error::InvalidData(format!(
                "JXL XYB inverse: channel {i} dims {}x{} differ from channel 0 {}x{} \
                 — chroma subsampling not supported in modular XYB output",
                d.width, d.height, desc0.width, desc0.height
            )));
        }
    }
    let w = desc0.width as usize;
    let h = desc0.height as usize;
    let n = w * h;
    if img.channels[0].len() < n || img.channels[1].len() < n || img.channels[2].len() < n {
        return Err(Error::InvalidData(format!(
            "JXL XYB inverse: channel sample count short of {}x{}={n}",
            w, h
        )));
    }

    // Step 1 — dequant rescale: integer (Y', X', B') channels →
    // float XYB planes (Listing L.2.2 preamble, `modular_xyb_rescale`).
    // The restoration filters (§J) and inverse XYB colour transform
    // (§L.2.2) both consume these float samples; the filters operate on
    // planes in `(x, y, b)` channel order (matching `epf_channel_scale`
    // and the §J.2 per-channel `gab_C_weight` indexing).
    let mut x_plane = vec![0.0_f32; n];
    let mut y_plane = vec![0.0_f32; n];
    let mut b_plane = vec![0.0_f32; n];
    for idx in 0..n {
        let y_prime = img.channels[0][idx];
        let x_prime = img.channels[1][idx];
        let b_prime = img.channels[2][idx];
        let (x, y, b) = crate::xyb::modular_xyb_rescale(y_prime, x_prime, b_prime, lf_dequant);
        x_plane[idx] = x;
        y_plane[idx] = y;
        b_plane[idx] = b;
    }

    // Step 2 — §J restoration filters, in spec order (§J.1): the
    // Gabor-like transform (§J.2) first, then the edge-preserving
    // filter (§J.3) "immediately after". Both are no-ops when their
    // respective enable flags are clear, so a frame with `gab == false`
    // and `epf_iters == 0` leaves the dequantised XYB planes untouched
    // (preserving the pre-filter result this path produced before the
    // filters were wired in).
    if rf.gab {
        crate::gaborish::apply_xyb_planes_in_place(
            &mut x_plane,
            &mut y_plane,
            &mut b_plane,
            w,
            h,
            rf,
        )?;
    }
    if rf.epf_iters > 0 {
        // §J.3.3: Modular frames use the constant degree of smoothing
        // `rf.epf_sigma_for_modular` for every reference pixel.
        crate::epf::apply_epf_iterations(
            &mut x_plane,
            &mut y_plane,
            &mut b_plane,
            w,
            h,
            rf.epf_sigma_for_modular,
            rf,
        )?;
    }

    // Step 2b — image features (Annex K, round 441): after the
    // restoration filters and before the colour transform (§5.2), in
    // draw order patches (§K.2) then splines (§K.3). The pre-CT domain
    // here is the float XYB planes, matching the domain the reference
    // frames were recorded in. (kNoise on Modular frames is rejected
    // upstream.)
    if (features.flags & crate::frame_header::flags::PATCHES) != 0 {
        let patches = features.patches.ok_or_else(|| {
            Error::InvalidData(
                "jxl decoder: kPatches flag set but LfGlobal carried no patch dictionary".into(),
            )
        })?;
        let mut color: [&mut [f32]; 3] = [&mut x_plane, &mut y_plane, &mut b_plane];
        crate::patches::render_patches(patches, features.refs, &mut color, w, h)?;
    }
    if (features.flags & crate::frame_header::flags::SPLINES) != 0 {
        let splines = features.splines.ok_or_else(|| {
            Error::InvalidData(
                "jxl decoder: kSplines flag set but LfGlobal carried no spline dictionary".into(),
            )
        })?;
        crate::splines::render_splines(splines, &mut x_plane, &mut y_plane, &mut b_plane, w, h)?;
    }

    // §C.2 `save_before_ct` recording: the post-feature float XYB
    // planes, one step short of the colour transform.
    let pre_ct = if features.want_pre_ct {
        Some(crate::patches::PreCtFrame {
            width: w,
            height: h,
            planes: vec![x_plane.clone(), y_plane.clone(), b_plane.clone()],
        })
    } else {
        None
    };

    // Step 3 — inverse XYB colour transform (§L.2.2) → linear RGB →
    // signalled transfer encoding (Table A.10, round 389) → the
    // image's sample storage.
    let planes = xyb_planes_to_output([&x_plane, &y_plane, &b_plane], w, h, metadata)?;
    Ok((planes, pre_ct))
}

/// Convert a 3-channel decoded modular image whose channels carry
/// `(Cb, Y, Cr)` samples (YCbCr-encoded modular path) into an
/// `R G B` plane triple per §L.3. Outputs 8-bit bytes; the spec
/// formula treats inputs as floats in the [0, 1] interval, so we
/// rescale `[0..=255]` integer samples by `1/255` first then re-
/// quantise the RGB outputs by 255.
fn build_rgb_planes_from_ycbcr(img: &crate::modular_fdis::ModularImage) -> Result<Vec<Plane>> {
    if img.channels.len() != 3 {
        return Err(Error::InvalidData(format!(
            "JXL YCbCr inverse: expected 3 channels (Cb, Y, Cr), got {}",
            img.channels.len()
        )));
    }
    let desc0 = img.descs[0];
    for (i, d) in img.descs.iter().enumerate().take(3) {
        if d.width != desc0.width || d.height != desc0.height {
            return Err(Error::Unsupported(format!(
                "JXL YCbCr inverse: channel {i} dims {}x{} differ from channel 0 {}x{} \
                 — chroma subsampling not yet supported in YCbCr modular output",
                d.width, d.height, desc0.width, desc0.height
            )));
        }
    }
    let w = desc0.width as usize;
    let h = desc0.height as usize;
    let n = w * h;
    let mut r_bytes = Vec::with_capacity(n);
    let mut g_bytes = Vec::with_capacity(n);
    let mut b_bytes = Vec::with_capacity(n);
    for idx in 0..n {
        // Spec §L.3 channel order: (Cb, Y, Cr).
        let cb = img.channels[0][idx] as f32 / 255.0;
        let y = img.channels[1][idx] as f32 / 255.0;
        let cr = img.channels[2][idx] as f32 / 255.0;
        let (r_lin, g_lin, b_lin) = crate::xyb::inverse_ycbcr_to_rgb(cb, y, cr);
        r_bytes.push(crate::xyb::linear_rgb_to_u8(r_lin));
        g_bytes.push(crate::xyb::linear_rgb_to_u8(g_lin));
        b_bytes.push(crate::xyb::linear_rgb_to_u8(b_lin));
    }
    Ok(vec![
        Plane {
            stride: w,
            data: r_bytes,
        },
        Plane {
            stride: w,
            data: g_bytes,
        },
        Plane {
            stride: w,
            data: b_bytes,
        },
    ])
}

/// Sample domain the §J filters run in for kModular non-XYB frames —
/// the §9.3 (fdis-errata.md Part 9) SPECGAP freedom. The FDIS never
/// states what domain Annex J sees for kModular; the staged errata
/// catalogue enumerates two self-consistent readings next to the
/// as-printed literal one, and prescribes an in-crate bisection with
/// the black-box reference decode as the residual oracle.
#[doc(hidden)] // internal: Part 9 bisection surface, not stable API
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModularEpfDomain {
    /// The as-printed literal reading: raw integer samples (scaled to
    /// the 8-bit range for non-8-bit depths), `sigma` as signalled.
    Raw8Literal,
    /// Part 9 reading **N1**: samples normalised to `[0, 1]`
    /// (`raw / (2^bps - 1)`), `sigma` and the §J.3.3 `sigma < 0.3`
    /// block-skip untouched.
    Normalised,
    /// Part 9 reading **N2**: samples raw, `sigma` multiplied by
    /// `2^bps - 1`. Weight-identical to N1; differs only through any
    /// clause that reads `sigma` directly (the 0.3 skip rule).
    SigmaScaled,
}

/// Which filter plane (and therefore which `epf_channel_scale` /
/// Gaborish weight position) a 1-channel Grey Modular frame rides —
/// the §9.2 (fdis-errata.md Part 9) SPECGAP freedom: Annex J is
/// written for exactly three channels and states no reduction rule.
#[doc(hidden)] // internal: Part 9 bisection surface, not stable API
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModularGreyMapping {
    /// Grey is channel 0 (§7.3 channel order "first Grey") —
    /// `epf_channel_scale[0]` (40.0) alone. Part 9's recommended
    /// posture.
    C0,
    /// Grey rides the Y position — `epf_channel_scale[1]` (5.0).
    YPlane,
    /// Grey replicated into all three planes — distances scale by
    /// `40 + 5 + 3.5` (the §9.2 "1.2125× relative to c0" candidate).
    Replicate3,
}

/// The (domain × grey-mapping) posture for §J filters on kModular
/// non-XYB frames. One home for the Part 9 bisection grid.
#[doc(hidden)] // internal: Part 9 bisection surface, not stable API
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ModularEpfPosture {
    /// §9.3 sample-domain reading.
    pub domain: ModularEpfDomain,
    /// §9.2 grey-channel mapping.
    pub grey: ModularGreyMapping,
}

impl Default for ModularEpfPosture {
    /// The shipped posture — the argmin of the round-437 3×3 grid
    /// measurement on the 18181-3 `grayscale_public_university`
    /// stream (lossy Squeeze, gab=1, epf_iters=3,
    /// `epf_sigma_for_modular = 20` signalled) against its black-box
    /// reference decode; the arbitration is CI-gated
    /// (`round437_modular_epf_posture`). Measured grid (grey-plane
    /// MAD / max, 2880×1620):
    ///
    /// | domain          | C0          | YPlane      | Replicate3      |
    /// |-----------------|-------------|-------------|-----------------|
    /// | `Raw8Literal`   | 1.0041 / 21 | 1.0009 / 21 | 1.0042 / 21     |
    /// | `Normalised`    | 0.4157 / 23 | 1.9995 / 83 | **0.2909 / 8**  |
    /// | `SigmaScaled`   | 0.4157 / 23 | 1.9995 / 83 | 0.2909 / 8      |
    ///
    /// `Normalised` and `SigmaScaled` are weight-identical (Part 9
    /// predicted this: they differ only through the §J.3.3
    /// `sigma < 0.3` skip, which the signalled sigma = 20 never
    /// triggers under either); `Normalised` is shipped so the skip
    /// rule keeps operating on its calibrated scale. The
    /// `Normalised/C0` cell reproduces #312's reported ≈ 0.42
    /// empirical best fit exactly, confirming the "×32" fit was the
    /// missing domain normalisation, and the §9.2 grey 3-way
    /// bisection then selects `Replicate3` decisively (0.29 vs 0.42
    /// vs 2.0).
    fn default() -> Self {
        Self {
            domain: ModularEpfDomain::Normalised,
            grey: ModularGreyMapping::Replicate3,
        }
    }
}

thread_local! {
    /// Per-thread override of [`ModularEpfPosture::default`] for the
    /// Part 9 bisection harness.
    static MODULAR_EPF_POSTURE_OVERRIDE: std::cell::Cell<Option<ModularEpfPosture>> =
        const { std::cell::Cell::new(None) };
}

/// Override the kModular §J posture for the CURRENT thread (`None`
/// restores the measured default). Bisection-harness hook.
#[doc(hidden)] // internal: per-thread bisection test hook, not stable API
pub fn set_modular_epf_posture_override(p: Option<ModularEpfPosture>) {
    MODULAR_EPF_POSTURE_OVERRIDE.with(|c| c.set(p));
}

fn modular_epf_posture() -> ModularEpfPosture {
    MODULAR_EPF_POSTURE_OVERRIDE
        .with(|c| c.get())
        .unwrap_or_default()
}

/// Apply the §J restoration filters (Gabor-like transform + EPF) to
/// the colour channels of a decoded Modular image, in place.
///
/// The sample domain and the 1-channel (Grey) plane mapping follow the
/// active [`ModularEpfPosture`] — the two SPECGAP freedoms the staged
/// `fdis-errata.md` Part 9 catalogues for kModular non-XYB frames
/// (§9.3: Annex J states no sample domain for kModular; §9.2: Annex J
/// is written for exactly three channels). The shipped default is the
/// argmin of the round-437 3×3 grid measurement on the
/// `grayscale_public_university` conformance stream (see
/// `ModularEpfPosture::default`); the filtered result is rounded back
/// to integers and the caller's output quantisation clamps as usual.
///
/// Fixture measurement (18181-3 `grayscale_public_university`, gab=1,
/// epf_iters=3, epf_sigma_for_modular=20 signalled): the Gabor-like
/// transform alone takes the reference-decode MAD from 1.57 to 1.00;
/// the J.2-weight-sign erratum fix (see `epf::inv_sigma_for_pass`)
/// keeps the EPF from wrecking that (literal sign: MAD 6.3). The
/// residual ≈1.0 tail (#312's "an unjustified sigma ≈ ×32 would reach
/// ≈ 0.42") remains open per Part 9's verdict: a factor that is
/// neither the full-scale normaliser nor a clean shift is a symptom of
/// a third missing rule and must not be adopted.
fn apply_modular_restoration_filters(
    img: &mut crate::modular_fdis::ModularImage,
    n_colour: usize,
    rf: &crate::frame_header::RestorationFilter,
    max_sample: i32,
) -> Result<()> {
    if !(rf.gab || rf.epf_iters > 0) || img.channels.is_empty() {
        return Ok(());
    }
    if n_colour != 1 && n_colour != 3 {
        return Err(Error::Unsupported(format!(
            "jxl decoder (round 420): restoration filters on {n_colour}-colour-channel \
             Modular frame not supported"
        )));
    }
    if n_colour == 3 && img.channels.len() < 3 {
        return Err(Error::InvalidData(
            "JXL restoration filters: 3 colour channels expected but image has fewer".into(),
        ));
    }
    let w = img.descs[0].width as usize;
    let h = img.descs[0].height as usize;
    for d in &img.descs[..n_colour] {
        if d.width as usize != w || d.height as usize != h {
            return Err(Error::Unsupported(
                "jxl decoder (round 420): restoration filters on subsampled colour channels \
                 not supported"
                    .into(),
            ));
        }
    }
    let posture = modular_epf_posture();
    // §9.3 sample domain (Part 9): the literal reading runs on
    // 8-bit-scaled samples with `sigma` as signalled; N1 normalises
    // samples to [0, 1]; N2 keeps samples raw-8-bit-scaled and scales
    // `sigma` by the same full-scale factor instead (weight-identical
    // to N1, but the §J.3.3 `sigma < 0.3` skip reads the scaled
    // sigma).
    let inv = match posture.domain {
        ModularEpfDomain::Raw8Literal | ModularEpfDomain::SigmaScaled => {
            255.0f32 / max_sample as f32
        }
        ModularEpfDomain::Normalised => 1.0f32 / max_sample as f32,
    };
    let sigma = match posture.domain {
        ModularEpfDomain::Raw8Literal => rf.epf_sigma_for_modular,
        // N1: samples land in [0, 1]; sigma (and the 0.3 skip) stay
        // untouched per the Part 9 recommendation.
        ModularEpfDomain::Normalised => rf.epf_sigma_for_modular,
        // N2: samples stay full-scale; sigma carries the full-scale
        // factor instead.
        ModularEpfDomain::SigmaScaled => rf.epf_sigma_for_modular * 255.0,
    };
    let to_f32 = |ch: &[i32]| -> Vec<f32> { ch.iter().map(|&v| v as f32 * inv).collect() };
    let (mut p0, mut p1, mut p2) = if n_colour == 3 {
        (
            to_f32(&img.channels[0]),
            to_f32(&img.channels[1]),
            to_f32(&img.channels[2]),
        )
    } else {
        // §9.2 grey mapping (Part 9): Annex J is written for exactly
        // three channels and states no reduction rule for a 1-channel
        // Grey frame; the three self-consistent candidates are
        // measured by the round-437 grid.
        let p = to_f32(&img.channels[0]);
        let z = vec![0.0f32; p.len()];
        match posture.grey {
            ModularGreyMapping::C0 => (p, z.clone(), z),
            ModularGreyMapping::YPlane => (z.clone(), p, z),
            ModularGreyMapping::Replicate3 => (p.clone(), p.clone(), p),
        }
    };
    if rf.gab {
        crate::gaborish::apply_xyb_planes_in_place(&mut p0, &mut p1, &mut p2, w, h, rf)?;
    }
    if rf.epf_iters > 0 {
        crate::epf::apply_epf_iterations(&mut p0, &mut p1, &mut p2, w, h, sigma, rf)?;
    }
    let from_f32 = |p: &[f32], ch: &mut Vec<i32>| {
        for (dst, &v) in ch.iter_mut().zip(p.iter()) {
            *dst = (v / inv).round() as i32;
        }
    };
    if n_colour == 3 {
        from_f32(&p0, &mut img.channels[0]);
        from_f32(&p1, &mut img.channels[1]);
        from_f32(&p2, &mut img.channels[2]);
    } else {
        let grey_out = match posture.grey {
            ModularGreyMapping::C0 | ModularGreyMapping::Replicate3 => &p0,
            ModularGreyMapping::YPlane => &p1,
        };
        from_f32(grey_out, &mut img.channels[0]);
    }
    Ok(())
}

thread_local! {
    /// Diagnostic capture of the integrated VarDCT decode's cropped
    /// pre-§L.2.2 XYB planes (`[X, Y, B]`, row-major, logical frame
    /// extent). Populated by `finish_vardct_decode` when
    /// [`set_vardct_xyb_capture_armed`] armed the **current thread**;
    /// caller clears / reads around the decode call. Same per-thread
    /// test-hook pattern as the `modular_fdis` rich-range statics — a
    /// process-global arm flag would race between concurrently running
    /// tests (one test disarming while another thread is mid-decode).
    #[doc(hidden)] // internal: per-thread diagnostic test hook, not stable API
    pub static VARDCT_XYB_CAPTURE: std::cell::RefCell<Option<[Vec<f32>; 3]>> =
        const { std::cell::RefCell::new(None) };
    /// Per-thread arm flag for [`VARDCT_XYB_CAPTURE`]. Off by default
    /// so the capture costs nothing on the normal decode path.
    static VARDCT_XYB_CAPTURE_ARMED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Diagnostic capture of the integrated VarDCT decode's per-group
    /// decoded quantised HF-coefficient stacks — the per-varblock HF
    /// trace #168 records as the clean-room crate's own instrumentation
    /// job. Each entry is `(group_index, per-pass ThreeChannelVarblock
    /// stack)` exactly as fed to the §C.8.3 cross-pass reconstruction.
    /// Populated when [`set_vardct_hf_coeff_capture_armed`] armed the
    /// current thread.
    #[doc(hidden)] // internal: per-thread diagnostic test hook, not stable API
    pub static VARDCT_HF_COEFF_CAPTURE: std::cell::RefCell<
        Option<Vec<(u32, crate::multi_pass_decode::MultiPassThreeChannelOutput)>>,
    > = const { std::cell::RefCell::new(None) };
    /// Per-thread arm flag for [`VARDCT_HF_COEFF_CAPTURE`].
    static VARDCT_HF_COEFF_CAPTURE_ARMED: std::cell::Cell<bool> =
        const { std::cell::Cell::new(false) };
    /// Diagnostic capture of the fully-assembled Modular image at the
    /// moment every per-LfGroup / per-PassGroup sub-bitstream has been
    /// decoded and copied back, IMMEDIATELY BEFORE the frame-level
    /// inverse transforms run (G.4.2 last paragraph). Payload:
    /// `(descs, channels, transforms)` — the transforms carry any
    /// materialised default Squeeze parameter sequence, so a test can
    /// re-run the forward transform against reference pixels and
    /// compare the coded-domain channels sample-by-sample. Populated
    /// when [`set_modular_pre_inverse_capture_armed`] armed the
    /// current thread.
    #[doc(hidden)] // internal: per-thread diagnostic test hook, not stable API
    #[allow(clippy::type_complexity)] // one-off diagnostic payload tuple
    pub static MODULAR_PRE_INVERSE_CAPTURE: std::cell::RefCell<
        Option<(
            Vec<crate::modular_fdis::ChannelDesc>,
            Vec<Vec<i32>>,
            Vec<crate::modular_fdis::TransformInfo>,
        )>,
    > = const { std::cell::RefCell::new(None) };
    /// Companion free-form diagnostics for
    /// [`MODULAR_PRE_INVERSE_CAPTURE`]: WP header + MA-tree summary of
    /// the GlobalModular section (armed by the same flag).
    #[doc(hidden)] // internal: per-thread diagnostic test hook, not stable API
    pub static MODULAR_PRE_INVERSE_CAPTURE_INFO: std::cell::RefCell<Option<String>> =
        const { std::cell::RefCell::new(None) };
    /// Per-thread arm flag for [`MODULAR_PRE_INVERSE_CAPTURE`].
    static MODULAR_PRE_INVERSE_CAPTURE_ARMED: std::cell::Cell<bool> =
        const { std::cell::Cell::new(false) };
}

/// Arm / disarm [`MODULAR_PRE_INVERSE_CAPTURE`] for the CURRENT thread.
#[doc(hidden)] // internal: per-thread diagnostic test hook, not stable API
pub fn set_modular_pre_inverse_capture_armed(on: bool) {
    MODULAR_PRE_INVERSE_CAPTURE_ARMED.with(|c| c.set(on));
}

/// Arm / disarm [`VARDCT_HF_COEFF_CAPTURE`] for the CURRENT thread.
#[doc(hidden)] // internal: per-thread diagnostic test hook, not stable API
pub fn set_vardct_hf_coeff_capture_armed(on: bool) {
    VARDCT_HF_COEFF_CAPTURE_ARMED.with(|c| c.set(on));
}

/// Arm / disarm [`VARDCT_XYB_CAPTURE`] for the CURRENT thread.
#[doc(hidden)] // internal: per-thread diagnostic test hook, not stable API
pub fn set_vardct_xyb_capture_armed(on: bool) {
    VARDCT_XYB_CAPTURE_ARMED.with(|c| c.set(on));
}

/// Inputs the integrated single-pass VarDCT finish step (`finish_vardct_decode`)
/// pulls together once the LfGlobal / LfGroup / HfGlobal sections have
/// been parsed and the LF image dequantised. Grouped into one struct so
/// the finisher's arity stays manageable (Clippy `too_many_arguments`).
struct VarDctFinishInputs<'a> {
    fh: &'a FrameHeader,
    metadata: &'a ImageMetadataFdis,
    /// Dequantised + (optionally) smoothed per-LfGroup LF image (Listing
    /// F.1). Channel order `[X, Y, B]`.
    lf: crate::lf_dequant::LfDequantOutput,
    /// The §C.5.4 per-LfGroup DctSelect + HfMul grid.
    grid: crate::dct_select::DctSelectGrid,
    /// Per-64×64-tile chroma-from-luma factor channels (HfMetadata).
    x_from_y: &'a [i32],
    b_from_y: &'a [i32],
    /// Per-8×8-cell Sharpness channel (HfMetadata) — drives the §J.3.3
    /// VarDCT per-block EPF sigma (Listing J.3) together with HfMul.
    sharpness: &'a [i32],
    /// LfGlobal §I.2.7 colour-correlation base/colour factors.
    cfl: crate::lf_global::LfChannelCorrelation,
    /// LfGlobal §C.4.5 patch dictionary — `Some` when the frame signals
    /// kPatches; drives the §K.2 renderer after the §J filters.
    patches: Option<Vec<crate::patches::Patch>>,
    /// LfGlobal §C.4.6 spline dictionary — `Some` when the frame
    /// signals kSplines; drives the §K.3 renderer after patches.
    splines: Option<Vec<crate::splines::Spline>>,
    /// The §C.2 `Reference[…]` slots in their pre-CT recordings — the
    /// §K.2 patch sample source.
    refs: &'a crate::patches::ReferenceFrames,
    /// Snapshot the post-feature pre-CT planes for §C.2
    /// `save_before_ct` reference recording.
    want_pre_ct: bool,
    /// LfGlobal §C.4.7 noise-synthesis LUT — `Some` when the frame
    /// signals kNoise; drives the §K.4 renderer after the §J filters.
    noise: Option<crate::noise::NoiseParameters>,
    /// LfGlobal §I.2.2 block-context bundle (drives the resolver).
    hf_block_context: crate::lf_global::HfBlockContext,
    /// Quantised LF samples in `[X, Y, B]` channel order (the §C.8.3
    /// `qdc[3]` source — the Listing C.13 `lf_thresholds` ladder reads
    /// the *quantised* LF value at each varblock's top-left 8×8 cell).
    /// Each channel is `lf_quant_width × lf_quant_height` row-major
    /// (the non-subsampled case: same dims as the block grid).
    lf_quant: [Vec<i32>; 3],
    lf_quant_width: u32,
    lf_quant_height: u32,
    /// Logical frame extent the padded block grid is cropped to (§6.2).
    frame_width: u32,
    frame_height: u32,
    /// §C.4.3 Quantizer `global_scale` — scales the §C.6.2 dequant
    /// matrices by `2^16 / global_scale` (round-444 §F.3 erratum).
    global_scale: u32,
}

/// Finish an integrated single-LfGroup VarDCT decode across all of the
/// frame's groups.
///
/// `group_readers` holds one `(GroupRect, BitReader)` pair per group in
/// §C.3.1 raster order, each reader positioned at the start of that
/// group's PassGroup section (the §C.8.3 `hfp` header followed by the
/// ANS state init and the HF-coefficient entropy stream). `hf_section`
/// is the parsed §C.7 HfGlobal section (borrowed mutably so its §C.7.2
/// histograms drive the per-section ANS decode state).
///
/// Per §C.8.1 every PassGroup decodes in group-local coordinates: for
/// each group this function slices the group's sub-grid / LF rect /
/// CfL tiles ([`crate::group_rect`]), reads the group's `hfp` header +
/// ANS state init, runs
/// [`crate::vardct_reconstruct::reconstruct_lf_group_from_histogram`]
/// over the sub-grid with fresh (group-local) NonZeros grids, and
/// pastes the group's XYB residual planes into the frame-level planes
/// at the group's pixel offset. The assembled planes are then cropped
/// to the logical frame extent (§6.2), restoration-filtered (§J), and
/// converted XYB → 8-bit RGB (§L.2.2).
fn finish_vardct_decode<'r>(
    inputs: VarDctFinishInputs<'_>,
    hf_section: &mut crate::hf_global_section::HfGlobalSection,
    group_readers: Vec<(crate::group_rect::GroupRect, Vec<BitReader<'r>>)>,
    pts: Option<i64>,
    after_hf: &mut dyn FnMut(u32, u32, &mut BitReader<'_>) -> Result<()>,
) -> Result<(RawFrame, Option<crate::patches::PreCtFrame>)> {
    use crate::block_context_resolver::BlockContextResolver;
    use crate::hf_dequant::QmScaleFactors;
    use crate::multi_pass_hf_header::PerPassHfHeaders;
    use crate::per_pass_non_zeros::PerPassNonZerosGrids;
    use crate::residual_plane::{ChannelResidualPlanes, ResidualPlane};
    use crate::vardct_reconstruct::{DequantContext, reconstruct_lf_group_cross_pass};

    let VarDctFinishInputs {
        fh,
        metadata,
        lf,
        grid,
        x_from_y,
        b_from_y,
        sharpness,
        cfl,
        patches,
        splines,
        refs,
        want_pre_ct,
        noise,
        hf_block_context,
        lf_quant,
        lf_quant_width,
        lf_quant_height,
        frame_width,
        frame_height,
        global_scale,
    } = inputs;

    let num_hf_presets = hf_section.num_hf_presets();
    let nb_block_ctx = hf_block_context.nb_block_ctx;

    let resolver = BlockContextResolver::new(&hf_block_context);

    // F.3 dequant context: default dequant-matrix set scaled by the
    // Quantizer's 2^16/global_scale (round-444 erratum) + opsin-inverse
    // bias + per-channel 0.8^(qm_scale - 2) factors.
    let set =
        crate::dct_quant_weights::materialise_default_dequant_set_for_quantizer(global_scale)?;
    let qm = QmScaleFactors::for_frame(fh);
    let dq = DequantContext {
        set: &set,
        oim: &metadata.opsin_inverse_matrix,
        qm: &qm,
    };

    // qdc_at: the quantised LF DC triple at each varblock's top-left
    // 8×8 cell (§C.8.3: "qdc[3] are the quantized LF values of (the
    // top-left 8x8 block within) the current varblock"), read from the
    // LfCoefficients' quantised samples in `[X, Y, B]` order. Only the
    // Listing C.13 `lf_thresholds` ladder consumes these; bundles with
    // empty thresholds (the common case) never read them, but the
    // lookup is exact either way — the round-355..388 zero-triple
    // stand-in and its non-empty-`lf_thresholds` reject gate are gone.
    if lf_quant
        .iter()
        .any(|c| c.len() != (lf_quant_width as usize) * (lf_quant_height as usize))
    {
        return Err(Error::InvalidData(format!(
            "jxl VarDCT integrated decode: lf_quant channel sizes {:?} != {}×{}",
            [lf_quant[0].len(), lf_quant[1].len(), lf_quant[2].len()],
            lf_quant_width,
            lf_quant_height
        )));
    }

    // Frame-level XYB residual planes on the padded block grid; each
    // group's reconstruction is pasted in at its pixel offset.
    let mut planes_xyb = ChannelResidualPlanes {
        planes: [
            ResidualPlane::for_grid(&grid)?,
            ResidualPlane::for_grid(&grid)?,
            ResidualPlane::for_grid(&grid)?,
        ],
    };

    let capture = VARDCT_HF_COEFF_CAPTURE_ARMED.with(|c| c.get());
    // One group: its PassGroup sections entropy-decoded and
    // reconstructed to the group's padded XYB planes. Returns them
    // with the decoded coefficient stacks and, per pass, the reader
    // positioned after the HF coefficients.
    type GroupDecode<'r> = (
        ChannelResidualPlanes,
        Vec<BitReader<'r>>,
        crate::multi_pass_decode::MultiPassThreeChannelOutput,
    );
    let decode_group = |hf_section: &mut crate::hf_global_section::HfGlobalSection,
                        rect: &crate::group_rect::GroupRect,
                        per_pass_readers: Vec<BitReader<'r>>|
     -> Result<GroupDecode<'r>> {
        // Group-local views (§C.8.1: all PassGroup coordinates are
        // relative to the group's top-left corner).
        let sub_grid = crate::group_rect::slice_dct_select_rect(&grid, rect)?;
        let sub_lf = crate::group_rect::slice_lf_rect(&lf, rect)?;
        let sub_xfy = crate::group_rect::slice_tiles_rect(
            x_from_y,
            grid.width_blocks,
            grid.height_blocks,
            rect,
        )?;
        let sub_bfy = crate::group_rect::slice_tiles_rect(
            b_from_y,
            grid.width_blocks,
            grid.height_blocks,
            rect,
        )?;

        if per_pass_readers.len() != fh.passes.num_passes as usize {
            return Err(Error::InvalidData(format!(
                "jxl VarDCT integrated decode: group {} has {} PassGroup readers for \
                 {} passes",
                rect.index,
                per_pass_readers.len(),
                fh.passes.num_passes
            )));
        }

        // Group-local qdc lookup: varblock coordinates are
        // group-relative (§C.8.1), so offset by the group rect into
        // the LfGroup-level quantised-LF planes.
        let qdc_at = |_p: u32, vb: &crate::varblock_walk::Varblock| -> Result<[i32; 3]> {
            let bx = rect.bx0 + vb.x;
            let by = rect.by0 + vb.y;
            if bx >= lf_quant_width || by >= lf_quant_height {
                return Err(Error::InvalidData(format!(
                    "jxl VarDCT integrated decode: qdc lookup ({bx}, {by}) outside \
                     quantised-LF plane {lf_quant_width}×{lf_quant_height}"
                )));
            }
            let idx = (by as usize) * (lf_quant_width as usize) + bx as usize;
            Ok([lf_quant[0][idx], lf_quant[1][idx], lf_quant[2][idx]])
        };

        // §C.8.3 per-(pass, group) decode: each PassGroup section is
        // its own entropy stream — read the section's `hfp` header,
        // re-init the ANS state on the section reader (D.3.3), bind
        // pass `p`'s §C.7 orders + histograms
        // (`HfPassData::single_pass_context`), and walk the group's
        // varblocks with a fresh group-local NonZeros grid (§C.8.1:
        // the PredictedNonZeros neighbours reset at the group's
        // top-left). The per-pass coefficient stacks are then folded
        // by the §C.8.3 cross-pass accumulation (Table C.6 shifts:
        // "If this is not the first pass, the decoder adds decoded HF
        // coefficients to previously-decoded ones").
        let mut stacks: crate::multi_pass_decode::MultiPassThreeChannelOutput =
            Vec::with_capacity(per_pass_readers.len());
        let mut readers: Vec<BitReader<'r>> = Vec::with_capacity(per_pass_readers.len());
        for (p, mut gbr) in per_pass_readers.into_iter().enumerate() {
            let headers = PerPassHfHeaders::read(&mut gbr, 1, num_hf_presets, nb_block_ctx)?;
            let pass_data = hf_section.pass_data_mut(p as u32)?;
            // Each PassGroup section is its own entropy stream over
            // the shared §C.7.2 histograms: fresh ANS `u(32)` init per
            // section (D.3.3), fresh state teardown + final-state
            // check after the section's last symbol (round-444 fix —
            // the previous `read_ans_state_init` call was silently
            // idempotent across sections on ANS streams).
            pass_data.histograms.begin_section(&mut gbr)?;
            let mut ctx = pass_data.single_pass_context(&headers)?;
            let mut nz = PerPassNonZerosGrids::new_uniform(
                1,
                3,
                sub_grid.width_blocks,
                sub_grid.height_blocks,
            )?;
            let mut out = ctx.decode_lf_group_multi_pass_three_channels(
                &mut gbr, &sub_grid, &mut nz, &resolver, qdc_at,
            )?;
            debug_assert_eq!(out.len(), 1);
            // D.3.3 section closure: the section's final ANS state
            // must be 0x130000; tears the state down either way so
            // the next section re-inits.
            hf_section
                .pass_data_mut(p as u32)?
                .histograms
                .finish_section()?;
            stacks.push(out.pop().ok_or_else(|| {
                Error::InvalidData(
                    "jxl VarDCT integrated decode: empty per-pass decode output".into(),
                )
            })?);
            // G.4: the group's Modular data (extra channels) follows
            // its HF coefficients on the same bit cursor; the caller
            // reads it from here.
            readers.push(gbr);
        }

        let group_planes = reconstruct_lf_group_cross_pass(
            &fh.passes, &sub_grid, &sub_lf, &dq, &sub_xfy, &sub_bfy, &cfl, &stacks,
        )?;
        // The coefficient stacks are only kept for the diagnostic
        // capture.
        Ok((
            group_planes,
            readers,
            if capture { stacks } else { Vec::new() },
        ))
    };

    // Groups are independent given the frame-level tables. With a
    // worker budget they decode in parallel, each worker on its own
    // copy of the entropy state; the Modular tails, the diagnostics
    // and the assembly stay on this thread, in group order, so the
    // result does not depend on the budget.
    let threads = crate::par::decode_threads();
    // The workers' copies of the entropy state, reused from batch to
    // batch (at most one per worker is ever made).
    let pool: std::sync::Mutex<Vec<crate::hf_global_section::HfGlobalSection>> =
        std::sync::Mutex::new(Vec::new());
    let mut pending = group_readers.into_iter();
    loop {
        let batch: Vec<_> = pending.by_ref().take(threads.max(1) * 2).collect();
        if batch.is_empty() {
            break;
        }
        let decoded: Vec<Result<(crate::group_rect::GroupRect, GroupDecode<'r>, [u64; 2])>> =
            if threads > 1 && batch.len() > 1 {
                let shared: &crate::hf_global_section::HfGlobalSection = hf_section;
                crate::par::par_map(threads, batch, |_, (rect, readers)| {
                    let spare = pool.lock().ok().and_then(|mut p| p.pop());
                    let mut section = spare.unwrap_or_else(|| shared.clone());
                    // The loudness counters are per thread: hand the
                    // worker's share back to the caller.
                    let before = [
                        crate::pass_group_hf::walk_underruns(),
                        crate::hf_coefficient_histograms::section_closure_failures(),
                    ];
                    let out = decode_group(&mut section, &rect, readers);
                    let noted = [
                        crate::pass_group_hf::walk_underruns() - before[0],
                        crate::hf_coefficient_histograms::section_closure_failures() - before[1],
                    ];
                    if let Ok(mut p) = pool.lock() {
                        p.push(section);
                    }
                    out.map(|d| (rect, d, noted))
                })
            } else {
                batch
                    .into_iter()
                    .map(|(rect, readers)| {
                        decode_group(hf_section, &rect, readers).map(|d| (rect, d, [0, 0]))
                    })
                    .collect()
            };
        for item in decoded {
            let (rect, (group_planes, readers, stacks), noted) = item?;
            crate::pass_group_hf::add_walk_underruns(noted[0]);
            crate::hf_coefficient_histograms::add_section_closure_failures(noted[1]);
            for (p, mut gbr) in readers.into_iter().enumerate() {
                after_hf(rect.index, p as u32, &mut gbr)?;
            }
            // Diagnostic capture: when armed, snapshot this group's
            // decoded quantised HF-coefficient stacks (the crate-side
            // per-varblock HF trace of #168).
            if capture {
                VARDCT_HF_COEFF_CAPTURE.with(|s| {
                    s.borrow_mut()
                        .get_or_insert_with(Vec::new)
                        .push((rect.index, stacks));
                });
            }
            // Paste the group's padded planes into the frame-level
            // planes at the group's pixel offset.
            let px0 = (rect.bx0 as usize) * 8;
            let py0 = (rect.by0 as usize) * 8;
            for (src, dst) in group_planes.planes.iter().zip(planes_xyb.planes.iter_mut()) {
                for sy in 0..src.height {
                    let src_row = sy * src.width;
                    let dst_row = (py0 + sy) * dst.width + px0;
                    dst.samples[dst_row..dst_row + src.width]
                        .copy_from_slice(&src.samples[src_row..src_row + src.width]);
                }
            }
        }
    }

    // §6.2 crop the padded block-grid reconstruction to the logical
    // frame extent.
    let mut cropped = planes_xyb.crop_to(frame_width as usize, frame_height as usize)?;

    // §J restoration filters, in spec order (§J.1): the Gabor-like
    // transform (§J.2) first, then the edge-preserving filter (§J.3)
    // with the §J.3.3 VarDCT per-block sigma (Listing J.3, from the
    // §C.5.4 HfMul + Sharpness fields via `derive_vardct_sigma_grid`).
    // Both are gated on the frame's RestorationFilter flags and operate
    // on the XYB planes before the §L.2.2 colour transform, matching
    // the §5.2 decode order (IT → RF → features → CT).
    {
        let w = frame_width as usize;
        let h = frame_height as usize;
        let rf = &fh.restoration_filter;
        if rf.gab || rf.epf_iters > 0 {
            let sigma_grid = if rf.epf_iters > 0 {
                Some(crate::epf::derive_vardct_sigma_grid(
                    &grid,
                    sharpness,
                    rf,
                    global_scale,
                )?)
            } else {
                None
            };
            let [x_plane, y_plane, b_plane] = &mut cropped.planes;
            if rf.gab {
                crate::gaborish::apply_xyb_planes_in_place(
                    &mut x_plane.samples,
                    &mut y_plane.samples,
                    &mut b_plane.samples,
                    w,
                    h,
                    rf,
                )?;
            }
            if let Some(sigma_grid) = sigma_grid {
                crate::epf::apply_epf_iterations_per_block_sigma(
                    &mut x_plane.samples,
                    &mut y_plane.samples,
                    &mut b_plane.samples,
                    w,
                    h,
                    &sigma_grid,
                    rf,
                )?;
            }
        }
    }

    // Image features (Annex K), rendered after the restoration filters
    // and before the §L.2.2 colour transform, per the §5.2 decode order
    // (IT → RF → features → CT) — in the K.1 draw order: patches (§K.2)
    // first, splines (§K.3) after patches, noise (§K.4) last.
    if (fh.flags & crate::frame_header::flags::PATCHES) != 0 {
        let patches = patches.ok_or_else(|| {
            Error::InvalidData(
                "jxl VarDCT decoder: kPatches flag set but LfGlobal carried no patch \
                 dictionary"
                    .into(),
            )
        })?;
        let w = frame_width as usize;
        let h = frame_height as usize;
        let [x_plane, y_plane, b_plane] = &mut cropped.planes;
        let mut color: [&mut [f32]; 3] = [
            &mut x_plane.samples,
            &mut y_plane.samples,
            &mut b_plane.samples,
        ];
        crate::patches::render_patches(&patches, refs, &mut color, w, h)?;
    }
    if (fh.flags & crate::frame_header::flags::SPLINES) != 0 {
        let splines = splines.ok_or_else(|| {
            Error::InvalidData(
                "jxl VarDCT decoder: kSplines flag set but LfGlobal carried no spline \
                 dictionary"
                    .into(),
            )
        })?;
        let w = frame_width as usize;
        let h = frame_height as usize;
        let [x_plane, y_plane, b_plane] = &mut cropped.planes;
        crate::splines::render_splines(
            &splines,
            &mut x_plane.samples,
            &mut y_plane.samples,
            &mut b_plane.samples,
            w,
            h,
        )?;
    }
    if (fh.flags & crate::frame_header::flags::NOISE) != 0 {
        let params = noise.ok_or_else(|| {
            Error::InvalidData(
                "jxl VarDCT decoder: kNoise flag set but LfGlobal carried no                  NoiseParameters"
                    .into(),
            )
        })?;
        let w = frame_width as usize;
        let h = frame_height as usize;
        let noise_planes = crate::noise::generate_noise_planes(w, h, fh.group_dim() as usize)?;
        let [x_plane, y_plane, b_plane] = &mut cropped.planes;
        crate::noise::apply_noise(
            &mut x_plane.samples,
            &mut y_plane.samples,
            &mut b_plane.samples,
            &noise_planes,
            &params,
            cfl.base_correlation_x,
            cfl.base_correlation_b,
        );
    }

    // Diagnostic capture: when armed, snapshot the cropped pre-§L.2.2
    // XYB planes for the current thread (same pattern as the modular
    // trace hooks in `modular_fdis`). Used by measurement tests that
    // compare the internal XYB domain against a reference decode without
    // the 8-bit RGB round-trip.
    if VARDCT_XYB_CAPTURE_ARMED.with(|c| c.get()) {
        VARDCT_XYB_CAPTURE.with(|s| {
            *s.borrow_mut() = Some([
                cropped.planes[0].samples.clone(),
                cropped.planes[1].samples.clone(),
                cropped.planes[2].samples.clone(),
            ]);
        });
    }

    // §C.2 `save_before_ct` reference recording: snapshot the pre-CT
    // planes after every drawn feature (the recording captures the
    // fully decoded frame, one step short of the colour transform).
    let pre_ct = if want_pre_ct {
        Some(crate::patches::PreCtFrame {
            width: frame_width as usize,
            height: frame_height as usize,
            planes: vec![
                cropped.planes[0].samples.clone(),
                cropped.planes[1].samples.clone(),
                cropped.planes[2].samples.clone(),
            ],
        })
    } else {
        None
    };

    // §L.2.2 inverse XYB → linear RGB → signalled transfer encoding
    // (Table A.10, round 389) → the image's sample storage. The
    // reconstructed XYB samples come straight out of the IDCT (no
    // §L.2.2 kModular rescale preamble — that is the modular path's
    // step).
    let planes = xyb_planes_to_output(
        [
            &cropped.planes[0].samples,
            &cropped.planes[1].samples,
            &cropped.planes[2].samples,
        ],
        frame_width as usize,
        frame_height as usize,
        metadata,
    )?;
    Ok((RawFrame { pts, planes }, pre_ct))
}

/// The sample storage of an image's decoded planes: the declared
/// integer depth (1–16 bits), or binary32 for floating-point samples.
/// For an `xyb_encoded` image the depth is only a suggested
/// representation (D.3.5), so an integer depth beyond 16 bits is
/// presented at 16.
pub(crate) fn sample_store(metadata: &ImageMetadataFdis) -> Result<SampleStore> {
    let depth = &metadata.bit_depth;
    if !depth.float_sample && depth.bits_per_sample > 16 && metadata.xyb_encoded {
        return Ok(SampleStore::Int { bits: 16 });
    }
    SampleStore::of(depth)
}

/// §L.2.2 inverse XYB → linear RGB → the signalled transfer encoding
/// (Table A.10) → three planes (R, G, B) in the image's sample
/// storage. Sample-wise, so the rows convert in bands on the decode
/// worker budget.
fn xyb_planes_to_output(
    xyb: [&[f32]; 3],
    w: usize,
    h: usize,
    metadata: &ImageMetadataFdis,
) -> Result<Vec<Plane>> {
    let store = sample_store(metadata)?;
    let bytes = store.bytes();
    let oim = &metadata.opsin_inverse_matrix;
    let tone = &metadata.tone_mapping;
    let enc = crate::xyb::TransferEncoder::for_transfer(&metadata.colour_encoding.tf)?;
    let float = store.is_float();
    let [x_plane, y_plane, b_plane] = xyb;
    let mut r_bytes = store.zeroed(w * h);
    let mut g_bytes = store.zeroed(w * h);
    let mut b_bytes = store.zeroed(w * h);
    {
        let band = (w * 64).max(1);
        let bands: Vec<(usize, [&mut [u8]; 3])> = r_bytes
            .chunks_mut(band * bytes)
            .zip(g_bytes.chunks_mut(band * bytes))
            .zip(b_bytes.chunks_mut(band * bytes))
            .enumerate()
            .map(|(k, ((r, g), b))| (k * band, [r, g, b]))
            .collect();
        crate::par::par_map(
            crate::par::decode_threads(),
            bands,
            |_, (start, [r, g, b])| {
                for k in 0..r.len() / bytes {
                    let i = start + k;
                    let (lr, lg, lb) = crate::xyb::inverse_xyb_to_rgb(
                        x_plane[i], y_plane[i], b_plane[i], oim, tone,
                    );
                    if float {
                        // Floats keep what lies outside the nominal
                        // range.
                        store.put(r, k, enc.encode_extended(lr));
                        store.put(g, k, enc.encode_extended(lg));
                        store.put(b, k, enc.encode_extended(lb));
                    } else {
                        store.put(r, k, enc.encode(lr));
                        store.put(g, k, enc.encode(lg));
                        store.put(b, k, enc.encode(lb));
                    }
                }
            },
        );
    }
    Ok(vec![
        Plane {
            stride: w * bytes,
            data: r_bytes,
        },
        Plane {
            stride: w * bytes,
            data: g_bytes,
        },
        Plane {
            stride: w * bytes,
            data: b_bytes,
        },
    ])
}

/// Extra channel `index` of a frame whose colour went through a
/// colour transform, as a plane in the storage of the colour planes:
/// an integer channel rescaled from its own depth (exactly when the
/// depths match), a floating-point one read by its bit pattern.
fn extra_channel_plane(
    ch: &[i32],
    index: usize,
    metadata: &ImageMetadataFdis,
    store: SampleStore,
    w: usize,
    h: usize,
) -> Result<Plane> {
    if ch.len() != w * h {
        return Err(Error::InvalidData(format!(
            "jxl decoder: extra channel {index} has {} samples, {} expected",
            ch.len(),
            w * h
        )));
    }
    let depth = metadata
        .extra_channel_info
        .get(index)
        .map(|ec| ec.bit_depth)
        .unwrap_or(metadata.bit_depth);
    let mut data = store.zeroed(w * h);
    if depth.float_sample {
        for (k, &v) in ch.iter().enumerate() {
            let f = crate::sample_store::float_from_bits(v, depth.bits_per_sample, depth.exp_bits);
            store.put(&mut data, k, f);
        }
    } else {
        let max = (1i64 << depth.bits_per_sample.clamp(1, 31)) - 1;
        let same = store
            == SampleStore::Int {
                bits: depth.bits_per_sample,
            };
        for (k, &v) in ch.iter().enumerate() {
            let v = i64::from(v).clamp(0, max);
            if same {
                // Exact: no trip through a float.
                if store.bytes() == 1 {
                    data[k] = v as u8;
                } else {
                    data[2 * k..2 * k + 2].copy_from_slice(&(v as u16).to_le_bytes());
                }
            } else {
                store.put(&mut data, k, (v as f64 / max as f64) as f32);
            }
        }
    }
    Ok(Plane {
        stride: w * store.bytes(),
        data,
    })
}

/// Re-store 8-bit planes in the image's sample storage (a JPEG
/// transcode frame decodes to the JPEG's 8-bit samples whatever depth
/// the image declares).
fn planes_from_8bit(frame: RawFrame, store: SampleStore) -> RawFrame {
    if store == (SampleStore::Int { bits: 8 }) {
        return frame;
    }
    let bytes = store.bytes();
    RawFrame {
        pts: frame.pts,
        planes: frame
            .planes
            .into_iter()
            .map(|p| {
                let mut data = store.zeroed(p.data.len());
                for (i, &v) in p.data.iter().enumerate() {
                    store.put(&mut data, i, f32::from(v) / 255.0);
                }
                Plane {
                    stride: p.stride * bytes,
                    data,
                }
            })
            .collect(),
    }
}

/// Integrated single-LfGroup VarDCT decode. Reads LfGlobal + LfGroup +
/// HfGlobal off the TOC, computes the per-channel LF multipliers
/// (Listing C.1 / F.1), runs Listing F.1 dequant + F.2 adaptive
/// smoothing on the LfCoefficients, then — for a single-pass frame whose
/// HfBlockContext carries empty `lf_thresholds` — feeds the dequantised
/// LF image into the integrated HF-entropy decode + F.3 dequant + §I.2.4
/// LLF merge + §I.2.3.2 IDCT + Annex G CfL finish step
/// (`finish_vardct_decode`), crops to the logical frame extent (§6.2),
/// and converts XYB → 8-bit RGB (§L.2.2). Sub-cases outside that
/// envelope (multi-pass, non-empty `lf_thresholds`, …) surface a precise
/// `Error::Unsupported`.
///
/// **Pixel-validation status.** The whole chain executes on a real
/// codestream, but the per-block HF coefficient scaling is not yet
/// validated bit-exact against a reference decode. The public
/// `decode` path therefore withheld the reconstructed pixels (lifted in
/// round 389); this function is exposed so the
/// crate's integration tests can drive the pipeline end-to-end and pin
/// its structural invariants (plane count, dimensions, that every stage
/// runs without aborting). Restoration filters (Gaborish §J.2, EPF
/// §J.3) are likewise not applied here yet.
#[doc(hidden)] // internal: mid-pipeline driver exposed for integration tests; use decode
pub fn decode_vardct_frame(
    fh: &FrameHeader,
    metadata: &ImageMetadataFdis,
    toc: &Toc,
    br: &mut BitReader<'_>,
    scaffold: crate::vardct::VarDctScaffold,
    pts: Option<i64>,
) -> Result<RawFrame> {
    decode_vardct_frame_with_refs(
        fh,
        metadata,
        toc,
        br,
        scaffold,
        pts,
        &crate::patches::ReferenceFrames::default(),
        false,
    )
    .map(|(frame, _)| frame)
}

/// [`decode_vardct_frame`] with the §C.2 reference-frame state the §K.2
/// patch renderer consumes, plus the `save_before_ct` pre-CT snapshot
/// request. The multi-frame walk drives this form.
#[doc(hidden)] // internal: mid-pipeline driver exposed for integration tests; use decode
#[allow(clippy::too_many_arguments)]
pub fn decode_vardct_frame_with_refs(
    fh: &FrameHeader,
    metadata: &ImageMetadataFdis,
    toc: &Toc,
    br: &mut BitReader<'_>,
    scaffold: crate::vardct::VarDctScaffold,
    pts: Option<i64>,
    refs: &crate::patches::ReferenceFrames,
    want_pre_ct: bool,
) -> Result<(RawFrame, Option<crate::patches::PreCtFrame>)> {
    let num_groups = fh.num_groups();
    let num_lf_groups = fh.num_lf_groups();

    let frame_data_start = br.bytes_consumed();
    let codestream_data = br.data();
    if frame_data_start > codestream_data.len() {
        return Err(Error::InvalidData(
            "JXL VarDCT round 13: frame data start past codestream end".into(),
        ));
    }
    let frame_bytes = &codestream_data[frame_data_start..];
    let total_frame_len: u64 = toc.entries.iter().map(|&e| e as u64).sum();
    if total_frame_len > frame_bytes.len() as u64 {
        return Err(Error::InvalidData(format!(
            "JXL VarDCT round 13: TOC declares {total_frame_len} frame bytes but only {} \
             remaining",
            frame_bytes.len()
        )));
    }
    // §C.3.3 byte offsets: `toc.group_offsets[i]` is the on-wire byte
    // offset of canonical section `i` — the permutation (large-image
    // progressive group ordering) is already folded in by `Toc::read`,
    // so a permuted TOC's offsets are NOT a running sum of `entries`.
    let section_byte_range = |idx: usize| -> Result<&[u8]> {
        if idx >= toc.entries.len() {
            return Err(Error::InvalidData(format!(
                "JXL VarDCT round 13: TOC slot {idx} out of range (entries={})",
                toc.entries.len()
            )));
        }
        let start = toc.group_offsets[idx] as usize;
        let len = toc.entries[idx] as usize;
        let end = start + len;
        if end > frame_bytes.len() {
            return Err(Error::InvalidData(format!(
                "JXL VarDCT round 13: section {idx} byte range [{start}..{end}) exceeds frame bytes ({})",
                frame_bytes.len()
            )));
        }
        Ok(&frame_bytes[start..end])
    };

    // Slot indexing per F.3.1 (round-9 fix: HfGlobal slot is unconditional):
    //   slot 0 — LfGlobal
    //   slots 1..1+num_lf_groups — LfGroup[*]
    //   slot 1+num_lf_groups — HfGlobal (contains HfPass for kVarDCT)
    let lf_global_slot = 0usize;
    let lf_group_slot = |lf_group_idx: u64| -> usize { 1 + lf_group_idx as usize };
    let hf_global_slot = 1 + num_lf_groups as usize;

    // Round 15: F.3.1 says when `num_groups == 1 && num_passes == 1`
    // the TOC has a SINGLE entry containing all section bytes
    // concatenated WITHOUT byte alignment between sections. Each section
    // continues from the previous section's bit cursor.  When the TOC
    // has multiple entries, each section is sliced into its own byte
    // range and read against a fresh BitReader.
    let single_toc = toc.entries.len() == 1
        && num_groups == 1
        && fh.passes.num_passes == 1
        && num_lf_groups == 1;

    // The PassGroup slots (each: §C.8.3 `hfp` header + ANS state init +
    // HF-coefficient entropy stream) are decoded by the integrated
    // finish step below. Per §C.3.1 they occupy slots
    // `2 + num_lf_groups + p·num_groups + g` (pass-major, groups in
    // raster order within each pass). In the single-TOC layout the sole
    // PassGroup continues on the *same* bit cursor immediately after
    // HfGlobal (no byte alignment); in the multi-TOC layout each is its
    // own byte-aligned section.
    let pass_group_slot = |p: u32, g: u64| -> usize {
        2 + num_lf_groups as usize + (p as u64 * num_groups + g) as usize
    };

    // The per-group bit readers positioned at each PassGroup start.
    // Single-TOC: one reader sharing the whole frame buffer, advanced
    // past HfGlobal. Multi-TOC: fresh section readers per PassGroup slot.
    let (mut lf_global, lf_groups, mut hf_global_section, pass_group_readers) = if single_toc {
        // Single-TOC-entry path: chain section reads on the same bit
        // reader, no byte-aligned slicing between sections.
        let lf_global_bytes = section_byte_range(lf_global_slot)?;
        let mut shared_br = BitReader::new_section(lf_global_bytes);
        let lf_global = LfGlobal::read(&mut shared_br, fh, metadata)?;
        let _quantizer = lf_global
            .quantizer
            .ok_or_else(|| Error::InvalidData("JXL VarDCT round 13: Quantizer missing".into()))?;
        let _ = lf_global.hf_block_context.as_ref().ok_or_else(|| {
            Error::InvalidData("JXL VarDCT round 13: HfBlockContext missing".into())
        })?;
        let _ = lf_global.lf_channel_correlation.ok_or_else(|| {
            Error::InvalidData("JXL VarDCT round 13: LfChannelCorrelation missing".into())
        })?;

        let lf_group = crate::lf_group::LfGroup::read(&mut shared_br, fh, &lf_global, metadata, 0)?;

        // §C.7: the HfGlobal TOC slot is three contiguous pieces on the
        // same bit cursor — HfGlobal (§I.2.4 + §I.2.6) → HfPass sequence
        // (§C.7.1) → HF-coefficient histograms (§C.7.2) + ANS-state init.
        // `nb_block_ctx` is the LfGlobal HfBlockContext invariant (§I.2.2).
        let nb_block_ctx = lf_global
            .hf_block_context
            .as_ref()
            .expect("HfBlockContext presence checked above")
            .nb_block_ctx;
        let raw_ctx = crate::hf_global::RawDequantContext {
            num_lf_groups,
            global_tree: lf_global.global_modular.global_tree.as_ref(),
        };
        let hf_global_section = crate::hf_global_section::HfGlobalSection::read_with_raw(
            &mut shared_br,
            num_groups,
            nb_block_ctx,
            fh.passes.num_passes,
            Some(&raw_ctx),
        )?;
        // PassGroup continues on the same cursor (no byte alignment).
        (
            lf_global,
            vec![lf_group],
            hf_global_section,
            vec![vec![shared_br]],
        )
    } else {
        // Multi-TOC-entry path: slice each section into its own byte
        // range and read against a fresh BitReader.
        let lf_global_bytes = section_byte_range(lf_global_slot)?;
        let mut lf_br = BitReader::new_section(lf_global_bytes);
        let lf_global = LfGlobal::read(&mut lf_br, fh, metadata)?;
        let _quantizer = lf_global
            .quantizer
            .ok_or_else(|| Error::InvalidData("JXL VarDCT round 13: Quantizer missing".into()))?;
        let _ = lf_global.hf_block_context.as_ref().ok_or_else(|| {
            Error::InvalidData("JXL VarDCT round 13: HfBlockContext missing".into())
        })?;
        let _ = lf_global.lf_channel_correlation.ok_or_else(|| {
            Error::InvalidData("JXL VarDCT round 13: LfChannelCorrelation missing".into())
        })?;

        // §C.5: one LfGroup section per LF (DC) group, raster order.
        let mut lf_groups = Vec::with_capacity(num_lf_groups as usize);
        for lg in 0..num_lf_groups {
            let lf_group_bytes = section_byte_range(lf_group_slot(lg))?;
            let mut lg_br = BitReader::new_section(lf_group_bytes);
            lf_groups.push(crate::lf_group::LfGroup::read(
                &mut lg_br, fh, &lf_global, metadata, lg as u32,
            )?);
        }

        // §C.7 full HfGlobal section (see single-TOC branch comment).
        let nb_block_ctx = lf_global
            .hf_block_context
            .as_ref()
            .expect("HfBlockContext presence checked above")
            .nb_block_ctx;
        let hf_global_bytes = section_byte_range(hf_global_slot)?;
        let mut hg_br = BitReader::new_section(hf_global_bytes);
        let raw_ctx = crate::hf_global::RawDequantContext {
            num_lf_groups,
            global_tree: lf_global.global_modular.global_tree.as_ref(),
        };
        let hf_global_section = crate::hf_global_section::HfGlobalSection::read_with_raw(
            &mut hg_br,
            num_groups,
            nb_block_ctx,
            fh.passes.num_passes,
            Some(&raw_ctx),
        )?;
        // Each PassGroup is its own byte-aligned section slot, laid out
        // pass-major on the wire (§C.3.1); collect them per GROUP (one
        // Vec of per-pass readers per group) for the per-group decode
        // loop.
        let mut readers = Vec::with_capacity(num_groups as usize);
        for g in 0..num_groups {
            let mut per_pass = Vec::with_capacity(fh.passes.num_passes as usize);
            for p in 0..fh.passes.num_passes {
                let pg_bytes = section_byte_range(pass_group_slot(p, g))?;
                per_pass.push(BitReader::new_section(pg_bytes));
            }
            readers.push(per_pass);
        }
        (lf_global, lf_groups, hf_global_section, readers)
    };

    // Re-extract Quantizer for the dequant path below (it was already
    // checked for presence above in both branches).
    let quantizer = lf_global
        .quantizer
        .ok_or_else(|| Error::InvalidData("JXL VarDCT round 13: Quantizer missing".into()))?;
    // §C.5 frame-level assembly: LfGroups tile the frame in raster
    // order at `group_dim × 8` pixels. Every per-LfGroup structure
    // (quantised LF, dequantised LF, DctSelect/HfMul grid, CfL tile
    // factors, Sharpness) is pasted at its LfGroup's offset so the
    // finish step below operates on ONE frame-level view regardless of
    // the LF-group count — and the §F.2 adaptive smoothing runs on
    // "each LF sample of the image" (frame-level, per the F.2 prose),
    // not per LfGroup.
    let fbw = fh.width.div_ceil(8) as usize; // blocks == LF samples
    let fbh = fh.height.div_ceil(8) as usize;
    let ftw = fh.width.div_ceil(64) as usize; // 64×64 CfL tiles
    let fth = fh.height.div_ceil(64) as usize;

    let multipliers = crate::lf_dequant::LfMultipliers::compute(&lf_global.lf_dequant, &quantizer);

    let mut lf_quant: [Vec<i32>; 3] = [
        vec![0i32; fbw * fbh],
        vec![0i32; fbw * fbh],
        vec![0i32; fbw * fbh],
    ];
    let mut lf_samples: [Vec<f32>; 3] = [
        vec![0f32; fbw * fbh],
        vec![0f32; fbw * fbh],
        vec![0f32; fbw * fbh],
    ];
    let mut cells = vec![crate::dct_select::DctSelectCell::Empty; fbw * fbh];
    let mut hf_mul_grid = vec![0i32; fbw * fbh];
    let mut x_from_y = vec![0i32; ftw * fth];
    let mut b_from_y = vec![0i32; ftw * fth];
    let mut sharpness = vec![0i32; fbw * fbh];

    for lf_group in &lf_groups {
        let lg_idx = lf_group.mlf_group.lf_group_index;
        let (px0, py0, lf_w, lf_h) = crate::lf_group::ModularLfGroup::rect_for_index(fh, lg_idx)?;
        let bx0 = (px0 / 8) as usize;
        let by0 = (py0 / 8) as usize;
        let tx0 = (px0 / 64) as usize;
        let ty0 = (py0 / 64) as usize;
        let gbw = lf_w.div_ceil(8) as usize;
        let gbh = lf_h.div_ceil(8) as usize;
        let gtw = lf_w.div_ceil(64) as usize;
        let gth = lf_h.div_ceil(64) as usize;

        let lf_coeff = lf_group.lf_coeff.as_ref().ok_or_else(|| {
            Error::InvalidData(
                "JXL VarDCT round 13: LfCoefficients missing on VarDCT LfGroup".into(),
            )
        })?;
        let hf_meta = lf_group.hf_meta.as_ref().ok_or_else(|| {
            Error::InvalidData("JXL VarDCT round 13: HfMetadata missing on VarDCT LfGroup".into())
        })?;
        if lf_coeff.lf_quant.len() != 3 {
            return Err(Error::InvalidData(format!(
                "JXL VarDCT round 13: LfCoefficients has {} channels, expected 3",
                lf_coeff.lf_quant.len()
            )));
        }
        // The frame-level canvases assume unsubsampled LF channels
        // (jpeg_upsampling == 0 — the only case §F.2 smoothing runs on
        // anyway); a subsampled channel would need per-channel canvas
        // geometry.
        if lf_coeff.lf_quant_widths != [gbw as u32; 3]
            || lf_coeff.lf_quant_heights != [gbh as u32; 3]
        {
            return Err(Error::Unsupported(format!(
                "jxl VarDCT decoder: subsampled LF channels ({:?}×{:?} vs {gbw}×{gbh}) in \
                 frame-level LF assembly",
                lf_coeff.lf_quant_widths, lf_coeff.lf_quant_heights
            )));
        }

        // Channel-order reindex: the LfCoefficients modular
        // sub-bitstream stores the three LF channels in JXL's native
        // XYB **modular** order `(Y, X, B)` — the same "first three
        // channels are Y', X', B'" convention §L.2.2 documents for the
        // kModular path. `dequant_lf` / `LfDequantOutput`, by contrast,
        // are contractually `[X, Y, B]` (Listing F.1 applies `m_x_dc`
        // to channel 0, `m_y_dc` to channel 1). So map modular index
        // 1 → X-slot 0 and modular index 0 → Y-slot 1; B is unchanged.
        let g_quant: [Vec<i32>; 3] = [
            lf_coeff.lf_quant[1].clone(),
            lf_coeff.lf_quant[0].clone(),
            lf_coeff.lf_quant[2].clone(),
        ];
        // F.1 LF dequantisation (Listing F.1) with this LfGroup's own
        // `extra_precision` (C.5.2 — per-LfGroup on the wire).
        let g_dequant = crate::lf_dequant::dequant_lf(
            &g_quant,
            [gbw as u32; 3],
            [gbh as u32; 3],
            lf_coeff.extra_precision,
            &multipliers,
        );

        // DctSelect / HfMul from BlockInfo per FDIS C.5.4 prose — the
        // placement grid covers the LfGroup's pixel rectangle.
        let g_grid = crate::dct_select::derive_dct_select(hf_meta, lf_w, lf_h)?;

        if hf_meta.sharpness.len() != gbw * gbh {
            return Err(Error::InvalidData(format!(
                "JXL VarDCT: Sharpness plane size {} != {gbw}×{gbh}",
                hf_meta.sharpness.len()
            )));
        }

        // Paste the per-LfGroup planes at the LfGroup offset.
        for gy in 0..gbh {
            let src = gy * gbw;
            let dst = (by0 + gy) * fbw + bx0;
            for c in 0..3 {
                lf_quant[c][dst..dst + gbw].copy_from_slice(&g_quant[c][src..src + gbw]);
                lf_samples[c][dst..dst + gbw]
                    .copy_from_slice(&g_dequant.samples[c][src..src + gbw]);
            }
            cells[dst..dst + gbw].copy_from_slice(&g_grid.cells[src..src + gbw]);
            hf_mul_grid[dst..dst + gbw].copy_from_slice(&g_grid.hf_mul[src..src + gbw]);
            sharpness[dst..dst + gbw].copy_from_slice(&hf_meta.sharpness[src..src + gbw]);
        }
        if hf_meta.x_from_y.len() != gtw * gth || hf_meta.b_from_y.len() != gtw * gth {
            return Err(Error::InvalidData(format!(
                "JXL VarDCT: CfL tile plane sizes (XFromY={}, BFromY={}) != {gtw}×{gth}",
                hf_meta.x_from_y.len(),
                hf_meta.b_from_y.len()
            )));
        }
        for gy in 0..gth {
            let src = gy * gtw;
            let dst = (ty0 + gy) * ftw + tx0;
            x_from_y[dst..dst + gtw].copy_from_slice(&hf_meta.x_from_y[src..src + gtw]);
            b_from_y[dst..dst + gtw].copy_from_slice(&hf_meta.b_from_y[src..src + gtw]);
        }
    }

    let mut dequant = crate::lf_dequant::LfDequantOutput {
        samples: lf_samples,
        widths: [fbw as u32; 3],
        heights: [fbh as u32; 3],
    };
    let dct_grid = crate::dct_select::DctSelectGrid {
        cells,
        hf_mul: hf_mul_grid,
        width_blocks: fbw as u32,
        height_blocks: fbh as u32,
    };

    // I.5.2 adaptive LF smoothing (gated by kSkipAdaptiveLFSmoothing
    // flag + no channel subsampled) — on the assembled frame-level LF
    // image, after the LF chroma-from-luma step as the 2024 text has
    // it.
    if crate::lf_dequant::should_apply_adaptive_lf_smoothing(fh) {
        match lf_global.lf_channel_correlation.as_ref() {
            Some(cfl) => crate::lf_dequant::apply_adaptive_lf_smoothing_after_cfl(
                &mut dequant,
                &multipliers,
                cfl,
            )?,
            None => crate::lf_dequant::apply_adaptive_lf_smoothing(&mut dequant, &multipliers),
        }
    }

    // Integrated finish: per-(pass, group) §C.8.3 HF decode + F.3
    // dequant + LLF merge + IDCT + CfL → XYB residual planes → §6.2
    // crop + §J filters + §L.2.2 XYB→RGB. The `qdc_at` lookup feeding
    // the Listing C.13 `lf_thresholds` ladder reads the real quantised
    // LF samples (`lf_quant`, swapped to `[X, Y, B]` above), so
    // non-empty-`lf_thresholds` block-context bundles resolve exactly.
    let hbc = lf_global
        .hf_block_context
        .clone()
        .ok_or_else(|| Error::InvalidData("JXL VarDCT round 13: HfBlockContext missing".into()))?;
    let cfl = lf_global.lf_channel_correlation.ok_or_else(|| {
        Error::InvalidData("JXL VarDCT round 13: LfChannelCorrelation missing".into())
    })?;
    // Pair each PassGroup reader with its §C.3.1 raster-order group
    // rectangle (in FRAME block coordinates — the group grid tiles the
    // frame, not the LfGroup).
    let group_rects =
        crate::group_rect::group_rects_in_blocks(fh.width, fh.height, fh.group_dim())?;
    if group_rects.len() != pass_group_readers.len() {
        return Err(Error::InvalidData(format!(
            "jxl VarDCT integrated decode: {} group rects vs {} PassGroup sections",
            group_rects.len(),
            pass_group_readers.len()
        )));
    }
    let group_readers: Vec<(crate::group_rect::GroupRect, Vec<BitReader<'_>>)> =
        group_rects.into_iter().zip(pass_group_readers).collect();

    let finish_inputs = VarDctFinishInputs {
        fh,
        metadata,
        lf: dequant,
        grid: dct_grid,
        x_from_y: &x_from_y,
        b_from_y: &b_from_y,
        sharpness: &sharpness,
        cfl,
        patches: lf_global.patches.take(),
        splines: lf_global.splines.take(),
        refs,
        want_pre_ct,
        noise: lf_global.noise,
        hf_block_context: hbc,
        lf_quant_width: fbw as u32,
        lf_quant_height: fbh as u32,
        lf_quant,
        frame_width: scaffold.width,
        frame_height: scaffold.height,
        global_scale: quantizer.global_scale,
    };
    // Extra channels: whatever GlobalModular did not carry is in the
    // PassGroup sections, right after each group's HF coefficients.
    let has_extra = metadata.num_extra_channels > 0;
    let extra_in_groups = has_extra && !lf_global.global_modular.fully_decoded;
    let (mut frame, pre_ct) = {
        let lf_global_ref = &mut lf_global;
        let mut after_hf = |group: u32, pass: u32, gbr: &mut BitReader<'_>| -> Result<()> {
            if extra_in_groups {
                crate::pass_group::decode_modular_group_into(gbr, fh, lf_global_ref, pass, group)?;
            }
            Ok(())
        };
        finish_vardct_decode(
            finish_inputs,
            &mut hf_global_section,
            group_readers,
            pts,
            &mut after_hf,
        )?
    };
    if has_extra {
        if extra_in_groups {
            let transforms = lf_global.global_modular.transforms.clone();
            let bit_depth = metadata.bit_depth.bits_per_sample.max(1);
            crate::global_modular::apply_inverse_transforms(
                &mut lf_global.global_modular.image,
                &transforms,
                bit_depth,
            )?;
        }
        let img = &lf_global.global_modular.image;
        let (w, h) = (scaffold.width as usize, scaffold.height as usize);
        let n_extra = metadata.num_extra_channels as usize;
        let store = sample_store(metadata)?;
        if img.channels.len() != n_extra {
            return Err(Error::InvalidData(format!(
                "jxl VarDCT decoder: {} Modular channels for {n_extra} extra channels",
                img.channels.len()
            )));
        }
        for (i, ch) in img.channels.iter().enumerate() {
            if ch.len() != w * h {
                return Err(Error::InvalidData(format!(
                    "jxl VarDCT decoder: extra channel {i} has {} samples, {} expected",
                    ch.len(),
                    w * h
                )));
            }
            frame
                .planes
                .push(extra_channel_plane(ch, i, metadata, store, w, h)?);
        }
    }
    Ok((frame, pre_ct))
}

/// FDIS-side `Headers` returned by [`probe_fdis`]. Mirrors the
/// committee-draft [`Headers`] but uses the FDIS bundle types.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct HeadersFdis {
    pub signature: container::Signature,
    pub size: SizeHeaderFdis,
    pub metadata: ImageMetadataFdis,
}

/// FDIS-side probe: parse SizeHeader + full A.6 ImageMetadata. Falls
/// back to the committee-draft probe if the FDIS path errors (so that
/// container detection still works on edge cases the committee-draft
/// path tolerates).
pub fn probe_fdis(input: &[u8]) -> Result<HeadersFdis> {
    let signature = container::detect(input)
        .ok_or_else(|| Error::InvalidData("jxl probe: no JXL signature".into()))?;
    match signature {
        container::Signature::RawCodestream => probe_fdis_codestream(&input[2..], signature),
        container::Signature::Isobmff => {
            let codestream_owned = container::extract_codestream(input)?;
            let cs: &[u8] = &codestream_owned;
            // The extracted codestream carries its own FF 0A signature;
            // the header bits start after it (the decode paths already
            // skip it — round 448 fixed this probe to match, previously
            // the two signature bytes were parsed as SizeHeader bits and
            // coincidentally yielded a plausible-but-wrong header for
            // 256-px-tall images).
            if cs.len() < 2 || cs[0] != 0xFF || cs[1] != 0x0A {
                return Err(Error::InvalidData(
                    "JXL ISOBMFF: jxlc/jxlp payload missing FF 0A codestream signature".into(),
                ));
            }
            probe_fdis_codestream(&cs[2..], signature)
        }
    }
}

fn probe_fdis_codestream(
    codestream: &[u8],
    signature: container::Signature,
) -> Result<HeadersFdis> {
    let mut br = BitReader::new(codestream);
    let size = SizeHeaderFdis::read(&mut br)?;
    let metadata = ImageMetadataFdis::read(&mut br)?;
    Ok(HeadersFdis {
        signature,
        size,
        metadata,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn headers_rejects_non_jxl() {
        let err = headers(&[0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A]).unwrap_err();
        assert!(matches!(err, Error::InvalidData(_)));
    }

    #[test]
    fn headers_accepts_minimal_raw_codestream() {
        // small=1, 8x8 square (ratio=1), all_default=1 → 10 bits total.
        // LSB-first packing: byte0 holds bits 0..=7, byte1 holds bits 8..=9.
        // bit0=1, bits1..=5=0, bits6..=8=001 (ratio=1), bit9=1 (all_default)
        // → byte0 = 0b01000001 = 0x41, byte1 = 0b00000010 = 0x02.
        let input = [0xFF, 0x0A, 0x41, 0x02];
        let h = headers(&input).unwrap();
        assert_eq!(h.size.width, 8);
        assert_eq!(h.size.height, 8);
        assert!(h.metadata.all_default);
    }

    // ---- §J restoration-filter wiring into the modular XYB path ----

    /// Build a flat 3-channel XYB modular image whose `(Y', X', B')`
    /// integer samples are all `(yv, xv, bv)` over `w × h`.
    fn flat_xyb_image(w: u32, h: u32, yv: i32, xv: i32, bv: i32) -> modular_fdis::ModularImage {
        let n = (w * h) as usize;
        let desc = modular_fdis::ChannelDesc {
            width: w,
            height: h,
            hshift: 0,
            vshift: 0,
        };
        modular_fdis::ModularImage {
            channels: vec![vec![yv; n], vec![xv; n], vec![bv; n]],
            descs: vec![desc; 3],
        }
    }

    /// §J.2 (Gabor-like kernel sums to 1) and §J.3 (all neighbour
    /// distances are 0 → identical weights → weighted average is the
    /// reference value) both preserve a *flat* field exactly. So a flat
    /// XYB modular image must decode to the same RGB whether the
    /// restoration filters are enabled or disabled — pinning that the
    /// §J stage was wired into `build_rgb_planes_from_xyb` without
    /// perturbing constant input.
    #[test]
    fn xyb_restoration_filters_preserve_flat_field() {
        let metadata = metadata_fdis::ImageMetadataFdis::defaults();
        let lf_dequant = lf_global::LfChannelDequantization::default();
        let img = flat_xyb_image(16, 16, 30, -5, 12);

        let rf_on = frame_header::RestorationFilter::default();
        assert!(
            rf_on.gab && rf_on.epf_iters > 0,
            "default RF enables gab+epf"
        );
        let rf_off = frame_header::RestorationFilter {
            gab: false,
            epf_iters: 0,
            ..frame_header::RestorationFilter::default()
        };

        let refs = crate::patches::ReferenceFrames::default();
        let no_features = || ModularXybFeatures {
            flags: 0,
            patches: None,
            splines: None,
            refs: &refs,
            want_pre_ct: false,
        };
        let (with_filters, _) =
            build_rgb_planes_from_xyb(&img, &lf_dequant, &metadata, &rf_on, no_features()).unwrap();
        let (without_filters, _) =
            build_rgb_planes_from_xyb(&img, &lf_dequant, &metadata, &rf_off, no_features())
                .unwrap();

        assert_eq!(with_filters.len(), 3);
        for (p_on, p_off) in with_filters.iter().zip(without_filters.iter()) {
            assert_eq!(p_on.data, p_off.data, "flat field perturbed by §J filters");
        }
        // A flat input also yields a spatially-constant output plane.
        for plane in &with_filters {
            let first = plane.data[0];
            assert!(
                plane.data.iter().all(|&b| b == first),
                "flat XYB field must produce a constant RGB plane"
            );
        }
    }

    // ---- §5.2 / Table C.5 drawn-image-feature gate ----

    #[test]
    fn no_feature_flags_passes_the_gate() {
        assert!(reject_undrawn_image_features(0).is_ok());
        // kUseLfFrame (0x20) and kSkipAdaptiveLFSmoothing (0x80) are not
        // drawn features, so they do not trip the gate.
        use frame_header::flags;
        assert!(reject_undrawn_image_features(flags::USE_LF_FRAME).is_ok());
        assert!(reject_undrawn_image_features(flags::SKIP_ADAPTIVE_LF_SMOOTHING).is_ok());
        assert!(
            reject_undrawn_image_features(flags::USE_LF_FRAME | flags::SKIP_ADAPTIVE_LF_SMOOTHING)
                .is_ok()
        );
    }

    #[test]
    fn each_drawn_feature_flag_is_rejected() {
        use frame_header::flags;
        for (bit, needle) in [
            (flags::NOISE, "noise (K.4)"),
            (flags::PATCHES, "patches (K.2)"),
            (flags::SPLINES, "splines (K.3)"),
        ] {
            let err = reject_undrawn_image_features(bit).unwrap_err();
            match err {
                Error::Unsupported(msg) => assert!(
                    msg.contains(needle),
                    "flag {bit:#x} message should mention {needle}, got: {msg}"
                ),
                other => panic!("expected Unsupported for flag {bit:#x}, got {other:?}"),
            }
        }
    }

    #[test]
    fn combined_feature_flags_list_all_in_draw_order() {
        use frame_header::flags;
        let err = reject_undrawn_image_features(flags::NOISE | flags::PATCHES | flags::SPLINES)
            .unwrap_err();
        let msg = match err {
            Error::Unsupported(m) => m,
            other => panic!("expected Unsupported, got {other:?}"),
        };
        // §5.2 listed order is patches → splines → noise.
        let p = msg.find("patches").expect("patches listed");
        let s = msg.find("splines").expect("splines listed");
        let n = msg.find("noise").expect("noise listed");
        assert!(
            p < s && s < n,
            "features not listed in §5.2 draw order: {msg}"
        );
    }

    /// Disabling `gab`/`epf` must reproduce the pre-filter output
    /// byte-for-byte for a *non*-flat XYB image (regression guard: the
    /// re-plumbed step-1/step-3 split must equal the old single-loop
    /// `modular_xyb_to_linear_rgb` path when the filters are off).
    #[test]
    fn xyb_filters_off_matches_unfiltered_gradient() {
        let metadata = metadata_fdis::ImageMetadataFdis::defaults();
        let lf_dequant = lf_global::LfChannelDequantization::default();
        // A small non-constant field.
        let (w, h) = (8u32, 8u32);
        let n = (w * h) as usize;
        let mut ych = vec![0i32; n];
        let mut xch = vec![0i32; n];
        let mut bch = vec![0i32; n];
        for (i, ((y, x), b)) in ych
            .iter_mut()
            .zip(xch.iter_mut())
            .zip(bch.iter_mut())
            .enumerate()
        {
            *y = (i as i32) - 32;
            *x = ((i as i32) % 7) - 3;
            *b = ((i as i32) % 5) + 1;
        }
        let desc = modular_fdis::ChannelDesc {
            width: w,
            height: h,
            hshift: 0,
            vshift: 0,
        };
        let img = modular_fdis::ModularImage {
            channels: vec![ych, xch, bch],
            descs: vec![desc; 3],
        };

        let rf_off = frame_header::RestorationFilter {
            gab: false,
            epf_iters: 0,
            ..frame_header::RestorationFilter::default()
        };
        let (planes, _) = build_rgb_planes_from_xyb(
            &img,
            &lf_dequant,
            &metadata,
            &rf_off,
            ModularXybFeatures {
                flags: 0,
                patches: None,
                splines: None,
                refs: &crate::patches::ReferenceFrames::default(),
                want_pre_ct: false,
            },
        )
        .unwrap();

        // Independent recompute via the convenience wrapper used before
        // the filter split, plus the signalled (default = sRGB) Table
        // A.10 transfer encoding applied by the output stage (round
        // 389).
        let oim = &metadata.opsin_inverse_matrix;
        let tm = &metadata.tone_mapping;
        let enc = xyb::TransferEncoder::for_transfer(&metadata.colour_encoding.tf).unwrap();
        assert_eq!(enc, xyb::TransferEncoder::SRgb);
        for idx in 0..n {
            let (r, g, b) = xyb::modular_xyb_to_linear_rgb(
                img.channels[0][idx],
                img.channels[1][idx],
                img.channels[2][idx],
                &lf_dequant,
                oim,
                tm,
            );
            assert_eq!(planes[0].data[idx], enc.encode_u8(r));
            assert_eq!(planes[1].data[idx], enc.encode_u8(g));
            assert_eq!(planes[2].data[idx], enc.encode_u8(b));
        }
    }
}
