//! Layer carriage: animation frames as sub-rectangles of the canvas
//! with offset, blending and disposal (`oxideav_jpegxl::layer`), the
//! loop count and the background, through the framework-free API and
//! through the registry (decoder option `layers`, the `image-layer`
//! frame blob, the `loop_count` / `background_color` keys).

use std::time::Duration;

mod common;

use oxideav_jpegxl::layer::{LayerBlend, LayerDispose, LayerRecord};
use oxideav_jpegxl::{
    AnimationInfo, DecodeOptions, EncodeOptions, Error, Frame, JxlImage, PixelFormat, decode_all,
    decode_all_with, encode_all, info,
};

const ANIMATION: &[u8] = include_bytes!("fixtures/animation_3frame.jxl");
const BLENDMODES: &[u8] = include_bytes!("fixtures/conformance_blendmodes.jxl");
const SUNSET: &[u8] = include_bytes!("fixtures/conformance_sunset_logo.jxl");
const TRIANGLES: &[u8] = include_bytes!("fixtures/conformance_alpha_triangles.jxl");
const ALPHA_64: &[u8] = include_bytes!("fixtures/alpha_64x64.jxl");
const GRAY_64: &[u8] = include_bytes!("fixtures/gray_64x64_lossless.jxl");
const JPEG_TRANSCODE: &[u8] = include_bytes!("fixtures/jpeg_transcode.jxl");
const CONFIRMED: &[u8] = include_bytes!("fixtures/layers_confirmed.jxl");

fn noise(seed: u32, i: u32) -> u32 {
    let mut h = seed
        .wrapping_mul(0x9E37_79B9)
        .wrapping_add(i.wrapping_mul(0x85EB_CA6B));
    h ^= h >> 15;
    h = h.wrapping_mul(0x2C1B_3C6D);
    h ^ (h >> 12)
}

/// A `w × h` RGBA picture; `holes` makes about a third of it fully
/// transparent (alpha is always 0 or 255, so blending is exact).
fn rgba(w: u32, h: u32, seed: u32, holes: bool) -> Vec<u8> {
    let mut out = Vec::with_capacity((w * h * 4) as usize);
    for i in 0..w * h {
        let n = noise(seed, i);
        if holes && n % 3 == 0 {
            out.extend_from_slice(&[0, 0, 0, 0]);
        } else {
            out.extend_from_slice(&[n as u8, (n >> 8) as u8, (n >> 16) as u8, 255]);
        }
    }
    out
}

/// One layer of a test animation.
#[derive(Clone)]
struct Layer {
    record: LayerRecord,
    pixels: Vec<u8>,
}

fn layer(
    (x, y, w, h): (i32, i32, u32, u32),
    blend: LayerBlend,
    dispose: LayerDispose,
    seed: u32,
) -> Layer {
    Layer {
        record: LayerRecord::new(w, h)
            .with_offset(x, y)
            .with_blend(blend)
            .with_dispose(dispose),
        pixels: rgba(w, h, seed, blend == LayerBlend::Over),
    }
}

/// The record model played on a straight-alpha canvas of `channels`
/// 8-bit samples per pixel (alpha last when `channels` is 2 or 4):
/// the canvas every layer shows. The background is all zeros.
fn play(canvas: (u32, u32), channels: usize, layers: &[Layer]) -> Vec<Vec<u8>> {
    let (cw, ch) = (canvas.0 as i64, canvas.1 as i64);
    let has_alpha = channels == 2 || channels == 4;
    let mut state = vec![0u8; (cw * ch) as usize * channels];
    let mut shown = Vec::new();
    for l in layers {
        let r = l.record;
        let before = state.clone();
        for fy in 0..r.height as i64 {
            for fx in 0..r.width as i64 {
                let (x, y) = (r.x as i64 + fx, r.y as i64 + fy);
                if x < 0 || y < 0 || x >= cw || y >= ch {
                    continue;
                }
                let s = &l.pixels[(fy * r.width as i64 + fx) as usize * channels..][..channels];
                let d = &mut state[(y * cw + x) as usize * channels..][..channels];
                if r.blend == LayerBlend::Source || !has_alpha {
                    d.copy_from_slice(s);
                    continue;
                }
                let (sa, da) = (
                    f64::from(s[channels - 1]) / 255.0,
                    f64::from(d[channels - 1]) / 255.0,
                );
                let a = da + sa * (1.0 - da);
                for c in 0..channels - 1 {
                    let v = if a == 0.0 {
                        0.0
                    } else {
                        (sa * f64::from(s[c]) + da * f64::from(d[c]) * (1.0 - sa)) / a
                    };
                    d[c] = (v + 0.5).floor().clamp(0.0, 255.0) as u8;
                }
                d[channels - 1] = (a * 255.0 + 0.5).floor().clamp(0.0, 255.0) as u8;
            }
        }
        shown.push(state.clone());
        match r.dispose {
            LayerDispose::Previous => state = before,
            LayerDispose::Background => {
                for fy in 0..r.height as i64 {
                    for fx in 0..r.width as i64 {
                        let (x, y) = (r.x as i64 + fx, r.y as i64 + fy);
                        if x >= 0 && y >= 0 && x < cw && y < ch {
                            state[(y * cw + x) as usize * channels..][..channels].fill(0);
                        }
                    }
                }
            }
            _ => {}
        }
    }
    shown
}

fn frames_of(canvas: (u32, u32), format: PixelFormat, layers: &[Layer]) -> Vec<Frame> {
    layers
        .iter()
        .enumerate()
        .map(|(i, l)| {
            let img = JxlImage::packed(l.record.width, l.record.height, format, l.pixels.clone())
                .unwrap();
            Frame::new(img)
                .with_delay(Duration::from_millis(40 + 10 * i as u64))
                .with_layer(l.record.with_canvas(canvas.0, canvas.1))
        })
        .collect()
}

/// The layers a decode in layer mode returned.
fn layers_of(frames: &[Frame]) -> Vec<Layer> {
    frames
        .iter()
        .map(|f| {
            let record = f
                .layer
                .expect("layer mode attaches a record to every frame");
            assert_eq!(
                (record.width, record.height),
                (f.image.width(), f.image.height()),
                "the record states the picture's own size"
            );
            assert_eq!((f.x, f.y), (record.x, record.y));
            Layer {
                record,
                pixels: f.image.as_bytes().unwrap().to_vec(),
            }
        })
        .collect()
}

fn close(a: &[u8], b: &[u8], tolerance: u8) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.abs_diff(*y) <= tolerance)
}

fn canvas(w: u32, h: u32) -> (u32, u32) {
    (w, h)
}

/// Offsets, sizes, blending and every disposal survive encode →
/// decode, the composed pictures are what the record model shows, and
/// the layer decode returns the very layers that went in.
#[test]
fn layers_round_trip_with_offsets_blending_and_disposal() {
    let cv = canvas(40, 30);
    let layers = vec![
        layer((0, 0, 40, 30), LayerBlend::Source, LayerDispose::None, 1),
        layer((5, 4, 12, 9), LayerBlend::Over, LayerDispose::None, 2),
        layer(
            (20, 10, 15, 15),
            LayerBlend::Source,
            LayerDispose::Previous,
            3,
        ),
        layer(
            (2, 12, 30, 6),
            LayerBlend::Over,
            LayerDispose::Background,
            4,
        ),
        layer((10, 10, 8, 8), LayerBlend::Over, LayerDispose::Previous, 5),
        layer(
            (30, 0, 10, 30),
            LayerBlend::Source,
            LayerDispose::Background,
            6,
        ),
        layer((0, 20, 40, 10), LayerBlend::Over, LayerDispose::None, 7),
    ];
    let opts = EncodeOptions::new().with_animation(AnimationInfo::new(100, 1, 7));
    let mut frames = frames_of(cv, PixelFormat::Rgba, &layers);
    for (i, f) in frames.iter_mut().enumerate() {
        *f = f.clone().with_ticks(3 + i as u32);
    }
    let file = encode_all(&frames, &opts).unwrap();

    let i = info(&file).unwrap();
    assert_eq!((i.width, i.height, i.frames), (40, 30, 7));
    assert_eq!(i.animation, Some(AnimationInfo::new(100, 1, 7)));

    // What a plain decode shows.
    let want = play(cv, 4, &layers);
    let composed = decode_all(&file).unwrap();
    assert_eq!(composed.len(), layers.len());
    for (n, (f, w)) in composed.iter().zip(&want).enumerate() {
        assert_eq!((f.image.width(), f.image.height()), cv);
        assert!(f.layer.is_none());
        assert_eq!(f.ticks, 3 + n as u32);
        assert_eq!(f.image.as_bytes().unwrap(), &w[..], "composed frame {n}");
    }

    // The layers themselves.
    let got = decode_all_with(&file, &DecodeOptions::new().with_layers(true)).unwrap();
    assert_eq!(got.len(), layers.len());
    for (n, (g, l)) in layers_of(&got).iter().zip(&layers).enumerate() {
        let mut want = l.record.with_canvas(cv.0, cv.1);
        if n == layers.len() - 1 {
            // Nothing follows the last frame: its disposal is not in
            // the file.
            want = want.with_dispose(LayerDispose::None);
        }
        assert_eq!(g.record, want, "record of layer {n}");
        assert_eq!(g.pixels, l.pixels, "pixels of layer {n}");
        assert_eq!(got[n].ticks, 3 + n as u32);
    }
    assert_eq!(play(cv, 4, &layers_of(&got)), want);
}

/// Layers that reach outside the canvas, and a first layer that does
/// not cover it.
#[test]
fn layers_partly_off_the_canvas_are_clipped_when_played() {
    let cv = canvas(24, 16);
    let layers = vec![
        layer((-3, -2, 10, 10), LayerBlend::Over, LayerDispose::None, 11),
        layer(
            (18, 10, 12, 12),
            LayerBlend::Source,
            LayerDispose::Background,
            12,
        ),
        layer((-5, 6, 40, 4), LayerBlend::Over, LayerDispose::Previous, 13),
        layer((30, 30, 4, 4), LayerBlend::Over, LayerDispose::None, 14),
        layer((8, 3, 6, 6), LayerBlend::Source, LayerDispose::None, 15),
    ];
    let file = encode_all(
        &frames_of(cv, PixelFormat::Rgba, &layers),
        &EncodeOptions::new(),
    )
    .unwrap();
    let want = play(cv, 4, &layers);
    let composed = decode_all(&file).unwrap();
    assert_eq!(composed.len(), want.len());
    for (n, (f, w)) in composed.iter().zip(&want).enumerate() {
        assert_eq!(f.image.as_bytes().unwrap(), &w[..], "composed frame {n}");
    }
    let got = decode_all_with(&file, &DecodeOptions::new().with_layers(true)).unwrap();
    let got = layers_of(&got);
    for (n, (g, l)) in got.iter().zip(&layers).enumerate() {
        assert_eq!(
            (g.record.x, g.record.y, g.record.width, g.record.height),
            (l.record.x, l.record.y, l.record.width, l.record.height),
            "rectangle of layer {n}"
        );
        assert_eq!(g.record.blend, l.record.blend, "blending of layer {n}");
        assert_eq!(g.pixels, l.pixels, "pixels of layer {n}");
    }
    assert_eq!(got[1].record.dispose, LayerDispose::Background);
    assert_eq!(got[2].record.dispose, LayerDispose::Previous);
    assert_eq!(play(cv, 4, &got), want);
}

/// Without an alpha channel `Over` is a replacement, the canvas starts
/// opaque black and a background disposal returns to it; grey and
/// 16-bit layouts take the same path.
#[test]
fn layers_without_alpha_and_in_other_layouts() {
    for (format, channels, bytes) in [
        (PixelFormat::Rgb24, 3usize, 1usize),
        (PixelFormat::Gray8, 1, 1),
        (PixelFormat::Ya8, 2, 1),
        (PixelFormat::Rgba64Le, 4, 2),
        (PixelFormat::Gray16Le, 1, 2),
    ] {
        let cv = canvas(20, 14);
        let rects = [
            ((3, 2, 10, 8), LayerBlend::Over, LayerDispose::None),
            ((0, 0, 20, 14), LayerBlend::Source, LayerDispose::None),
            ((6, 5, 9, 9), LayerBlend::Over, LayerDispose::Background),
            ((1, 1, 5, 12), LayerBlend::Source, LayerDispose::Previous),
            ((12, 0, 8, 6), LayerBlend::Over, LayerDispose::None),
        ];
        let has_alpha = channels == 2 || channels == 4;
        // 8-bit pictures of the layout; the 16-bit ones widen them
        // (v × 257), so the 8-bit model is exact for both.
        let layers: Vec<Layer> = rects
            .iter()
            .enumerate()
            .map(|(i, &(rect, blend, dispose))| {
                let (w, h) = (rect.2, rect.3);
                let mut pixels = Vec::new();
                for p in 0..w * h {
                    let n = noise(40 + i as u32, p);
                    let hole = has_alpha && blend == LayerBlend::Over && n % 3 == 0;
                    for c in 0..channels {
                        let alpha = has_alpha && c == channels - 1;
                        pixels.push(match (hole, alpha) {
                            (true, _) => 0,
                            (false, true) => 255,
                            (false, false) => (n >> (8 * c)) as u8,
                        });
                    }
                }
                Layer {
                    record: LayerRecord::new(w, h)
                        .with_offset(rect.0, rect.1)
                        .with_blend(blend)
                        .with_dispose(dispose),
                    pixels,
                }
            })
            .collect();
        let widen = |px: &[u8]| -> Vec<u8> {
            if bytes == 1 {
                px.to_vec()
            } else {
                px.iter().flat_map(|&v| [v, v]).collect()
            }
        };
        let frames: Vec<Frame> = layers
            .iter()
            .map(|l| {
                let img =
                    JxlImage::packed(l.record.width, l.record.height, format, widen(&l.pixels))
                        .unwrap();
                Frame::new(img)
                    .with_delay(Duration::from_millis(30))
                    .with_layer(l.record)
            })
            .collect();
        // The first record leaves the canvas to the first frame's size:
        // state it on one of them.
        let mut frames = frames;
        frames[0].layer = frames[0].layer.map(|l| l.with_canvas(cv.0, cv.1));
        let file = encode_all(&frames, &EncodeOptions::new()).unwrap();
        let want = play(cv, channels, &layers);
        let composed = decode_all(&file).unwrap();
        assert_eq!(composed.len(), want.len(), "{format:?}");
        for (n, (f, w)) in composed.iter().zip(&want).enumerate() {
            assert_eq!(f.image.format(), format);
            assert_eq!(
                f.image.as_bytes().unwrap(),
                &widen(w)[..],
                "{format:?}: composed frame {n}"
            );
        }
        let got = decode_all_with(&file, &DecodeOptions::new().with_layers(true)).unwrap();
        assert_eq!(got.len(), layers.len(), "{format:?}");
        let narrowed: Vec<Layer> = layers_of(&got)
            .into_iter()
            .map(|l| Layer {
                record: l.record,
                pixels: l.pixels.iter().step_by(bytes).copied().collect(),
            })
            .collect();
        for (n, (g, l)) in narrowed.iter().zip(&layers).enumerate() {
            assert_eq!(
                (g.record.x, g.record.y, g.record.width, g.record.height),
                (l.record.x, l.record.y, l.record.width, l.record.height),
                "{format:?}: rectangle of layer {n}"
            );
            assert_eq!(g.pixels, l.pixels, "{format:?}: pixels of layer {n}");
            // Without alpha an overlay is written as a replacement.
            let blend = if has_alpha {
                l.record.blend
            } else {
                LayerBlend::Source
            };
            assert_eq!(g.record.blend, blend, "{format:?}: blending of layer {n}");
        }
        assert_eq!(narrowed[2].record.dispose, LayerDispose::Background);
        assert_eq!(narrowed[3].record.dispose, LayerDispose::Previous);
        assert_eq!(play(cv, channels, &narrowed), want, "{format:?}");
    }
}

/// Semi-transparent overlays: the composed pictures follow the
/// straight-alpha formula to within one code.
#[test]
fn semi_transparent_overlays_blend_like_the_record_model() {
    let cv = canvas(16, 16);
    let mut layers = vec![
        layer((0, 0, 16, 16), LayerBlend::Source, LayerDispose::None, 21),
        layer((2, 2, 10, 10), LayerBlend::Over, LayerDispose::None, 22),
        layer((6, 6, 10, 10), LayerBlend::Over, LayerDispose::None, 23),
    ];
    for (i, l) in layers.iter_mut().enumerate() {
        for (p, px) in l.pixels.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            let n = noise(90 + i as u32, p as u32);
            px[0] = n as u8;
            px[1] = (n >> 8) as u8;
            px[2] = (n >> 16) as u8;
            px[3] = (n >> 24) as u8;
        }
    }
    let file = encode_all(
        &frames_of(cv, PixelFormat::Rgba, &layers),
        &EncodeOptions::new(),
    )
    .unwrap();
    let want = play(cv, 4, &layers);
    let composed = decode_all(&file).unwrap();
    for (n, (f, w)) in composed.iter().zip(&want).enumerate() {
        assert!(
            close(f.image.as_bytes().unwrap(), w, 1),
            "composed frame {n}"
        );
    }
    let got = decode_all_with(&file, &DecodeOptions::new().with_layers(true)).unwrap();
    for (g, l) in layers_of(&got).iter().zip(&layers) {
        assert_eq!(g.pixels, l.pixels);
        assert_eq!(g.record.blend, l.record.blend);
    }
}

/// Frames without a record are written exactly as before layers
/// existed, and a mixed list treats them as whole canvases that stay.
#[test]
fn frames_without_a_record_are_whole_canvases() {
    let cv = canvas(18, 12);
    let full: Vec<Frame> = (0..3)
        .map(|i| {
            Frame::new(JxlImage::from_rgba8(18, 12, rgba(18, 12, 60 + i, false)).unwrap())
                .with_delay(Duration::from_millis(20))
        })
        .collect();
    let plain = encode_all(&full, &EncodeOptions::new()).unwrap();
    for f in decode_all_with(&plain, &DecodeOptions::new().with_coalesce(false)).unwrap() {
        assert_eq!((f.x, f.y), (0, 0));
        assert_eq!((f.image.width(), f.image.height()), cv);
    }
    // In layer mode they are whole-canvas replacements that stay.
    for (f, src) in decode_all_with(&plain, &DecodeOptions::new().with_layers(true))
        .unwrap()
        .iter()
        .zip(&full)
    {
        assert_eq!(
            f.layer,
            Some(
                LayerRecord::new(18, 12)
                    .with_canvas(18, 12)
                    .with_blend(LayerBlend::Source)
                    .with_dispose(LayerDispose::None)
            )
        );
        assert_eq!(f.image.as_bytes(), src.image.as_bytes());
    }
    // One layer among whole canvases.
    let patch = layer((4, 3, 6, 5), LayerBlend::Over, LayerDispose::None, 70);
    let mut mixed = full.clone();
    mixed.insert(
        1,
        Frame::new(JxlImage::from_rgba8(6, 5, patch.pixels.clone()).unwrap())
            .with_delay(Duration::from_millis(20))
            .with_layer(patch.record),
    );
    let file = encode_all(&mixed, &EncodeOptions::new()).unwrap();
    let whole = |i: usize| Layer {
        record: LayerRecord::new(18, 12).with_blend(LayerBlend::Source),
        pixels: full[i].image.as_bytes().unwrap().to_vec(),
    };
    let want = play(cv, 4, &[whole(0), patch.clone(), whole(1), whole(2)]);
    for (n, (f, w)) in decode_all(&file).unwrap().iter().zip(&want).enumerate() {
        assert_eq!(f.image.as_bytes().unwrap(), &w[..], "frame {n}");
    }
}

/// A single layer is a still with a cropped frame.
#[test]
fn a_single_layer_is_a_cropped_still() {
    let l = layer((3, 2, 5, 4), LayerBlend::Over, LayerDispose::Background, 80);
    let cv = canvas(12, 9);
    let file = encode_all(
        &frames_of(cv, PixelFormat::Rgba, std::slice::from_ref(&l)),
        &EncodeOptions::new(),
    )
    .unwrap();
    let i = info(&file).unwrap();
    assert_eq!((i.width, i.height, i.frames), (12, 9, 1));
    assert!(i.animation.is_none());
    let want = play(cv, 4, std::slice::from_ref(&l));
    assert_eq!(
        oxideav_jpegxl::decode(&file).unwrap().as_bytes().unwrap(),
        &want[0][..]
    );
    let got = decode_all_with(&file, &DecodeOptions::new().with_layers(true)).unwrap();
    assert_eq!(got.len(), 1);
    let r = got[0].layer.unwrap();
    assert_eq!((r.x, r.y, r.width, r.height), (3, 2, 5, 4));
    assert_eq!(got[0].image.as_bytes().unwrap(), &l.pixels[..]);
}

/// Lossy layers: the rectangles and fields are kept, the pictures stay
/// close to the record model's.
#[test]
fn lossy_layers_keep_their_fields() {
    let cv = canvas(64, 48);
    let smooth = |w: u32, h: u32, seed: u32| -> Vec<u8> {
        let mut out = Vec::new();
        for y in 0..h {
            for x in 0..w {
                out.extend_from_slice(&[
                    (x * 3 + seed * 20) as u8,
                    (y * 4 + seed * 9) as u8,
                    ((x + y) * 2) as u8,
                    255,
                ]);
            }
        }
        out
    };
    let mut layers = vec![
        layer((0, 0, 64, 48), LayerBlend::Source, LayerDispose::None, 0),
        layer((8, 8, 32, 24), LayerBlend::Over, LayerDispose::Previous, 0),
        layer((20, 16, 40, 30), LayerBlend::Source, LayerDispose::None, 0),
    ];
    for (i, l) in layers.iter_mut().enumerate() {
        l.pixels = smooth(l.record.width, l.record.height, i as u32);
    }
    let file = encode_all(
        &frames_of(cv, PixelFormat::Rgba, &layers),
        &EncodeOptions::new().with_distance(1.0),
    )
    .unwrap();
    assert!(info(&file).unwrap().xyb_encoded);
    let want = play(cv, 4, &layers);
    let composed = decode_all(&file).unwrap();
    assert_eq!(composed.len(), 3);
    for (n, (f, w)) in composed.iter().zip(&want).enumerate() {
        assert!(
            close(f.image.as_bytes().unwrap(), w, 24),
            "composed frame {n}"
        );
    }
    let got = decode_all_with(&file, &DecodeOptions::new().with_layers(true)).unwrap();
    for (n, (g, l)) in layers_of(&got).iter().zip(&layers).enumerate() {
        assert_eq!(
            (g.record.x, g.record.y, g.record.width, g.record.height),
            (l.record.x, l.record.y, l.record.width, l.record.height),
            "rectangle of layer {n}"
        );
        assert_eq!(g.record.blend, l.record.blend);
        assert!(close(&g.pixels, &l.pixels, 24), "pixels of layer {n}");
    }
    assert_eq!(got[1].layer.unwrap().dispose, LayerDispose::Previous);
}

/// Whatever a file does — every blend mode, several reference slots,
/// zero-duration layers, crops reaching outside the image — playing
/// the layers of the layer mode shows the pictures of the plain
/// decode.
#[test]
fn playing_the_layers_of_any_file_shows_its_pictures() {
    for (name, bytes) in [
        ("animation_3frame", ANIMATION),
        ("blendmodes", BLENDMODES),
        ("sunset_logo", SUNSET),
        ("alpha_triangles", TRIANGLES),
        ("alpha_64", ALPHA_64),
        ("gray_64", GRAY_64),
    ] {
        let composed = decode_all(bytes).unwrap();
        let got = decode_all_with(bytes, &DecodeOptions::new().with_layers(true)).unwrap();
        assert_eq!(got.len(), composed.len(), "{name}: one layer per picture");
        let i = info(bytes).unwrap();
        let format = composed[0].image.format();
        let (channels, sample) = (format.channels(), format.bytes_per_sample());
        // Play on whole samples of any width: a layer either replaces
        // or — on the 8-bit overlays here — is checked by the 8-bit
        // tests above; so only replacements and exact overlays occur.
        let mut state = vec![0u8; (i.width * i.height) as usize * channels * sample];
        let px = channels * sample;
        for (n, (g, c)) in got.iter().zip(&composed).enumerate() {
            let r = g.layer.unwrap();
            assert_eq!((r.canvas_width, r.canvas_height), (i.width, i.height));
            assert_eq!((g.ticks, g.delay), (c.ticks, c.delay), "{name}: timing {n}");
            let data = g.image.as_bytes().unwrap();
            let before = state.clone();
            for fy in 0..r.height as i64 {
                for fx in 0..r.width as i64 {
                    let (x, y) = (r.x as i64 + fx, r.y as i64 + fy);
                    if x < 0 || y < 0 || x >= i.width as i64 || y >= i.height as i64 {
                        continue;
                    }
                    let s = &data[(fy * r.width as i64 + fx) as usize * px..][..px];
                    let d = &mut state[(y * i.width as i64 + x) as usize * px..][..px];
                    match r.blend {
                        LayerBlend::Source => d.copy_from_slice(s),
                        _ => {
                            // Exact where alpha is 0 or full; the
                            // fixtures' overlays are compared with a
                            // tolerance below.
                            let opaque = s[px - sample..].iter().all(|&b| b == 0xFF);
                            let clear = s[px - sample..].iter().all(|&b| b == 0);
                            if opaque || d[px - sample..].iter().all(|&b| b == 0) {
                                d.copy_from_slice(s);
                            } else if !clear && sample == 1 {
                                let (sa, da) =
                                    (f64::from(s[px - 1]) / 255.0, f64::from(d[px - 1]) / 255.0);
                                let a = da + sa * (1.0 - da);
                                for ch in 0..px - 1 {
                                    let v = (sa * f64::from(s[ch])
                                        + da * f64::from(d[ch]) * (1.0 - sa))
                                        / a;
                                    d[ch] = (v + 0.5).floor().clamp(0.0, 255.0) as u8;
                                }
                                d[px - 1] = (a * 255.0 + 0.5).floor() as u8;
                            } else if !clear {
                                panic!("{name}: deep semi-transparent overlay in a fixture");
                            }
                        }
                    }
                }
            }
            assert!(
                close(&state, c.image.as_bytes().unwrap(), 1),
                "{name}: picture {n} ({r:?})"
            );
            match r.dispose {
                LayerDispose::Previous => state = before,
                LayerDispose::Background => {
                    for fy in 0..r.height as i64 {
                        for fx in 0..r.width as i64 {
                            let (x, y) = (r.x as i64 + fx, r.y as i64 + fy);
                            if x >= 0 && y >= 0 && x < i.width as i64 && y < i.height as i64 {
                                state[(y * i.width as i64 + x) as usize * px..][..px].fill(0);
                            }
                        }
                    }
                }
                _ => {}
            }
        }
    }
    // A JPEG transcode is one whole planar picture.
    let got = decode_all_with(JPEG_TRANSCODE, &DecodeOptions::new().with_layers(true)).unwrap();
    assert_eq!(got.len(), 1);
    let r = got[0].layer.unwrap();
    assert_eq!((r.x, r.y, r.blend), (0, 0, LayerBlend::Source));
    assert_eq!(
        (r.width, r.height),
        (got[0].image.width(), got[0].image.height())
    );
}

/// The loop count is written and read back in both directions:
/// `AnimationHeader.num_loops`, the number of plays, `0` = forever.
#[test]
fn loop_count_is_written_and_read() {
    let frames: Vec<Frame> = (0..2)
        .map(|i| Frame::new(JxlImage::from_rgb8(4, 4, vec![i * 80; 48]).unwrap()).with_ticks(5))
        .collect();
    for loops in [0u32, 1, 2, 7, 8, 300, 70_000, u32::MAX] {
        let opts = EncodeOptions::new().with_animation(AnimationInfo::new(1000, 1, loops));
        let file = encode_all(&frames, &opts).unwrap();
        assert_eq!(
            info(&file).unwrap().animation,
            Some(AnimationInfo::new(1000, 1, loops)),
            "loops {loops}"
        );
    }
    // Without an animation option: an endless loop.
    let file = encode_all(&frames, &EncodeOptions::new()).unwrap();
    assert_eq!(info(&file).unwrap().animation.unwrap().loops, 0);
}

#[test]
fn hostile_layer_inputs_are_errors_not_panics() {
    let img = || JxlImage::from_rgba8(4, 4, rgba(4, 4, 1, false)).unwrap();
    let two = |record: LayerRecord| {
        vec![
            Frame::new(JxlImage::from_rgba8(8, 8, rgba(8, 8, 2, false)).unwrap()),
            Frame::new(img()).with_layer(record),
        ]
    };
    // The record's size is not the picture's.
    assert!(matches!(
        encode_all(&two(LayerRecord::new(5, 4)), &EncodeOptions::new()),
        Err(Error::InvalidData(_))
    ));
    // Two canvases in one animation.
    let mut frames = two(LayerRecord::new(4, 4).with_canvas(9, 9));
    frames[0].layer = Some(LayerRecord::new(8, 8).with_canvas(8, 8));
    assert!(matches!(
        encode_all(&frames, &EncodeOptions::new()),
        Err(Error::Unsupported(_))
    ));
    // A record-less frame that is not the canvas.
    let frames = vec![
        Frame::new(img()).with_layer(LayerRecord::new(4, 4).with_canvas(8, 8)),
        Frame::new(img()),
    ];
    assert!(matches!(
        encode_all(&frames, &EncodeOptions::new()),
        Err(Error::Unsupported(_))
    ));
    // Offsets the frame header cannot hold.
    for (x, y) in [(i32::MIN, 0), (0, i32::MAX), (i32::MAX, i32::MIN)] {
        assert!(matches!(
            encode_all(
                &two(LayerRecord::new(4, 4).with_offset(x, y)),
                &EncodeOptions::new()
            ),
            Err(Error::Unsupported(_))
        ));
    }
    // Far outside the canvas but in range: written, never shown.
    let far = encode_all(
        &two(LayerRecord::new(4, 4).with_offset(-1_000_000, 2_000_000)),
        &EncodeOptions::new(),
    )
    .unwrap();
    let shown = decode_all(&far).unwrap();
    assert_eq!(shown[0].image.as_bytes(), shown[1].image.as_bytes());
    let got = decode_all_with(&far, &DecodeOptions::new().with_layers(true)).unwrap();
    assert_eq!(
        play_records(&got, (8, 8)),
        [
            shown[0].image.as_bytes().unwrap(),
            shown[1].image.as_bytes().unwrap()
        ]
    );

    // Every truncation and a sweep of single-byte damage of a layered
    // file: an error or a picture, never a panic, in both modes.
    let cv = canvas(20, 14);
    let layers = vec![
        layer((0, 0, 20, 14), LayerBlend::Source, LayerDispose::None, 31),
        layer((3, 3, 9, 7), LayerBlend::Over, LayerDispose::Background, 32),
        layer(
            (-2, 6, 12, 12),
            LayerBlend::Over,
            LayerDispose::Previous,
            33,
        ),
        layer((10, 0, 10, 10), LayerBlend::Source, LayerDispose::None, 34),
    ];
    let file = encode_all(
        &frames_of(cv, PixelFormat::Rgba, &layers),
        &EncodeOptions::new(),
    )
    .unwrap();
    let on = DecodeOptions::new().with_layers(true);
    for cut in 0..file.len() {
        let _ = decode_all_with(&file[..cut], &on);
    }
    for at in 0..file.len() {
        for flip in [0x01u8, 0x10, 0x80, 0xFF] {
            let mut bad = file.clone();
            bad[at] ^= flip;
            if let Ok(frames) = decode_all_with(&bad, &on) {
                for f in frames {
                    let r = f.layer.expect("a record on every layer");
                    assert_eq!((r.width, r.height), (f.image.width(), f.image.height()));
                }
            }
            let _ = decode_all(&bad);
        }
    }
}

/// The layer list of the black-box check and of the committed file
/// it confirmed.
fn confirmed_layers() -> Vec<Layer> {
    vec![
        layer((0, 0, 48, 36), LayerBlend::Source, LayerDispose::None, 301),
        layer((6, 5, 20, 14), LayerBlend::Over, LayerDispose::None, 302),
        layer(
            (22, 10, 20, 20),
            LayerBlend::Source,
            LayerDispose::Previous,
            303,
        ),
        layer(
            (-4, 16, 30, 12),
            LayerBlend::Over,
            LayerDispose::Background,
            304,
        ),
        layer(
            (12, 12, 10, 10),
            LayerBlend::Over,
            LayerDispose::Previous,
            305,
        ),
        layer(
            (30, 0, 18, 36),
            LayerBlend::Source,
            LayerDispose::Background,
            306,
        ),
        layer((0, 24, 48, 12), LayerBlend::Over, LayerDispose::None, 307),
        layer((40, 30, 20, 20), LayerBlend::Over, LayerDispose::None, 308),
    ]
}

/// `tests/fixtures/layers_confirmed.jxl` is [`confirmed_layers`] as
/// this crate's encoder wrote them (every layer but the last with a
/// zero duration), kept because the host's image tool, run as a black
/// box, shows the record model's composite for it. Its cropped and
/// blended frames can be referenced and do not reset the canvas, so
/// their headers carry no `save_before_ct` bit (Table F.2); a reader
/// that expects one mis-frames the file.
#[test]
fn the_confirmed_layer_file_decodes_to_the_record_model() {
    let cv = canvas(48, 36);
    let layers = confirmed_layers();
    let want = play(cv, 4, &layers).pop().unwrap();
    let got = decode_all(CONFIRMED).unwrap();
    assert_eq!(got.len(), 1);
    assert_eq!(got[0].image.as_bytes().unwrap(), &want[..]);
    assert_eq!(
        oxideav_jpegxl::decode(CONFIRMED)
            .unwrap()
            .as_bytes()
            .unwrap(),
        &want[..]
    );
    // Every frame of the array, as decoded.
    let raw = decode_all_with(CONFIRMED, &DecodeOptions::new().with_coalesce(false)).unwrap();
    assert_eq!((raw[1].x, raw[1].y), (6, 5));
    assert_eq!(raw[1].image.as_bytes().unwrap(), &layers[1].pixels[..]);
    // The encoder still writes these bytes.
    let mut frames = frames_of(cv, PixelFormat::Rgba, &layers);
    let n = frames.len();
    for (i, f) in frames.iter_mut().enumerate() {
        *f = f.clone().with_ticks(u32::from(i == n - 1));
    }
    let opts = EncodeOptions::new().with_animation(AnimationInfo::new(10, 1, 0));
    assert_eq!(encode_all(&frames, &opts).unwrap(), CONFIRMED);
}

/// Black-box check with the host's own JPEG XL reader (`sips`, the
/// macOS image tool; skipped where it is not installed or does not
/// read JPEG XL). It shows one picture per file, so every layer but
/// the last gets a zero duration — the file is then one composite of
/// all its layers (crop offsets, `kBlend` / `kReplace`, the reference
/// slots behind every disposal, clearing frames) — and each prefix of
/// the list is checked: the tool must show what the record model
/// shows, which is also what this crate decodes.
#[test]
fn black_box_viewer_shows_the_layers_composite_when_installed() {
    use std::process::Command;
    let formats = match Command::new("sips").arg("--formats").output() {
        Ok(out) if out.status.success() => String::from_utf8_lossy(&out.stdout).into_owned(),
        _ => return,
    };
    if !formats.contains("public.jpeg-xl") {
        return;
    }
    let dir = std::env::temp_dir().join(format!("oxideav-jpegxl-layers-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let cv = canvas(48, 36);
    let rgba_layers = confirmed_layers();
    let rgb_layers: Vec<Layer> = rgba_layers
        .iter()
        .map(|l| Layer {
            record: l.record,
            pixels: l
                .pixels
                .as_chunks::<4>()
                .0
                .iter()
                .flat_map(|p| [p[0] | 1, p[1], p[2]])
                .collect(),
        })
        .collect();
    let mut checked = 0;
    for (name, format, channels, layers, lossy) in [
        ("rgba", PixelFormat::Rgba, 4usize, &rgba_layers, false),
        ("rgb", PixelFormat::Rgb24, 3, &rgb_layers, false),
        ("rgba-lossy", PixelFormat::Rgba, 4, &rgba_layers, true),
    ] {
        for n in 1..=layers.len() {
            let list = &layers[..n];
            let mut frames = frames_of(cv, format, list);
            for (i, f) in frames.iter_mut().enumerate() {
                *f = f.clone().with_ticks(u32::from(i == n - 1));
            }
            let mut opts = EncodeOptions::new().with_animation(AnimationInfo::new(10, 1, 0));
            if lossy {
                opts = opts.with_distance(1.0);
            }
            let file = encode_all(&frames, &opts).unwrap();
            let ours = decode_all(&file).unwrap();
            assert_eq!(ours.len(), 1, "{name}/{n}: one composite");
            let ours = ours[0].image.as_bytes().unwrap().to_vec();
            let model = play(cv, channels, list).pop().unwrap();
            if !lossy {
                assert_eq!(ours, model, "{name}/{n}: decode against the record model");
            }
            let jxl = dir.join(format!("{name}-{n}.jxl"));
            let png = dir.join(format!("{name}-{n}.png"));
            std::fs::write(&jxl, &file).unwrap();
            let out = Command::new("sips")
                .args(["-s", "format", "png"])
                .arg(&jxl)
                .arg("--out")
                .arg(&png)
                .output()
                .unwrap();
            assert!(
                out.status.success() && png.exists(),
                "{name}/{n}: the tool refused the file: {}{}",
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr)
            );
            let seen = common::png::decode_png(&std::fs::read(&png).unwrap());
            assert_eq!((seen.width, seen.height), cv, "{name}/{n}: canvas size");
            assert_eq!(seen.channels(), channels, "{name}/{n}: channels");
            // A fully transparent pixel has no colour to compare.
            let visible = |px: &[u8]| -> Vec<u8> {
                px.chunks_exact(channels)
                    .flat_map(|p| {
                        if channels == 4 && p[3] == 0 {
                            vec![0; 4]
                        } else {
                            p.to_vec()
                        }
                    })
                    .collect()
            };
            let tolerance = if lossy { 3 } else { 0 };
            assert!(
                close(&visible(&seen.data), &visible(&ours), tolerance),
                "{name}/{n}: the tool shows another picture than this crate decodes"
            );
            if name == "rgba"
                && n == layers.len()
                && std::env::var_os("OXIDEAV_JPEGXL_WRITE_FIXTURES").is_some()
            {
                // Regenerates the committed file once the tool agrees.
                let path = concat!(
                    env!("CARGO_MANIFEST_DIR"),
                    "/tests/fixtures/layers_confirmed.jxl"
                );
                std::fs::write(path, &file).unwrap();
            }
            checked += 1;
        }
    }
    assert_eq!(checked, 24);
    let _ = std::fs::remove_dir_all(&dir);
}

/// The record model played on RGBA8 layers of a decode.
fn play_records(frames: &[Frame], cv: (u32, u32)) -> Vec<Vec<u8>> {
    play(cv, 4, &layers_of(frames))
}

#[cfg(feature = "registry")]
mod registry {
    use std::io::Cursor;
    use std::sync::{Arc, Mutex};

    use oxideav_core::{
        BlobKind, CodecId, CodecParameters, Error, Frame, MetadataBlob, Packet, PixelFormat,
        ReadSeek, RuntimeContext, StreamInfo, TimeBase, VideoFrame,
    };
    use oxideav_jpegxl::demux::{BACKGROUND_COLOR_KEY, CONTAINER_NAME, LOOP_COUNT_KEY, open_muxer};
    use oxideav_jpegxl::layer::{LAYER_BLOB_KIND, LAYER_RECORD_LEN};
    use oxideav_jpegxl::registry::{LAYERS_ON, OPTION_LAYERS};
    use oxideav_jpegxl::{CODEC_ID_STR, register};

    use super::*;

    fn ctx() -> RuntimeContext {
        let mut ctx = RuntimeContext::new();
        register(&mut ctx);
        ctx
    }

    fn kind() -> BlobKind {
        BlobKind::from_static(LAYER_BLOB_KIND)
    }

    fn params(w: u32, h: u32, format: PixelFormat) -> CodecParameters {
        let mut p = CodecParameters::video(CodecId::new(CODEC_ID_STR));
        p.width = Some(w);
        p.height = Some(h);
        p.pixel_format = Some(format);
        p
    }

    #[derive(Clone, Default)]
    struct Shared(Arc<Mutex<Cursor<Vec<u8>>>>);

    impl std::io::Write for Shared {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            self.0.lock().unwrap().write(buf)
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    impl std::io::Seek for Shared {
        fn seek(&mut self, pos: std::io::SeekFrom) -> std::io::Result<u64> {
            self.0.lock().unwrap().seek(pos)
        }
    }

    /// A layer as the frame an encoder is handed: its own planes and
    /// the record blob, canvas words zero.
    fn layer_frame(l: &Layer, format: oxideav_jpegxl::PixelFormat, pts: i64) -> VideoFrame {
        let img =
            JxlImage::packed(l.record.width, l.record.height, format, l.pixels.clone()).unwrap();
        let mut vf: VideoFrame = (&img).into();
        vf.pts = Some(pts);
        vf.set_blobs(vec![MetadataBlob::new(
            kind(),
            l.record.with_canvas(0, 0).to_bytes().to_vec(),
        )]);
        vf
    }

    fn encode_packets(
        ctx: &RuntimeContext,
        p: &CodecParameters,
        frames: Vec<VideoFrame>,
        tb: TimeBase,
        duration: i64,
    ) -> Vec<Packet> {
        let mut enc = ctx.codecs.first_encoder(p).expect("encoder");
        let mut out = Vec::new();
        for vf in frames {
            enc.send_frame(&Frame::Video(vf)).expect("send_frame");
            let mut pkt = enc.receive_packet().expect("packet");
            pkt.time_base = tb;
            pkt.duration = Some(duration);
            out.push(pkt);
        }
        out
    }

    fn mux(
        p: &CodecParameters,
        tb: TimeBase,
        packets: &[Packet],
        metadata: &[(String, String)],
    ) -> oxideav_core::Result<Vec<u8>> {
        let stream = StreamInfo {
            index: 0,
            params: p.clone(),
            time_base: tb,
            start_time: Some(0),
            duration: None,
        };
        let sink = Shared::default();
        let mut muxer = open_muxer(Box::new(sink.clone()), std::slice::from_ref(&stream))?;
        if !metadata.is_empty() {
            muxer.set_metadata(metadata)?;
        }
        muxer.write_header()?;
        for pkt in packets {
            muxer.write_packet(pkt)?;
        }
        muxer.write_trailer()?;
        drop(muxer);
        let bytes = sink.0.lock().unwrap().get_ref().clone();
        Ok(bytes)
    }

    /// The stream, the container metadata, the packets and the frames
    /// of a file.
    type Opened = (
        StreamInfo,
        Vec<(String, String)>,
        Vec<Packet>,
        Vec<VideoFrame>,
    );

    /// Demux and decode `bytes`, with the layer option when `layers`.
    fn open(ctx: &RuntimeContext, bytes: &[u8], layers: bool) -> Opened {
        let reader: Box<dyn ReadSeek> = Box::new(Cursor::new(bytes.to_vec()));
        let mut demux = ctx
            .containers
            .open_demuxer(CONTAINER_NAME, reader, &ctx.codecs)
            .expect("open_demuxer");
        let stream = demux.streams()[0].clone();
        let metadata = demux.metadata().to_vec();
        let mut p = stream.params.clone();
        if layers {
            p.options.insert(OPTION_LAYERS, LAYERS_ON);
        }
        let mut dec = ctx.codecs.first_decoder(&p).expect("decoder");
        let (mut packets, mut frames) = (Vec::new(), Vec::new());
        loop {
            match demux.next_packet() {
                Ok(pkt) => {
                    dec.send_packet(&pkt).expect("send_packet");
                    match dec.receive_frame() {
                        Ok(Frame::Video(vf)) => frames.push(vf),
                        other => panic!("one frame per packet, got {other:?}"),
                    }
                    assert!(matches!(dec.receive_frame(), Err(Error::NeedMore)));
                    packets.push(pkt);
                }
                Err(Error::Eof) => break,
                Err(e) => panic!("next_packet: {e}"),
            }
        }
        (stream, metadata, packets, frames)
    }

    fn value<'a>(metadata: &'a [(String, String)], key: &str) -> Option<&'a str> {
        metadata
            .iter()
            .find(|(k, _)| k == key)
            .map(|(_, v)| v.as_str())
    }

    fn test_layers() -> Vec<Layer> {
        vec![
            layer((0, 0, 36, 28), LayerBlend::Source, LayerDispose::None, 101),
            layer((4, 5, 14, 10), LayerBlend::Over, LayerDispose::None, 102),
            layer(
                (16, 8, 18, 18),
                LayerBlend::Source,
                LayerDispose::Previous,
                103,
            ),
            layer(
                (-3, 14, 30, 9),
                LayerBlend::Over,
                LayerDispose::Background,
                104,
            ),
            layer(
                (9, 9, 9, 9),
                LayerBlend::Over,
                LayerDispose::Unspecified,
                105,
            ),
            layer((20, 2, 12, 20), LayerBlend::Over, LayerDispose::None, 106),
        ]
    }

    /// Encoder (record blobs in) → muxer → demuxer → decoder with the
    /// layer option (record blobs out): the exact record bytes, the
    /// layers' own pixels, the loop count, the timing; and a plain
    /// decode of the same file shows the record model's pictures.
    #[test]
    fn records_travel_through_encoder_muxer_demuxer_decoder() {
        let ctx = ctx();
        let cv = canvas(36, 28);
        let layers = test_layers();
        let tb = TimeBase::new(1, 100);
        let mut p = params(cv.0, cv.1, PixelFormat::Rgba);
        let frames = layers
            .iter()
            .enumerate()
            .map(|(i, l)| layer_frame(l, oxideav_jpegxl::PixelFormat::Rgba, i as i64 * 4))
            .collect();
        let packets = encode_packets(&ctx, &p, frames, tb, 4);
        // Every packet is a still of the canvas that decodes on its own.
        for (pkt, l) in packets.iter().zip(&layers) {
            let i = info(&pkt.data).unwrap();
            assert_eq!((i.width, i.height, i.frames), (cv.0, cv.1, 1));
            let alone = play(cv, 4, std::slice::from_ref(l));
            assert_eq!(
                oxideav_jpegxl::decode(&pkt.data)
                    .unwrap()
                    .as_bytes()
                    .unwrap(),
                &alone[0][..]
            );
        }
        p.options.insert(LOOP_COUNT_KEY, "5");
        let file = mux(&p, tb, &packets, &[]).unwrap();

        let (stream, metadata, pkts, got) = open(&ctx, &file, true);
        assert_eq!(
            (stream.params.width, stream.params.height),
            (Some(cv.0), Some(cv.1))
        );
        assert_eq!(stream.time_base, tb);
        assert_eq!(value(&metadata, LOOP_COUNT_KEY), Some("5"));
        // An alpha channel: the canvas starts transparent, which is
        // the default background and is not stated.
        assert_eq!(value(&metadata, BACKGROUND_COLOR_KEY), None);
        assert_eq!(got.len(), layers.len());
        for (n, ((vf, l), pkt)) in got.iter().zip(&layers).zip(&pkts).enumerate() {
            assert_eq!(pkt.duration, Some(4), "packet {n}");
            assert_eq!(pkt.pts, Some(n as i64 * 4));
            let blob = vf.blob(&kind()).expect("a record on every frame");
            assert_eq!(blob.data.len(), LAYER_RECORD_LEN);
            let mut want = l.record.with_canvas(0, 0);
            want = match (n == layers.len() - 1, want.dispose) {
                // The last frame's disposal is not in the file; an
                // unstated one reads as "stays".
                (true, _) | (false, LayerDispose::Unspecified) => {
                    want.with_dispose(LayerDispose::None)
                }
                _ => want,
            };
            assert_eq!(blob.data, want.to_bytes(), "record bytes of layer {n}");
            assert_eq!(vf.image_planes()[0].data, l.pixels, "pixels of layer {n}");
            assert_eq!(
                vf.image_planes()[0].stride,
                l.record.width as usize * 4,
                "the planes hold the layer's own size"
            );
        }
        // Exact bytes of one record, as the gateway documents them.
        assert_eq!(
            got[2].blob(&kind()).unwrap().data,
            [
                1, 3, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 16, 0, 0, 0, 8, 0, 0, 0, 18, 0, 0, 0, 18, 0, 0,
                0
            ]
        );
        assert_eq!(
            got[3].blob(&kind()).unwrap().data,
            [
                1, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0xFD, 0xFF, 0xFF, 0xFF, 14, 0, 0, 0, 30, 0, 0,
                0, 9, 0, 0, 0
            ]
        );

        // The default decode is unchanged: whole canvases, no record.
        let (_, _, _, plain) = open(&ctx, &file, false);
        let want = play(cv, 4, &layers);
        assert_eq!(plain.len(), want.len());
        for (n, (vf, w)) in plain.iter().zip(&want).enumerate() {
            assert!(vf.blob(&kind()).is_none());
            assert_eq!(vf.image_planes()[0].data, *w, "composed frame {n}");
        }
    }

    /// The codec declares the kinds it embeds, and the options it
    /// takes.
    #[test]
    fn the_codec_declares_the_layer_blob_and_the_loop_count() {
        let ctx = ctx();
        let id = CodecId::new(CODEC_ID_STR);
        let caps = &ctx.codecs.implementations(&id)[0].caps;
        assert!(caps.embedded_blob_kinds.contains(&kind()));
        assert!(caps.embedded_blob_kinds.contains(&BlobKind::ICC));
        let schema = ctx.codecs.encoder_options_schema(&id).unwrap();
        assert!(schema.iter().any(|f| f.name == LOOP_COUNT_KEY));
        // The decoder option is validated.
        let mut p = params(4, 4, PixelFormat::Rgba);
        p.options.insert(OPTION_LAYERS, "sometimes");
        assert!(matches!(
            ctx.codecs.first_decoder(&p),
            Err(Error::InvalidData(_))
        ));
        for v in ["true", "1", "false", "0"] {
            let mut p = params(4, 4, PixelFormat::Rgba);
            p.options.insert(OPTION_LAYERS, v);
            assert!(ctx.codecs.first_decoder(&p).is_ok(), "layers={v}");
        }
    }

    /// The loop count: the muxer's stream option (and the encoder
    /// option, which hands it on with the output parameters) in, the
    /// demuxer's metadata key out — plays, `0` = forever.
    #[test]
    fn loop_count_through_the_muxer_and_the_demuxer() {
        let ctx = ctx();
        let tb = TimeBase::new(1, 1000);
        let base = params(8, 6, PixelFormat::Rgb24);
        let frames = || -> Vec<VideoFrame> {
            (0..2u8)
                .map(|i| {
                    let img = JxlImage::from_rgb8(8, 6, vec![i * 90 + 10; 8 * 6 * 3]).unwrap();
                    let mut vf: VideoFrame = (&img).into();
                    vf.pts = Some(i64::from(i) * 50);
                    vf
                })
                .collect()
        };
        let packets = encode_packets(&ctx, &base, frames(), tb, 50);
        for (option, want) in [
            (None, 0u32),
            (Some("0"), 0),
            (Some("1"), 1),
            (Some("3"), 3),
            (Some("65536"), 65536),
            (Some("4294967295"), u32::MAX),
        ] {
            let mut p = base.clone();
            if let Some(v) = option {
                p.options.insert(LOOP_COUNT_KEY, v);
            }
            let file = mux(&p, tb, &packets, &[]).unwrap();
            assert_eq!(info(&file).unwrap().animation.unwrap().loops, want);
            let (_, metadata, _, _) = open(&ctx, &file, false);
            assert_eq!(
                value(&metadata, LOOP_COUNT_KEY),
                Some(want.to_string().as_str())
            );
        }
        for bad in ["-1", "forever", "", "4294967296"] {
            let mut p = base.clone();
            p.options.insert(LOOP_COUNT_KEY, bad);
            assert!(
                matches!(mux(&p, tb, &packets, &[]), Err(Error::InvalidData(_))),
                "loop_count={bad:?}"
            );
        }
        // The encoder takes the option and hands it on.
        let mut p = base.clone();
        p.options.insert(LOOP_COUNT_KEY, "4");
        let enc = ctx.codecs.first_encoder(&p).expect("encoder");
        let out = enc.output_params().clone();
        assert_eq!(out.options.get(LOOP_COUNT_KEY), Some("4"));
        let packets = encode_packets(&ctx, &p, frames(), tb, 50);
        let file = mux(&out, tb, &packets, &[]).unwrap();
        assert_eq!(info(&file).unwrap().animation.unwrap().loops, 4);
        p.options.insert(LOOP_COUNT_KEY, "many");
        assert!(ctx.codecs.first_encoder(&p).is_err());
        // A still has no animation header and states no loop count.
        let still = mux(&base, tb, &packets[..1], &[]).unwrap();
        let (_, metadata, _, _) = open(&ctx, &still, false);
        assert_eq!(value(&metadata, LOOP_COUNT_KEY), None);
        assert_eq!(value(&metadata, BACKGROUND_COLOR_KEY), None);
    }

    /// The background: implied (zero samples) unless the muxer is told
    /// another colour, which becomes the canvas under every layer and
    /// what a background disposal returns to.
    #[test]
    fn background_colour_through_the_muxer_and_the_demuxer() {
        let ctx = ctx();
        let tb = TimeBase::new(1, 100);
        let cv = canvas(16, 12);
        // Without alpha the canvas starts opaque black, and says so.
        let p = params(cv.0, cv.1, PixelFormat::Rgb24);
        let rgb_layer = |rect: (i32, i32, u32, u32), dispose, seed: u32| Layer {
            record: LayerRecord::new(rect.2, rect.3)
                .with_offset(rect.0, rect.1)
                .with_blend(LayerBlend::Source)
                .with_dispose(dispose),
            pixels: (0..rect.2 * rect.3 * 3)
                .map(|i| noise(seed, i) as u8 | 1)
                .collect(),
        };
        let layers = vec![
            rgb_layer((2, 2, 8, 6), LayerDispose::Background, 1),
            rgb_layer((6, 4, 9, 7), LayerDispose::None, 2),
            rgb_layer((0, 0, 4, 4), LayerDispose::None, 3),
        ];
        let frames = |ls: &[Layer]| -> Vec<VideoFrame> {
            ls.iter()
                .enumerate()
                .map(|(i, l)| layer_frame(l, oxideav_jpegxl::PixelFormat::Rgb24, i as i64 * 3))
                .collect()
        };
        let packets = encode_packets(&ctx, &p, frames(&layers), tb, 3);
        let file = mux(&p, tb, &packets, &[]).unwrap();
        let (_, metadata, _, got) = open(&ctx, &file, true);
        assert_eq!(value(&metadata, BACKGROUND_COLOR_KEY), Some("#000000ff"));
        let want = play(cv, 3, &layers);
        let (_, _, _, plain) = open(&ctx, &file, false);
        for (n, (vf, w)) in plain.iter().zip(&want).enumerate() {
            assert_eq!(vf.image_planes()[0].data, *w, "composed frame {n}");
        }
        let records: Vec<LayerRecord> = got
            .iter()
            .map(|vf| LayerRecord::from_bytes(&vf.blob(&kind()).unwrap().data).unwrap())
            .collect();
        assert_eq!(records[0].dispose, LayerDispose::Background);
        assert_eq!((records[0].x, records[0].y), (2, 2));
        assert_eq!(got[1].image_planes()[0].data, layers[1].pixels);

        // The muxer carries the key; the implied colour changes nothing.
        let stream = StreamInfo {
            index: 0,
            params: p.clone(),
            time_base: tb,
            start_time: Some(0),
            duration: None,
        };
        let muxer = open_muxer(Box::new(Shared::default()), std::slice::from_ref(&stream)).unwrap();
        assert!(muxer.carries_metadata_key(BACKGROUND_COLOR_KEY));
        assert!(!muxer.carries_metadata_key("title"));
        drop(muxer);
        let pair = |v: &str| vec![(BACKGROUND_COLOR_KEY.to_string(), v.to_string())];
        assert_eq!(mux(&p, tb, &packets, &pair("#000000ff")).unwrap(), file);
        assert_eq!(mux(&p, tb, &packets, &pair("#00000000")).unwrap(), file);
        assert!(matches!(
            mux(&p, tb, &packets, &pair("teal")),
            Err(Error::InvalidData(_))
        ));

        // Another colour is the canvas under the layers and what the
        // disposal returns to.
        let coloured = mux(&p, tb, &packets, &pair("#3366cc")).unwrap();
        let (_, _, pkts, shown) = open(&ctx, &coloured, false);
        assert_eq!((pkts.len(), shown.len()), (3, 3));
        let mut canvas_px: Vec<u8> = [0x33u8, 0x66, 0xCC].repeat((cv.0 * cv.1) as usize);
        let draw = |canvas_px: &mut Vec<u8>, l: &Layer| {
            for fy in 0..l.record.height {
                for fx in 0..l.record.width {
                    let (x, y) = (l.record.x as u32 + fx, l.record.y as u32 + fy);
                    let s = &l.pixels[((fy * l.record.width + fx) * 3) as usize..][..3];
                    canvas_px[((y * cv.0 + x) * 3) as usize..][..3].copy_from_slice(s);
                }
            }
        };
        let mut first = canvas_px.clone();
        draw(&mut first, &layers[0]);
        assert_eq!(shown[0].image_planes()[0].data, first);
        // Disposed to the background, then the next two stay.
        draw(&mut canvas_px, &layers[1]);
        assert_eq!(shown[1].image_planes()[0].data, canvas_px);
        draw(&mut canvas_px, &layers[2]);
        assert_eq!(shown[2].image_planes()[0].data, canvas_px);
        // Its layers still play to the same pictures.
        let (_, _, _, got) = open(&ctx, &coloured, true);
        assert_eq!(got.len(), 3);
    }

    /// Frames without a record: the muxer writes what it always wrote.
    #[test]
    fn packets_without_a_record_are_whole_canvases_that_replace() {
        let ctx = ctx();
        let tb = TimeBase::new(1, 100);
        let p = params(12, 10, PixelFormat::Rgba);
        let pictures: Vec<Vec<u8>> = (0..3).map(|i| rgba(12, 10, 200 + i, true)).collect();
        let frames = pictures
            .iter()
            .enumerate()
            .map(|(i, px)| {
                let img = JxlImage::from_rgba8(12, 10, px.clone()).unwrap();
                let mut vf: VideoFrame = (&img).into();
                vf.pts = Some(i as i64 * 2);
                vf
            })
            .collect();
        let packets = encode_packets(&ctx, &p, frames, tb, 2);
        let file = mux(&p, tb, &packets, &[]).unwrap();
        for f in decode_all_with(&file, &DecodeOptions::new().with_coalesce(false)).unwrap() {
            assert_eq!(
                (f.x, f.y, f.image.width(), f.image.height()),
                (0, 0, 12, 10)
            );
        }
        let (_, _, _, got) = open(&ctx, &file, true);
        for (vf, px) in got.iter().zip(&pictures) {
            assert_eq!(vf.image_planes()[0].data, *px);
            let r = LayerRecord::from_bytes(&vf.blob(&kind()).unwrap().data).unwrap();
            assert_eq!(
                r,
                LayerRecord::new(12, 10)
                    .with_blend(LayerBlend::Source)
                    .with_dispose(LayerDispose::None)
            );
        }
    }

    /// Lossy (VarDCT) layers through the registry: the muxer re-times
    /// cropped, blended VarDCT frames and clears with a VarDCT frame.
    #[test]
    fn lossy_layers_through_the_registry() {
        let ctx = ctx();
        let cv = canvas(64, 48);
        let tb = TimeBase::new(1, 100);
        let mut p = params(cv.0, cv.1, PixelFormat::Rgba);
        p.options.insert("quality", "90");
        let smooth = |w: u32, h: u32, seed: u32| -> Vec<u8> {
            (0..w * h)
                .flat_map(|i| {
                    let (x, y) = (i % w, i / w);
                    [
                        (x * 3 + seed * 30) as u8,
                        (y * 4 + seed * 11) as u8,
                        ((x + y) * 2) as u8,
                        255,
                    ]
                })
                .collect()
        };
        let mut layers = vec![
            layer((0, 0, 64, 48), LayerBlend::Source, LayerDispose::None, 0),
            layer(
                (8, 8, 32, 24),
                LayerBlend::Over,
                LayerDispose::Background,
                0,
            ),
            layer(
                (20, 16, 40, 30),
                LayerBlend::Over,
                LayerDispose::Previous,
                0,
            ),
            layer((4, 30, 24, 16), LayerBlend::Source, LayerDispose::None, 0),
        ];
        for (i, l) in layers.iter_mut().enumerate() {
            l.pixels = smooth(l.record.width, l.record.height, i as u32);
        }
        let frames = layers
            .iter()
            .enumerate()
            .map(|(i, l)| layer_frame(l, oxideav_jpegxl::PixelFormat::Rgba, i as i64 * 5))
            .collect();
        let packets = encode_packets(&ctx, &p, frames, tb, 5);
        let file = mux(&p, tb, &packets, &[]).unwrap();
        assert!(info(&file).unwrap().xyb_encoded);
        let want = play(cv, 4, &layers);
        let (_, _, _, plain) = open(&ctx, &file, false);
        assert_eq!(plain.len(), want.len());
        for (n, (vf, w)) in plain.iter().zip(&want).enumerate() {
            assert!(
                close(&vf.image_planes()[0].data, w, 24),
                "composed frame {n}"
            );
        }
        let (_, _, _, got) = open(&ctx, &file, true);
        let records: Vec<LayerRecord> = got
            .iter()
            .map(|vf| LayerRecord::from_bytes(&vf.blob(&kind()).unwrap().data).unwrap())
            .collect();
        for (n, (r, l)) in records.iter().zip(&layers).enumerate() {
            assert_eq!(
                (r.x, r.y, r.width, r.height, r.blend),
                (
                    l.record.x,
                    l.record.y,
                    l.record.width,
                    l.record.height,
                    l.record.blend
                ),
                "layer {n}"
            );
            assert!(close(&got[n].image_planes()[0].data, &l.pixels, 24));
        }
        assert_eq!(records[1].dispose, LayerDispose::Background);
        assert_eq!(records[2].dispose, LayerDispose::Previous);
    }

    #[test]
    fn hostile_records_are_refused_by_the_encoder() {
        let ctx = ctx();
        let p = params(10, 10, PixelFormat::Rgba);
        let l = layer((1, 1, 4, 4), LayerBlend::Over, LayerDispose::None, 9);
        let send = |blob: Vec<u8>, pixels: Vec<u8>| {
            let img = JxlImage::packed(4, 4, oxideav_jpegxl::PixelFormat::Rgba, pixels).unwrap();
            let mut vf: VideoFrame = (&img).into();
            vf.set_blobs(vec![MetadataBlob::new(kind(), blob)]);
            let mut enc = ctx.codecs.first_encoder(&p).expect("encoder");
            enc.send_frame(&Frame::Video(vf))
        };
        let good = l.record.to_bytes().to_vec();
        assert!(send(good.clone(), l.pixels.clone()).is_ok());
        // Not a record.
        for bad in [
            good[..27].to_vec(),
            [good.as_slice(), &[0]].concat(),
            vec![0xFF; 28],
            vec![9],
        ] {
            assert!(matches!(
                send(bad, l.pixels.clone()),
                Err(Error::InvalidData(_))
            ));
        }
        // Another canvas than the stream's.
        assert!(matches!(
            send(
                l.record.with_canvas(11, 10).to_bytes().to_vec(),
                l.pixels.clone()
            ),
            Err(Error::InvalidData(_))
        ));
        // A record larger than the planes handed over.
        assert!(
            send(
                LayerRecord::new(40, 40).to_bytes().to_vec(),
                l.pixels.clone()
            )
            .is_err()
        );
        assert!(
            send(
                LayerRecord::new(u32::MAX, u32::MAX).to_bytes().to_vec(),
                l.pixels.clone()
            )
            .is_err()
        );
        // An offset no frame header holds.
        assert!(
            send(
                l.record.with_offset(i32::MIN, i32::MAX).to_bytes().to_vec(),
                l.pixels.clone()
            )
            .is_err()
        );
    }
}
