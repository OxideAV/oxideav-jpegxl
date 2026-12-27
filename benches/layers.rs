//! Animation timing: full-canvas frames (the default paths) against
//! layered frames (sub-rectangles with a layer record).
//!
//! ```text
//! cargo bench --bench layers -- [size] [frames] [runs]
//!   size    canvas side in pixels (default 256)
//!   frames  pictures in the animation (default 12)
//!   runs    repetitions the median is taken over (default 5)
//! ```
//!
//! One line per operation: median wall time, heap allocations made and
//! the peak of live heap bytes during one run (a counting allocator).
//! The `full` lines are the paths every caller had before layers
//! existed — a change to the layer code must leave them where they
//! were; the `layers` lines are the opt-in paths.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use oxideav_jpegxl::layer::{LayerBlend, LayerDispose, LayerRecord};
use oxideav_jpegxl::{DecodeOptions, EncodeOptions, Frame, JxlImage, decode_all_with, encode_all};

struct Counting;

static LIVE: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);
static CALLS: AtomicUsize = AtomicUsize::new(0);

fn note(grown: usize) {
    CALLS.fetch_add(1, Ordering::Relaxed);
    let now = LIVE.fetch_add(grown, Ordering::Relaxed) + grown;
    PEAK.fetch_max(now, Ordering::Relaxed);
}

// SAFETY: every call is forwarded unchanged to the system allocator;
// the counters only observe sizes.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        note(layout.size());
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        LIVE.fetch_sub(layout.size(), Ordering::Relaxed);
        unsafe { System.dealloc(ptr, layout) }
    }
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        note(layout.size());
        unsafe { System.alloc_zeroed(layout) }
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        note(new_size);
        let moved = unsafe { System.realloc(ptr, layout, new_size) };
        LIVE.fetch_sub(layout.size(), Ordering::Relaxed);
        moved
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

fn hash(x: u32, y: u32, seed: u32) -> u32 {
    let mut h = x
        .wrapping_mul(0x9E37_79B9)
        .wrapping_add(y.wrapping_mul(0x85EB_CA6B))
        .wrapping_add(seed.wrapping_mul(0xC2B2_AE35));
    h ^= h >> 15;
    h = h.wrapping_mul(0x2C1B_3C6D);
    h ^ (h >> 12)
}

/// The animation's canvases: a smooth textured ground with a square
/// that moves a few pixels per picture — what an optimiser turns into
/// small sub-rectangles.
fn canvases(size: u32, frames: u32) -> Vec<Vec<u8>> {
    let side = (size / 6).max(2);
    (0..frames)
        .map(|f| {
            let (bx, by) = (
                (f * 5) % (size - side).max(1),
                (f * 3) % (size - side).max(1),
            );
            let mut data = Vec::with_capacity((size * size * 4) as usize);
            for y in 0..size {
                for x in 0..size {
                    let inside = x >= bx && x < bx + side && y >= by && y < by + side;
                    let px = if inside {
                        let n = (hash(x - bx, y - by, 7) & 31) as u8;
                        [200 + n, 40 + n, 90, 255]
                    } else {
                        let n = (hash(x / 4, y / 4, 1) & 15) as u8;
                        [(x * 255 / size) as u8, (y * 255 / size) as u8, 60 + n, 255]
                    };
                    data.extend_from_slice(&px);
                }
            }
            data
        })
        .collect()
}

fn measure<T>(label: &str, runs: usize, mut op: impl FnMut() -> T) -> T {
    let mut times = Vec::with_capacity(runs);
    let mut calls = 0;
    let mut peak = 0;
    let mut last = None;
    for _ in 0..runs {
        drop(last.take());
        let live = LIVE.load(Ordering::Relaxed);
        PEAK.store(live, Ordering::Relaxed);
        let before = CALLS.load(Ordering::Relaxed);
        let t = Instant::now();
        let out = op();
        times.push(t.elapsed().as_secs_f64() * 1e3);
        calls = CALLS.load(Ordering::Relaxed) - before;
        peak = PEAK.load(Ordering::Relaxed) - live;
        last = Some(out);
    }
    times.sort_by(f64::total_cmp);
    println!(
        "{label:<34} {:>9.2} ms  {calls:>8} allocs  peak {:>8.2} MiB",
        times[times.len() / 2],
        peak as f64 / (1024.0 * 1024.0)
    );
    last.expect("at least one run")
}

fn main() {
    let args: Vec<String> = std::env::args()
        .skip(1)
        .filter(|a| !a.starts_with("--"))
        .collect();
    let arg = |i: usize, d: u32| args.get(i).and_then(|a| a.parse().ok()).unwrap_or(d);
    let (size, count) = (arg(0, 256).max(16), arg(1, 12).max(2));
    let runs = arg(2, 5).max(1) as usize;
    let pictures = canvases(size, count);
    let full: Vec<Frame> = pictures
        .iter()
        .map(|p| {
            Frame::new(JxlImage::from_rgba8(size, size, p.clone()).expect("geometry"))
                .with_delay(Duration::from_millis(40))
        })
        .collect();
    let opts = EncodeOptions::new();
    println!("{size}x{size} RGBA, {count} frames, lossless, serial");
    let file = measure("encode full canvases", runs, || {
        encode_all(&full, &opts).expect("encode")
    });
    println!("  {} bytes", file.len());
    let decode = DecodeOptions::new();
    let frames = measure("decode full (default)", runs, || {
        decode_all_with(&file, &decode).expect("decode")
    });
    assert_eq!(frames.len(), count as usize);
    // The same animation as layers: each picture cut to the rectangle
    // that differs from the one before.
    let mut layered = vec![full[0].clone()];
    for pair in pictures.windows(2) {
        let (x, y, w, h) = changed(&pair[0], &pair[1], size);
        let mut data = Vec::with_capacity((w * h * 4) as usize);
        for row in y..y + h {
            let at = ((row * size + x) * 4) as usize;
            data.extend_from_slice(&pair[1][at..at + (w * 4) as usize]);
        }
        layered.push(
            Frame::new(JxlImage::from_rgba8(w, h, data).expect("geometry"))
                .with_delay(Duration::from_millis(40))
                .with_layer(
                    LayerRecord::new(w, h)
                        .with_offset(x as i32, y as i32)
                        .with_blend(LayerBlend::Source)
                        .with_dispose(LayerDispose::None),
                ),
        );
    }
    let layer_file = measure("encode layers", runs, || {
        encode_all(&layered, &opts).expect("encode")
    });
    println!("  {} bytes", layer_file.len());
    let composed = measure("decode layered file (default)", runs, || {
        decode_all_with(&layer_file, &decode).expect("decode")
    });
    for (a, b) in composed.iter().zip(&frames) {
        assert_eq!(a.image.as_bytes(), b.image.as_bytes());
    }
    let on = DecodeOptions::new().with_layers(true);
    let layers = measure("decode layered file (layers)", runs, || {
        decode_all_with(&layer_file, &on).expect("decode")
    });
    assert_eq!(layers.len(), count as usize);
    measure("decode full file (layers)", runs, || {
        decode_all_with(&file, &on).expect("decode")
    });
}

/// The smallest rectangle outside which two RGBA canvases agree.
fn changed(a: &[u8], b: &[u8], size: u32) -> (u32, u32, u32, u32) {
    let (mut x0, mut y0, mut x1, mut y1) = (size, size, 0, 0);
    for y in 0..size {
        for x in 0..size {
            let at = ((y * size + x) * 4) as usize;
            if a[at..at + 4] != b[at..at + 4] {
                x0 = x0.min(x);
                x1 = x1.max(x + 1);
                y0 = y0.min(y);
                y1 = y1.max(y + 1);
            }
        }
    }
    if x1 <= x0 {
        (0, 0, 1, 1)
    } else {
        (x0, y0, x1 - x0, y1 - y0)
    }
}
