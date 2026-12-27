//! The layer record of an animation frame: where the frame sits on
//! the image canvas, how it is drawn onto it and what happens to its
//! rectangle afterwards.
//!
//! This is the `image-layer` record of the `oxideav-image` gateway
//! (`LayerRecord` in its `layer` module, where the model and the wire
//! form are defined); this crate does not depend on the gateway and
//! reads / writes the 28 bytes itself. Through the registry the record
//! travels as a frame metadata blob of kind [`LAYER_BLOB_KIND`]; in the
//! framework-free API it is [`Frame::layer`](crate::Frame::layer).
//!
//! # How JPEG XL maps onto the record
//!
//! A JPEG XL frame (ISO/IEC 18181-1 Table F.2) is a rectangle
//! (`have_crop`: signed `x0` / `y0`, `width`, `height`) blended with a
//! mode of Table F.8 over *any* of four saved canvases
//! (`Reference[blending_info.source]`), and the result is optionally
//! saved in one of them (`save_as_reference`). The record has one
//! canvas, two blend modes and three disposals, so:
//!
//! | record | written as | read from |
//! |---|---|---|
//! | offset, own size | `have_crop` + `x0` / `y0` / `width` / `height` (no crop when the frame is exactly the canvas) | the same fields |
//! | [`LayerBlend::Source`] | `kReplace` on the colour channels and on alpha | `kReplace` on both |
//! | [`LayerBlend::Over`] | `kBlend` on both when the image has alpha (straight alpha), `kReplace` when it has none (the two are then the same) | `kBlend` on both with straight alpha |
//! | [`LayerDispose::None`] / `Unspecified` | the frame is saved (`save_as_reference = 1`) and the next frame blends over it (`source = 1`) | the next frame blends over the canvas this frame left |
//! | [`LayerDispose::Previous`] | the frame is not saved; the next frame blends over what this one was drawn on | the next frame blends over the canvas this frame was drawn on |
//! | [`LayerDispose::Background`] | the frame is not saved and a zero-duration `kReplace` frame of background samples over its rectangle follows, saved for the next frame | such a clearing frame between the two, or a full-canvas frame followed by one that blends over an empty canvas |
//!
//! The canvas starts as all-zero samples: transparent black with an
//! alpha channel, opaque black without one — the animation's implied
//! background.
//!
//! # What the record cannot hold
//!
//! `kAdd`, `kMul` and `kMulAdd` blending, premultiplied-alpha `kBlend`,
//! a colour mode that differs from the alpha channel's, blending over
//! a canvas other than the three the disposals name, and frames of an
//! image with a non-identity orientation have no record form. The
//! layer decode mode
//! ([`DecodeOptions::layers`](crate::DecodeOptions::layers)) then hands
//! out the *composed* picture instead — the smallest rectangle of it
//! that differs from the canvas the record model has at that point, as
//! a [`LayerBlend::Source`] layer — so playing the layers always shows
//! the pictures the file shows.
//!
//! A zero-duration frame that is not the last one is never presented
//! (Table F.2 `duration`): it is a layer of the next presented picture.
//! The layer mode keeps one layer per *presented* frame, so such a
//! group comes out as one layer (the changed rectangle of its
//! composite) unless it is a clearing frame, which becomes the
//! [`LayerDispose::Background`] of the frame before it.

/// Metadata-blob kind of the record (the gateway's `LayerRecord::KIND`).
pub const LAYER_BLOB_KIND: &str = "image-layer";

/// Length of the record's wire form.
pub const LAYER_RECORD_LEN: usize = 28;

/// What happens to a frame's rectangle once its delay has elapsed.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum LayerDispose {
    /// Not stated; acts as [`None`](Self::None). Wire code 0.
    #[default]
    Unspecified,
    /// The frame stays on the canvas. Wire code 1.
    None,
    /// The rectangle returns to the background. Wire code 2.
    Background,
    /// The rectangle returns to what it held before the frame. Wire
    /// code 3.
    Previous,
}

/// How a frame's samples are combined with the canvas under it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum LayerBlend {
    /// Alpha-composited over the canvas (straight alpha). Wire code 0.
    #[default]
    Over,
    /// Replaces the rectangle, alpha included. Wire code 1.
    Source,
}

/// One frame's layer fields.
///
/// Wire form ([`to_bytes`](Self::to_bytes), 28 bytes, little-endian):
///
/// | bytes | field |
/// |---|---|
/// | 0 | version, `1` |
/// | 1 | disposal: `0` unspecified, `1` none, `2` background, `3` previous |
/// | 2 | blending: `0` over, `1` source |
/// | 3 | reserved, `0` |
/// | 4..8, 8..12 | canvas width, height (`u32`; `0` = the stream's) |
/// | 12..16, 16..20 | offset x, y (`i32`) |
/// | 20..24, 24..28 | frame width, height (`u32`) |
///
/// `#[non_exhaustive]`: build it with [`new`](Self::new) and the
/// `with_*` builders.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub struct LayerRecord {
    /// Canvas width; `0` = the stream's (the image size).
    pub canvas_width: u32,
    /// Canvas height; `0` = the stream's.
    pub canvas_height: u32,
    /// Column of the frame's left edge on the canvas (may be negative).
    pub x: i32,
    /// Row of the frame's top edge on the canvas (may be negative).
    pub y: i32,
    /// The frame's own width in pixels.
    pub width: u32,
    /// The frame's own height in pixels.
    pub height: u32,
    /// What happens to the rectangle after the delay.
    pub dispose: LayerDispose,
    /// How the frame is combined with the canvas.
    pub blend: LayerBlend,
}

impl LayerRecord {
    /// A `width × height` frame at `+0+0` of the stream's canvas,
    /// [`LayerDispose::Unspecified`], [`LayerBlend::Over`].
    pub fn new(width: u32, height: u32) -> Self {
        Self {
            canvas_width: 0,
            canvas_height: 0,
            x: 0,
            y: 0,
            width,
            height,
            dispose: LayerDispose::Unspecified,
            blend: LayerBlend::Over,
        }
    }

    /// The same record at `(x, y)`.
    pub fn with_offset(mut self, x: i32, y: i32) -> Self {
        self.x = x;
        self.y = y;
        self
    }

    /// The same record on a `width × height` canvas (`0` = the
    /// stream's).
    pub fn with_canvas(mut self, width: u32, height: u32) -> Self {
        self.canvas_width = width;
        self.canvas_height = height;
        self
    }

    /// The same record with another disposal.
    pub fn with_dispose(mut self, dispose: LayerDispose) -> Self {
        self.dispose = dispose;
        self
    }

    /// The same record with another blending.
    pub fn with_blend(mut self, blend: LayerBlend) -> Self {
        self.blend = blend;
        self
    }

    /// The wire form.
    pub fn to_bytes(&self) -> [u8; LAYER_RECORD_LEN] {
        let mut out = [0u8; LAYER_RECORD_LEN];
        out[0] = 1;
        out[1] = match self.dispose {
            LayerDispose::Unspecified => 0,
            LayerDispose::None => 1,
            LayerDispose::Background => 2,
            LayerDispose::Previous => 3,
        };
        out[2] = u8::from(self.blend == LayerBlend::Source);
        out[4..8].copy_from_slice(&self.canvas_width.to_le_bytes());
        out[8..12].copy_from_slice(&self.canvas_height.to_le_bytes());
        out[12..16].copy_from_slice(&self.x.to_le_bytes());
        out[16..20].copy_from_slice(&self.y.to_le_bytes());
        out[20..24].copy_from_slice(&self.width.to_le_bytes());
        out[24..28].copy_from_slice(&self.height.to_le_bytes());
        out
    }

    /// Read the wire form. `None` for another length or version, an
    /// unknown disposal or blending code, a non-zero reserved byte or
    /// a frame with a zero side.
    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        let b: &[u8; LAYER_RECORD_LEN] = bytes.try_into().ok()?;
        if b[0] != 1 || b[1] > 3 || b[2] > 1 || b[3] != 0 {
            return None;
        }
        let word = |i: usize| [b[i], b[i + 1], b[i + 2], b[i + 3]];
        let (width, height) = (u32::from_le_bytes(word(20)), u32::from_le_bytes(word(24)));
        if width == 0 || height == 0 {
            return None;
        }
        Some(Self {
            canvas_width: u32::from_le_bytes(word(4)),
            canvas_height: u32::from_le_bytes(word(8)),
            x: i32::from_le_bytes(word(12)),
            y: i32::from_le_bytes(word(16)),
            width,
            height,
            dispose: match b[1] {
                1 => LayerDispose::None,
                2 => LayerDispose::Background,
                3 => LayerDispose::Previous,
                _ => LayerDispose::Unspecified,
            },
            blend: if b[2] == 1 {
                LayerBlend::Source
            } else {
                LayerBlend::Over
            },
        })
    }
}

/// The intersection of a signed rectangle with a `cw × ch` canvas.
pub(crate) fn clip_rect(
    x: i32,
    y: i32,
    w: u32,
    h: u32,
    cw: u32,
    ch: u32,
) -> Option<(u32, u32, u32, u32)> {
    let (x0, y0) = (i64::from(x).max(0), i64::from(y).max(0));
    let x1 = (i64::from(x) + i64::from(w)).min(i64::from(cw));
    let y1 = (i64::from(y) + i64::from(h)).min(i64::from(ch));
    (x1 > x0 && y1 > y0).then(|| (x0 as u32, y0 as u32, (x1 - x0) as u32, (y1 - y0) as u32))
}

/// A rectangle on the canvas: `(x, y, width, height)`.
pub(crate) type CanvasRect = (u32, u32, u32, u32);

/// What the frame-array walk knows about one frame of the image when
/// it asks [`LayerTracker::step`] how to hand it out.
pub(crate) struct LayerFacts {
    /// `Reference[]` slot the frame blends over.
    pub source: usize,
    /// The composed frame does not depend on its source (it replaces
    /// every channel of the whole canvas).
    pub resets_canvas: bool,
    /// The frame is recorded as `Reference[save_slot]` after blending.
    pub can_reference: bool,
    pub save_slot: usize,
    /// The recording is of the samples before the colour transform:
    /// not a canvas a later frame can blend over.
    pub saved_before_ct: bool,
    /// The frame's rectangle clipped to the canvas.
    pub rect: Option<CanvasRect>,
    /// `duration > 0 || is_last`.
    pub presented: bool,
    /// The record blending that draws the frame's own samples the way
    /// the file blends them; `None` when the record has no such mode.
    pub blend: Option<LayerBlend>,
    /// A `kReplace` frame whose samples are all zero.
    pub clears: bool,
}

/// How a presented frame is handed out in the layer decode mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum LayerVerdict {
    /// Not presented: part of a later picture.
    Hidden,
    /// The frame's own samples at its own rectangle, drawn with this
    /// blending.
    Own(LayerBlend),
    /// The record model cannot draw this frame: the changed rectangle
    /// of the composed picture replaces the canvas.
    Composite,
}

/// The layer shown last, in the record model's terms.
#[derive(Debug, Clone, Copy)]
struct Shown {
    /// Canvas after the layer.
    after: u32,
    /// Canvas the layer was drawn on.
    before: u32,
    /// The layer's rectangle on the canvas.
    rect: Option<CanvasRect>,
}

/// Follows which canvas every `Reference[]` slot holds while the frame
/// array is walked, and decides for each presented frame whether the
/// record model — one canvas, a disposal per layer — reaches the canvas
/// the frame blends over (see the module docs for the mapping).
///
/// Canvases are numbered: `0` is the empty one (all samples zero),
/// every composed frame gets a new number, and a canvas made by a
/// clearing frame is remembered as "that canvas with this rectangle
/// emptied".
pub(crate) struct LayerTracker {
    canvas: (u32, u32),
    next: u32,
    slots: [u32; 4],
    /// `(canvas, the canvas it was cleared from, cleared rectangle)`.
    cleared: Vec<(u32, u32, CanvasRect)>,
    shown: Option<Shown>,
    /// Rectangle of a clearing frame met since the layer shown last.
    /// Emptying a rectangle that was empty before the layer gives the
    /// canvas the layer was drawn on: the clearing frame tells a
    /// background disposal from a "previous" one.
    cleared_since: Option<CanvasRect>,
}

impl LayerTracker {
    pub(crate) fn new(canvas_width: u32, canvas_height: u32) -> Self {
        Self {
            canvas: (canvas_width, canvas_height),
            next: 1,
            slots: [0; 4],
            cleared: Vec::new(),
            shown: None,
            cleared_since: None,
        }
    }

    fn fresh(&mut self) -> u32 {
        let id = self.next;
        self.next = self.next.saturating_add(1);
        id
    }

    fn covers_canvas(&self, rect: Option<CanvasRect>) -> bool {
        rect == Some((0, 0, self.canvas.0, self.canvas.1))
    }

    /// Account for one frame. For a presented frame the second value is
    /// the disposal this gives the layer shown before it (`None` when
    /// there is none, or it is left as it was).
    pub(crate) fn step(&mut self, f: &LayerFacts) -> (LayerVerdict, Option<LayerDispose>) {
        let base = (!f.resets_canvas).then(|| self.slots[f.source.min(3)]);
        // The canvas this frame composes to.
        let after = match base {
            // Nothing of the frame is on the canvas.
            Some(b) if f.rect.is_none() => b,
            Some(0) if f.clears => 0,
            None if f.clears => 0,
            Some(b) if f.clears => {
                let rect = f.rect.expect("a frame off the canvas was handled above");
                if self.covers_canvas(Some(rect)) {
                    0
                } else {
                    let id = self.fresh();
                    self.cleared.push((id, b, rect));
                    id
                }
            }
            _ => self.fresh(),
        };
        if f.can_reference {
            let slot = f.save_slot.min(3);
            self.slots[slot] = if f.saved_before_ct && slot != 0 {
                self.fresh()
            } else {
                after
            };
        }
        if !f.presented {
            if f.clears && f.rect.is_some() {
                self.cleared_since = f.rect;
            }
            return (LayerVerdict::Hidden, None);
        }
        let cleared_since = self.cleared_since.take();
        let own = f.blend.and_then(|blend| {
            let Some(base) = base else {
                // Drawn the same over anything: the layer before stays.
                let before = self.shown.map_or(0, |p| p.after);
                return Some((blend, None, before));
            };
            let Some(p) = self.shown else {
                return (base == 0).then_some((blend, None, 0));
            };
            if base == p.after {
                Some((blend, Some(LayerDispose::None), base))
            } else if base == p.before && cleared_since.is_some() && cleared_since == p.rect {
                Some((blend, Some(LayerDispose::Background), base))
            } else if base == p.before {
                Some((blend, Some(LayerDispose::Previous), base))
            } else if (base == 0 && self.covers_canvas(p.rect))
                || self.cleared.iter().any(|&(id, of, rect)| {
                    id == base && (of == p.after || of == p.before) && Some(rect) == p.rect
                })
            {
                Some((blend, Some(LayerDispose::Background), base))
            } else {
                None
            }
        });
        match own {
            Some((blend, dispose, before)) => {
                self.shown = Some(Shown {
                    after,
                    before,
                    rect: f.rect,
                });
                (LayerVerdict::Own(blend), dispose)
            }
            None => {
                let dispose = self.shown.map(|_| LayerDispose::None);
                self.shown = Some(Shown {
                    after,
                    before: self.shown.map_or(0, |p| p.after),
                    // Set by `composite_rect` once the changed
                    // rectangle is known.
                    rect: None,
                });
                (LayerVerdict::Composite, dispose)
            }
        }
    }

    /// The rectangle a [`LayerVerdict::Composite`] layer was given.
    pub(crate) fn composite_rect(&mut self, rect: CanvasRect) {
        if let Some(p) = self.shown.as_mut() {
            p.rect = Some(rect);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wire_form_is_the_documented_28_bytes() {
        let r = LayerRecord::new(0x0102, 0x0304)
            .with_offset(-2, 0x0A0B0C)
            .with_canvas(640, 480)
            .with_dispose(LayerDispose::Previous)
            .with_blend(LayerBlend::Source);
        let bytes = r.to_bytes();
        assert_eq!(
            bytes,
            [
                1, 3, 1, 0, // version, previous, source, reserved
                0x80, 0x02, 0, 0, // canvas width 640
                0xE0, 0x01, 0, 0, // canvas height 480
                0xFE, 0xFF, 0xFF, 0xFF, // x = -2
                0x0C, 0x0B, 0x0A, 0, // y
                0x02, 0x01, 0, 0, // width
                0x04, 0x03, 0, 0, // height
            ]
        );
        assert_eq!(LayerRecord::from_bytes(&bytes), Some(r));
        let plain = LayerRecord::new(1, 1);
        let mut want = [0u8; 28];
        want[0] = 1;
        want[20] = 1;
        want[24] = 1;
        assert_eq!(plain.to_bytes(), want);
        assert_eq!(LayerRecord::from_bytes(&want), Some(plain));
    }

    #[test]
    fn every_disposal_and_blend_round_trips() {
        for d in [
            LayerDispose::Unspecified,
            LayerDispose::None,
            LayerDispose::Background,
            LayerDispose::Previous,
        ] {
            for b in [LayerBlend::Over, LayerBlend::Source] {
                let r = LayerRecord::new(3, 2).with_dispose(d).with_blend(b);
                assert_eq!(LayerRecord::from_bytes(&r.to_bytes()), Some(r));
            }
        }
    }

    #[test]
    fn malformed_records_are_refused() {
        let good = LayerRecord::new(4, 4).to_bytes();
        assert!(LayerRecord::from_bytes(&good[..27]).is_none());
        assert!(LayerRecord::from_bytes(&[good.as_slice(), &[0]].concat()).is_none());
        assert!(LayerRecord::from_bytes(&[]).is_none());
        for (at, value) in [(0, 0u8), (0, 2), (1, 4), (2, 2), (3, 1)] {
            let mut bad = good;
            bad[at] = value;
            assert!(LayerRecord::from_bytes(&bad).is_none(), "byte {at}={value}");
        }
        for at in [20, 24] {
            let mut bad = good;
            bad[at] = 0;
            assert!(LayerRecord::from_bytes(&bad).is_none(), "zero side at {at}");
        }
    }

    #[test]
    fn clipping_keeps_the_part_on_the_canvas() {
        assert_eq!(clip_rect(-2, 3, 10, 10, 8, 8), Some((0, 3, 8, 5)));
        assert_eq!(clip_rect(8, 0, 4, 4, 8, 8), None);
        assert_eq!(clip_rect(-4, -4, 4, 4, 8, 8), None);
        assert_eq!(
            clip_rect(i32::MIN, i32::MAX, u32::MAX, u32::MAX, 8, 8),
            None
        );
        assert_eq!(
            clip_rect(i32::MIN, 0, u32::MAX, 1, 8, 8),
            Some((0, 0, 8, 1))
        );
    }
}
