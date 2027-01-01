//! Win32 virtual key codes (`VK_*`) and per-frame keyboard/mouse input state.

use std::collections::HashSet;

/// Windows Win32 virtual key codes (`VK_*`) delivered via `WM_KEYDOWN` / `WM_KEYUP` / `WM_SYSKEYDOWN`.
pub mod key {
    pub const A: u16 = 0x41;
    pub const B: u16 = 0x42;
    pub const C: u16 = 0x43;
    pub const D: u16 = 0x44;
    pub const E: u16 = 0x45;
    pub const F: u16 = 0x46;
    pub const G: u16 = 0x47;
    pub const H: u16 = 0x48;
    pub const I: u16 = 0x49;
    pub const J: u16 = 0x4A;
    pub const K: u16 = 0x4B;
    pub const L: u16 = 0x4C;
    pub const M: u16 = 0x4D;
    pub const N: u16 = 0x4E;
    pub const O: u16 = 0x4F;
    pub const P: u16 = 0x50;
    pub const Q: u16 = 0x51;
    pub const R: u16 = 0x52;
    pub const S: u16 = 0x53;
    pub const T: u16 = 0x54;
    pub const U: u16 = 0x55;
    pub const V: u16 = 0x56;
    pub const W: u16 = 0x57;
    pub const X: u16 = 0x58;
    pub const Y: u16 = 0x59;
    pub const Z: u16 = 0x5A;

    pub const NUM_0: u16 = 0x30;
    pub const NUM_1: u16 = 0x31;
    pub const NUM_2: u16 = 0x32;
    pub const NUM_3: u16 = 0x33;
    pub const NUM_4: u16 = 0x34;
    pub const NUM_5: u16 = 0x35;
    pub const NUM_6: u16 = 0x36;
    pub const NUM_7: u16 = 0x37;
    pub const NUM_8: u16 = 0x38;
    pub const NUM_9: u16 = 0x39;

    pub const BACKSPACE: u16 = 0x08;
    pub const TAB: u16 = 0x09;
    pub const ENTER: u16 = 0x0D;
    pub const SHIFT: u16 = 0x10;
    pub const CTRL: u16 = 0x11;
    pub const ALT: u16 = 0x12;
    pub const ESC: u16 = 0x1B;
    pub const SPACE: u16 = 0x20;
    pub const LEFT: u16 = 0x25;
    pub const UP: u16 = 0x26;
    pub const RIGHT: u16 = 0x27;
    pub const DOWN: u16 = 0x28;
    pub const LSHIFT: u16 = 0xA0;
    pub const LCTRL: u16 = 0xA2;
    pub const EQUAL: u16 = 0xBB; // VK_OEM_PLUS
    pub const MINUS: u16 = 0xBD; // VK_OEM_MINUS
    pub const F1: u16 = 0x70;
    pub const F2: u16 = 0x71;
    pub const F3: u16 = 0x72;
    pub const F11: u16 = 0x7A;
}

/// Per-frame keyboard and pointer state polled by the game loop.
#[derive(Clone, Debug, Default)]
pub struct InputState {
    pub(crate) keys_down: HashSet<u16>,
    pub(crate) keys_pressed: HashSet<u16>,
    pub(crate) mouse_pos: (f32, f32),
    pub(crate) mouse_delta: (f32, f32),
    pub(crate) scroll_delta: f32,
    pub(crate) left_down: bool,
    pub(crate) left_pressed: bool,
    pub(crate) left_released: bool,
    pub(crate) right_down: bool,
    pub(crate) right_pressed: bool,
    pub(crate) right_released: bool,
    pub(crate) shift: bool,
    pub(crate) ctrl: bool,
    pub(crate) alt: bool,
    pub(crate) mouse_captured: bool,
}

impl InputState {
    /// Clears edge-triggered state at the start of a new frame.
    pub fn begin_frame(&mut self) {
        self.keys_pressed.clear();
        self.mouse_delta = (0.0, 0.0);
        self.scroll_delta = 0.0;
        self.left_pressed = false;
        self.left_released = false;
        self.right_pressed = false;
        self.right_released = false;
    }

    /// Returns `true` while virtual key `code` is held down.
    #[inline]
    pub fn key_down(&self, code: u16) -> bool {
        self.keys_down.contains(&code)
    }

    /// Returns `true` only on the frame `code` transitioned from up to down.
    #[inline]
    pub fn key_pressed(&self, code: u16) -> bool {
        self.keys_pressed.contains(&code)
    }

    /// Client-area cursor position in pixels (origin top-left).
    #[inline]
    pub fn mouse_pos(&self) -> (f32, f32) {
        self.mouse_pos
    }

    /// Accumulated relative mouse delta `(dx, dy)` for this frame (Raw Input when captured).
    #[inline]
    pub fn mouse_delta(&self) -> (f32, f32) {
        self.mouse_delta
    }

    /// Accumulated vertical scroll wheel delta for this frame (1.0 per detent).
    #[inline]
    pub fn scroll_delta(&self) -> f32 {
        self.scroll_delta
    }

    #[inline]
    pub fn left_down(&self) -> bool {
        self.left_down
    }

    #[inline]
    pub fn left_pressed(&self) -> bool {
        self.left_pressed
    }

    #[inline]
    pub fn left_released(&self) -> bool {
        self.left_released
    }

    #[inline]
    pub fn right_down(&self) -> bool {
        self.right_down
    }

    #[inline]
    pub fn right_pressed(&self) -> bool {
        self.right_pressed
    }

    #[inline]
    pub fn right_released(&self) -> bool {
        self.right_released
    }

    #[inline]
    pub fn shift(&self) -> bool {
        self.shift
    }

    #[inline]
    pub fn ctrl(&self) -> bool {
        self.ctrl
    }

    #[inline]
    pub fn alt(&self) -> bool {
        self.alt
    }

    #[inline]
    pub fn mouse_captured(&self) -> bool {
        self.mouse_captured
    }
}
