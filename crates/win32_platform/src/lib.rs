//! Native Windows Win32 windowing, `extern "system"` WndProc message pump,
//! Raw Input relative mouse capture, HiDPI scaling, and high-resolution QPC timing
//! built directly on `windows` 0.101 + raw FFI/ABI/unsafe.

#![feature(likely_unlikely, strict_provenance_lints)]
#![warn(implicit_provenance_casts)]
#![allow(unsafe_op_in_unsafe_fn)]

pub mod ffi;
pub mod input;

use std::{
    hint::{cold_path, unlikely},
    mem::size_of,
    ptr::{self, NonNull},
    sync::OnceLock,
};

use windows::Win32::{
    Foundation::{HWND, LPARAM, LRESULT, RECT, WPARAM},
    UI::{
        HiDpi::{AdjustWindowRectExForDpi, GetDpiForSystem},
        WindowsAndMessaging::{
            CS_HREDRAW, CS_OWNDC, CS_VREDRAW, CW_USEDEFAULT, CreateWindowExW, DefWindowProcW, DestroyWindow, DispatchMessageW, GWLP_USERDATA,
            GetClientRect, GetWindowLongPtrW, HCURSOR, HICON, IDC_ARROW, IsIconic, IsWindow,
            LoadCursorW, MSG, PM_REMOVE, PeekMessageW, PostQuitMessage, RegisterClassExW,
            SW_SHOWNORMAL, SetWindowLongPtrW, SetWindowTextW, ShowWindow, TranslateMessage,
            WHEEL_DELTA, WM_ACTIVATEAPP, WM_CLOSE, WM_DESTROY, WM_DPICHANGED, WM_INPUT, WM_KEYDOWN,
            WM_KEYUP, WM_LBUTTONDOWN, WM_LBUTTONUP, WM_MOUSEMOVE, WM_MOUSEWHEEL, WM_QUIT,
            WM_RBUTTONDOWN, WM_RBUTTONUP, WM_SIZE, WM_SYSKEYDOWN, WM_SYSKEYUP, WNDCLASSEXW,
            WS_EX_APPWINDOW, WS_OVERLAPPEDWINDOW,
        },
    },
};
use windows_core::PCWSTR;

pub use crate::{
    ffi::{QpcTimer, Win32PlatformTelemetryC, WinMmTimerGuard, win32_voxel_query_telemetry},
    input::{InputState, key},
};

/// Internal state heap-pinned and stashed in `GWLP_USERDATA` for raw `extern "system"` WndProc.
struct WindowState {
    input: InputState,
    width: u32,
    height: u32,
    dpi_scale: f32,
    resized: bool,
    running: bool,
    focused: bool,
    last_mouse_pos: Option<(f32, f32)>,
}

/// Native Win32 top-level window backed by `CreateWindowExW`, Raw Input, and `HWND` swapchain interop.
pub struct PlatformWindow {
    hwnd: HWND,
    state: NonNull<WindowState>,
    _timer_guard: WinMmTimerGuard,
}

impl PlatformWindow {
    /// Creates a native Win32 window with client-area pixel dimensions `(width, height)`.
    pub fn new(title: &str, width: u32, height: u32) -> Result<Self, String> {
        unsafe {
            ffi::enable_per_monitor_dpi_v2();
            let hinstance = ffi::current_module_handle()?;
            register_window_class(hinstance)?;

            let style = WS_OVERLAPPEDWINDOW;
            let ex_style = WS_EX_APPWINDOW;
            let mut rect = RECT {
                left: 0,
                top: 0,
                right: width.max(64) as i32,
                bottom: height.max(64) as i32,
            };
            let _ = AdjustWindowRectExForDpi(&mut rect, style, false, ex_style, GetDpiForSystem());
            let outer_w = rect.right - rect.left;
            let outer_h = rect.bottom - rect.top;

            let wide_title = ffi::to_wide_null(title);
            let hwnd = CreateWindowExW(
                ex_style,
                window_class_name(),
                PCWSTR(wide_title.as_ptr()),
                style,
                CW_USEDEFAULT,
                CW_USEDEFAULT,
                outer_w,
                outer_h,
                None,
                None,
                Some(hinstance.into()),
                None,
            )
            .map_err(|e| format!("CreateWindowExW failed: {e}"))?;

            ffi::enable_dark_title_bar(hwnd);

            let mut client = RECT::default();
            let _ = GetClientRect(hwnd, &mut client);
            let cw = (client.right - client.left).max(1) as u32;
            let ch = (client.bottom - client.top).max(1) as u32;
            let dpi_scale = ffi::window_dpi_scale(hwnd);

            let boxed = Box::new(WindowState {
                input: InputState::default(),
                width: cw,
                height: ch,
                dpi_scale,
                resized: false,
                running: true,
                focused: true,
                last_mouse_pos: None,
            });
            let state_ptr = Box::into_non_null(boxed);
            let addr = state_ptr.as_ptr().expose_provenance() as isize;
            SetWindowLongPtrW(hwnd, GWLP_USERDATA, addr);

            let _ = ffi::register_raw_mouse_input(hwnd);
            let _ = ShowWindow(hwnd, SW_SHOWNORMAL);

            Ok(Self {
                hwnd,
                state: state_ptr,
                _timer_guard: WinMmTimerGuard::new(1),
            })
        }
    }

    /// Returns the raw Win32 `HWND` for Direct3D 11 / DXGI `CreateSwapChainForHwnd`.
    #[inline]
    pub fn hwnd(&self) -> HWND {
        self.hwnd
    }

    /// Returns the raw `HWND` as `*mut c_void` for cross-crate FFI interop.
    #[inline]
    pub fn hwnd_raw(&self) -> *mut std::ffi::c_void {
        self.hwnd.0
    }

    /// Current client-area pixel dimensions `(width, height)`.
    #[inline]
    pub fn drawable_size(&self) -> (u32, u32) {
        let s = unsafe { self.state.as_ref() };
        (s.width.max(1), s.height.max(1))
    }

    /// Current window DPI scale factor (`1.0` = 96 DPI).
    #[inline]
    pub fn dpi_scale(&self) -> f32 {
        unsafe { self.state.as_ref().dpi_scale }
    }

    /// Consumes and returns `Some((width, height))` if the window resized since the last check.
    pub fn take_resized(&mut self) -> Option<(u32, u32)> {
        let s = unsafe { self.state.as_mut() };
        if s.resized {
            s.resized = false;
            Some((s.width.max(1), s.height.max(1)))
        } else {
            None
        }
    }

    /// Returns `true` when the window is currently minimized (`IsIconic`).
    #[inline]
    pub fn is_minimized(&self) -> bool {
        unsafe { IsIconic(self.hwnd).as_bool() }
    }

    /// Current window input state for this frame.
    #[inline]
    pub fn input(&self) -> &InputState {
        unsafe { &self.state.as_ref().input }
    }

    /// Updates the native Win32 window title bar text.
    pub fn set_title(&self, title: &str) {
        let wide = ffi::to_wide_null(title);
        unsafe {
            let _ = SetWindowTextW(self.hwnd, PCWSTR(wide.as_ptr()));
        }
    }

    /// Enables or disables Win32 `ClipCursor` + `ShowCursor` FPS relative mouse capture.
    pub fn set_mouse_captured(&mut self, captured: bool) {
        let s = unsafe { self.state.as_mut() };
        if s.input.mouse_captured != captured {
            s.input.mouse_captured = captured;
            unsafe { ffi::set_cursor_capture(self.hwnd, captured) };
        }
    }

    /// Toggles relative mouse capture.
    pub fn toggle_mouse_captured(&mut self) {
        let cur = unsafe { self.state.as_ref().input.mouse_captured };
        self.set_mouse_captured(!cur);
    }

    /// Marks the window loop for shutdown.
    pub fn request_close(&mut self) {
        unsafe {
            self.state.as_mut().running = false;
        }
    }

    /// Pumps all pending Win32 messages via `PeekMessageW` without blocking,
    /// updates modifier flags, and returns `true` while the window remains open.
    pub fn pump_events(&mut self) -> bool {
        unsafe {
            let s = self.state.as_mut();
            s.input.begin_frame();
            let (shift, ctrl, alt) = ffi::current_modifier_states();
            s.input.shift = shift;
            s.input.ctrl = ctrl;
            s.input.alt = alt;

            let mut msg = MSG::default();
            while PeekMessageW(&mut msg, None, 0, 0, PM_REMOVE).as_bool() {
                ffi::record_pumped_message();
                if msg.message == WM_QUIT {
                    self.state.as_mut().running = false;
                    break;
                }
                let _ = TranslateMessage(&msg);
                DispatchMessageW(&msg);
            }

            if !IsWindow(Some(self.hwnd)).as_bool() {
                self.state.as_mut().running = false;
            }
            self.state.as_ref().running
        }
    }
}

impl Drop for PlatformWindow {
    fn drop(&mut self) {
        unsafe {
            let captured = self.state.as_ref().input.mouse_captured;
            if captured {
                ffi::set_cursor_capture(self.hwnd, false);
            }
            if IsWindow(Some(self.hwnd)).as_bool() {
                SetWindowLongPtrW(self.hwnd, GWLP_USERDATA, 0);
                let _ = DestroyWindow(self.hwnd);
            }
            drop(Box::from_raw(self.state.as_ptr()));
        }
    }
}

fn window_class_name() -> PCWSTR {
    static CLASS_NAME: OnceLock<Vec<u16>> = OnceLock::new();
    let wide = CLASS_NAME.get_or_init(|| ffi::to_wide_null("Win32VoxelEngineWindowClass"));
    PCWSTR(wide.as_ptr())
}

unsafe fn register_window_class(
    hinstance: windows::Win32::Foundation::HMODULE,
) -> Result<(), String> {
    static REGISTERED: OnceLock<Result<(), String>> = OnceLock::new();
    REGISTERED
        .get_or_init(|| {
            let cursor = LoadCursorW(None, IDC_ARROW).unwrap_or(HCURSOR(ptr::null_mut()));
            let wc = WNDCLASSEXW {
                cbSize: size_of::<WNDCLASSEXW>() as u32,
                style: CS_HREDRAW | CS_VREDRAW | CS_OWNDC,
                lpfnWndProc: Some(wnd_proc),
                cbClsExtra: 0,
                cbWndExtra: 0,
                hInstance: hinstance.into(),
                hIcon: HICON(ptr::null_mut()),
                hCursor: cursor,
                hbrBackground: windows::Win32::Graphics::Gdi::HBRUSH(ptr::null_mut()),
                lpszMenuName: PCWSTR::null(),
                lpszClassName: window_class_name(),
                hIconSm: HICON(ptr::null_mut()),
            };
            if RegisterClassExW(&wc) == 0 {
                return Err("RegisterClassExW failed".to_string());
            }
            Ok(())
        })
        .clone()
}

/// Raw Win32 `extern "system"` window procedure decoding keyboard, mouse, Raw Input,
/// DPI change, focus loss, resize, and close messages directly into [`WindowState`].
unsafe extern "system" fn wnd_proc(
    hwnd: HWND,
    msg: u32,
    wparam: WPARAM,
    lparam: LPARAM,
) -> LRESULT {
    let raw_ptr = GetWindowLongPtrW(hwnd, GWLP_USERDATA);
    if unlikely(raw_ptr == 0) {
        return DefWindowProcW(hwnd, msg, wparam, lparam);
    }
    let state = &mut *ptr::with_exposed_provenance_mut::<WindowState>(raw_ptr as usize);

    match msg {
        WM_CLOSE => {
            state.running = false;
            LRESULT(0)
        }
        WM_DESTROY => {
            state.running = false;
            PostQuitMessage(0);
            LRESULT(0)
        }
        WM_SIZE => {
            let w = (lparam.0 & 0xFFFF) as u32;
            let h = ((lparam.0 >> 16) & 0xFFFF) as u32;
            if w > 0 && h > 0 && (w != state.width || h != state.height) {
                state.width = w;
                state.height = h;
                state.resized = true;
            }
            LRESULT(0)
        }
        WM_DPICHANGED => {
            let new_dpi = (wparam.0 & 0xFFFF) as u32;
            if new_dpi >= 96 {
                state.dpi_scale = new_dpi as f32 / 96.0;
            }
            LRESULT(0)
        }
        WM_ACTIVATEAPP => {
            let active = wparam.0 != 0;
            state.focused = active;
            if !active {
                cold_path();
                state.input.keys_down.clear();
                state.input.left_down = false;
                state.input.right_down = false;
                if state.input.mouse_captured {
                    state.input.mouse_captured = false;
                    ffi::set_cursor_capture(hwnd, false);
                }
            }
            LRESULT(0)
        }
        WM_KEYDOWN | WM_SYSKEYDOWN => {
            let vk = (wparam.0 & 0xFFFF) as u16;
            if vk == key::ESC {
                if state.input.mouse_captured {
                    state.input.mouse_captured = false;
                    ffi::set_cursor_capture(hwnd, false);
                } else {
                    state.running = false;
                }
                return LRESULT(0);
            }
            if state.input.keys_down.insert(vk) {
                state.input.keys_pressed.insert(vk);
            }
            LRESULT(0)
        }
        WM_KEYUP | WM_SYSKEYUP => {
            let vk = (wparam.0 & 0xFFFF) as u16;
            state.input.keys_down.remove(&vk);
            LRESULT(0)
        }
        WM_LBUTTONDOWN => {
            state.input.left_down = true;
            state.input.left_pressed = true;
            update_mouse_pos_from_lparam(state, lparam);
            LRESULT(0)
        }
        WM_LBUTTONUP => {
            state.input.left_down = false;
            state.input.left_released = true;
            update_mouse_pos_from_lparam(state, lparam);
            LRESULT(0)
        }
        WM_RBUTTONDOWN => {
            state.input.right_down = true;
            state.input.right_pressed = true;
            update_mouse_pos_from_lparam(state, lparam);
            LRESULT(0)
        }
        WM_RBUTTONUP => {
            state.input.right_down = false;
            state.input.right_released = true;
            update_mouse_pos_from_lparam(state, lparam);
            LRESULT(0)
        }
        WM_MOUSEMOVE => {
            let prev = state.last_mouse_pos;
            update_mouse_pos_from_lparam(state, lparam);
            if !state.input.mouse_captured
                && let Some((px, py)) = prev
            {
                state.input.mouse_delta.0 += state.input.mouse_pos.0 - px;
                state.input.mouse_delta.1 += state.input.mouse_pos.1 - py;
            }
            LRESULT(0)
        }
        WM_INPUT => {
            if state.input.mouse_captured
                && let Some((dx, dy)) = ffi::decode_raw_mouse_delta(lparam.0)
            {
                state.input.mouse_delta.0 += dx;
                state.input.mouse_delta.1 += dy;
            }
            DefWindowProcW(hwnd, msg, wparam, lparam)
        }
        WM_MOUSEWHEEL => {
            let wheel_delta = ((wparam.0 >> 16) as u16) as i16;
            state.input.scroll_delta += (wheel_delta as f32) / (WHEEL_DELTA as f32);
            LRESULT(0)
        }
        _ => DefWindowProcW(hwnd, msg, wparam, lparam),
    }
}

#[inline]
fn update_mouse_pos_from_lparam(state: &mut WindowState, lparam: LPARAM) {
    let x = ((lparam.0 & 0xFFFF) as u16) as i16 as f32;
    let y = (((lparam.0 >> 16) & 0xFFFF) as u16) as i16 as f32;
    state.input.mouse_pos = (x, y);
    state.last_mouse_pos = Some((x, y));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn win32_ffi_abi_and_input_state_work() {
        let mut telemetry = Win32PlatformTelemetryC::default();
        let rc = unsafe { win32_voxel_query_telemetry(&mut telemetry) };
        assert_eq!(rc, 0);
        assert!(telemetry.qpc_frequency > 0);
        assert!(telemetry.logical_cpus >= 1);
        assert!(telemetry.uptime_ms > 0);

        let pid = unsafe { ffi::dynamic_current_process_id() };
        assert_eq!(pid, std::process::id());

        let (w_crate, wv_crate) = ffi::webview_and_window_crate_ready();
        assert_eq!(w_crate, "windows-window 0.101");
        assert_eq!(wv_crate, "windows-webview 0.101");

        let mut timer = QpcTimer::new();
        assert!(timer.elapsed_secs() >= 0.0);
        assert!(timer.tick_delta_secs() >= 0.0);

        let mut inp = InputState::default();
        inp.keys_down.insert(key::W);
        inp.keys_pressed.insert(key::W);
        inp.mouse_delta = (4.5, -2.0);
        assert!(inp.key_down(key::W));
        assert!(inp.key_pressed(key::W));
        inp.begin_frame();
        assert!(inp.key_down(key::W));
        assert!(!inp.key_pressed(key::W));
        assert_eq!(inp.mouse_delta(), (0.0, 0.0));
    }
}
