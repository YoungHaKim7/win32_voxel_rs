//! Raw Win32 FFI, ABI, dynamic DLL symbol resolution, high-resolution QPC timing,
//! Raw Input mouse delta decoding, DWM dark mode, multimedia timer precision,
//! and C-ABI telemetry hooks.

#![allow(unsafe_op_in_unsafe_fn)]

use std::{
    ffi::{c_char, c_void},
    hint::cold_path,
    mem::{MaybeUninit, size_of, transmute},
    ptr,
    sync::atomic::{AtomicU64, Ordering},
};

use windows::{
    Win32::{
        Foundation::{HWND, POINT, RECT},
        Graphics::{
            Dwm::{DWMWA_USE_IMMERSIVE_DARK_MODE, DwmSetWindowAttribute},
            Gdi::ClientToScreen,
        },
        Media::{timeBeginPeriod, timeEndPeriod},
        System::{
            LibraryLoader::{GetModuleHandleW, GetProcAddress, LoadLibraryW},
            Performance::{QueryPerformanceCounter, QueryPerformanceFrequency},
            SystemInformation::{GetSystemInfo, SYSTEM_INFO},
        },
        UI::{
            HiDpi::{
                DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2, GetDpiForSystem, GetDpiForWindow,
                SetProcessDpiAwarenessContext,
            },
            Input::{
                GetRawInputData, HRAWINPUT, MOUSE_MOVE_ABSOLUTE, RAWINPUT, RAWINPUTDEVICE,
                RAWINPUTHEADER, RID_INPUT, RIDEV_INPUTSINK, RIM_TYPEMOUSE, RegisterRawInputDevices,
            },
            Input::KeyboardAndMouse::{GetAsyncKeyState, VK_CONTROL, VK_MENU, VK_SHIFT},
            WindowsAndMessaging::{ClipCursor, GetClientRect, ShowCursor},
        },
    },
};
use windows_core::{BOOL, PCSTR, PCWSTR};

// Direct raw FFI declaration into `kernel32.dll` for `GetTickCount64` and `IsDebuggerPresent`
// demonstrating explicit Rust `unsafe extern "system"` ABI linkage alongside `windows` 0.101.
#[link(name = "kernel32")]
unsafe extern "system" {
    fn GetTickCount64() -> u64;
    fn IsDebuggerPresent() -> i32;
}

/// Global atomic telemetry counters exposed via `#[unsafe(no_mangle)] extern "C"` ABI.
static PUMPED_MESSAGES_TOTAL: AtomicU64 = AtomicU64::new(0);
static RAW_MOUSE_EVENTS_TOTAL: AtomicU64 = AtomicU64::new(0);

/// C-ABI snapshot struct exported for external profilers / native DLL plugins.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
pub struct Win32PlatformTelemetryC {
    pub pumped_messages: u64,
    pub raw_mouse_events: u64,
    pub qpc_frequency: i64,
    pub uptime_ms: u64,
    pub logical_cpus: u32,
    pub debugger_attached: u32,
}

const _: () = assert!(size_of::<Win32PlatformTelemetryC>() == 40);

/// C-ABI exported function writing live Win32 platform telemetry into a caller-provided struct.
///
/// # Safety
/// `out` must be a valid, aligned, writable pointer to a [`Win32PlatformTelemetryC`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn win32_voxel_query_telemetry(out: *mut Win32PlatformTelemetryC) -> i32 {
    if out.is_null() {
        cold_path();
        return -1;
    }
    let mut freq = 0i64;
    let _ = QueryPerformanceFrequency(&mut freq);
    let mut sys_info = MaybeUninit::<SYSTEM_INFO>::zeroed();
    GetSystemInfo(sys_info.as_mut_ptr());
    let sys_info = sys_info.assume_init();

    ptr::write(
        out,
        Win32PlatformTelemetryC {
            pumped_messages: PUMPED_MESSAGES_TOTAL.load(Ordering::Relaxed),
            raw_mouse_events: RAW_MOUSE_EVENTS_TOTAL.load(Ordering::Relaxed),
            qpc_frequency: freq,
            uptime_ms: GetTickCount64(),
            logical_cpus: sys_info.dwNumberOfProcessors,
            debugger_attached: u32::from(IsDebuggerPresent() != 0),
        },
    );
    0
}

#[inline]
pub(crate) fn record_pumped_message() {
    PUMPED_MESSAGES_TOTAL.fetch_add(1, Ordering::Relaxed);
}

#[inline]
pub(crate) fn record_raw_mouse_event() {
    RAW_MOUSE_EVENTS_TOTAL.fetch_add(1, Ordering::Relaxed);
}

/// High-resolution Win32 `QueryPerformanceCounter` stopwatch.
#[derive(Copy, Clone, Debug)]
pub struct QpcTimer {
    freq: f64,
    start: i64,
    last: i64,
}

impl QpcTimer {
    /// Initializes a QPC timer from Win32 `QueryPerformanceFrequency` / `QueryPerformanceCounter`.
    pub fn new() -> Self {
        unsafe {
            let mut freq = 1i64;
            let mut now = 0i64;
            let _ = QueryPerformanceFrequency(&mut freq);
            let _ = QueryPerformanceCounter(&mut now);
            Self {
                freq: (freq.max(1)) as f64,
                start: now,
                last: now,
            }
        }
    }

    /// Returns elapsed seconds since construction.
    #[inline]
    pub fn elapsed_secs(&self) -> f64 {
        unsafe {
            let mut now = 0i64;
            let _ = QueryPerformanceCounter(&mut now);
            (now - self.start) as f64 / self.freq
        }
    }

    /// Advances the frame clock and returns delta seconds since the previous tick.
    #[inline]
    pub fn tick_delta_secs(&mut self) -> f32 {
        unsafe {
            let mut now = 0i64;
            let _ = QueryPerformanceCounter(&mut now);
            let dt = (now - self.last) as f64 / self.freq;
            self.last = now;
            dt as f32
        }
    }
}

impl Default for QpcTimer {
    fn default() -> Self {
        Self::new()
    }
}

/// RAII guard enabling 1 ms Windows multimedia timer resolution (`timeBeginPeriod(1)`).
pub struct WinMmTimerGuard {
    period_ms: u32,
    active: bool,
}

impl WinMmTimerGuard {
    pub fn new(period_ms: u32) -> Self {
        let rc = unsafe { timeBeginPeriod(period_ms) };
        Self {
            period_ms,
            active: rc == 0,
        }
    }
}

impl Drop for WinMmTimerGuard {
    fn drop(&mut self) {
        if self.active {
            unsafe {
                let _ = timeEndPeriod(self.period_ms);
            }
        }
    }
}

/// Encodes a Rust `&str` as a NUL-terminated UTF-16 `Vec<u16>` for Win32 `*W` APIs.
pub fn to_wide_null(s: &str) -> Vec<u16> {
    let mut wide: Vec<u16> = s.encode_utf16().collect();
    wide.push(0);
    wide
}

/// Dynamically probes a Win32 DLL export via `LoadLibraryW` + `GetProcAddress` and returns
/// its raw symbol address (0 if unavailable).
///
/// # Safety
/// Caller must pass valid NUL-free ASCII export names.
pub unsafe fn probe_dll_export(dll_name: &str, symbol_ascii: &str) -> usize {
    let wide_dll = to_wide_null(dll_name);
    let Ok(hmod) = LoadLibraryW(PCWSTR(wide_dll.as_ptr())) else {
        cold_path();
        return 0;
    };
    let mut sym = Vec::with_capacity(symbol_ascii.len() + 1);
    sym.extend_from_slice(symbol_ascii.as_bytes());
    sym.push(0);
    match GetProcAddress(hmod, PCSTR(sym.as_ptr())) {
        Some(f) => f as usize,
        None => 0,
    }
}

/// Enables Per-Monitor-V2 DPI awareness for crisp native-pixel rendering on Windows 10/11.
///
/// # Safety
/// Calls the process-wide Win32 DPI awareness API; should be invoked on the UI thread prior to
/// creating top-level windows.
pub unsafe fn enable_per_monitor_dpi_v2() {
    let _ = SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
}

/// Queries the effective DPI scale factor (`1.0` = 96 DPI) for `hwnd` (or system DPI if null).
///
/// # Safety
/// `hwnd` must be either null or a valid window handle belonging to the current process.
pub unsafe fn window_dpi_scale(hwnd: HWND) -> f32 {
    let dpi = if hwnd.0.is_null() {
        GetDpiForSystem()
    } else {
        let d = GetDpiForWindow(hwnd);
        if d == 0 { GetDpiForSystem() } else { d }
    };
    (dpi.max(96) as f32) / 96.0
}

/// Requests Windows 10/11 DWM immersive dark title bar (`DWMWA_USE_IMMERSIVE_DARK_MODE`).
///
/// # Safety
/// `hwnd` must be a valid top-level window handle.
pub unsafe fn enable_dark_title_bar(hwnd: HWND) {
    let dark = BOOL::from(true);
    let _ = DwmSetWindowAttribute(
        hwnd,
        DWMWA_USE_IMMERSIVE_DARK_MODE,
        ptr::from_ref(&dark).cast::<c_void>(),
        size_of::<BOOL>() as u32,
    );
}

/// Registers HID Generic Desktop Mouse (`UsagePage = 0x01`, `Usage = 0x02`) for `WM_INPUT`
/// raw high-precision relative mouse deltas.
///
/// # Safety
/// `hwnd` must be a valid window handle owned by the calling thread.
pub unsafe fn register_raw_mouse_input(hwnd: HWND) -> bool {
    let device = RAWINPUTDEVICE {
        usUsagePage: 0x01, // HID_USAGE_PAGE_GENERIC
        usUsage: 0x02,     // HID_USAGE_GENERIC_MOUSE
        dwFlags: RIDEV_INPUTSINK,
        hwndTarget: hwnd,
    };
    RegisterRawInputDevices(&[device], size_of::<RAWINPUTDEVICE>() as u32).is_ok()
}

/// Decodes relative mouse `(dx, dy)` deltas from a `WM_INPUT` `lparam` (`HRAWINPUT`).
///
/// # Safety
/// `lparam` must be a live `HRAWINPUT` handle delivered by a `WM_INPUT` message.
pub unsafe fn decode_raw_mouse_delta(lparam: isize) -> Option<(f32, f32)> {
    let hraw = HRAWINPUT(std::ptr::with_exposed_provenance_mut(lparam as usize));
    let mut size = 0u32;
    let header_sz = size_of::<RAWINPUTHEADER>() as u32;
    if GetRawInputData(hraw, RID_INPUT, None, &mut size, header_sz) != 0 || size == 0 {
        return None;
    }

    // Fast stack buffer for standard RAWINPUT structs (typically 40–48 bytes on x64).
    let mut stack_buf = [0u64; 16];
    let mut heap_buf: Vec<u8>;
    let data_ptr: *mut c_void = if (size as usize) <= size_of_val(&stack_buf) {
        stack_buf.as_mut_ptr().cast()
    } else {
        heap_buf = vec![0u8; size as usize];
        heap_buf.as_mut_ptr().cast()
    };

    let read = GetRawInputData(hraw, RID_INPUT, Some(data_ptr), &mut size, header_sz);
    if read == u32::MAX || (read as usize) < size_of::<RAWINPUTHEADER>() {
        return None;
    }

    let raw = ptr::read_unaligned(data_ptr.cast::<RAWINPUT>());
    if raw.header.dwType == RIM_TYPEMOUSE.0 {
        let mouse = raw.data.mouse;
        if (mouse.usFlags.0 & MOUSE_MOVE_ABSOLUTE.0) == 0 {
            record_raw_mouse_event();
            return Some((mouse.lLastX as f32, mouse.lLastY as f32));
        }
    }
    None
}

/// Clips (confines) and hides the cursor inside `hwnd`'s client area when `captured == true`,
/// or releases and restores cursor visibility when `captured == false`.
///
/// # Safety
/// `hwnd` must be a valid window handle on the calling UI thread.
pub unsafe fn set_cursor_capture(hwnd: HWND, captured: bool) {
    if captured {
        let mut rect = RECT::default();
        if GetClientRect(hwnd, &mut rect).is_ok() {
            let mut tl = POINT {
                x: rect.left,
                y: rect.top,
            };
            let mut br = POINT {
                x: rect.right,
                y: rect.bottom,
            };
            let _ = ClientToScreen(hwnd, &mut tl);
            let _ = ClientToScreen(hwnd, &mut br);
            let screen_rect = RECT {
                left: tl.x,
                top: tl.y,
                right: br.x,
                bottom: br.y,
            };
            let _ = ClipCursor(Some(&screen_rect));
        }
        // Win32 ShowCursor maintains an internal display counter; step until hidden (< 0).
        while ShowCursor(false) >= 0 {}
    } else {
        let _ = ClipCursor(None);
        // Step until visible (>= 0).
        while ShowCursor(true) < 0 {}
    }
}

/// Queries live Shift / Ctrl / Alt modifier states via `GetAsyncKeyState`.
///
/// # Safety
/// Calls the Win32 `GetAsyncKeyState` FFI entry point.
#[inline]
pub unsafe fn current_modifier_states() -> (bool, bool, bool) {
    let shift = (GetAsyncKeyState(i32::from(VK_SHIFT.0)) as u16 & 0x8000) != 0;
    let ctrl = (GetAsyncKeyState(i32::from(VK_CONTROL.0)) as u16 & 0x8000) != 0;
    let alt = (GetAsyncKeyState(i32::from(VK_MENU.0)) as u16 & 0x8000) != 0;
    (shift, ctrl, alt)
}

/// Returns the current executable `HMODULE` handle via `GetModuleHandleW(NULL)`.
///
/// # Safety
/// Calls the Win32 `GetModuleHandleW` FFI entry point.
pub unsafe fn current_module_handle() -> Result<windows::Win32::Foundation::HMODULE, String> {
    GetModuleHandleW(PCWSTR::null())
        .map_err(|e| format!("GetModuleHandleW(NULL) failed: {e}"))
}

/// Demonstrates calling a dynamically resolved `extern "system"` function pointer via `GetProcAddress`
/// (`kernel32.dll!GetCurrentProcessId`) without static import table overhead.
///
/// # Safety
/// Resolves and invokes `kernel32.dll!GetCurrentProcessId` via raw function pointer transmutation.
pub unsafe fn dynamic_current_process_id() -> u32 {
    let addr = probe_dll_export("kernel32.dll", "GetCurrentProcessId");
    if addr == 0 {
        cold_path();
        return 0;
    }
    type GetCurrentProcessIdFn = unsafe extern "system" fn() -> u32;
    let f: GetCurrentProcessIdFn = transmute(addr);
    f()
}

/// Optional interoperability probe verifying `windows-window` and `windows-webview` 0.101
/// crates are linked and ready for overlay/inspector tooling.
pub fn webview_and_window_crate_ready() -> (&'static str, &'static str) {
    // Reference concrete symbols from both workspace crates to ensure ABI linkage.
    let _ = std::any::type_name::<windows_window::Window>();
    let _ = std::any::type_name::<windows_webview::EnvironmentOptions>();
    ("windows-window 0.101", "windows-webview 0.101")
}

/// Formats a C string pointer safely (used for D3D/Win32 diagnostic blobs).
///
/// # Safety
/// `ptr` must either be null or point to a valid NUL-terminated C string.
pub unsafe fn cstr_ptr_to_string(ptr: *const c_char) -> String {
    if ptr.is_null() {
        return String::new();
    }
    std::ffi::CStr::from_ptr(ptr).to_string_lossy().into_owned()
}
