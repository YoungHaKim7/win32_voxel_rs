//! `win32-voxel`: Windows-only Win32 + Direct3D 11 voxel game engine running both Aetherwork
//! and Veloren worlds over a single `windows` 0.101 COM/FFI renderer and Win32 platform layer.

#[cfg(feature = "aetherwork")]
mod aether_driver;
#[cfg(feature = "veloren")]
mod veloren_driver;

use std::path::PathBuf;

use clap::{Parser, ValueEnum};

#[derive(Copy, Clone, Debug, Eq, PartialEq, ValueEnum)]
pub enum WorldBackend {
    Aetherwork,
    Veloren,
}

/// Optional camera override `(x, y, z, yaw, pitch)`.
#[derive(Copy, Clone, Debug)]
pub struct CameraOverride {
    pub pos: [f32; 3],
    pub yaw: f32,
    pub pitch: f32,
}

/// Headless & screenshot harness configuration (from CLI flags or `WIN32_VOXEL_*` env vars).
#[derive(Clone, Debug)]
pub struct HarnessConfig {
    pub headless: bool,
    pub frames: Option<u64>,
    pub shot: Option<PathBuf>,
    pub cam: Option<CameraOverride>,
    pub edit_test: bool,
}

#[derive(Parser, Debug)]
#[command(
    name = "win32-voxel",
    about = "Windows Win32 + Direct3D 11 Voxel Game Engine"
)]
pub struct Cli {
    /// Which voxel world engine to run.
    #[arg(long, value_enum, default_value_t = WorldBackend::Aetherwork)]
    pub world: WorldBackend,

    /// Deterministic world generation seed.
    #[arg(long, default_value_t = 42026)]
    pub seed: u64,

    /// Chunk draw radius around the camera.
    #[arg(long, default_value_t = 6)]
    pub draw_chunks: i32,

    /// Render/window client width in pixels.
    #[arg(long, default_value_t = 1280)]
    pub width: u32,

    /// Render/window client height in pixels.
    #[arg(long, default_value_t = 720)]
    pub height: u32,

    /// Aetherwork graphics preset (`potato`, `balanced`, `toon`, `ultra`).
    #[arg(long, default_value = "toon")]
    pub preset: String,

    /// Normalized time of day in [0.0, 1.0) (0.0=dawn, 0.25=noon, 0.5=dusk, 0.75=midnight).
    #[arg(long, default_value_t = 0.22)]
    pub day_phase: f32,

    /// Start in free-fly camera mode (press F at runtime to toggle walk/fly).
    #[arg(long)]
    pub fly: bool,

    /// Connect to a remote Aetherwork/Veloren multiplayer server (`host:port`).
    #[arg(long)]
    pub connect: Option<String>,

    /// Player display name for multiplayer sessions.
    #[arg(long, default_value = "Win32Explorer")]
    pub player_name: String,

    /// Veloren world map size log2 (e.g. `5` -> 32x32 chunks for fast generation, `7` -> 128x128).
    #[arg(long, default_value_t = 6)]
    pub map_size_lg: u32,

    /// Run offscreen without opening a Win32 window (auto-enabled when `WIN32_VOXEL_SHOT` is set).
    #[arg(long)]
    pub headless: bool,

    /// Number of frames to render before exiting (`WIN32_VOXEL_FRAMES`).
    #[arg(long)]
    pub frames: Option<u64>,

    /// Path to save the final frame screenshot PNG (`WIN32_VOXEL_SHOT`).
    #[arg(long)]
    pub shot: Option<PathBuf>,

    /// Override camera as `x,y,z,yaw,pitch` (`WIN32_VOXEL_CAM`).
    #[arg(long)]
    pub cam: Option<String>,

    /// Run automated break+place+remesh diff check (`WIN32_VOXEL_EDIT_TEST=1`).
    #[arg(long)]
    pub edit_test: bool,
}

fn parse_cam_override(raw: &str) -> Result<CameraOverride, String> {
    let parts: Vec<f32> = raw
        .split(',')
        .map(|s| {
            s.trim()
                .parse::<f32>()
                .map_err(|e| format!("invalid float '{s}': {e}"))
        })
        .collect::<Result<_, _>>()?;
    if parts.len() != 5 {
        return Err(format!(
            "expected 5 comma-separated values x,y,z,yaw,pitch; got {}",
            parts.len()
        ));
    }
    Ok(CameraOverride {
        pos: [parts[0], parts[1], parts[2]],
        yaw: parts[3],
        pitch: parts[4],
    })
}

impl Cli {
    pub fn harness(&self) -> Result<HarnessConfig, String> {
        let frames = self.frames.or_else(|| {
            std::env::var("WIN32_VOXEL_FRAMES")
                .ok()
                .and_then(|v| v.parse().ok())
        });
        let shot = self.shot.clone().or_else(|| {
            std::env::var_os("WIN32_VOXEL_SHOT")
                .filter(|v| !v.is_empty())
                .map(PathBuf::from)
        });
        let cam_str = self.cam.clone().or_else(|| {
            std::env::var("WIN32_VOXEL_CAM")
                .ok()
                .filter(|v| !v.is_empty())
        });
        let cam = match cam_str {
            Some(ref s) => Some(parse_cam_override(s)?),
            None => None,
        };
        let edit_test = self.edit_test
            || std::env::var("WIN32_VOXEL_EDIT_TEST")
                .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
                .unwrap_or(false);
        let headless = self.headless || shot.is_some() || frames.is_some();
        Ok(HarnessConfig {
            headless,
            frames,
            shot,
            cam,
            edit_test,
        })
    }
}

fn main() {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .init();

    let cli = Cli::parse();
    let harness = match cli.harness() {
        Ok(h) => h,
        Err(e) => {
            eprintln!("error: {e}");
            std::process::exit(2);
        }
    };

    let res = match cli.world {
        WorldBackend::Aetherwork => {
            #[cfg(feature = "aetherwork")]
            {
                aether_driver::run(&cli, &harness)
            }
            #[cfg(not(feature = "aetherwork"))]
            {
                Err("aetherwork feature is disabled in this build".to_string())
            }
        }
        WorldBackend::Veloren => {
            #[cfg(feature = "veloren")]
            {
                veloren_driver::run(&cli, &harness)
            }
            #[cfg(not(feature = "veloren"))]
            {
                Err("veloren feature is disabled in this build".to_string())
            }
        }
    };

    if let Err(err) = res {
        eprintln!("win32-voxel error: {err}");
        std::process::exit(1);
    }
}
