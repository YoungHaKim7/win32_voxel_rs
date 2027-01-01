//! 3D camera, column-major matrix math, Metal & Vulkan projection matrices, and frustum culling.
//!
//! Conventions:
//! - **Coordinate system**: Right-handed world space (`+Y` up, `+X` right, `+Z` forward at `yaw = PI/2`).
//! - **Matrix layout**: Column-major `[[f32; 4]; 4]` (`m[col][row]`), matching MSL/GLSL uniforms.
//! - **Metal clip space**: Y-up (`+f` on Y) and depth `Z` in `[0, 1]`.
//!   - [`perspective_metal_rh`] uses **reversed-Z** (`near -> 1.0`, `far -> 0.0`).
//!   - [`ortho_metal_rh_zo`] uses standard `[0, 1]` depth (`near -> 0.0`, `far -> 1.0`) for shadows.
//! - **Vulkan clip space**: Y-down (`-f` on Y), kept for upstream parity and tests.

/// First-person / free-fly 3D camera parameters in world space.
#[derive(Debug, Clone, Copy)]
pub struct Camera {
    /// Camera eye position in world-space meters/blocks.
    pub pos: [f32; 3],
    /// Horizontal look angle in radians (`0.0` = `+X`, `PI/2` = `+Z`).
    pub yaw: f32,
    /// Vertical look angle in radians (`+` = up, `-` = down).
    pub pitch: f32,
    /// Vertical field of view in radians.
    pub fov_y_rad: f32,
    /// Near clip distance in world units.
    pub near: f32,
    /// Far clip distance in world units.
    pub far: f32,
}

impl Default for Camera {
    fn default() -> Self {
        Self {
            pos: [0.5, 269.5, -10.5],
            yaw: std::f32::consts::FRAC_PI_2,
            pitch: -0.18,
            fov_y_rad: 70.0_f32.to_radians(),
            near: 0.05,
            far: 16_384.0,
        }
    }
}

impl Camera {
    /// Returns the normalized 3D look direction vector from [`Self::yaw`] and [`Self::pitch`].
    pub fn forward(&self) -> [f32; 3] {
        let cp = self.pitch.cos();
        normalize([self.yaw.cos() * cp, self.pitch.sin(), self.yaw.sin() * cp])
    }

    /// Returns the normalized horizontal forward vector projected onto the XZ plane (`y = 0`).
    pub fn forward_xz(&self) -> [f32; 3] {
        normalize([self.yaw.cos(), 0.0, self.yaw.sin()])
    }

    /// Returns the normalized horizontal right vector on the XZ plane (`forward_xz × +Y`).
    pub fn right_xz(&self) -> [f32; 3] {
        let f = self.forward_xz();
        normalize(cross(f, [0.0, 1.0, 0.0]))
    }

    /// Computes the Metal Y-up reversed-Z `projection * view` matrix for `aspect` (`width / height`).
    pub fn view_proj_metal(&self, aspect: f32) -> [[f32; 4]; 4] {
        let view = look_at_dir_rh(self.pos, self.forward(), [0.0, 1.0, 0.0]);
        let proj = perspective_metal_rh(self.fov_y_rad, aspect.max(0.01), self.near, self.far);
        mul_mat4(proj, view)
    }

    /// Computes the Vulkan Y-down reversed-Z `projection * view` matrix for `aspect`.
    pub fn view_proj(&self, aspect: f32) -> [[f32; 4]; 4] {
        let view = look_at_dir_rh(self.pos, self.forward(), [0.0, 1.0, 0.0]);
        let proj = perspective_vulkan_rh(self.fov_y_rad, aspect.max(0.01), self.near, self.far);
        mul_mat4(proj, view)
    }
}

/// Computes the 3D dot product `a · b`.
#[inline]
pub fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// Computes the right-handed 3D cross product `a × b`.
#[inline]
pub fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// Normalizes `v` to unit length, falling back to `[0.0, 0.0, 1.0]` if near-zero.
#[inline]
pub fn normalize(v: [f32; 3]) -> [f32; 3] {
    let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    if len <= 1e-6 {
        [0.0, 0.0, 1.0]
    } else {
        [v[0] / len, v[1] / len, v[2] / len]
    }
}

/// Builds a right-handed look-at view matrix from `eye` along direction `forward` with world `up`.
pub fn look_at_dir_rh(eye: [f32; 3], forward: [f32; 3], up: [f32; 3]) -> [[f32; 4]; 4] {
    let f = normalize(forward);
    let s = normalize(cross(f, up));
    let u = cross(s, f);

    [
        [s[0], u[0], -f[0], 0.0],
        [s[1], u[1], -f[1], 0.0],
        [s[2], u[2], -f[2], 0.0],
        [-dot(s, eye), -dot(u, eye), dot(f, eye), 1.0],
    ]
}

/// Builds a right-handed look-at view matrix from `eye` toward `target` with world `up`.
pub fn look_at_rh(eye: [f32; 3], target: [f32; 3], up: [f32; 3]) -> [[f32; 4]; 4] {
    look_at_dir_rh(
        eye,
        [target[0] - eye[0], target[1] - eye[1], target[2] - eye[2]],
        up,
    )
}

/// Builds a right-handed **Metal** reversed-Z perspective projection matrix (`near -> 1.0`, `far -> 0.0`, **Y-up**).
pub fn perspective_metal_rh(fov_y_rad: f32, aspect: f32, near: f32, far: f32) -> [[f32; 4]; 4] {
    let f = 1.0 / (fov_y_rad * 0.5).tan();
    let depth = far - near;
    [
        [f / aspect, 0.0, 0.0, 0.0],
        [0.0, f, 0.0, 0.0],
        [0.0, 0.0, near / depth, -1.0],
        [0.0, 0.0, (near * far) / depth, 0.0],
    ]
}

/// Builds a right-handed Vulkan reversed-Z perspective projection matrix (`near -> 1.0`, `far -> 0.0`, Y-down).
pub fn perspective_vulkan_rh(fov_y_rad: f32, aspect: f32, near: f32, far: f32) -> [[f32; 4]; 4] {
    let f = 1.0 / (fov_y_rad * 0.5).tan();
    let depth = far - near;
    [
        [f / aspect, 0.0, 0.0, 0.0],
        [0.0, -f, 0.0, 0.0],
        [0.0, 0.0, near / depth, -1.0],
        [0.0, 0.0, (near * far) / depth, 0.0],
    ]
}

/// Multiplies two column-major 4x4 matrices (`a * b`).
pub fn mul_mat4(a: [[f32; 4]; 4], b: [[f32; 4]; 4]) -> [[f32; 4]; 4] {
    let mut out = [[0.0_f32; 4]; 4];
    for col in 0..4 {
        for row in 0..4 {
            out[col][row] = a[0][row] * b[col][0]
                + a[1][row] * b[col][1]
                + a[2][row] * b[col][2]
                + a[3][row] * b[col][3];
        }
    }
    out
}

/// Component-wise 3D vector addition `a + b`.
#[inline]
pub fn add3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

/// Component-wise 3D vector subtraction `a - b`.
#[inline]
pub fn sub3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

/// Scales a 3D vector `v` by scalar `s`.
#[inline]
pub fn scale3(v: [f32; 3], s: f32) -> [f32; 3] {
    [v[0] * s, v[1] * s, v[2] * s]
}

/// Multiplies a column-major 4x4 matrix `m` by a 4D column vector `v`.
#[inline]
pub fn mul_mat4_vec4(m: [[f32; 4]; 4], v: [f32; 4]) -> [f32; 4] {
    [
        m[0][0] * v[0] + m[1][0] * v[1] + m[2][0] * v[2] + m[3][0] * v[3],
        m[0][1] * v[0] + m[1][1] * v[1] + m[2][1] * v[2] + m[3][1] * v[3],
        m[0][2] * v[0] + m[1][2] * v[1] + m[2][2] * v[2] + m[3][2] * v[3],
        m[0][3] * v[0] + m[1][3] * v[1] + m[2][3] * v[2] + m[3][3] * v[3],
    ]
}

/// Right-handed **Metal** orthographic projection (`z` in `[0, 1]`, **Y-up** clip space).
pub fn ortho_metal_rh_zo(
    left: f32,
    right: f32,
    bottom: f32,
    top: f32,
    near: f32,
    far: f32,
) -> [[f32; 4]; 4] {
    let inv_w = 1.0 / (right - left);
    let inv_h = 1.0 / (top - bottom);
    let inv_d = 1.0 / (far - near);
    [
        [2.0 * inv_w, 0.0, 0.0, 0.0],
        [0.0, 2.0 * inv_h, 0.0, 0.0],
        [0.0, 0.0, -inv_d, 0.0],
        [
            -(right + left) * inv_w,
            -(top + bottom) * inv_h,
            -near * inv_d,
            1.0,
        ],
    ]
}

/// Right-handed Vulkan orthographic projection (`z` in `[0, 1]`, Y-down clip space).
pub fn ortho_vulkan_rh_zo(
    left: f32,
    right: f32,
    bottom: f32,
    top: f32,
    near: f32,
    far: f32,
) -> [[f32; 4]; 4] {
    let inv_w = 1.0 / (right - left);
    let inv_h = 1.0 / (top - bottom);
    let inv_d = 1.0 / (far - near);
    [
        [2.0 * inv_w, 0.0, 0.0, 0.0],
        [0.0, -2.0 * inv_h, 0.0, 0.0],
        [0.0, 0.0, -inv_d, 0.0],
        [
            -(right + left) * inv_w,
            (top + bottom) * inv_h,
            -near * inv_d,
            1.0,
        ],
    ]
}

/// General 4x4 matrix inverse for column-major matrices (`[[col]; 4]`).
pub fn invert_mat4(m: [[f32; 4]; 4]) -> [[f32; 4]; 4] {
    let c00 = m[2][2] * m[3][3] - m[3][2] * m[2][3];
    let c02 = m[1][2] * m[3][3] - m[3][2] * m[1][3];
    let c03 = m[1][2] * m[2][3] - m[2][2] * m[1][3];

    let c04 = m[2][1] * m[3][3] - m[3][1] * m[2][3];
    let c06 = m[1][1] * m[3][3] - m[3][1] * m[1][3];
    let c07 = m[1][1] * m[2][3] - m[2][1] * m[1][3];

    let c08 = m[2][1] * m[3][2] - m[3][1] * m[2][2];
    let c10 = m[1][1] * m[3][2] - m[3][1] * m[1][2];
    let c11 = m[1][1] * m[2][2] - m[2][1] * m[1][2];

    let c12 = m[2][0] * m[3][3] - m[3][0] * m[2][3];
    let c14 = m[1][0] * m[3][3] - m[3][0] * m[1][3];
    let c15 = m[1][0] * m[2][3] - m[2][0] * m[1][3];

    let c16 = m[2][0] * m[3][2] - m[3][0] * m[2][2];
    let c18 = m[1][0] * m[3][2] - m[3][0] * m[1][2];
    let c19 = m[1][0] * m[2][2] - m[2][0] * m[1][2];

    let c20 = m[2][0] * m[3][1] - m[3][0] * m[2][1];
    let c22 = m[1][0] * m[3][1] - m[3][0] * m[1][1];
    let c23 = m[1][0] * m[2][1] - m[2][0] * m[1][1];

    let f0 = [c00, c00, c02, c03];
    let f1 = [c04, c04, c06, c07];
    let f2 = [c08, c08, c10, c11];
    let f3 = [c12, c12, c14, c15];
    let f4 = [c16, c16, c18, c19];
    let f5 = [c20, c20, c22, c23];

    let v0 = [m[1][0], m[0][0], m[0][0], m[0][0]];
    let v1 = [m[1][1], m[0][1], m[0][1], m[0][1]];
    let v2 = [m[1][2], m[0][2], m[0][2], m[0][2]];
    let v3 = [m[1][3], m[0][3], m[0][3], m[0][3]];

    let sign_a = [1.0_f32, -1.0, 1.0, -1.0];
    let sign_b = [-1.0_f32, 1.0, -1.0, 1.0];

    let mut inv = [[0.0_f32; 4]; 4];
    for i in 0..4 {
        inv[0][i] = (v1[i] * f0[i] - v2[i] * f1[i] + v3[i] * f2[i]) * sign_a[i];
        inv[1][i] = (v0[i] * f0[i] - v2[i] * f3[i] + v3[i] * f4[i]) * sign_b[i];
        inv[2][i] = (v0[i] * f1[i] - v1[i] * f3[i] + v3[i] * f5[i]) * sign_a[i];
        inv[3][i] = (v0[i] * f2[i] - v1[i] * f4[i] + v2[i] * f5[i]) * sign_b[i];
    }

    let det = m[0][0] * inv[0][0] + m[0][1] * inv[1][0] + m[0][2] * inv[2][0] + m[0][3] * inv[3][0];
    if det.abs() <= 1e-12 {
        return [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ];
    }
    let inv_det = 1.0 / det;
    for col in &mut inv {
        for val in col {
            *val *= inv_det;
        }
    }
    inv
}

/// Extracts a translation-free sky-ray unprojection matrix directly from a Metal or Vulkan
/// reversed-Z `perspective * look_at_rh` matrix so `sky_ray_matrix * [ndc_x, ndc_y, 0.0, 1.0]`
/// yields the exact world-space camera ray direction.
pub fn sky_ray_matrix_from_view_proj(vp: [[f32; 4]; 4]) -> [[f32; 4]; 4] {
    let row0 = [vp[0][0], vp[1][0], vp[2][0]];
    let row1 = [vp[0][1], vp[1][1], vp[2][1]];
    let row3 = [vp[0][3], vp[1][3], vp[2][3]];
    let d0 = dot(row0, row0);
    let d1 = dot(row1, row1);
    let d3 = dot(row3, row3);
    if d0 > 1e-12 && d1 > 1e-12 && d3 > 1e-6 {
        [
            [row0[0] / d0, row0[1] / d0, row0[2] / d0, 0.0],
            [row1[0] / d1, row1[1] / d1, row1[2] / d1, 0.0],
            [0.0, 0.0, 0.0, 0.0],
            [row3[0], row3[1], row3[2], 1.0],
        ]
    } else {
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 1.0],
        ]
    }
}

/// Six-plane view frustum in world space for fast AABB visibility culling.
#[derive(Debug, Clone, Copy)]
pub struct Frustum {
    /// Normalized planes `(a, b, c, d)` where `a*x + b*y + c*z + d >= 0` is inside the frustum.
    pub planes: [[f32; 4]; 6],
}

impl Frustum {
    /// Extracts the six frustum planes from a column-major `view_proj` matrix (`[0, 1]` Z clip space).
    pub fn from_view_proj(m: [[f32; 4]; 4]) -> Self {
        let r0 = [m[0][0], m[1][0], m[2][0], m[3][0]];
        let r1 = [m[0][1], m[1][1], m[2][1], m[3][1]];
        let r2 = [m[0][2], m[1][2], m[2][2], m[3][2]];
        let r3 = [m[0][3], m[1][3], m[2][3], m[3][3]];

        let raw = [
            [r3[0] + r0[0], r3[1] + r0[1], r3[2] + r0[2], r3[3] + r0[3]],
            [r3[0] - r0[0], r3[1] - r0[1], r3[2] - r0[2], r3[3] - r0[3]],
            [r3[0] + r1[0], r3[1] + r1[1], r3[2] + r1[2], r3[3] + r1[3]],
            [r3[0] - r1[0], r3[1] - r1[1], r3[2] - r1[2], r3[3] - r1[3]],
            [r2[0], r2[1], r2[2], r2[3]],
            [r3[0] - r2[0], r3[1] - r2[1], r3[2] - r2[2], r3[3] - r2[3]],
        ];

        let mut planes = [[0.0_f32; 4]; 6];
        for (i, p) in raw.into_iter().enumerate() {
            let len = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt();
            planes[i] = if len > 1e-12 {
                [p[0] / len, p[1] / len, p[2] / len, p[3] / len]
            } else {
                p
            };
        }
        Self { planes }
    }

    /// Returns `true` if the AABB `[min, max]` is at least partially inside all six frustum planes.
    #[inline]
    pub fn intersects_aabb(&self, min: [f32; 3], max: [f32; 3]) -> bool {
        for p in &self.planes {
            let px = if p[0] >= 0.0 { max[0] } else { min[0] };
            let py = if p[1] >= 0.0 { max[1] } else { min[1] };
            let pz = if p[2] >= 0.0 { max[2] } else { min[2] };
            if p[0] * px + p[1] * py + p[2] * pz + p[3] < 0.0 {
                return false;
            }
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frustum_keeps_visible_aabbs_and_culls_behind_or_side_metal() {
        let cam = Camera::default();
        let vp = cam.view_proj_metal(16.0 / 9.0);
        let frustum = Frustum::from_view_proj(vp);

        assert!(frustum.intersects_aabb([-8.0, 250.0, 0.0], [8.0, 282.0, 16.0]));
        assert!(!frustum.intersects_aabb([-8.0, 250.0, -40.0], [8.0, 282.0, -16.0]));
        assert!(!frustum.intersects_aabb([80.0, 250.0, -5.0], [96.0, 282.0, 10.0]));
        assert!(!frustum.intersects_aabb([-8.0, 250.0, 17_000.0], [8.0, 282.0, 17_100.0]));
    }

    #[test]
    fn perspective_metal_rh_uses_y_up_and_reversed_z() {
        let cam = Camera::default();
        let proj = perspective_metal_rh(cam.fov_y_rad, 16.0 / 9.0, cam.near, cam.far);
        let project_ndc = |x: f32, y: f32, dist: f32| -> [f32; 3] {
            let clip = mul_mat4_vec4(proj, [x, y, -dist, 1.0]);
            [clip[0] / clip[3], clip[1] / clip[3], clip[2] / clip[3]]
        };
        let near_pt = project_ndc(0.0, 0.0, cam.near);
        let far_pt = project_ndc(0.0, 0.0, cam.far);
        let up_pt = project_ndc(0.0, 1.0, 10.0);
        assert!((near_pt[2] - 1.0).abs() < 1e-5);
        assert!(far_pt[2].abs() < 1e-5);
        assert!(up_pt[1] > 0.0, "Metal clip space must be Y-up");
        assert!(project_ndc(0.0, 0.0, 100.0)[2] > project_ndc(0.0, 0.0, 1000.0)[2]);
    }

    #[test]
    fn ortho_metal_rh_zo_maps_top_to_pos_y_and_depth_zero_to_one() {
        let ortho = ortho_metal_rh_zo(-50.0, 50.0, -50.0, 50.0, 1.0, 201.0);
        let p_near = mul_mat4_vec4(ortho, [0.0, 0.0, -1.0, 1.0]);
        let p_far = mul_mat4_vec4(ortho, [0.0, 0.0, -201.0, 1.0]);
        let p_top = mul_mat4_vec4(ortho, [0.0, 50.0, -101.0, 1.0]);
        assert!((p_near[2] - 0.0).abs() < 1e-5);
        assert!((p_far[2] - 1.0).abs() < 1e-5);
        assert!((p_top[1] - 1.0).abs() < 1e-5);
    }

    #[test]
    fn sky_ray_matrix_metal_matches_y_up_ndc() {
        let aspect = 16.0 / 9.0;
        let cam = Camera {
            yaw: 0.91,
            pitch: 0.22,
            ..Camera::default()
        };
        let fwd = cam.forward();
        let right = normalize(cross(fwd, [0.0, 1.0, 0.0]));
        let up = cross(right, fwd);
        let tan_half_y = (cam.fov_y_rad * 0.5).tan();
        let tan_half_x = tan_half_y * aspect;

        let sm = sky_ray_matrix_from_view_proj(cam.view_proj_metal(aspect));
        for &(nx, ny) in &[(0.0_f32, 0.0_f32), (0.65, 0.42), (-0.8, -0.35)] {
            let raw = mul_mat4_vec4(sm, [nx, ny, 0.0, 1.0]);
            let dir = normalize([raw[0], raw[1], raw[2]]);
            let expected = normalize([
                fwd[0] + right[0] * (nx * tan_half_x) + up[0] * (ny * tan_half_y),
                fwd[1] + right[1] * (nx * tan_half_x) + up[1] * (ny * tan_half_y),
                fwd[2] + right[2] * (nx * tan_half_x) + up[2] * (ny * tan_half_y),
            ]);
            let err = (dir[0] - expected[0])
                .abs()
                .max((dir[1] - expected[1]).abs())
                .max((dir[2] - expected[2]).abs());
            assert!(err < 1e-5, "ndc ({nx},{ny}): dir {dir:?} vs {expected:?}");
        }
    }
}
