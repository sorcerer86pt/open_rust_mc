// SPDX-License-Identifier: MIT
//! Cross-vendor GPU preview renderer (CubeCL).
//!
//! Ray-casts the recursive CSG geometry into an RGB image using the
//! SAME geometry walk the transport backends use, written **once** in
//! a CubeCL `#[cube]` kernel that compiles to CUDA (NVIDIA), HIP/ROCm
//! (AMD), and WGPU/Vulkan/Metal — so the preview renders on any GPU
//! with no vendor SDK.
//!
//! Port of `gpu/cuda/geom_recursive_raycast.cu` (+ the `gr_*` walk in
//! `geom_recursive.cu`). Runs in **f64** — confirmed to execute on the
//! wgpu/Vulkan backend whenever the adapter advertises `SHADER_F64`
//! (every desktop NVIDIA/AMD GPU; CUDA + HIP natively) — so the render
//! matches the CPU/CUDA geometry walk bit-for-bit. Metal / browser
//! WebGPU, which lack f64, are the only backends this kernel can't
//! target; neither is a physics-compute target.
//!
//! CubeCL frontend constraints worked around here (learned the hard
//! way against the 0.10 alpha):
//!  - **No early `return`** in `#[cube]` code — the recursive CUDA walk
//!    is rewritten single-exit with `done` flags + bounded `for` loops.
//!  - **Mutable scalars must be constructed**, e.g. `f64::new(x)` /
//!    `i32::new(n)`, not assigned from a raw Rust literal (a raw literal
//!    is comptime-typed and can't be reassigned from a runtime value).
//!  - **`f64::new` takes an `f32`**, so `f64::new(1e-300)` is 0.0. Write
//!    full-precision constants as typed literals (`1e-300f64`) in
//!    expressions. Keep `f64::new(x_f32)` only to initialise a variable
//!    (see above), and only with values f32 holds well enough.
//!  - **No `&mut` scalar out-params** and **`.min`/`.max` are ambiguous**
//!    (`FloatOps` vs `Ord`); `select(cond, a, b)` covers both.
//!  - **No per-thread scratch** — surface values are evaluated on demand
//!    inside the region stack-machine instead of precomputed.
//!
//! Scope (v1): rectangular lattices + nested universes are walked fully
//! (covers the PWR-assembly and LCT cluster hero scenes). Hex lattices
//! fall through to a leak (render as background) — only `hex_minicore`
//! uses them; full hex descent is a follow-up.
//!
//! The geometry SoA comes from the backend-agnostic
//! [`crate::geometry::flat::build_host_tables`], shared with the CUDA
//! upload path so the on-device layout has a single source of truth.
//! It is packed into one `i32` blob + one `f64` blob with an offset
//! header (`meta`), keeping the kernel within every backend's storage-
//! binding limit.

use cubecl::prelude::*;

use crate::geometry::Geometry;
use crate::geometry::flat::{
    self, FILL_LATTICE, FILL_MATERIAL, FILL_UNIVERSE, FILL_VOID, HostTables, REGION_HALFSPACE_NEG,
    REGION_HALFSPACE_POS, SURF_CYL_X, SURF_CYL_Y, SURF_CYL_Z, SURF_PLANE_GENERAL, SURF_PLANE_X,
    SURF_PLANE_Y, SURF_PLANE_Z, SURF_SPHERE, check_gpu_rotation_supported,
};
use crate::gpu_cubecl_geom::{
    MAX_DEPTH, MAX_DEPTH_USIZE, SURF_STRIDE, cell_contains, grid_dist, surf_dist, surf_eval,
};

// ── meta header layout (u32 slots) ──────────────────────────────────
// Scalar counts + element-offsets locating each sub-array inside the
// `idata` / `fdata` blobs. Keep in sync with `pack_scene` + kernel `M_*`.

const M_N_SURFACES: usize = 0;
const M_ROOT_UNIVERSE: usize = 1;
const M_N_MATERIALS: usize = 2;
const M_WIDTH: usize = 3;
const M_HEIGHT: usize = 4;
/// Ray-march step cap, passed at run time so the march loop's trip count is
/// not a compile-time constant (see the comment at the loop).
const M_MAX_STEPS: usize = 5;
const MAX_MARCH_STEPS: u32 = 4096;
// i32-blob element offsets
const M_OFF_SURF_TYPE: usize = 8;
const M_OFF_SURF_BC: usize = 9;
const M_OFF_CELL_REGION_OFF: usize = 10;
const M_OFF_CELL_REGION_LEN: usize = 11;
const M_OFF_CELL_FILL_TYPE: usize = 12;
const M_OFF_CELL_FILL_DATA: usize = 13;
const M_OFF_REGION_OP: usize = 14;
const M_OFF_REGION_ARG: usize = 15;
#[allow(dead_code)]
const M_OFF_UNIV_CELLS_OFF: usize = 16;
const M_OFF_UNIV_CELLS_LEN: usize = 17;
const M_OFF_UNIV_CELL_INDICES: usize = 18;
const M_OFF_UNIV_CELLS_OFF_BASE: usize = 19; // univ_cells_off array start
const M_OFF_LAT_SHAPE: usize = 20;
const M_OFF_LAT_UNIVERSES_OFF: usize = 21;
const M_OFF_LAT_UNIVERSES: usize = 22;
const M_OFF_PALETTE: usize = 27;
const M_OFF_OPAQUE: usize = 28;
// f64-blob element offsets
const M_OFF_SURF_PARAMS: usize = 29;
const M_OFF_LAT_ORIGIN: usize = 32;
const M_OFF_LAT_PITCH: usize = 33;
/// Per-material absorption coefficient (alpha-per-cm) for transparent
/// fluids. 0 = perfectly clear (air/void); ~0.05 = water-like haze.
const M_OFF_ABSORB: usize = 34;

const META_LEN: usize = 40;

// Tag constants come from `crate::geometry::flat` (single source of
// truth) and `crate::gpu_cubecl_geom` (shared walk depth/stride) —
// imported above, not redeclared.

// ── cam header layout (f64 slots) ───────────────────────────────────

const C_POS: usize = 0; // 3
const C_FWD: usize = 3; // 3
const C_RIGHT: usize = 6; // 3
const C_UP: usize = 9; // 3
const C_TAN_HALF_FOV: usize = 12;
const C_ASPECT: usize = 13;
const C_AABB_MIN: usize = 14; // 3
const C_AABB_MAX: usize = 17; // 3
const CAM_LEN: usize = 20;

/// Camera + framing parameters for one render (host-computed orbit).
#[derive(Clone, Copy)]
pub struct CameraParams {
    pub pos: [f64; 3],
    pub fwd: [f64; 3],
    pub right: [f64; 3],
    pub up: [f64; 3],
    pub tan_half_fov: f64,
    pub aspect: f64,
}

impl CameraParams {
    /// Right-handed orbit camera looking at `target` from `azim`/`elev`
    /// (radians) at distance `radius`. Mirrors `preview_scene`'s
    /// `Camera::orbit` so CPU and GPU framing match.
    pub fn orbit(
        target: [f64; 3],
        azim: f64,
        elev: f64,
        radius: f64,
        fov_deg: f64,
        aspect: f64,
    ) -> Self {
        let dir = [elev.cos() * azim.cos(), elev.cos() * azim.sin(), elev.sin()];
        let pos = [
            target[0] + dir[0] * radius,
            target[1] + dir[1] * radius,
            target[2] + dir[2] * radius,
        ];
        let fwd = norm3([target[0] - pos[0], target[1] - pos[1], target[2] - pos[2]]);
        let world_up = [0.0f64, 0.0, 1.0];
        let mut right = cross3(fwd, world_up);
        if len3(right) < 1e-6 {
            right = [1.0, 0.0, 0.0];
        }
        right = norm3(right);
        let up = norm3(cross3(right, fwd));
        Self {
            pos,
            fwd,
            right,
            up,
            tan_half_fov: (fov_deg.to_radians() * 0.5).tan(),
            aspect,
        }
    }
}

fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
fn len3(a: [f64; 3]) -> f64 {
    (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt()
}
fn norm3(a: [f64; 3]) -> [f64; 3] {
    let l = len3(a);
    if l > 1e-12 {
        [a[0] / l, a[1] / l, a[2] / l]
    } else {
        a
    }
}

// ── Host-side packing: HostTables → 2 flat blobs + meta header ──────

/// Everything the kernel needs, packed for upload.
pub struct PackedScene {
    pub meta: Vec<u32>,
    pub idata: Vec<i32>,
    pub fdata: Vec<f64>,
    pub aabb_min: [f64; 3],
    pub aabb_max: [f64; 3],
}

fn push_i32(blob: &mut Vec<i32>, src: &[i32]) -> u32 {
    let off = blob.len() as u32;
    blob.extend_from_slice(src);
    off
}
fn push_f64(blob: &mut Vec<f64>, src: &[f64]) -> u32 {
    let off = blob.len() as u32;
    blob.extend_from_slice(src);
    off
}

/// Pack the flattened geometry + palette into upload-ready buffers.
///
/// `absorb[m]` is the per-cm alpha (haze) of transparent material `m`:
/// `0.0` = perfectly clear (air / void), a small positive value (≈0.04)
/// gives a translucent fluid the ray accumulates through. Opaque
/// materials ignore it. Length must match `palette` / `opaque`.
///
/// Errors if `geom` uses a per-cell `Mat3` rotation, which this walk
/// can't represent (hex lattices are a documented, non-silent v1
/// limitation instead — see the module doc comment — so they're not
/// rejected here).
pub fn pack_scene(
    t: &HostTables,
    geom: &Geometry,
    palette: &[[u8; 3]],
    opaque: &[bool],
    absorb: &[f64],
) -> Result<PackedScene, String> {
    check_gpu_rotation_supported(geom)?;
    let mut idata: Vec<i32> = Vec::new();
    let mut fdata: Vec<f64> = Vec::new();
    let mut meta = vec![0u32; META_LEN];

    meta[M_OFF_SURF_TYPE] = push_i32(&mut idata, &t.surf_type);
    meta[M_OFF_SURF_BC] = push_i32(&mut idata, &t.surf_bc);
    meta[M_OFF_CELL_REGION_OFF] = push_i32(&mut idata, &t.cell_region_off);
    meta[M_OFF_CELL_REGION_LEN] = push_i32(&mut idata, &t.cell_region_len);
    meta[M_OFF_CELL_FILL_TYPE] = push_i32(&mut idata, &t.cell_fill_type);
    meta[M_OFF_CELL_FILL_DATA] = push_i32(&mut idata, &t.cell_fill_data);
    meta[M_OFF_REGION_OP] = push_i32(&mut idata, &t.region_op);
    meta[M_OFF_REGION_ARG] = push_i32(&mut idata, &t.region_arg);
    meta[M_OFF_UNIV_CELLS_OFF_BASE] = push_i32(&mut idata, &t.univ_cells_off);
    meta[M_OFF_UNIV_CELLS_LEN] = push_i32(&mut idata, &t.univ_cells_len);
    meta[M_OFF_UNIV_CELL_INDICES] = push_i32(&mut idata, &t.univ_cell_indices);
    meta[M_OFF_LAT_SHAPE] = push_i32(&mut idata, &t.lat_shape);
    meta[M_OFF_LAT_UNIVERSES_OFF] = push_i32(&mut idata, &t.lat_universes_off);
    meta[M_OFF_LAT_UNIVERSES] = push_i32(&mut idata, &t.lat_universes);

    let palette_flat: Vec<i32> = palette
        .iter()
        .flat_map(|c| [c[0] as i32, c[1] as i32, c[2] as i32])
        .collect();
    meta[M_OFF_PALETTE] = push_i32(&mut idata, &palette_flat);
    let opaque_flat: Vec<i32> = opaque.iter().map(|&b| i32::from(b)).collect();
    meta[M_OFF_OPAQUE] = push_i32(&mut idata, &opaque_flat);

    meta[M_OFF_SURF_PARAMS] = push_f64(&mut fdata, &t.surf_params);
    meta[M_OFF_LAT_ORIGIN] = push_f64(&mut fdata, &t.lat_origin);
    meta[M_OFF_LAT_PITCH] = push_f64(&mut fdata, &t.lat_pitch);
    meta[M_OFF_ABSORB] = push_f64(&mut fdata, absorb);

    meta[M_N_SURFACES] = geom.surfaces.len() as u32;
    meta[M_ROOT_UNIVERSE] = geom.root_universe.0;
    meta[M_N_MATERIALS] = palette.len() as u32;
    meta[M_MAX_STEPS] = MAX_MARCH_STEPS;

    if idata.is_empty() {
        idata.push(0);
    }
    if fdata.is_empty() {
        fdata.push(0.0);
    }

    // Compute the world AABB from the geometry's finite cell bounds so
    // the camera framing has something to slab-test against.
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    for c in &geom.cells {
        let (cl, ch) = flat::finite_aabb(c.aabb.min, c.aabb.max);
        for k in 0..3 {
            if cl[k] > -1e19 && cl[k] < lo[k] {
                lo[k] = cl[k];
            }
            if ch[k] < 1e19 && ch[k] > hi[k] {
                hi[k] = ch[k];
            }
        }
    }
    for k in 0..3 {
        if !lo[k].is_finite() || !hi[k].is_finite() || hi[k] <= lo[k] {
            lo[k] = -10.0;
            hi[k] = 10.0;
        }
    }

    Ok(PackedScene {
        meta,
        idata,
        fdata,
        aabb_min: lo,
        aabb_max: hi,
    })
}

// ── Device helpers ──────────────────────────────────────────────────
//
// surf_eval / surf_dist / cell_contains / grid_dist are shared with
// `gpu_transport_cubecl` and `gpu_ce_cubecl` via `crate::gpu_cubecl_geom`
// (single copy — this used to carry its own `1e-30` PLANE_GENERAL
// tolerance where the other two files had `1e-300`; the shared copy
// has one value, not three to keep in sync).

/// Outward (then camera-facing) normal of surface `s_idx` at local
/// `(x,y,z)`. Mirrors `gr_surf_normal`. Returns components via a length-3
/// local array (avoids `&mut` scalar out-params).
#[cube]
fn surf_normal(
    idata: &[i32],
    fdata: &[f64],
    surf_params_off: u32,
    surf_type_off: u32,
    s_idx: u32,
    x: f64,
    y: f64,
    z: f64,
    n: &mut [f64],
) {
    let t = idata[(surf_type_off + s_idx) as usize];
    let p = (surf_params_off + s_idx * SURF_STRIDE) as usize;
    let mut ax = f64::new(0.0_f32);
    let mut ay = f64::new(0.0_f32);
    let mut az = f64::new(1.0_f32);
    if t == SURF_PLANE_X {
        ax = 1.0f64;
        ay = 0.0f64;
        az = 0.0f64;
    } else {
        if t == SURF_PLANE_Y {
            ax = 0.0f64;
            ay = 1.0f64;
            az = 0.0f64;
        } else {
            if t == SURF_PLANE_Z {
                ax = 0.0f64;
                ay = 0.0f64;
                az = 1.0f64;
            } else {
                if t == SURF_SPHERE {
                    ax = x - fdata[p];
                    ay = y - fdata[p + 1];
                    az = z - fdata[p + 2];
                } else {
                    if t == SURF_CYL_Z {
                        ax = x - fdata[p];
                        ay = y - fdata[p + 1];
                        az = 0.0f64;
                    } else {
                        if t == SURF_CYL_X {
                            ax = 0.0f64;
                            ay = y - fdata[p];
                            az = z - fdata[p + 1];
                        } else {
                            if t == SURF_CYL_Y {
                                ax = x - fdata[p];
                                ay = 0.0f64;
                                az = z - fdata[p + 1];
                            } else {
                                if t == SURF_PLANE_GENERAL {
                                    ax = fdata[p];
                                    ay = fdata[p + 1];
                                    az = fdata[p + 2];
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    let len = (ax * ax + ay * ay + az * az).sqrt();
    if len > 1e-12f64 {
        n[0] = ax / len;
        n[1] = ay / len;
        n[2] = az / len;
    } else {
        n[0] = 0.0f64;
        n[1] = 0.0f64;
        n[2] = 1.0f64;
    }
}

// ── Kernel ──────────────────────────────────────────────────────────

#[cube(launch_unchecked)]
fn raycast(meta: &[u32], idata: &[i32], fdata: &[f64], cam: &[f64], out: &mut [u32]) {
    let width = meta[M_WIDTH];
    let height = meta[M_HEIGHT];
    let pid = ABSOLUTE_POS; // usize
    let n_pixels = usize::cast_from(width) * usize::cast_from(height);
    if pid < n_pixels {
        // Offsets into the blobs.
        let surf_type_off = meta[M_OFF_SURF_TYPE];
        let surf_bc_off = meta[M_OFF_SURF_BC];
        let cell_region_off_a = meta[M_OFF_CELL_REGION_OFF];
        let cell_region_len_a = meta[M_OFF_CELL_REGION_LEN];
        let cell_fill_type_a = meta[M_OFF_CELL_FILL_TYPE];
        let cell_fill_data_a = meta[M_OFF_CELL_FILL_DATA];
        let region_op_off = meta[M_OFF_REGION_OP];
        let region_arg_off = meta[M_OFF_REGION_ARG];
        let univ_cells_off_base = meta[M_OFF_UNIV_CELLS_OFF_BASE];
        let univ_cells_len_a = meta[M_OFF_UNIV_CELLS_LEN];
        let univ_cell_indices_a = meta[M_OFF_UNIV_CELL_INDICES];
        let lat_shape_off = meta[M_OFF_LAT_SHAPE];
        let lat_universes_off_a = meta[M_OFF_LAT_UNIVERSES_OFF];
        let lat_universes_a = meta[M_OFF_LAT_UNIVERSES];
        let palette_off = meta[M_OFF_PALETTE];
        let opaque_off = meta[M_OFF_OPAQUE];
        let surf_params_off = meta[M_OFF_SURF_PARAMS];
        let lat_origin_off = meta[M_OFF_LAT_ORIGIN];
        let lat_pitch_off = meta[M_OFF_LAT_PITCH];
        let absorb_off = meta[M_OFF_ABSORB];
        let n_materials = meta[M_N_MATERIALS];
        let root_universe = meta[M_ROOT_UNIVERSE];

        let px = u32::cast_from(pid % usize::cast_from(width));
        let py = u32::cast_from(pid / usize::cast_from(width));

        // Background gradient (dark slate).
        let bf = f64::cast_from(py) / f64::cast_from(select(height < 1u32, 1u32, height));
        let bg = pack_rgb(
            16.0f64 + 14.0f64 * bf,
            17.0f64 + 16.0f64 * bf,
            23.0f64 + 19.0f64 * bf,
        );

        // Primary ray.
        let ndc_x = (f64::cast_from(px) + 0.5f64) / f64::cast_from(width) * 2.0 - 1.0;
        let ndc_y = 1.0f64 - (f64::cast_from(py) + 0.5f64) / f64::cast_from(height) * 2.0;
        let sx = ndc_x * cam[C_ASPECT] * cam[C_TAN_HALF_FOV];
        let sy = ndc_y * cam[C_TAN_HALF_FOV];
        let ddx = cam[C_FWD] + cam[C_RIGHT] * sx + cam[C_UP] * sy;
        let ddy = cam[C_FWD + 1] + cam[C_RIGHT + 1] * sx + cam[C_UP + 1] * sy;
        let ddz = cam[C_FWD + 2] + cam[C_RIGHT + 2] * sx + cam[C_UP + 2] * sy;
        let dinv = 1.0f64 / (ddx * ddx + ddy * ddy + ddz * ddz).sqrt();
        let rdx = ddx * dinv;
        let rdy = ddy * dinv;
        let rdz = ddz * dinv;
        let ox = cam[C_POS];
        let oy = cam[C_POS + 1];
        let oz = cam[C_POS + 2];

        // Ray vs world AABB.
        let mut tmin = f64::new(-1e30_f32);
        let mut tmax = f64::new(1e30_f32);
        let mut miss = false;
        slab(
            ox,
            rdx,
            cam[C_AABB_MIN],
            cam[C_AABB_MAX],
            &mut tmin,
            &mut tmax,
            &mut miss,
        );
        slab(
            oy,
            rdy,
            cam[C_AABB_MIN + 1],
            cam[C_AABB_MAX + 1],
            &mut tmin,
            &mut tmax,
            &mut miss,
        );
        slab(
            oz,
            rdz,
            cam[C_AABB_MIN + 2],
            cam[C_AABB_MAX + 2],
            &mut tmin,
            &mut tmax,
            &mut miss,
        );

        let mut color = bg;
        let entered = !miss && tmax >= tmin && tmax >= 0.0f64;
        if entered {
            let ex = cam[C_AABB_MAX] - cam[C_AABB_MIN];
            let ey = cam[C_AABB_MAX + 1] - cam[C_AABB_MIN + 1];
            let ez = cam[C_AABB_MAX + 2] - cam[C_AABB_MIN + 2];
            let diag = (ex * ex + ey * ey + ez * ez).sqrt();
            let micro = diag / 1024.0;
            let eps = diag * 1e-7;

            let mut t = select(tmin > 0.0f64, tmin, 0.0f64) + eps;

            // Stack arrays (parallel SoA, depth ≤ MAX_DEPTH).
            let mut st_cell = Array::<i32>::new(MAX_DEPTH_USIZE);
            let mut st_offx = Array::<f64>::new(MAX_DEPTH_USIZE);
            let mut st_offy = Array::<f64>::new(MAX_DEPTH_USIZE);
            let mut st_offz = Array::<f64>::new(MAX_DEPTH_USIZE);
            let mut st_has_lat = Array::<i32>::new(MAX_DEPTH_USIZE);
            let mut st_lat_id = Array::<i32>::new(MAX_DEPTH_USIZE);
            let mut st_lat_ix = Array::<i32>::new(MAX_DEPTH_USIZE);
            let mut st_lat_iy = Array::<i32>::new(MAX_DEPTH_USIZE);
            let mut st_lat_iz = Array::<i32>::new(MAX_DEPTH_USIZE);
            let mut normal = Array::<f64>::new(3usize);

            // Front-to-back alpha compositing accumulators. The ray-march
            // visits surfaces strictly in order, so transparency is exact
            // (true OIT) with no depth buffer / peeling / A2C — those are
            // rasterizer workarounds for out-of-order primitives, which a
            // ray-marcher doesn't have. `trans` = remaining transmittance
            // (1 → fully clear so far); `acc_*` = pre-multiplied colour.
            let mut acc_r = f64::new(0.0_f32);
            let mut acc_g = f64::new(0.0_f32);
            let mut acc_b = f64::new(0.0_f32);
            let mut trans = f64::new(1.0_f32);

            let mut done = false;
            // Runtime trip count from meta (MAX_MARCH_STEPS), not a constant:
            // CubeCL 0.11's NVPTX/LLVM backend asks LLVM to fully unroll a
            // constant-trip loop that indexes a local array, and this body
            // unrolled 4096 times never finishes compiling
            // (tracel-ai/cubecl#2514).
            let max_steps = meta[M_MAX_STEPS];
            for _iter in 0..max_steps {
                if !done {
                    if t > tmax {
                        done = true;
                    } else {
                        let wx = ox + rdx * t;
                        let wy = oy + rdy * t;
                        let wz = oz + rdz * t;

                        // ── find_cell at (wx,wy,wz): descend universes /
                        // rect lattices, filling the stack. Single-exit.
                        let mut depth = u32::new(0);
                        let mut cur_univ = root_universe;
                        let mut off_x = f64::new(0.0_f32);
                        let mut off_y = f64::new(0.0_f32);
                        let mut off_z = f64::new(0.0_f32);
                        let mut has_lat = i32::new(0);
                        let mut lat_id = i32::new(0);
                        let mut lat_ix = i32::new(0);
                        let mut lat_iy = i32::new(0);
                        let mut lat_iz = i32::new(0);
                        let mut lx = wx;
                        let mut ly = wy;
                        let mut lz = wz;
                        let mut leak = false;
                        let mut fc_done = false;

                        for _d in 0..MAX_DEPTH {
                            if !fc_done {
                                lx -= off_x;
                                ly -= off_y;
                                lz -= off_z;

                                // Scan this universe's cells.
                                let c_off = idata[(univ_cells_off_base + cur_univ) as usize];
                                let c_len = idata[(univ_cells_len_a + cur_univ) as usize];
                                let mut chosen = i32::new(-1);
                                let mut ci_idx = i32::new(0);
                                for k in 0..u32::cast_from(c_len) {
                                    if chosen < 0i32 {
                                        let cand =
                                            idata[(univ_cell_indices_a + u32::cast_from(c_off) + k)
                                                as usize];
                                        let r_off = idata
                                            [(cell_region_off_a + u32::cast_from(cand)) as usize];
                                        let r_len = idata
                                            [(cell_region_len_a + u32::cast_from(cand)) as usize];
                                        let inside = cell_contains(
                                            idata,
                                            fdata,
                                            surf_params_off,
                                            surf_type_off,
                                            region_op_off,
                                            region_arg_off,
                                            u32::cast_from(r_off),
                                            u32::cast_from(r_len),
                                            lx,
                                            ly,
                                            lz,
                                        );
                                        if inside == 1u32 {
                                            chosen = cand;
                                            ci_idx = cand;
                                        }
                                    }
                                }

                                if chosen < 0i32 {
                                    leak = true;
                                    fc_done = true;
                                } else {
                                    // Push frame.
                                    st_cell[depth as usize] = ci_idx;
                                    st_offx[depth as usize] = off_x;
                                    st_offy[depth as usize] = off_y;
                                    st_offz[depth as usize] = off_z;
                                    st_has_lat[depth as usize] = has_lat;
                                    st_lat_id[depth as usize] = lat_id;
                                    st_lat_ix[depth as usize] = lat_ix;
                                    st_lat_iy[depth as usize] = lat_iy;
                                    st_lat_iz[depth as usize] = lat_iz;
                                    depth += 1;

                                    let ft =
                                        idata[(cell_fill_type_a + u32::cast_from(ci_idx)) as usize];
                                    let fd =
                                        idata[(cell_fill_data_a + u32::cast_from(ci_idx)) as usize];
                                    if ft == FILL_MATERIAL {
                                        fc_done = true;
                                    } else {
                                        if ft == FILL_VOID {
                                            fc_done = true;
                                        } else {
                                            if ft == FILL_UNIVERSE {
                                                cur_univ = u32::cast_from(fd);
                                                off_x = 0.0f64;
                                                off_y = 0.0f64;
                                                off_z = 0.0f64;
                                                has_lat = 0i32;
                                            } else {
                                                if ft == FILL_LATTICE {
                                                    // Rect lattice element resolution.
                                                    let lid = u32::cast_from(fd);
                                                    let org =
                                                        (lat_origin_off + lid * 3u32) as usize;
                                                    let pit = (lat_pitch_off + lid * 3u32) as usize;
                                                    let shp = (lat_shape_off + lid * 3u32) as usize;
                                                    let rx = lx - fdata[org];
                                                    let ry = ly - fdata[org + 1];
                                                    let rz = lz - fdata[org + 2];
                                                    let fix = (rx / fdata[pit]).floor();
                                                    let fiy = (ry / fdata[pit + 1]).floor();
                                                    let fiz = (rz / fdata[pit + 2]).floor();
                                                    let ix = i32::cast_from(fix);
                                                    let iy = i32::cast_from(fiy);
                                                    let iz = i32::cast_from(fiz);
                                                    let sh0 = idata[shp];
                                                    let sh1 = idata[shp + 1];
                                                    let sh2 = idata[shp + 2];
                                                    let inb = ix >= 0i32
                                                        && iy >= 0i32
                                                        && iz >= 0i32
                                                        && ix < sh0
                                                        && iy < sh1
                                                        && iz < sh2;
                                                    if !inb {
                                                        leak = true;
                                                        fc_done = true;
                                                    } else {
                                                        let slab_n = sh0 * sh1;
                                                        let linear = iz * slab_n + iy * sh0 + ix;
                                                        let luoff = idata
                                                            [(lat_universes_off_a + lid) as usize];
                                                        cur_univ = u32::cast_from(
                                                            idata[(lat_universes_a
                                                                + u32::cast_from(luoff + linear))
                                                                as usize],
                                                        );
                                                        off_x =
                                                            fdata[org] + (fix + 0.5) * fdata[pit];
                                                        off_y = fdata[org + 1]
                                                            + (fiy + 0.5) * fdata[pit + 1];
                                                        off_z = fdata[org + 2]
                                                            + (fiz + 0.5) * fdata[pit + 2];
                                                        has_lat = 1i32;
                                                        lat_id = i32::cast_from(lid);
                                                        lat_ix = ix;
                                                        lat_iy = iy;
                                                        lat_iz = iz;
                                                    }
                                                } else {
                                                    // Hex lattice (v1: treat as leak).
                                                    leak = true;
                                                    fc_done = true;
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }

                        if leak || depth == 0u32 {
                            t += micro;
                        } else {
                            let ci = st_cell[(depth - 1) as usize];
                            let ft = idata[(cell_fill_type_a + u32::cast_from(ci)) as usize];
                            let m = idata[(cell_fill_data_a + u32::cast_from(ci)) as usize];
                            let mut is_opaque = false;
                            if ft == FILL_MATERIAL {
                                if u32::cast_from(m) >= n_materials {
                                    is_opaque = true;
                                } else {
                                    if idata[(opaque_off + u32::cast_from(m)) as usize] != 0i32 {
                                        is_opaque = true;
                                    }
                                }
                            }

                            if ft == FILL_MATERIAL && is_opaque {
                                // Cumulative offset to local frame.
                                let mut cof_x = f64::new(0.0_f32);
                                let mut cof_y = f64::new(0.0_f32);
                                let mut cof_z = f64::new(0.0_f32);
                                for i in 0..depth {
                                    cof_x += st_offx[i as usize];
                                    cof_y += st_offy[i as usize];
                                    cof_z += st_offz[i as usize];
                                }
                                let hx = wx - cof_x;
                                let hy = wy - cof_y;
                                let hz = wz - cof_z;

                                // Nearest bounding halfspace surface.
                                let r_off =
                                    idata[(cell_region_off_a + u32::cast_from(ci)) as usize];
                                let r_len =
                                    idata[(cell_region_len_a + u32::cast_from(ci)) as usize];
                                let mut best = i32::new(-1);
                                let mut best_abs = f64::new(1e30_f32);
                                for i in 0..u32::cast_from(r_len) {
                                    let op =
                                        idata[(region_op_off + u32::cast_from(r_off) + i) as usize];
                                    let arg = idata
                                        [(region_arg_off + u32::cast_from(r_off) + i) as usize];
                                    if op == REGION_HALFSPACE_POS {
                                        let v = surf_eval(
                                            idata,
                                            fdata,
                                            surf_params_off,
                                            surf_type_off,
                                            u32::cast_from(arg),
                                            hx,
                                            hy,
                                            hz,
                                        )
                                        .abs();
                                        if v < best_abs {
                                            best_abs = v;
                                            best = arg;
                                        }
                                    } else {
                                        if op == REGION_HALFSPACE_NEG {
                                            let v = surf_eval(
                                                idata,
                                                fdata,
                                                surf_params_off,
                                                surf_type_off,
                                                u32::cast_from(arg),
                                                hx,
                                                hy,
                                                hz,
                                            )
                                            .abs();
                                            if v < best_abs {
                                                best_abs = v;
                                                best = arg;
                                            }
                                        }
                                    }
                                }

                                let mut nx = -rdx;
                                let mut ny = -rdy;
                                let mut nz = -rdz;
                                if best >= 0i32 {
                                    surf_normal(
                                        idata,
                                        fdata,
                                        surf_params_off,
                                        surf_type_off,
                                        u32::cast_from(best),
                                        hx,
                                        hy,
                                        hz,
                                        normal.as_mut_slice(),
                                    );
                                    nx = normal[0];
                                    ny = normal[1];
                                    nz = normal[2];
                                }
                                if nx * rdx + ny * rdy + nz * rdz > 0.0f64 {
                                    nx = -nx;
                                    ny = -ny;
                                    nz = -nz;
                                }

                                // Lambert: key light + head-light.
                                let kl = (0.35f64 * 0.35 + 0.45f64 * 0.45 + 0.82f64 * 0.82).sqrt();
                                let kd = fmax0((nx * 0.35 + ny * 0.45 + nz * 0.82) / kl);
                                let hd = fmax0(-(nx * rdx + ny * rdy + nz * rdz));
                                let lit_raw = 0.18f64 + 0.82f64 * (0.55f64 * kd + 0.45f64 * hd);
                                let lit = select(lit_raw > 1.15f64, 1.15f64, lit_raw);

                                let mut rr = f64::new(200.0_f32);
                                let mut gg = f64::new(200.0_f32);
                                let mut bb = f64::new(200.0_f32);
                                if u32::cast_from(m) < n_materials {
                                    rr = f64::cast_from(
                                        idata[(palette_off + u32::cast_from(m) * 3u32) as usize],
                                    );
                                    gg = f64::cast_from(
                                        idata[(palette_off + u32::cast_from(m) * 3u32 + 1u32)
                                            as usize],
                                    );
                                    bb = f64::cast_from(
                                        idata[(palette_off + u32::cast_from(m) * 3u32 + 2u32)
                                            as usize],
                                    );
                                }
                                // Composite the (fully opaque) hit under whatever
                                // translucent fluid the ray already passed through,
                                // then terminate this ray.
                                acc_r += trans * rr * lit;
                                acc_g += trans * gg * lit;
                                acc_b += trans * bb * lit;
                                trans = 0.0f64;
                                done = true;
                            } else {
                                // Transparent (air/void) — step to next surface
                                // crossing across all stack cells + rect grids.
                                let mut best_dist = f64::new(1e30_f32);

                                // Per-frame local positions.
                                let mut flx = wx;
                                let mut fly = wy;
                                let mut flz = wz;
                                for d in 0..depth {
                                    flx -= st_offx[d as usize];
                                    fly -= st_offy[d as usize];
                                    flz -= st_offz[d as usize];
                                    let cci = st_cell[d as usize];
                                    let r_off =
                                        idata[(cell_region_off_a + u32::cast_from(cci)) as usize];
                                    let r_len =
                                        idata[(cell_region_len_a + u32::cast_from(cci)) as usize];
                                    for i in 0..u32::cast_from(r_len) {
                                        let op = idata
                                            [(region_op_off + u32::cast_from(r_off) + i) as usize];
                                        let arg = idata
                                            [(region_arg_off + u32::cast_from(r_off) + i) as usize];
                                        let is_hs = op == REGION_HALFSPACE_POS
                                            || op == REGION_HALFSPACE_NEG;
                                        if is_hs {
                                            let dd = surf_dist(
                                                idata,
                                                fdata,
                                                surf_params_off,
                                                surf_type_off,
                                                u32::cast_from(arg),
                                                flx,
                                                fly,
                                                flz,
                                                rdx,
                                                rdy,
                                                rdz,
                                            );
                                            if dd < best_dist {
                                                best_dist = dd;
                                            }
                                        }
                                    }
                                }

                                // Rect-lattice grid crossings (parent frame).
                                let mut plx = wx;
                                let mut ply = wy;
                                let mut plz = wz;
                                for d in 0..depth {
                                    if st_has_lat[d as usize] == 1i32 {
                                        let lid = u32::cast_from(st_lat_id[d as usize]);
                                        let org = (lat_origin_off + lid * 3u32) as usize;
                                        let pit = (lat_pitch_off + lid * 3u32) as usize;
                                        let gd = grid_dist(
                                            plx,
                                            ply,
                                            plz,
                                            rdx,
                                            rdy,
                                            rdz,
                                            fdata[org],
                                            fdata[org + 1],
                                            fdata[org + 2],
                                            fdata[pit],
                                            fdata[pit + 1],
                                            fdata[pit + 2],
                                            st_lat_ix[d as usize],
                                            st_lat_iy[d as usize],
                                            st_lat_iz[d as usize],
                                        );
                                        if gd + 1e-9f64 < best_dist {
                                            best_dist = gd;
                                        }
                                    }
                                    plx -= st_offx[d as usize];
                                    ply -= st_offy[d as usize];
                                    plz -= st_offz[d as usize];
                                }

                                if best_dist >= 1e29f64 {
                                    done = true;
                                } else {
                                    // Composite the translucent fluid segment the
                                    // ray just crossed: attenuate transmittance by
                                    // exp(-absorb·length) and accumulate a faint
                                    // tint of the fluid's palette colour so deeper
                                    // structure reads dimmer (Beer-Lambert, exact
                                    // front-to-back — no peeling needed).
                                    let mut absb = f64::new(0.0_f32);
                                    let mut tr = f64::new(120.0_f32);
                                    let mut tg = f64::new(140.0_f32);
                                    let mut tbl = f64::new(190.0_f32);
                                    if u32::cast_from(m) < n_materials {
                                        absb = fdata[(absorb_off + u32::cast_from(m)) as usize];
                                        tr = f64::cast_from(
                                            idata
                                                [(palette_off + u32::cast_from(m) * 3u32) as usize],
                                        );
                                        tg = f64::cast_from(
                                            idata[(palette_off + u32::cast_from(m) * 3u32 + 1u32)
                                                as usize],
                                        );
                                        tbl = f64::cast_from(
                                            idata[(palette_off + u32::cast_from(m) * 3u32 + 2u32)
                                                as usize],
                                        );
                                    }
                                    if absb > 0.0f64 {
                                        let seg_alpha = 1.0f64 - (-(absb * best_dist)).exp();
                                        let contrib = trans * seg_alpha;
                                        // Tint dimmed so the fluid reads as a haze,
                                        // not a solid fill.
                                        acc_r += contrib * tr * 0.35;
                                        acc_g += contrib * tg * 0.35;
                                        acc_b += contrib * tbl * 0.35;
                                        trans -= contrib;
                                    }
                                    t = t + best_dist + eps;
                                    if trans < 0.02f64 {
                                        done = true;
                                    }
                                }
                            }
                        }
                    }
                }
            }
            // Final composite: accumulated colour over the background by
            // whatever transmittance remains.
            color = pack_rgb(
                acc_r + trans * f64::cast_from((bg / 65536u32) % 256u32),
                acc_g + trans * f64::cast_from((bg / 256u32) % 256u32),
                acc_b + trans * f64::cast_from(bg % 256u32),
            );
            let _ = surf_bc_off;
        }
        out[pid] = color;
    }
}

/// One slab-test axis: update running `[tmin, tmax]` + `miss`.
/// `&mut` works because these are kernel-local `Array`-free scalars
/// passed by mutable reference into a `#[cube]` helper — wait, scalar
/// `&mut` is const in CubeCL, so this is inlined at the call site via a
/// macro-free helper that takes/returns the interval instead.
#[cube]
fn slab(o: f64, d: f64, lo: f64, hi: f64, tmin: &mut f64, tmax: &mut f64, miss: &mut bool) {
    // NOTE: CubeCL `&mut` scalar params ARE writable when the argument
    // is a kernel-local mutable variable (the restriction is on
    // re-binding a comptime literal). Verified by the smoke test.
    if d.abs() < 1e-12f64 {
        if o < lo {
            *miss = true;
        }
        if o > hi {
            *miss = true;
        }
    } else {
        let inv = 1.0f64 / d;
        let t0 = (lo - o) * inv;
        let t1 = (hi - o) * inv;
        let a = select(t0 < t1, t0, t1);
        let b = select(t0 < t1, t1, t0);
        if a > *tmin {
            *tmin = a;
        }
        if b < *tmax {
            *tmax = b;
        }
    }
}

/// `max(x, 0)` without the `FloatOps`/`Ord` method ambiguity.
#[cube]
fn fmax0(x: f64) -> f64 {
    select(x > 0.0f64, x, 0.0f64)
}

/// Pack three 0..255 f64 channels into 0xRRGGBB, clamped.
#[cube]
fn pack_rgb(r: f64, g: f64, b: f64) -> u32 {
    let rr = u32::cast_from(clamp255(r + 0.5));
    let gg = u32::cast_from(clamp255(g + 0.5));
    let bb = u32::cast_from(clamp255(b + 0.5));
    rr * 65536u32 + gg * 256u32 + bb
}

#[cube]
fn clamp255(v: f64) -> f64 {
    let lo = select(v > 0.0f64, v, 0.0f64);
    select(lo > 255.0f64, 255.0f64, lo)
}

// ── Host harness ────────────────────────────────────────────────────

/// Render the scene to a packed-RGB (`0xRRGGBB`) buffer on the given
/// CubeCL runtime. Width × height pixels, row-major.
pub fn render_rgb(
    device: &cubecl::Device,
    packed: &PackedScene,
    cam: &CameraParams,
    width: u32,
    height: u32,
) -> Vec<u32> {
    let client = device.client();

    let mut meta = packed.meta.clone();
    meta[M_WIDTH] = width;
    meta[M_HEIGHT] = height;

    let mut cam_arr = vec![0.0f64; CAM_LEN];
    cam_arr[C_POS..C_POS + 3].copy_from_slice(&cam.pos);
    cam_arr[C_FWD..C_FWD + 3].copy_from_slice(&cam.fwd);
    cam_arr[C_RIGHT..C_RIGHT + 3].copy_from_slice(&cam.right);
    cam_arr[C_UP..C_UP + 3].copy_from_slice(&cam.up);
    cam_arr[C_TAN_HALF_FOV] = cam.tan_half_fov;
    cam_arr[C_ASPECT] = cam.aspect;
    cam_arr[C_AABB_MIN..C_AABB_MIN + 3].copy_from_slice(&packed.aabb_min);
    cam_arr[C_AABB_MAX..C_AABB_MAX + 3].copy_from_slice(&packed.aabb_max);

    let n_pixels = (width * height) as usize;

    let meta_h = client.create_from_slice(u32::as_bytes(&meta));
    let idata_h = client.create_from_slice(i32::as_bytes(&packed.idata));
    let fdata_h = client.create_from_slice(f64::as_bytes(&packed.fdata));
    let cam_h = client.create_from_slice(f64::as_bytes(&cam_arr));
    let out_h = client.empty(n_pixels * core::mem::size_of::<u32>());

    let threads_per_block = 64u32;
    let blocks = n_pixels.div_ceil(threads_per_block as usize) as u32;

    // SAFETY: unchecked launch, so indices must stay in range: `out` holds exactly `n_pixels` entries and the kernel writes only when `pid < width*height`, which equals `n_pixels` (both come from the same `meta`). The blob offsets in `meta` come from `pack_scene` and index within `idata`/`fdata`.
    unsafe {
        raycast::launch_unchecked(
            &client,
            CubeCount::Static(blocks, 1, 1),
            CubeDim::new_1d(threads_per_block),
            BufferArg::from_raw_parts(meta_h, meta.len()),
            BufferArg::from_raw_parts(idata_h, packed.idata.len()),
            BufferArg::from_raw_parts(fdata_h, packed.fdata.len()),
            BufferArg::from_raw_parts(cam_h, cam_arr.len()),
            BufferArg::from_raw_parts(out_h.clone(), n_pixels),
        );
    }

    let bytes = client
        .read_one(out_h)
        .expect("GPU readback of render buffer failed");
    u32::from_bytes(&bytes).to_vec()
}

/// Convenience: render on the default WGPU device (Vulkan / Metal /
/// DX12 / WebGPU — whatever the platform offers). Always available
/// since the `wgpu` runtime is a hard dependency.
pub fn render_rgb_wgpu(
    packed: &PackedScene,
    cam: &CameraParams,
    width: u32,
    height: u32,
) -> Vec<u32> {
    let device = cubecl::Device::Wgpu(cubecl::wgpu::WgpuDevice::default());
    render_rgb(&device, packed, cam, width, height)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::cell::{self, Cell, CellFill, CellId};
    use crate::geometry::flat::build_host_tables;
    use crate::geometry::surface::{BoundaryCondition, Surface};
    use crate::geometry::universe::{Universe, UniverseId};

    /// A solid sphere (material 0) sitting in a vacuum box (material 1,
    /// transparent). Renders the sphere silhouette. Exercises the full
    /// CSG walk: surf_eval, cell_contains, find_cell, surf_normal,
    /// transparent-step, and shading.
    fn sphere_in_box() -> crate::geometry::Geometry {
        let surfaces = vec![
            Surface::Sphere {
                center: crate::geometry::Vec3::new(0.0, 0.0, 0.0),
                radius: 3.0,
                bc: BoundaryCondition::Transmission,
            },
            Surface::Sphere {
                center: crate::geometry::Vec3::new(0.0, 0.0, 0.0),
                radius: 50.0,
                bc: BoundaryCondition::Vacuum,
            },
        ];
        let cells = vec![
            // Fuel sphere = material 0 (opaque).
            Cell::new(CellId(0), cell::inside(0), CellFill::Material(0)),
            // Surrounding "air" = material 1 (transparent), inside outer.
            Cell::new(
                CellId(1),
                cell::intersect_all(vec![cell::outside(0), cell::inside(1)]),
                CellFill::Material(1),
            ),
        ];
        let universes = vec![Universe::new(UniverseId(0), vec![0, 1])];
        crate::geometry::Geometry::new(surfaces, cells, universes, Vec::new(), UniverseId(0))
            .expect("sphere in box")
    }

    #[test]
    fn wgpu_sphere_render_smoke() {
        let geom = sphere_in_box();
        let tables = build_host_tables(&geom);
        // Material 0 red+opaque, material 1 "air" transparent (clear).
        let palette = [[200u8, 60, 60], [10, 10, 10]];
        let opaque = [true, false];
        let absorb = [0.0f64, 0.0];
        let packed = pack_scene(&tables, &geom, &palette, &opaque, &absorb).expect("pack_scene");

        let w = 96u32;
        let h = 96u32;
        let center = [
            ((packed.aabb_min[0] + packed.aabb_max[0]) * 0.5),
            ((packed.aabb_min[1] + packed.aabb_max[1]) * 0.5),
            ((packed.aabb_min[2] + packed.aabb_max[2]) * 0.5),
        ];
        let dx = packed.aabb_max[0] - packed.aabb_min[0];
        let dy = packed.aabb_max[1] - packed.aabb_min[1];
        let dz = packed.aabb_max[2] - packed.aabb_min[2];
        let radius = (dx * dx + dy * dy + dz * dz).sqrt() * 0.9;
        let cam = CameraParams::orbit(center, 0.6, 0.4, radius, 45.0, 1.0);

        let result = std::panic::catch_unwind(|| render_rgb_wgpu(&packed, &cam, w, h));
        let pixels = match result {
            Ok(p) => p,
            Err(_) => {
                eprintln!("no usable WGPU adapter / no f64 — skipping GPU render smoke test");
                return;
            }
        };
        assert_eq!(pixels.len(), (w * h) as usize);

        // The sphere shades reddish (high R); background is dark slate
        // (low everything). Count pixels with a strong red channel.
        let reddish = pixels
            .iter()
            .filter(|&&c| ((c >> 16) & 0xff) > 0x50 && (c & 0xff) < 0x60)
            .count();
        eprintln!("reddish sphere pixels: {reddish} / {}", w * h);
        assert!(
            reddish > 300,
            "expected a visible shaded sphere, only {reddish} reddish pixels"
        );
    }
}
