# AI, here is you mission. read this code. don't follow up with questions or give me code unless i ask for it.
#
# STANDING ORDERS: 
# don't delete these comments.
# don't cast into floats unless its necessary.
# keep the units consistent throughout the simulation.
# use lambdas if they are necessary.
# use a single empty line to separate functions and classes.
# use trapz instead of trapezoid.
# don't aggressively split lines into multiple lines. i can read long lines.
#
# CLOSE-TERM CHANGES:
# reference thrust and pressure data is in the file "reference-408.txt". 
# first column is time in seconds, 2nd is force, 4th column is chamber pressure.
# plot the reference data and the simulation results on the same plot for comparison. reference data should be green.
#
# FUTURE CHANGES:
# Parse grain geometry from an indexed declarative ASCII DSL text file (point, line, polyline, sphere, torus. solid/void/inhibitor roles) into MotorConfig.
# Split the file into clean modules (config.py, solver.py, viewer.py, maybe more)
# Add 1D erosive burning to ParaPhysics
# enable parametric optimization runs. how to input geometry? maybe a separate file with a function that returns a MotorConfig object. maybe a separate file for each geometry type. maybe a single file with multiple functions for each geometry type.

import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

Phase = Literal[
    "INIT",
    "IGNITION",
    "MAIN_BURN",
    "BLOWDOWN",
    "CUTOFF_TIME",
    "CUTOFF_STEPS",
    "CUTOFF_THRUST",
    "CUTOFF_PRESSURE",
]
TERMINAL_PHASES: tuple[Phase, ...] = (
    "CUTOFF_TIME",
    "CUTOFF_STEPS",
    "CUTOFF_THRUST",
    "CUTOFF_PRESSURE",
)

import numpy as np
import pyvista as pv
import shapely
import skfmm
from scipy.interpolate import interpn
from scipy.ndimage import map_coordinates
from shapely.geometry import Point, Polygon
from skimage.measure import marching_cubes

Point2D = tuple[float, float]
Poly2D  = tuple[Point2D, ...]
MultiPoly2D = tuple[Poly2D, ...]
Circle2D = tuple[float, float, float]

# --- Physical Motor Design ---
@dataclass(frozen=True)
class ParaPro:
    rho_p:  float = 1720.0        # [kg/m^3]
    c_star: float = 1520.0        # [m/s]
    burn_a: float = 5.603087e-6   # [m/s / Pa^n]
    burn_n: float = 0.49887       # [-]
    gamma:  float = 1.20          # [-] ratio of specific heats
    r_gas_j_kgk: float = 310.0    # [J/(kg·K)] combustion gas constant
    t_flame_k: float = 3100.0     # [K] flame temperature

@dataclass(frozen=True)
class ParaMot:
    throat_radius_mm: float = 25.0
    throat_erosion_ref_mm_s: float = 0.8   # radial erosion rate at reference pressure [mm/s]
    throat_erosion_p_ref_pa: float = 7e6   # reference chamber pressure for erosion [Pa]
    throat_erosion_exp: float = 0.8        # pressure exponent (Bartz convective ~0.8)
    cf: float = 1.45
    chamber_vol_m3: float = 0.035          # total internal casing + convergent nozzle volume [m^3]
    p_amb_pa: float = 101300.0             # ambient / initial chamber pressure [Pa]

@dataclass(frozen=True)
class Geo_ZR_Grain:
    # Closed 2D (z, r) [mm] polygon defining the base solid propellant cross-section
    solid_poly_zr: Poly2D = (
        (0.00, 33.2464),
        (0.00, 87.12),
        (131.047, 87.12),
        (157.2564, 88.00),
        (1074.5854, 88.00),
        (1100.7948, 87.12),
        (1310.47, 87.12),
        (1310.47, 33.748),
        (945.8972, 33.748),
    )
    # 2D (z, r) [mm] polygons subtracted from solid_poly_zr
    void_polys_zr: MultiPoly2D = (
        ((3.00, 58.94), (3.00, 90.00), (-16.00, 90.00), (-16.00, 39.94)),
        ((1326.47, 30.32), (1326.47, 90.00), (1297.47, 90.00), (1297.47, 64.88)),
    )
    # 2D (z_center, r_center, r_minor) [mm] circular voids subtracted from solid_poly_zr
    void_circles_zr: tuple[Circle2D, ...] = (
        (0.0, 71.5, 11.0),
        (1297.47, 73.40, 5.5),
    )
    # 2D (z, r) [mm] polylines marking inhibited surfaces (buffered by inhibitor_eps_mm)
    inhibitor_lines_zr: MultiPoly2D = (
        (
            (0.00, 87.12),
            (131.047, 87.12),
            (157.2564, 88.00),
            (1074.5854, 88.00),
            (1100.7948, 87.12),
            (1310.47, 87.12),
        ),
    )
    # Optional 2D (z, r) [mm] polygons marking inhibited zones
    inhibitor_polys_zr: MultiPoly2D = ()

@dataclass(frozen=True)
class Geo_XY_Finocyl:
    num_fins: int = 5
    half_width_root_mm: float = 10.36
    half_width_tip_mm: float = 4.72
    tip_radius_mm: float = 64.49
    z_aft_mm: float = 1320.0
    z_taper_start_mm: float = 1060.47
    taper_angle_deg: float = 20.0

# --- Fidelity & Execution Settings ---
@dataclass(frozen=True)
class ParaSolver:
    n_voxels: int = 500_000
    axial_stretch: float = 2.0
    dt_min: float = 0.01
    dt_max: float = 0.30
    dt_blowdown: float = 0.01
    dw_max_mm: float = 1.0
    ignition_pc_fraction: float = 0.90
    min_free_vol_m3: float = 1e-6
    time_eps_s: float = 1e-9
    substeps_ode: int = 20
    vol_sub_samples: int = 4
    cutoff_time_s:    float = 4.0
    cutoff_pc_ratio:  float = 1.02
    cutoff_thrust_kn: float = 0.1
    cutoff_steps:       int = 200

@dataclass(frozen=True)
class ParaPhysics:
    enable_throat_erosion: bool = True
    use_unsteady_pc_ode: bool = True

@dataclass(frozen=True)
class ParaFid:
    solver: ParaSolver = ParaSolver()
    physics: ParaPhysics = ParaPhysics()
    # Geometric & SDF numerical tolerances
    sdf_2d_oversample: int = 4
    sdf_2d_min_pts: int = 100
    inhibitor_eps_mm: float = 0.25
    envelope_offset_mm: float = 1e-3
    empty_geom_dist_mm: float = 1e6
    wall_skin_tol_factor: float = 0.20
    envelope_margin_factor: float = 0.25
    fixed_tol_factor: float = 0.50

@dataclass(frozen=True)
class MotorConfig:
    pro: ParaPro = ParaPro()
    mot: ParaMot = ParaMot()
    grain: Geo_ZR_Grain = Geo_ZR_Grain()
    finocyl: Geo_XY_Finocyl | None = Geo_XY_Finocyl()
    fid: ParaFid = ParaFid()

@dataclass(frozen=True)
class State_Grid:
    spacing: tuple[float, float, float]
    origin: np.ndarray
    phi_envelope: np.ndarray
    d_fixed: np.ndarray
    phi_burn_initial: np.ndarray

@dataclass
class Step:
    step_no: int = 0
    time_s: float = 0.0
    dt_s: float = 0.0
    web_mm: float = 0.0
    web_rem_mm: float = 0.0
    pc_pa: float = 0.0
    pc_max_pa: float = 0.0
    r_throat_mm: float = 0.0
    throat_area_mm2: float = 0.0
    burning_area_mm2: float = 0.0
    fixed_area_mm2: float = 0.0
    vol_mm3: float = 0.0
    kn: float = 0.0
    rb_mm_s: float = 0.0
    rt_dot_mm_s: float = 0.0
    thrust_kn: float = 0.0
    thrust_max_kn: float = 0.0
    mdot_kg_s: float = 0.0
    m_prop_kg: float = 0.0
    total_impulse_ns: float = 0.0
    isp_s: float = 0.0
    phase: Phase = "INIT"
    burn_mesh: pv.PolyData | None = None
    fixed_mesh: pv.PolyData | None = None

@dataclass(frozen=True)
class SummarySteps:
    t_action_s: float = 0.0
    pc_avg_pa: float = 0.0
    thrust_avg_kn: float = 0.0

@dataclass
class EventMarkers:
    time_events: tuple = ()
    pc_points:   tuple = ()
    f_points:    tuple = ()
    web_events:  tuple = ()

# --- Physics & Math Helpers ---
def burn_rate_m_s(cfg: MotorConfig, pc_pa: float) -> float:
    return cfg.pro.burn_a * (pc_pa ** cfg.pro.burn_n) if pc_pa >= cfg.mot.p_amb_pa else 0.0

def mdot_kg_s(cfg: MotorConfig, pc_pa: float, at_m2: float) -> float:
    if pc_pa <= cfg.mot.p_amb_pa or at_m2 <= 0.0:
        return 0.0
    g = cfg.pro.gamma
    p_crit = cfg.mot.p_amb_pa * ((0.5 * (g + 1.0)) ** (g / (g - 1.0)))
    if pc_pa >= p_crit:
        return (pc_pa * at_m2) / cfg.pro.c_star
    pr = cfg.mot.p_amb_pa / pc_pa
    rt = cfg.pro.r_gas_j_kgk * cfg.pro.t_flame_k
    term = (2.0 * g / ((g - 1.0) * rt)) * ((pr ** (2.0 / g)) - (pr ** ((g + 1.0) / g)))
    return pc_pa * at_m2 * np.sqrt(max(0.0, term))

def throat_erosion_rate_mm_s(cfg: MotorConfig, pc_pa: float) -> float:
    if (not cfg.fid.physics.enable_throat_erosion) or cfg.mot.throat_erosion_ref_mm_s <= 0.0 or pc_pa <= cfg.mot.p_amb_pa:
        return 0.0
    p_ref = max(cfg.mot.throat_erosion_p_ref_pa, 1.0)
    return cfg.mot.throat_erosion_ref_mm_s * ((pc_pa / p_ref) ** cfg.mot.throat_erosion_exp)

def estimate_eq_pressure_pa(cfg: MotorConfig, kn: float) -> float:
    if kn <= 0.0:
        return cfg.mot.p_amb_pa
    pc_eq = (cfg.pro.rho_p * cfg.pro.burn_a * cfg.pro.c_star * kn) ** (1.0 / (1.0 - cfg.pro.burn_n))
    return max(pc_eq, cfg.mot.p_amb_pa)

# --- Geometry & Grid Construction ---
def initialize_2d_profiles(cfg: MotorConfig):
    """Build physical 2D grain polygon, burning boundary, and inhibited boundary in [mm]."""
    grain_phys = Polygon(cfg.grain.solid_poly_zr).buffer(0)

    voids = [Polygon(poly_pts).buffer(0) for poly_pts in cfg.grain.void_polys_zr]
    voids.extend(
        Point(z_c, r_c).buffer(r_m, quad_segs=32)
        for z_c, r_c, r_m in cfg.grain.void_circles_zr
    )
    if voids:
        grain_phys = grain_phys.difference(shapely.union_all(voids))

    masks = [shapely.LineString(line_pts).buffer(cfg.fid.inhibitor_eps_mm) for line_pts in cfg.grain.inhibitor_lines_zr]
    masks.extend(Polygon(poly_pts).buffer(0) for poly_pts in cfg.grain.inhibitor_polys_zr)

    boundary = grain_phys.boundary
    if masks:
        fixed_geom = boundary.intersection(shapely.union_all(masks))
        burn_geom = boundary.difference(fixed_geom)
    else:
        fixed_geom = shapely.GeometryCollection()
        burn_geom = boundary

    return grain_phys, burn_geom, fixed_geom

def initialize_finocyl_sdf(cfg: MotorConfig, Z: np.ndarray, rad: np.ndarray, theta: np.ndarray) -> np.ndarray:
    """Signed distance field for 3D tapered finocyl slots in [mm] (negative inside void)."""
    assert cfg.finocyl is not None
    sector = 2.0 * np.pi / cfg.finocyl.num_fins
    alpha_sym = (theta + 0.5 * sector) % sector - 0.5 * sector
    y_rot = rad * np.cos(alpha_sym)
    x_rot = np.abs(rad * np.sin(alpha_sym))

    dx_w = cfg.finocyl.half_width_tip_mm - cfg.finocyl.half_width_root_mm
    dy_w = cfg.finocyl.tip_radius_mm
    tan_a = np.tan(np.deg2rad(cfg.finocyl.taper_angle_deg))

    d_side = ((x_rot - cfg.finocyl.half_width_root_mm) * dy_w - y_rot * dx_w) / np.hypot(dx_w, dy_w)
    d_tip_flat = y_rot - cfg.finocyl.tip_radius_mm
    d_tip_ramp = ((y_rot - cfg.finocyl.tip_radius_mm) + tan_a * (cfg.finocyl.z_taper_start_mm - Z)) / np.hypot(1.0, tan_a)
    d_aft = Z - cfg.finocyl.z_aft_mm

    distances = [d_side, d_tip_flat, d_tip_ramp, d_aft]
    dist_out = np.sqrt(np.sum(np.square([np.maximum(d, 0.0) for d in distances]), axis=0))
    dist_in = np.minimum(0.0, np.maximum.reduce(distances, axis=0))
    return dist_out + dist_in

def build_state_grid(cfg: MotorConfig) -> State_Grid:
    """Derive domain bounds from grain geometry, size grid from n_voxels & axial_stretch, and build 3D SDFs."""
    poly, burn_geom, fixed_geom = initialize_2d_profiles(cfg)
    z_min_g, _, z_max_g, r_max_g = poly.bounds

    lx = 2.0 * r_max_g
    ly = 2.0 * r_max_g
    lz = z_max_g - z_min_g

    h_xy = ((lx * ly * lz) / (cfg.fid.solver.n_voxels * cfg.fid.solver.axial_stretch)) ** (1.0 / 3.0)
    h_z = h_xy * cfg.fid.solver.axial_stretch

    nx = max(4, round(lx / h_xy) + 1)
    ny = max(4, round(ly / h_xy) + 1)
    nz = max(4, round(lz / h_z) + 1)

    dx = lx / (nx - 1)
    dy = ly / (ny - 1)
    dz = lz / (nz - 1)
    spacing = (dx, dy, dz)

    x = np.linspace(-r_max_g - dx, r_max_g + dx, nx + 2)
    y = np.linspace(-r_max_g - dy, r_max_g + dy, ny + 2)
    z = np.linspace(z_min_g - dz, z_max_g + dz, nz + 2)

    X, Y, Z = np.meshgrid(x, y, z, indexing="ij")
    rad = np.hypot(X, Y)
    theta = np.arctan2(Y, X)

    r_corner = np.max(rad)
    nz_2d = max(cfg.fid.sdf_2d_min_pts, round((z[-1] - z[0]) / (dz / cfg.fid.sdf_2d_oversample)) + 1)
    nr_2d = max(cfg.fid.sdf_2d_min_pts, round(r_corner / (min(dx, dy) / cfg.fid.sdf_2d_oversample)) + 1)
    z_1d = np.linspace(z[0], z[-1], nz_2d)
    r_1d = np.linspace(0.0, r_corner, nr_2d)

    Zg, Rg = np.meshgrid(z_1d, r_1d, indexing="ij")
    pts_2d = shapely.points(Zg.ravel(), Rg.ravel())

    sign_2d = np.where(shapely.contains(poly, pts_2d), 1.0, -1.0).reshape(Zg.shape)
    d_all_2d = shapely.distance(pts_2d, poly.boundary).reshape(Zg.shape)
    d_burn_2d = (
        shapely.distance(pts_2d, burn_geom).reshape(Zg.shape)
        if not burn_geom.is_empty
        else np.full(Zg.shape, cfg.fid.empty_geom_dist_mm)
    )
    d_fixed_2d = (
        shapely.distance(pts_2d, fixed_geom).reshape(Zg.shape)
        if not fixed_geom.is_empty
        else np.full(Zg.shape, cfg.fid.empty_geom_dist_mm)
    )

    phi_env_2d = sign_2d * d_all_2d - cfg.fid.envelope_offset_mm
    in_void_2d = (sign_2d < 0.0) & (d_burn_2d <= d_fixed_2d)
    phi_burn_2d = np.where(in_void_2d, -d_burn_2d, d_burn_2d)

    query_zr = np.column_stack((Z.ravel(), rad.ravel()))
    phi_envelope = interpn((z_1d, r_1d), phi_env_2d, query_zr, bounds_error=False, fill_value=None).reshape(Z.shape)
    d_fixed = interpn((z_1d, r_1d), d_fixed_2d, query_zr, bounds_error=False, fill_value=None).reshape(Z.shape)
    phi_burn_initial = interpn((z_1d, r_1d), phi_burn_2d, query_zr, bounds_error=False, fill_value=None).reshape(Z.shape)

    if cfg.finocyl is not None:
        phi_burn_initial = np.minimum(phi_burn_initial, initialize_finocyl_sdf(cfg, Z, rad, theta))

    # Re-initialize full signed distance across zero-crossing to avoid a C0 stitch seam
    masked_phi = np.ma.MaskedArray(phi_burn_initial, mask=(phi_envelope < -2.0 * max(spacing)))
    phi_fmm = np.asarray(skfmm.distance(masked_phi, dx=spacing, order=2).filled(cfg.fid.empty_geom_dist_mm))
    h_max = max(spacing)
    blend = np.clip((phi_burn_initial + h_max) / (2.0 * h_max), 0.0, 1.0)
    phi_burn_initial = (1.0 - blend) * phi_burn_initial + blend * phi_fmm

    return State_Grid(
        spacing=spacing,
        origin=np.array([x[0], y[0], z[0]]),
        phi_envelope=phi_envelope,
        d_fixed=d_fixed,
        phi_burn_initial=phi_burn_initial,
    )

def extract_surface(
    cfg: MotorConfig,
    grid: State_Grid,
    step: Step,
    build_meshes: bool = True,
) -> None:
    """Populate geometry, surface areas, solid volume, meshes, and burnout transition directly on step."""
    phi = np.minimum(grid.phi_envelope, grid.phi_burn_initial - step.web_mm)
    step.web_rem_mm = float(np.max(phi))
    if np.min(phi) >= 0.0 or step.web_rem_mm <= 0.0:
        step.phase = "BLOWDOWN"
        step.burning_area_mm2 = 0.0
        step.vol_mm3 = 0.0
        return

    verts, faces, _, _ = marching_cubes(phi, level=0.0, spacing=grid.spacing)
    verts += grid.origin

    # Classify at vertices first, then take majority per triangle for cleaner surface boundaries
    vert_coords = ((verts - grid.origin) / np.asarray(grid.spacing)).T
    v_env = map_coordinates(grid.phi_envelope, vert_coords, order=1, mode="nearest")
    v_burn = map_coordinates(grid.phi_burn_initial, vert_coords, order=1, mode="nearest") - step.web_mm
    v_dfix = map_coordinates(grid.d_fixed, vert_coords, order=1, mode="nearest")

    h_min, h_max = min(grid.spacing), max(grid.spacing)
    vert_fixed = (v_dfix < cfg.fid.wall_skin_tol_factor * h_min) | (
        (v_env <= v_burn + cfg.fid.envelope_margin_factor * h_min)
        & (v_dfix < cfg.fid.fixed_tol_factor * h_max)
    )
    fixed_mask = np.sum(vert_fixed[faces], axis=1) >= 2
    burning_mask = ~fixed_mask

    p1, p2, p3 = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    tri_areas = 0.5 * np.linalg.norm(np.cross(p2 - p1, p3 - p1), axis=1)

    # Sub-cell trilinear quadrature on boundary cells for accurate solid volume (phi > 0)
    dv = grid.spacing[0] * grid.spacing[1] * grid.spacing[2]
    h_diag = np.hypot(np.hypot(grid.spacing[0], grid.spacing[1]), grid.spacing[2])
    c000 = phi[:-1, :-1, :-1]
    c100 = phi[1:, :-1, :-1]
    c010 = phi[:-1, 1:, :-1]
    c110 = phi[1:, 1:, :-1]
    c001 = phi[:-1, :-1, 1:]
    c101 = phi[1:, :-1, 1:]
    c011 = phi[:-1, 1:, 1:]
    c111 = phi[1:, 1:, 1:]

    interior_count = np.count_nonzero(c000 > h_diag)
    c_max = np.maximum.reduce([c000, c100, c010, c110, c001, c101, c011, c111])
    boundary_mask = (c000 <= h_diag) & (c_max > 0.0)

    if np.any(boundary_mask):
        n_sub = cfg.fid.solver.vol_sub_samples
        sub_1d = (np.arange(n_sub) + 0.5) / n_sub
        sx, sy, sz = np.meshgrid(sub_1d, sub_1d, sub_1d, indexing="ij")
        sx, sy, sz = sx.ravel(), sy.ravel(), sz.ravel()

        c00 = c000[boundary_mask][:, None] * (1.0 - sx) + c100[boundary_mask][:, None] * sx
        c10 = c010[boundary_mask][:, None] * (1.0 - sx) + c110[boundary_mask][:, None] * sx
        c01 = c001[boundary_mask][:, None] * (1.0 - sx) + c101[boundary_mask][:, None] * sx
        c11 = c011[boundary_mask][:, None] * (1.0 - sx) + c111[boundary_mask][:, None] * sx
        phi_sub = (c00 * (1.0 - sy) + c10 * sy) * (1.0 - sz) + (c01 * (1.0 - sy) + c11 * sy) * sz
        step.vol_mm3 = (interior_count + np.sum(phi_sub > 0.0) / (n_sub ** 3)) * dv
    else:
        step.vol_mm3 = interior_count * dv

    raw_burn_area = float(np.sum(tri_areas * burning_mask))
    step.fixed_area_mm2 = float(np.sum(tri_areas * fixed_mask))
    if raw_burn_area <= 0.0:
        step.phase = "BLOWDOWN"
        step.burning_area_mm2 = 0.0
    else:
        step.burning_area_mm2 = raw_burn_area

    if build_meshes:
        burn_faces = faces[burning_mask]
        fixed_faces = faces[fixed_mask]
        if step.phase != "BLOWDOWN" and len(burn_faces) > 0:
            step.burn_mesh = pv.PolyData(verts, np.column_stack((np.full(len(burn_faces), 3), burn_faces)).ravel())
        if len(fixed_faces) > 0:
            step.fixed_mesh = pv.PolyData(verts, np.column_stack((np.full(len(fixed_faces), 3), fixed_faces)).ravel())

# --- 0D Ballistics & Time Integration ---
def integrate_chamber_pressure(
    cfg: MotorConfig,
    pc_pa_0: float,
    dt_step: float,
    ab_0_m2: float,
    ab_1_m2: float,
    v_free_0_m3: float,
    v_free_1_m3: float,
    at_0_m2: float,
    at_1_m2: float,
) -> float:
    """Integrate 0D unsteady chamber pressure ODE over dt_step via RK4, or evaluate quasi-steady equilibrium."""
    if not cfg.fid.physics.use_unsteady_pc_ode:
        kn_1 = (ab_1_m2 / at_1_m2) if at_1_m2 > 0.0 else 0.0
        return estimate_eq_pressure_pa(cfg, kn_1)

    if dt_step <= 0.0:
        return pc_pa_0

    rt = cfg.pro.r_gas_j_kgk * cfg.pro.t_flame_k
    n_sub = max(1, cfg.fid.solver.substeps_ode)
    h = dt_step / n_sub
    dv_dt = (v_free_1_m3 - v_free_0_m3) / dt_step

    def dp_dt(alpha: float, p_pa: float) -> float:
        p_eff = max(p_pa, cfg.mot.p_amb_pa)
        ab = ab_0_m2 + alpha * (ab_1_m2 - ab_0_m2)
        at = at_0_m2 + alpha * (at_1_m2 - at_0_m2)
        v_free = max(v_free_0_m3 + alpha * (v_free_1_m3 - v_free_0_m3), cfg.fid.solver.min_free_vol_m3)

        rb = burn_rate_m_s(cfg, p_eff) if ab > 0.0 else 0.0
        mdot_gen = cfg.pro.rho_p * ab * rb
        mdot_noz = mdot_kg_s(cfg, p_eff, at)
        return (rt / v_free) * (mdot_gen - mdot_noz - (p_eff / rt) * dv_dt)

    p = pc_pa_0
    for i in range(n_sub):
        a0, a_mid, a1 = i / n_sub, (i + 0.5) / n_sub, (i + 1) / n_sub
        k1 = dp_dt(a0, p)
        k2 = dp_dt(a_mid, p + 0.5 * h * k1)
        k3 = dp_dt(a_mid, p + 0.5 * h * k2)
        k4 = dp_dt(a1, p + h * k3)
        p = max(cfg.mot.p_amb_pa, p + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4))
    return p

def initialize_step(cfg: MotorConfig, grid: State_Grid) -> Step:
    """Create and populate the t = 0 INIT step directly."""
    step = Step(step_no=0, phase="INIT")
    extract_surface(cfg, grid, step, build_meshes=True)

    step.r_throat_mm = cfg.mot.throat_radius_mm
    step.throat_area_mm2 = np.pi * (step.r_throat_mm ** 2)
    step.kn = (step.burning_area_mm2 / step.throat_area_mm2) if step.throat_area_mm2 > 0.0 else 0.0

    at_m2 = step.throat_area_mm2 * 1e-6
    step.pc_pa = integrate_chamber_pressure(
        cfg, cfg.mot.p_amb_pa, 0.0,
        step.burning_area_mm2 * 1e-6, step.burning_area_mm2 * 1e-6,
        max(cfg.mot.chamber_vol_m3 - step.vol_mm3 * 1e-9, cfg.fid.solver.min_free_vol_m3),
        max(cfg.mot.chamber_vol_m3 - step.vol_mm3 * 1e-9, cfg.fid.solver.min_free_vol_m3),
        at_m2, at_m2,
    )
    step.pc_max_pa = step.pc_pa
    step.thrust_kn = ((cfg.mot.cf * step.pc_pa * at_m2) * 1e-3) if step.pc_pa > cfg.mot.p_amb_pa else 0.0
    step.thrust_max_kn = step.thrust_kn
    step.rb_mm_s = burn_rate_m_s(cfg, step.pc_pa) * 1e3 if step.phase != "BLOWDOWN" else 0.0
    step.rt_dot_mm_s = throat_erosion_rate_mm_s(cfg, step.pc_pa) if step.phase != "BLOWDOWN" else 0.0
    step.mdot_kg_s = mdot_kg_s(cfg, step.pc_pa, at_m2)
    step.m_prop_kg = cfg.pro.rho_p * (step.vol_mm3 * 1e-9)

    if step.step_no >= cfg.fid.solver.cutoff_steps:
        step.phase = "CUTOFF_STEPS"
    elif step.time_s >= cfg.fid.solver.cutoff_time_s - cfg.fid.solver.time_eps_s:
        step.phase = "CUTOFF_TIME"
    elif step.phase == "BLOWDOWN":
        if step.thrust_kn <= cfg.fid.solver.cutoff_thrust_kn:
            step.phase = "CUTOFF_THRUST"
        elif step.pc_pa <= cfg.mot.p_amb_pa * cfg.fid.solver.cutoff_pc_ratio:
            step.phase = "CUTOFF_PRESSURE"
    return step

def calculate_next_step(cfg: MotorConfig, grid: State_Grid, prev: Step, m_prop_0_kg: float) -> Step:
    """Create a Step, populate state chronologically based on active phase, and assign next phase."""
    active_phase: Phase = "IGNITION" if prev.phase == "INIT" else prev.phase
    step = Step(step_no=prev.step_no + 1, phase=active_phase)

    # 1. Step size dt selection by active phase
    if active_phase == "IGNITION":
        dt = cfg.fid.solver.dt_min
    elif active_phase == "MAIN_BURN":
        pc_eq = estimate_eq_pressure_pa(cfg, prev.kn)
        rb_bound = max(prev.rb_mm_s, burn_rate_m_s(cfg, pc_eq) * 1e3)
        dt = float(np.clip(cfg.fid.solver.dw_max_mm / rb_bound, cfg.fid.solver.dt_min, cfg.fid.solver.dt_max)) if rb_bound > 0.0 else cfg.fid.solver.dt_min
    else:  # BLOWDOWN
        dt = cfg.fid.solver.dt_blowdown

    if active_phase in ("IGNITION", "MAIN_BURN") and prev.rb_mm_s > 0.0 and prev.web_rem_mm <= prev.rb_mm_s * dt:
        dt = prev.web_rem_mm / prev.rb_mm_s
    step.dt_s = dt
    step.time_s = prev.time_s + step.dt_s

    # 2. Web advance & 3D geometry extraction
    if active_phase == "BLOWDOWN":
        step.web_mm = prev.web_mm
        step.vol_mm3 = prev.vol_mm3
        step.fixed_area_mm2 = prev.fixed_area_mm2
        step.web_rem_mm = prev.web_rem_mm
        step.fixed_mesh = prev.fixed_mesh
    elif prev.rb_mm_s > 0.0 and prev.web_rem_mm <= prev.rb_mm_s * step.dt_s + 1e-12:
        step.phase = "BLOWDOWN"
        step.web_mm = prev.web_mm + prev.web_rem_mm
    else:
        step.web_mm = prev.web_mm + prev.rb_mm_s * step.dt_s
        extract_surface(cfg, grid, step, build_meshes=True)

    # 3. Throat erosion & chamber pressure integration
    step.r_throat_mm = prev.r_throat_mm + prev.rt_dot_mm_s * step.dt_s
    step.throat_area_mm2 = np.pi * (step.r_throat_mm ** 2)
    step.kn = (step.burning_area_mm2 / step.throat_area_mm2) if step.throat_area_mm2 > 0.0 else 0.0

    at_1_m2 = step.throat_area_mm2 * 1e-6
    step.pc_pa = integrate_chamber_pressure(
        cfg, prev.pc_pa, step.dt_s,
        prev.burning_area_mm2 * 1e-6, step.burning_area_mm2 * 1e-6,
        max(cfg.mot.chamber_vol_m3 - prev.vol_mm3 * 1e-9, cfg.fid.solver.min_free_vol_m3),
        max(cfg.mot.chamber_vol_m3 - step.vol_mm3 * 1e-9, cfg.fid.solver.min_free_vol_m3),
        prev.throat_area_mm2 * 1e-6, at_1_m2,
    )

    # 4. Instantaneous rates, mass & running aggregates
    is_burning = step.phase != "BLOWDOWN"
    step.thrust_kn = ((cfg.mot.cf * step.pc_pa * at_1_m2) * 1e-3) if step.pc_pa > cfg.mot.p_amb_pa else 0.0
    step.rb_mm_s = (burn_rate_m_s(cfg, step.pc_pa) * 1e3) if is_burning else 0.0
    step.rt_dot_mm_s = throat_erosion_rate_mm_s(cfg, step.pc_pa) if is_burning else 0.0
    step.mdot_kg_s = mdot_kg_s(cfg, step.pc_pa, at_1_m2)
    step.m_prop_kg = cfg.pro.rho_p * (step.vol_mm3 * 1e-9)

    step.total_impulse_ns = prev.total_impulse_ns + 0.5 * (prev.thrust_kn + step.thrust_kn) * 1e3 * step.dt_s
    step.pc_max_pa = max(prev.pc_max_pa, step.pc_pa)
    step.thrust_max_kn = max(prev.thrust_max_kn, step.thrust_kn)

    m_consumed_kg = (m_prop_0_kg - step.m_prop_kg) if m_prop_0_kg > 0.0 else 0.0
    step.isp_s = (step.total_impulse_ns / (m_consumed_kg * 9.80665)) if m_consumed_kg > 1e-9 else 0.0

    # 5. Phase transitions
    if step.phase == "IGNITION" and step.pc_pa >= cfg.fid.solver.ignition_pc_fraction * estimate_eq_pressure_pa(cfg, step.kn):
        step.phase = "MAIN_BURN"

    if step.step_no >= cfg.fid.solver.cutoff_steps:
        step.phase = "CUTOFF_STEPS"
    elif step.time_s >= cfg.fid.solver.cutoff_time_s - cfg.fid.solver.time_eps_s:
        step.phase = "CUTOFF_TIME"
    elif step.phase == "BLOWDOWN":
        if step.thrust_kn <= cfg.fid.solver.cutoff_thrust_kn:
            step.phase = "CUTOFF_THRUST"
        elif step.pc_pa <= cfg.mot.p_amb_pa * cfg.fid.solver.cutoff_pc_ratio:
            step.phase = "CUTOFF_PRESSURE"

    return step

def solve_burnback(
    cfg: MotorConfig,
    grid: State_Grid,
    t0: float,
    on_step: Callable[[list[Step], float], None] | None = None,
) -> list[Step]:
    """Step through time t = 0..t_end coupling 3D burnback, unsteady Pc, and Pc-coupled throat erosion."""
    steps = [initialize_step(cfg, grid)]
    if on_step is not None:
        on_step(steps, t0)

    while steps[-1].phase not in TERMINAL_PHASES:
        steps.append(calculate_next_step(cfg, grid, steps[-1], steps[0].m_prop_kg))
        if on_step is not None:
            on_step(steps, t0)

    return steps

def summarize_steps(steps: list[Step]) -> SummarySteps:
    """Compute post-simulation action time (10% peak thrust threshold) and action-time averages."""
    if len(steps) < 2:
        pc0 = steps[0].pc_pa if steps else 0.0
        f0 = steps[0].thrust_kn if steps else 0.0
        return SummarySteps(t_action_s=0.0, pc_avg_pa=pc0, thrust_avg_kn=f0)

    times = np.array([s.time_s for s in steps])
    pcs = np.array([s.pc_pa for s in steps])
    thrusts = np.array([s.thrust_kn for s in steps])

    f_thresh = 0.10 * steps[-1].thrust_max_kn
    active_idx = np.flatnonzero(thrusts >= f_thresh)
    if len(active_idx) < 2 or f_thresh <= 0.0:
        t_action = times[-1] - times[0]
        if t_action <= 0.0:
            return SummarySteps(t_action_s=0.0, pc_avg_pa=pcs[-1], thrust_avg_kn=thrusts[-1])
        pc_avg = float(np.trapz(pcs, times) / t_action)
        f_avg = float(np.trapz(thrusts, times) / t_action)
        return SummarySteps(t_action_s=float(t_action), pc_avg_pa=pc_avg, thrust_avg_kn=f_avg)

    i0 = int(active_idx[0])
    i1 = int(active_idx[-1])

    t_start = times[i0]
    if i0 > 0 and thrusts[i0] > thrusts[i0 - 1]:
        frac = (f_thresh - thrusts[i0 - 1]) / (thrusts[i0] - thrusts[i0 - 1])
        t_start = times[i0 - 1] + frac * (times[i0] - times[i0 - 1])

    t_end = times[i1]
    if i1 < len(steps) - 1 and thrusts[i1] > thrusts[i1 + 1]:
        frac = (thrusts[i1] - f_thresh) / (thrusts[i1] - thrusts[i1 + 1])
        t_end = times[i1] + frac * (times[i1 + 1] - times[i1])

    t_action = float(t_end - t_start)
    if t_action <= 0.0:
        return SummarySteps(t_action_s=0.0, pc_avg_pa=float(pcs[i0]), thrust_avg_kn=float(thrusts[i0]))

    pc_start = float(np.interp(t_start, times, pcs))
    pc_end = float(np.interp(t_end, times, pcs))
    mask_mid = (times > t_start) & (times < t_end)
    t_win = np.concatenate(([t_start], times[mask_mid], [t_end]))
    pc_win = np.concatenate(([pc_start], pcs[mask_mid], [pc_end]))
    f_win = np.concatenate(([f_thresh], thrusts[mask_mid], [f_thresh]))

    pc_avg = float(np.trapz(pc_win, t_win) / t_action)
    f_avg = float(np.trapz(f_win, t_win) / t_action)
    return SummarySteps(t_action_s=t_action, pc_avg_pa=pc_avg, thrust_avg_kn=f_avg)

# --- Console Reporting & Event Markers ---
def log_console_grid_ready(dt_init: float, grid: State_Grid) -> None:
    dx, dy, dz = grid.spacing
    nx, ny, nz = grid.phi_burn_initial.shape
    print(
        f"\n[GRID] {nx} x {ny} x {nz} = {nx*ny*nz} voxels (dx={dx:.2f}, dy={dy:.2f}, dz={dz:.2f} mm) "
        f"initialized in {dt_init:.2f} s\n"
    )

def log_console_step(steps: list[Step], t0: float) -> None:
    step = steps[-1]
    header1 = (
        f"{'No':>4} {'Elap':>6} {'t':>6} {'dt':>6} {'w':>6} {'Rt':>6} "
        f"{'Pc':>7} {'F':>6} {'Itot':>7} {'Isp':>6} {'m_prop':>7} {'Ab':>7} {'Kn':>6} {'PHASE':<15}"
    )
    header2 = (
        f"{'[-]':>4} {'[s]':>6} {'[s]':>6} {'[s]':>6} {'[mm]':>6} {'[mm]':>6} "
        f"{'[bar]':>7} {'[kN]':>6} {'[kN·s]':>7} {'[s]':>6} {'[kg]':>7} {'[mm2]':>7} {'[-]':>6} {'[-]':<15}"
    )
    row = (
        f"{step.step_no:4d} {time.perf_counter() - t0:6.3f} {step.time_s:6.3f} {step.dt_s:6.3f} "
        f"{step.web_mm:6.2f} {step.r_throat_mm:6.2f} {step.pc_pa * 1e-5:7.2f} "
        f"{step.thrust_kn:6.2f} {step.total_impulse_ns * 1e-3:7.2f} "
        f"{step.isp_s:6.1f} {step.m_prop_kg:7.3f} {step.burning_area_mm2:7.0f} {step.kn:6.1f} "
        f"{step.phase:<15}"
    )

    if step.step_no == 0:
        print(f"{header1}\n{header2}\n{row}\n{header2}\n{header1}", flush=True)
    else:
        print(f"\033[2F\033[K{row}\n\033[K{header2}\n\033[K{header1}", flush=True)

def log_console_step_summary(steps: list[Step], summary: SummarySteps) -> None:
    if not steps:
        return
    last = steps[-1]
    print(
        f"\n[SUMMARY] t_action = {summary.t_action_s:.3f} s | "
        f"Pc_max = {last.pc_max_pa * 1e-5:.2f} bar | Pc_avg = {summary.pc_avg_pa * 1e-5:.2f} bar | "
        f"F_max = {last.thrust_max_kn:.2f} kN | F_avg = {summary.thrust_avg_kn:.2f} kN | "
        f"Itot = {last.total_impulse_ns * 1e-3:.2f} kN·s | Isp = {last.isp_s:.1f} s\n",
        flush=True,
    )

def compute_event_markers(steps: list[Step]) -> EventMarkers:
    """Identify key ballistic and geometric transition markers for the 2D charts."""
    markers = EventMarkers()
    if not steps:
        return markers

    times = np.array([s.time_s for s in steps])
    pc_mpa = np.array([s.pc_pa * 1e-6 for s in steps])
    thrust_kn = np.array([s.thrust_kn for s in steps])
    webs_mm = np.array([s.web_mm for s in steps])
    fixed_areas = np.array([s.fixed_area_mm2 for s in steps])

    idx_meop = int(np.argmax(pc_mpa))
    idx_fmax = int(np.argmax(thrust_kn))
    markers.pc_points = ((times[idx_meop], pc_mpa[idx_meop], f"MEOP ({pc_mpa[idx_meop]:.2f} MPa)", "dimgray"),)
    markers.f_points = ((times[idx_fmax], thrust_kn[idx_fmax], f"F_max ({thrust_kn[idx_fmax]:.2f} kN)", "dimgray"),)

    burnout_t = next((s.time_s for s in steps if s.phase == "BLOWDOWN"), None)
    markers.time_events = ((burnout_t, f"Burnout ({burnout_t:.2f} s)", "gray"),) if burnout_t is not None else ()

    if len(fixed_areas) > 1:
        f0 = fixed_areas.item(0)
        sliver_mask = fixed_areas > f0 * 1.05 + 10.0
        if np.any(sliver_mask):
            w_sliver = webs_mm[int(np.argmax(sliver_mask))]
            markers.web_events = ((w_sliver, f"Wall Contact / Sliver ({w_sliver:.1f} mm)", "purple"),)

    return markers


# --- PyVista Visualization ---
@dataclass(frozen=True)
class ReferenceData:
    label: str
    color: str
    time_s: np.ndarray
    thrust_kn: np.ndarray
    pc_mpa: np.ndarray

def load_reference_data(path: str, label: str, color: str, force_scale: float = 1e-3, pc_scale: float = 1e-1, skiprows: int = 1, pc_align_mpa: float = 0.3) -> ReferenceData | None:
    """Load test-stand time [s], force [N -> kN], and chamber pressure [bar -> MPa], aligned to Pc threshold."""
    try:
        raw = np.loadtxt(path, comments="#", usecols=(0, 1, 3), skiprows=skiprows)
    except OSError:
        return None
    if raw.size == 0:
        return None
    raw = np.atleast_2d(raw)
    time_s, thrust_kn, pc_mpa = raw[:, 0], raw[:, 1] * force_scale, raw[:, 2] * pc_scale
    idx = np.flatnonzero(pc_mpa >= pc_align_mpa)
    if len(idx) > 0:
        keep = slice(int(idx[0]), None)
        time_s = time_s[keep] - time_s[idx[0]]
        thrust_kn, pc_mpa = thrust_kn[keep], pc_mpa[keep]
    return ReferenceData(label=label, color=color, time_s=time_s, thrust_kn=thrust_kn, pc_mpa=pc_mpa)

@dataclass(frozen=True)
class AreaReferenceData:
    label: str
    color: str
    web_mm: np.ndarray
    area_cm2: np.ndarray

def load_area_reference_data(path: str, label: str, color: str, area_scale: float = 1e-2, skiprows: int = 1) -> AreaReferenceData | None:
    """Load reference web [mm] and burning area [mm^2 -> cm^2] with no alignment."""
    try:
        raw = np.loadtxt(path, comments="#", usecols=(0, 1), skiprows=skiprows)
    except OSError:
        return None
    if raw.size == 0:
        return None
    raw = np.atleast_2d(raw)
    return AreaReferenceData(label=label, color=color, web_mm=raw[:, 0], area_cm2=raw[:, 1] * area_scale)

@dataclass
class LineChart:
    chart: pv.Chart2D
    vline: object
    marker: object

def create_line_chart(
    x_vals: np.ndarray,
    y_vals: np.ndarray,
    title: str,
    x_label: str,
    y_label: str,
    y_color: str = "darkorange",
    overlays: tuple = (),
    event_markers: tuple = (),
    point_markers: tuple = (),
    hline_markers: tuple = (),
) -> LineChart:
    chart = pv.Chart2D()
    chart.title, chart.x_label, chart.y_label, chart.grid = title, x_label, y_label, True

    x0 = x_vals.item(0) if len(x_vals) > 0 else 0.0
    y0 = y_vals.item(0) if len(y_vals) > 0 else 0.0

    x_candidates = [x_vals[-1]] if len(x_vals) > 0 else []
    x_candidates.extend(ox[-1] for ox, _, _, _, _ in overlays if len(ox) > 0)
    x_max = max([v for v in x_candidates if v > 0], default=1.0)

    y_candidates = [np.max(y_vals)] if len(y_vals) > 0 else []
    y_candidates.extend(np.max(oy) for _, oy, _, _, _ in overlays if len(oy) > 0)
    y_max = max(max(y_candidates, default=0.0) * 1.15, 1e-3)

    chart.x_range = [0.0, x_max]
    chart.y_range = [0.0, y_max]
    chart.line(x_vals, y_vals, color=y_color, width=2.5, label=y_label)
    chart.scatter(x_vals, y_vals, color=y_color, size=5, style="o")

    for ox, oy, o_label, o_color, o_style in overlays:
        chart.line(ox, oy, color=o_color, width=2.0, style=o_style, label=o_label)

    for x_ev, ev_label, ev_color in event_markers:
        if 0.0 < x_ev <= x_max:
            chart.line([x_ev, x_ev], [0.0, y_max], color=ev_color, width=1.6, style=":", label=ev_label)

    for y_val, h_label, h_color in hline_markers:
        chart.line([0.0, x_max], [y_val, y_val], color=h_color, width=1.6, style="-.", label=h_label)

    for px, py, pt_label, pt_color in point_markers:
        chart.scatter([px], [py], color=pt_color, size=11, style="d", label=pt_label)

    vline = chart.line([x0, x0], [0.0, y_max], color="dimgray", width=1.8, style="-.")
    marker = chart.scatter([x0], [y0], color=y_color, size=12, style="o")
    return LineChart(chart, vline, marker)

def ui_show_results(steps: list[Step], summary: SummarySteps, markers: EventMarkers, refs: tuple[ReferenceData, ...] = (), ab_refs: tuple[AreaReferenceData, ...] = ()) -> None:
    """Display interactive 3D grain and three vertically stacked charts in pure PyVista."""
    if not steps:
        return

    times = np.array([s.time_s for s in steps])
    pc_mpa = np.array([s.pc_pa * 1e-6 for s in steps])
    thrust_kn = np.array([s.thrust_kn for s in steps])
    webs_mm = np.array([s.web_mm for s in steps])
    areas_cm2 = np.array([s.burning_area_mm2 / 100.0 for s in steps])

    win_w, win_h = 1400, 900
    plotter = pv.Plotter(shape=(3, 2), groups=[(list(range(3)), 0), (0, 1), (1, 1), (2, 1)], window_size=(win_w, win_h))
    plotter.set_background("white")

    pc_overlays = tuple((r.time_s, r.pc_mpa, f"{r.label} Pc [MPa]", r.color, "-") for r in refs)
    f_overlays = tuple((r.time_s, r.thrust_kn, f"{r.label} F [kN]", r.color, "-") for r in refs)
    ab_overlays = tuple((r.web_mm, r.area_cm2, f"{r.label} Ab [cm²]", r.color, "-") for r in ab_refs)

    plotter.subplot(0, 1)
    c1 = create_line_chart(times, pc_mpa, "Chamber Pressure Pc(t)", "Time [s]", "Pc [MPa]", "darkorange", pc_overlays, markers.time_events, markers.pc_points)
    plotter.add_chart(c1.chart)

    plotter.subplot(1, 1)
    c2_hlines = ((summary.thrust_avg_kn, f"F_avg ({summary.thrust_avg_kn:.2f} kN)", "slategray"),)
    c2 = create_line_chart(times, thrust_kn, "Thrust F(t)", "Time [s]", "Thrust F [kN]", "darkorange", f_overlays, markers.time_events, markers.f_points, c2_hlines)
    plotter.add_chart(c2.chart)

    plotter.subplot(2, 1)
    c3 = create_line_chart(webs_mm, areas_cm2, "Burning Area Ab(w)", "Web Burned [mm]", "Area Ab [cm²]", "darkorange", ab_overlays, markers.web_events)
    plotter.add_chart(c3.chart)

    plotter.subplot(0, 0)
    state = {"idx": 0, "show_edges": False, "show_burning": True, "show_fixed": True}
    first = steps[0]
    burn_actor = plotter.add_mesh(first.burn_mesh or pv.PolyData(), name="burn", color="orange", smooth_shading=True, reset_camera=False)
    fixed_actor = plotter.add_mesh(first.fixed_mesh or pv.PolyData(), name="fixed", color="lightgray", opacity=0.45, reset_camera=False)

    def render_step(idx: int) -> None:
        state["idx"] = int(np.clip(idx, 0, len(steps) - 1))
        s = steps[state["idx"]]
        plotter.subplot(0, 0)

        for actor, mesh, is_enabled in (
            (burn_actor, s.burn_mesh, state["show_burning"]),
            (fixed_actor, s.fixed_mesh, state["show_fixed"]),
        ):
            has_mesh = is_enabled and mesh is not None and mesh.n_points > 0
            actor.SetVisibility(has_mesh)
            if has_mesh:
                actor.mapper.dataset = mesh
                actor.prop.show_edges = state["show_edges"]

        pc_mpa_val = s.pc_pa * 1e-6
        at_val = s.throat_area_mm2 / 100.0
        plotter.add_text(
            f"t = {s.time_s:.2f} s | Web = {s.web_mm:.1f} mm | Pc = {pc_mpa_val:.2f} MPa | "
            f"F = {s.thrust_kn:.2f} kN | Kn = {s.kn:.0f} | At = {at_val:.2f} cm² | m_prop = {s.m_prop_kg:.2f} kg",
            name="hud", position="upper_left", font_size=10, color="black",
        )

        for dc, x_val, y_val in (
            (c1, s.time_s, pc_mpa_val),
            (c2, s.time_s, s.thrust_kn),
            (c3, s.web_mm, s.burning_area_mm2 / 100.0),
        ):
            dc.vline.update([x_val, x_val], dc.chart.y_range)
            dc.marker.update([x_val], [y_val])

        slider.GetRepresentation().SetValue(state["idx"])
        plotter.render()

    slider = plotter.add_slider_widget(
        lambda val: render_step(round(val)) if round(val) != state["idx"] else None, [0, len(steps) - 1],
        value=0, title="Time Step", fmt="%.0f", pointa=(0.30, 0.05), pointb=(0.70, 0.05), interaction_event="always",
    )

    for label, key, default_val, y_pos in (
        ("Edges", "show_edges", False, win_h - 70),
        ("Burning", "show_burning", True, win_h - 100),
        ("Fixed", "show_fixed", True, win_h - 130),
    ):
        plotter.add_checkbox_button_widget(
            lambda flag, k=key: (state.update({k: flag}), render_step(state["idx"])),
            value=default_val, position=(15, y_pos), size=22,
        )
        plotter.add_text(label, position=(45, y_pos + 2), font_size=9, color="black")

    render_step(0)
    plotter.reset_camera()
    plotter.add_axes()
    plotter.show()

def main() -> None:
    cfg = MotorConfig()

    t0 = time.perf_counter()
    grid = build_state_grid(cfg)
    log_console_grid_ready(time.perf_counter() - t0, grid)

    steps = solve_burnback(cfg, grid, t0, on_step=log_console_step)
    summary = summarize_steps(steps)
    log_console_step_summary(steps, summary)
    markers = compute_event_markers(steps)
    refs = tuple(r for r in (load_reference_data("reference-408.txt", "Ref 408", "forestgreen"), load_reference_data("reference-407.txt", "Ref 407", "mediumseagreen")) if r is not None)
    ab_refs = tuple(r for r in (load_area_reference_data("garez ref web ab 3d.txt", "Garez 3D", "forestgreen"),) if r is not None)
    ui_show_results(steps, summary, markers, refs, ab_refs)


if __name__ == "__main__":
    main()
