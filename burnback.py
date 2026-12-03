# DON't DELETE THESE COMMENTS!!!
# don't float cast unless its absolutely necessary.
# keep the units consistent throughout the simulation.
# use lambdas if they are necessary.
# use a single empty line to separate functions and classes.

import time
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pyvista as pv
import shapely
import skfmm
from scipy.interpolate import interpn
from scipy.ndimage import map_coordinates
from shapely.geometry import Point, Polygon
from skimage.measure import marching_cubes

@dataclass(frozen=True)
class ParaSim:
    nx: int = 80
    ny: int = 80
    nz: int = 250
    dt_max: float = 0.30
    dw_max_mm: float = 2.0
    t_end: float = 4.0
    # Solver time-stepping & cutoff thresholds
    dt_ignition_s: float = 0.005
    ignition_pc_fraction: float = 0.90
    blowdown_dt_factor: float = 0.25
    blowdown_pc_ratio: float = 1.02
    thrust_cutoff_kn: float = 1e-3
    min_free_vol_m3: float = 1e-6
    time_eps_s: float = 1e-9
    # Geometric & SDF numerical parameters
    inhibitor_eps_mm: float = 0.25
    envelope_offset_mm: float = 1e-3
    empty_geom_dist_mm: float = 1e6
    # Mesh classification tolerance multipliers
    wall_skin_tol_factor: float = 0.20
    envelope_margin_factor: float = 0.25
    fixed_tol_factor: float = 0.50

@dataclass(frozen=True)
class ParaPro:
    rho_p: float = 1720.0         # [kg/m^3]
    c_star: float = 1520.0        # [m/s]
    burn_a: float = 5.603087e-6   # [m/s / Pa^n]
    burn_n: float = 0.49887       # [-]
    gamma: float = 1.20           # [-] ratio of specific heats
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
    substeps_ode: int = 20                 # internal substeps per solver step for dPc/dt

@dataclass(frozen=True)
class Geo_ZR_Env:
    length_mm: float = 1310.47
    radius_mm: float = 88.0

@dataclass(frozen=True)
class Geo_ZR_Grain:
    # Closed 2D (z, r) [mm] polygon defining the base solid propellant cross-section
    solid_poly_zr: tuple[tuple[float, float], ...] = (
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
    void_polys_zr: tuple[tuple[tuple[float, float], ...], ...] = (
        ((3.00, 58.94), (3.00, 90.00), (-16.00, 90.00), (-16.00, 39.94)),
        ((1326.47, 30.32), (1326.47, 90.00), (1297.47, 90.00), (1297.47, 64.88)),
    )
    # 2D (z_center, r_center, r_minor) [mm] circular voids subtracted from solid_poly_zr
    void_circles_zr: tuple[tuple[float, float, float], ...] = (
        (0.0, 71.5, 11.0),
        (1297.47, 73.40, 5.5),
    )
    # 2D (z, r) [mm] polylines marking inhibited surfaces (buffered by inhibitor_eps_mm)
    inhibitor_lines_zr: tuple[tuple[tuple[float, float], ...], ...] = (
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
    inhibitor_polys_zr: tuple[tuple[tuple[float, float], ...], ...] = ()

@dataclass(frozen=True)
class Geo_XY_Finocyl:
    num_fins: int = 5
    half_width_root_mm: float = 10.36
    half_width_tip_mm: float = 4.72
    tip_radius_mm: float = 64.49
    z_aft_mm: float = 1320.0
    z_taper_start_mm: float = 1060.47
    taper_angle_deg: float = 20.0

@dataclass(frozen=True)
class MotorConfig:
    sim: ParaSim = ParaSim()
    pro: ParaPro = ParaPro()
    mot: ParaMot = ParaMot()
    env: Geo_ZR_Env = Geo_ZR_Env()
    grain: Geo_ZR_Grain = Geo_ZR_Grain()
    finocyl: Geo_XY_Finocyl | None = Geo_XY_Finocyl()

@dataclass(frozen=True)
class State_Grid:
    axes: tuple[np.ndarray, np.ndarray, np.ndarray]
    spacing: tuple[float, float, float]
    origin: np.ndarray
    phi_envelope: np.ndarray
    d_fixed: np.ndarray
    phi_burn_initial: np.ndarray

@dataclass
class Step:
    time_s: float = 0.0
    dt_s: float = 0.0
    web_mm: float = 0.0
    web_rem_mm: float = 0.0
    pc_pa: float = 0.0
    r_throat_mm: float = 0.0
    throat_area_mm2: float = 0.0
    burning_area_mm2: float = 0.0
    fixed_area_mm2: float = 0.0
    vol_mm3: float = 0.0
    dab_dw_mm: float = 0.0
    dvol_dw_mm2: float = 0.0
    kn: float = 0.0
    rb_mm_s: float = 0.0
    rt_dot_mm_s: float = 0.0
    thrust_kn: float = 0.0
    mdot_kg_s: float = 0.0
    m_prop_kg: float = 0.0
    total_impulse_ns: float = 0.0
    burn_time_s: float = 0.0
    flag_extinguished: bool = False
    flag_thrust_ended: bool = False
    burn_mesh: pv.PolyData | None = None
    fixed_mesh: pv.PolyData | None = None

# --- Physics & Math Helpers ---
def prop_burn_rate_m_s(cfg: MotorConfig, pc_pa: float) -> float:
    return cfg.pro.burn_a * (pc_pa ** cfg.pro.burn_n) if pc_pa >= cfg.mot.p_amb_pa else 0.0

def srm_nozzle_mdot_kg_s(cfg: MotorConfig, pc_pa: float, at_m2: float) -> float:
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

def srm_erosion_rate_mm_s(cfg: MotorConfig, pc_pa: float) -> float:
    if cfg.mot.throat_erosion_ref_mm_s <= 0.0 or pc_pa <= cfg.mot.p_amb_pa:
        return 0.0
    p_ref = max(cfg.mot.throat_erosion_p_ref_pa, 1.0)
    return cfg.mot.throat_erosion_ref_mm_s * ((pc_pa / p_ref) ** cfg.mot.throat_erosion_exp)

def circle_area_m2(radius_mm: float) -> float:
    return np.pi * ((radius_mm * 1e-3) ** 2)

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

    masks = [shapely.LineString(line_pts).buffer(cfg.sim.inhibitor_eps_mm) for line_pts in cfg.grain.inhibitor_lines_zr]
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

def initialize_grain_sdfs(
    cfg: MotorConfig,
    Z: np.ndarray,
    rad: np.ndarray,
    theta: np.ndarray,
    spacing: tuple[float, float, float],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate 3D (phi_envelope, d_fixed, phi_burn_initial) from 2D profile + optional 3D finocyl."""
    poly, burn_geom, fixed_geom = initialize_2d_profiles(cfg)

    z_min, z_max = Z[0, 0, 0], Z[0, 0, -1]
    r_max = np.max(rad)
    z_1d = np.linspace(z_min, z_max, max(Z.shape[2] * 4, 600))
    r_1d = np.linspace(0.0, r_max, max(int(r_max / 0.25), 400))

    Zg, Rg = np.meshgrid(z_1d, r_1d, indexing="ij")
    pts_2d = shapely.points(Zg.ravel(), Rg.ravel())

    sign_2d = np.where(shapely.contains(poly, pts_2d), 1.0, -1.0).reshape(Zg.shape)
    d_all_2d = shapely.distance(pts_2d, poly.boundary).reshape(Zg.shape)
    d_burn_2d = (
        shapely.distance(pts_2d, burn_geom).reshape(Zg.shape)
        if not burn_geom.is_empty
        else np.full(Zg.shape, cfg.sim.empty_geom_dist_mm)
    )
    d_fixed_2d = (
        shapely.distance(pts_2d, fixed_geom).reshape(Zg.shape)
        if not fixed_geom.is_empty
        else np.full(Zg.shape, cfg.sim.empty_geom_dist_mm)
    )

    phi_env_2d = sign_2d * d_all_2d - cfg.sim.envelope_offset_mm
    in_void_2d = (sign_2d < 0.0) & (d_burn_2d <= d_fixed_2d)
    phi_burn_2d = np.where(in_void_2d, -d_burn_2d, d_burn_2d)

    query_zr = np.column_stack((Z.ravel(), rad.ravel()))

    def to_3d(field: np.ndarray) -> np.ndarray:
        return interpn((z_1d, r_1d), field, query_zr, bounds_error=False, fill_value=None).reshape(Z.shape)

    phi_envelope = to_3d(phi_env_2d)
    d_fixed = to_3d(d_fixed_2d)
    phi_burn_initial = to_3d(phi_burn_2d)

    if cfg.finocyl is not None:
        phi_fin = initialize_finocyl_sdf(cfg, Z, rad, theta)
        phi_burn_initial = np.minimum(phi_burn_initial, phi_fin)

    # Re-initialize full signed distance across zero-crossing to avoid a C0 stitch seam
    masked_phi = np.ma.MaskedArray(phi_burn_initial, mask=(phi_envelope < -2.0 * max(spacing)))
    phi_fmm = np.asarray(skfmm.distance(masked_phi, dx=spacing, order=2).filled(cfg.sim.empty_geom_dist_mm))
    h_max = max(spacing)
    blend = np.clip((phi_burn_initial + h_max) / (2.0 * h_max), 0.0, 1.0)
    phi_burn_initial = (1.0 - blend) * phi_burn_initial + blend * phi_fmm

    return phi_envelope, d_fixed, phi_burn_initial

def build_state_grid(cfg: MotorConfig) -> State_Grid:
    """Build the 3D Cartesian grid and SDF arrays."""
    dx = (2.0 * cfg.env.radius_mm) / (cfg.sim.nx - 1)
    dy = (2.0 * cfg.env.radius_mm) / (cfg.sim.ny - 1)
    dz = cfg.env.length_mm / (cfg.sim.nz - 1)

    x = np.linspace(-cfg.env.radius_mm - dx, cfg.env.radius_mm + dx, cfg.sim.nx + 2)
    y = np.linspace(-cfg.env.radius_mm - dy, cfg.env.radius_mm + dy, cfg.sim.ny + 2)
    z = np.linspace(-dz, cfg.env.length_mm + dz, cfg.sim.nz + 2)

    X, Y, Z = np.meshgrid(x, y, z, indexing="ij")
    phi_env, d_fixed, phi_burn = initialize_grain_sdfs(
        cfg, Z, np.hypot(X, Y), np.arctan2(Y, X), (dx, dy, dz),
    )

    return State_Grid(
        axes=(x, y, z),
        spacing=(dx, dy, dz),
        origin=np.array([x[0], y[0], z[0]]),
        phi_envelope=phi_env,
        d_fixed=d_fixed,
        phi_burn_initial=phi_burn,
    )

def mesh_to_polydata(verts: np.ndarray, faces: np.ndarray) -> pv.PolyData | None:
    """Convert triangle vertices and faces into a PyVista PolyData mesh."""
    if len(faces) == 0:
        return None
    pv_faces = np.column_stack((np.full(len(faces), 3), faces)).ravel()
    return pv.PolyData(verts, pv_faces)

def compute_sdf_volume_mm3(phi: np.ndarray, spacing: tuple[float, float, float], n_sub: int = 4) -> float:
    """Compute solid volume (phi > 0) in [mm^3] via sub-cell trilinear quadrature on boundary cells."""
    dv = spacing[0] * spacing[1] * spacing[2]
    h_diag = np.hypot(np.hypot(spacing[0], spacing[1]), spacing[2])

    # Interior cells away from the zero-level surface are fully solid
    interior_count = np.count_nonzero(phi[:-1, :-1, :-1] > h_diag)

    # Boundary cells straddling phi = 0 (at least one corner > 0, and min corner <= h_diag)
    c000 = phi[:-1, :-1, :-1]
    c100 = phi[1:, :-1, :-1]
    c010 = phi[:-1, 1:, :-1]
    c110 = phi[1:, 1:, :-1]
    c001 = phi[:-1, :-1, 1:]
    c101 = phi[1:, :-1, 1:]
    c011 = phi[:-1, 1:, 1:]
    c111 = phi[1:, 1:, 1:]

    c_max = np.maximum.reduce([c000, c100, c010, c110, c001, c101, c011, c111])
    boundary_mask = (c000 <= h_diag) & (c_max > 0.0)

    if not np.any(boundary_mask):
        return interior_count * dv

    sub_1d = (np.arange(n_sub) + 0.5) / n_sub
    sx, sy, sz = np.meshgrid(sub_1d, sub_1d, sub_1d, indexing="ij")
    sx, sy, sz = sx.ravel(), sy.ravel(), sz.ravel()

    v000 = c000[boundary_mask][:, None]
    v100 = c100[boundary_mask][:, None]
    v010 = c010[boundary_mask][:, None]
    v110 = c110[boundary_mask][:, None]
    v001 = c001[boundary_mask][:, None]
    v101 = c101[boundary_mask][:, None]
    v011 = c011[boundary_mask][:, None]
    v111 = c111[boundary_mask][:, None]

    c00 = v000 * (1.0 - sx) + v100 * sx
    c10 = v010 * (1.0 - sx) + v110 * sx
    c01 = v001 * (1.0 - sx) + v101 * sx
    c11 = v011 * (1.0 - sx) + v111 * sx

    c0 = c00 * (1.0 - sy) + c10 * sy
    c1 = c01 * (1.0 - sy) + c11 * sy
    phi_sub = c0 * (1.0 - sz) + c1 * sz

    boundary_frac = np.sum(phi_sub > 0.0) / (n_sub ** 3)
    return (interior_count + boundary_frac) * dv

def extract_surface(
    cfg: MotorConfig,
    grid: State_Grid,
    web_mm: float,
    build_meshes: bool = True,
) -> dict | None:
    """Extract burning area (mm^2), fixed area (mm^2), volume (mm^3), and optional PyVista meshes."""
    phi = np.minimum(grid.phi_envelope, grid.phi_burn_initial - web_mm)
    web_rem_mm = np.max(phi)
    if np.min(phi) >= 0.0 or web_rem_mm <= 0.0:
        return None

    verts, faces, _, _ = marching_cubes(phi, level=0.0, spacing=grid.spacing)
    verts += grid.origin

    # Classify at vertices first, then take majority per triangle for cleaner surface boundaries
    vert_coords = ((verts - grid.origin) / np.asarray(grid.spacing)).T

    def interp_v(arr: np.ndarray) -> np.ndarray:
        return map_coordinates(arr, vert_coords, order=1, mode="nearest")

    v_env = interp_v(grid.phi_envelope)
    v_burn = interp_v(grid.phi_burn_initial) - web_mm
    v_dfix = interp_v(grid.d_fixed)

    h_min, h_max = min(grid.spacing), max(grid.spacing)
    vert_fixed = (v_dfix < cfg.sim.wall_skin_tol_factor * h_min) | (
        (v_env <= v_burn + cfg.sim.envelope_margin_factor * h_min)
        & (v_dfix < cfg.sim.fixed_tol_factor * h_max)
    )
    fixed_mask = np.sum(vert_fixed[faces], axis=1) >= 2
    burning_mask = ~fixed_mask

    p1, p2, p3 = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    tri_areas = 0.5 * np.linalg.norm(np.cross(p2 - p1, p3 - p1), axis=1)

    result = {
        "burning_area_mm2": np.sum(tri_areas * burning_mask),
        "fixed_area_mm2": np.sum(tri_areas * fixed_mask),
        "web_rem_mm": web_rem_mm,
        "vol_mm3": compute_sdf_volume_mm3(phi, grid.spacing),
    }
    if build_meshes:
        result["burn_mesh"] = mesh_to_polydata(verts, faces[burning_mask])
        result["fixed_mesh"] = mesh_to_polydata(verts, faces[fixed_mask])
    return result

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
    """Integrate 0D unsteady chamber pressure ODE over dt_step via RK4 sub-stepping."""
    if dt_step <= 0.0:
        return pc_pa_0

    rt = cfg.pro.r_gas_j_kgk * cfg.pro.t_flame_k
    n_sub = max(1, cfg.mot.substeps_ode)
    h = dt_step / n_sub
    dv_dt = (v_free_1_m3 - v_free_0_m3) / dt_step

    def dp_dt(alpha: float, p_pa: float) -> float:
        p_eff = max(p_pa, cfg.mot.p_amb_pa)
        ab = ab_0_m2 + alpha * (ab_1_m2 - ab_0_m2)
        at = at_0_m2 + alpha * (at_1_m2 - at_0_m2)
        v_free = max(v_free_0_m3 + alpha * (v_free_1_m3 - v_free_0_m3), cfg.sim.min_free_vol_m3)

        rb = prop_burn_rate_m_s(cfg, p_eff) if ab > 0.0 else 0.0
        mdot_gen = cfg.pro.rho_p * ab * rb
        mdot_noz = srm_nozzle_mdot_kg_s(cfg, p_eff, at)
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

def populate_step_geometry(step: Step, geom: dict | None, prev_extinguished: bool) -> None:
    """Assign geometry and combustion state fields on a Step from extracted surface data."""
    if geom is None:
        step.flag_extinguished = True
        step.vol_mm3 = 0.0
        step.burning_area_mm2 = 0.0
        step.fixed_area_mm2 = 0.0
        step.web_rem_mm = 0.0
        step.burn_mesh = None
        step.fixed_mesh = None
    else:
        step.vol_mm3 = geom["vol_mm3"]
        step.fixed_area_mm2 = geom["fixed_area_mm2"]
        step.web_rem_mm = geom["web_rem_mm"]
        step.flag_extinguished = prev_extinguished or (geom["burning_area_mm2"] <= 0.0)
        step.burning_area_mm2 = 0.0 if step.flag_extinguished else geom["burning_area_mm2"]
        step.burn_mesh = None if step.flag_extinguished else geom["burn_mesh"]
        step.fixed_mesh = geom["fixed_mesh"]

def populate_step_ballistics(cfg: MotorConfig, step: Step, prev: Step | None) -> None:
    """Assign derived ballistic, throat, flag, and cumulative performance fields on a Step."""
    step.throat_area_mm2 = np.pi * (step.r_throat_mm ** 2)
    step.kn = (step.burning_area_mm2 / step.throat_area_mm2) if step.throat_area_mm2 > 0.0 else 0.0
    step.flag_thrust_ended = step.flag_extinguished and (step.pc_pa <= cfg.mot.p_amb_pa * cfg.sim.blowdown_pc_ratio)

    at_m2 = circle_area_m2(step.r_throat_mm)
    step.thrust_kn = ((cfg.mot.cf * step.pc_pa * at_m2) * 1e-3) if step.pc_pa > cfg.mot.p_amb_pa else 0.0
    step.rb_mm_s = (prop_burn_rate_m_s(cfg, step.pc_pa) * 1e3) if not step.flag_extinguished else 0.0
    step.rt_dot_mm_s = srm_erosion_rate_mm_s(cfg, step.pc_pa) if not step.flag_extinguished else 0.0
    step.mdot_kg_s = srm_nozzle_mdot_kg_s(cfg, step.pc_pa, at_m2)
    step.m_prop_kg = cfg.pro.rho_p * (step.vol_mm3 * 1e-9)

    if prev is None:
        step.dab_dw_mm = 0.0
        step.dvol_dw_mm2 = 0.0
        step.total_impulse_ns = 0.0
        step.burn_time_s = step.time_s if step.thrust_kn > cfg.sim.thrust_cutoff_kn else 0.0
    else:
        dw = step.web_mm - prev.web_mm
        if dw > 1e-9 and (not step.flag_extinguished):
            step.dab_dw_mm = (step.burning_area_mm2 - prev.burning_area_mm2) / dw
            step.dvol_dw_mm2 = (step.vol_mm3 - prev.vol_mm3) / dw
        else:
            step.dab_dw_mm = 0.0
            step.dvol_dw_mm2 = 0.0

        dt_actual = step.time_s - prev.time_s
        step.total_impulse_ns = prev.total_impulse_ns + 0.5 * (prev.thrust_kn + step.thrust_kn) * 1e3 * dt_actual
        is_thrusting = (step.thrust_kn > cfg.sim.thrust_cutoff_kn) or (prev.thrust_kn > cfg.sim.thrust_cutoff_kn)
        step.burn_time_s = step.time_s if is_thrusting else prev.burn_time_s

def initialize_first_step(cfg: MotorConfig, grid: State_Grid) -> Step:
    """Create and initialize step at t = 0."""
    step = Step()
    step.time_s = 0.0
    step.dt_s = 0.0
    step.web_mm = 0.0
    step.pc_pa = cfg.mot.p_amb_pa
    step.r_throat_mm = cfg.mot.throat_radius_mm

    geom = extract_surface(cfg, grid, 0.0, build_meshes=True)
    populate_step_geometry(step, geom, prev_extinguished=False)
    populate_step_ballistics(cfg, step, None)
    return step

def coupled_pressure_erosion_step(
    cfg: MotorConfig,
    prev: Step,
    dt: float,
    ab_1_m2: float,
    v_free_1_m3: float,
    is_burning_1: bool,
) -> tuple[float, float, float]:
    """Predictor-corrector update for chamber pressure and throat radius over dt."""
    ab_0_m2 = prev.burning_area_mm2 * 1e-6
    v_free_0_m3 = max(cfg.mot.chamber_vol_m3 - prev.vol_mm3 * 1e-9, cfg.sim.min_free_vol_m3)
    at_0_m2 = circle_area_m2(prev.r_throat_mm)
    at_pred_m2 = circle_area_m2(prev.r_throat_mm + prev.rt_dot_mm_s * dt)

    pc_pred = integrate_chamber_pressure(
        cfg, prev.pc_pa, dt, ab_0_m2, ab_1_m2, v_free_0_m3, v_free_1_m3, at_0_m2, at_pred_m2,
    )
    rt_dot_pred = srm_erosion_rate_mm_s(cfg, pc_pred) if is_burning_1 else 0.0
    r_new = prev.r_throat_mm + 0.5 * (prev.rt_dot_mm_s + rt_dot_pred) * dt
    pc_new = integrate_chamber_pressure(
        cfg, prev.pc_pa, dt, ab_0_m2, ab_1_m2, v_free_0_m3, v_free_1_m3, at_0_m2, circle_area_m2(r_new),
    )
    return pc_new, pc_pred, r_new

def calculate_next_step(cfg: MotorConfig, grid: State_Grid, prev: Step) -> Step | None:
    """Advance simulation by one time step from prev, returning a newly initialized Step."""
    t_rem = cfg.sim.t_end - prev.time_s
    curr = Step()

    # Branch 1: Post-burnout or flameout blowdown
    if prev.flag_extinguished:
        curr.dt_s = min(cfg.sim.dt_max * cfg.sim.blowdown_dt_factor, t_rem)
        if curr.dt_s <= cfg.sim.time_eps_s:
            return None

        curr.time_s = prev.time_s + curr.dt_s
        curr.web_mm = prev.web_mm
        curr.r_throat_mm = prev.r_throat_mm

        v_free_blowdown = max(cfg.mot.chamber_vol_m3 - prev.vol_mm3 * 1e-9, cfg.sim.min_free_vol_m3)
        at_m2 = circle_area_m2(prev.r_throat_mm)
        curr.pc_pa = integrate_chamber_pressure(
            cfg, prev.pc_pa, curr.dt_s, 0.0, 0.0, v_free_blowdown, v_free_blowdown, at_m2, at_m2,
        )

        curr.flag_extinguished = True
        curr.vol_mm3 = prev.vol_mm3
        curr.burning_area_mm2 = 0.0
        curr.fixed_area_mm2 = prev.fixed_area_mm2
        curr.web_rem_mm = prev.web_rem_mm
        curr.burn_mesh = None
        curr.fixed_mesh = prev.fixed_mesh

        populate_step_ballistics(cfg, curr, prev)
        return curr

    # Branch 2: Active burning step sizing
    pc_eq = estimate_eq_pressure_pa(cfg, prev.kn)
    rb_bound = max(prev.rb_mm_s, prop_burn_rate_m_s(cfg, pc_eq) * 1e3)
    dt_ign = cfg.sim.dt_ignition_s if prev.pc_pa < cfg.sim.ignition_pc_fraction * pc_eq else cfg.sim.dt_max
    dt_web = (cfg.sim.dw_max_mm / rb_bound) if rb_bound > 0.0 else dt_ign
    dt = min(cfg.sim.dt_max, dt_ign, dt_web, t_rem)
    if dt <= cfg.sim.time_eps_s:
        return None

    # Branch 3: Exact burnout hitting inside this step
    if prev.web_rem_mm <= prev.rb_mm_s * dt:
        curr.dt_s = prev.web_rem_mm / prev.rb_mm_s
        curr.time_s = prev.time_s + curr.dt_s
        curr.web_mm = prev.web_mm + prev.web_rem_mm
        curr.pc_pa, _, curr.r_throat_mm = coupled_pressure_erosion_step(
            cfg, prev, curr.dt_s, 0.0, cfg.mot.chamber_vol_m3, True,
        )
        populate_step_geometry(curr, None, prev.flag_extinguished)
        populate_step_ballistics(cfg, curr, prev)
        return curr

    # Branch 4: Standard coupled burnback step (linear geometry predictor + single marching_cubes corrector)
    curr.dt_s = dt
    curr.time_s = prev.time_s + dt

    dw_pred = prev.rb_mm_s * dt
    ab_pred_mm2 = max(0.0, prev.burning_area_mm2 + prev.dab_dw_mm * dw_pred)
    vol_pred_mm3 = max(0.0, prev.vol_mm3 + prev.dvol_dw_mm2 * dw_pred)

    ab_pred_m2 = ab_pred_mm2 * 1e-6
    v_pred_m3 = max(cfg.mot.chamber_vol_m3 - vol_pred_mm3 * 1e-9, cfg.sim.min_free_vol_m3)
    burning_pred = ab_pred_m2 > 0.0

    curr.pc_pa, pc_pred, curr.r_throat_mm = coupled_pressure_erosion_step(
        cfg, prev, dt, ab_pred_m2, v_pred_m3, burning_pred,
    )
    rb_pred = (prop_burn_rate_m_s(cfg, pc_pred) * 1e3) if burning_pred else 0.0
    curr.web_mm = prev.web_mm + 0.5 * (prev.rb_mm_s + rb_pred) * dt

    geom_new = extract_surface(cfg, grid, curr.web_mm, build_meshes=True)
    populate_step_geometry(curr, geom_new, prev.flag_extinguished)
    populate_step_ballistics(cfg, curr, prev)
    return curr

def solve_burnback(
    cfg: MotorConfig,
    grid: State_Grid,
    t0: float,
    on_step: Callable[[list[Step], float], None] | None = None,
) -> list[Step]:
    """Step through time t = 0..t_end coupling 3D burnback, unsteady Pc, and Pc-coupled throat erosion."""
    step = initialize_first_step(cfg, grid)
    steps = [step]

    while not (step.flag_thrust_ended or np.isclose(step.time_s, cfg.sim.t_end, atol=cfg.sim.time_eps_s)):
        next_step = calculate_next_step(cfg, grid, step)
        if next_step is None:
            break
        if on_step is not None:
            on_step(steps, t0)
        step = next_step
        steps.append(step)

    if on_step is not None:
        on_step(steps, t0)
    return steps

# --- Console Reporting & Summary ---
@dataclass(frozen=True)
class SimSummary:
    burn_time_s: float
    m_consumed_kg: float
    pc_max_pa: float
    pc_avg_pa: float
    thrust_max_kn: float
    thrust_avg_kn: float
    total_impulse_ns: float
    isp_s: float
    rt_final_mm: float
    rt_delta_mm: float
    time_events: list[tuple[float, str, str]]
    c1_points: list[tuple[float, float, str, str, bool]]
    c2_points: list[tuple[float, float, str, str, bool]]
    web_events: list[tuple[float, str, str]]

def console_log_grid_ready(t0: float, grid: State_Grid) -> float:
    dt_init = time.perf_counter() - t0
    dx, dy, dz = grid.spacing
    nx, ny, nz = grid.phi_burn_initial.shape
    print(
        f"\n[GRID] {nx} x {ny} x {nz} = {nx*ny*nz} voxels (dx={dx:.2f}, dy={dy:.2f}, dz={dz:.2f} mm) "
        f"initialized in {dt_init:.2f} s\n"
    )
    return time.perf_counter()

def console_on_step(steps: list[Step], t0: float) -> None:
    step = steps[-1]
    step_no = len(steps) - 1
    if step_no == 0:
        print(
            f"{'No':>4} {'Elap':>6} {'Prog':>5} {'t':>6} {'t_brn':>6} {'dt':>6} {'w':>6} {'Rt':>6} "
            f"{'Pc':>8} {'F':>6} {'Itot':>9} {'m_prop':>7} {'Ab':>7} {'Kn':>6} {'EXT':>3} {'END':>3}"
        )
        print(
            f"{'[-]':>4} {'[s]':>6} {'[%]':>5} {'[s]':>6} {'[s]':>6} {'[s]':>6} {'[mm]':>6} {'[mm]':>6} "
            f"{'[Pa]':>8} {'[kN]':>6} {'[N·s]':>9} {'[kg]':>7} {'[mm2]':>7} {'[-]':>6} {'[-]':>3} {'[-]':>3}"
        )
        print("-" * 124)

    m_prop_0 = max(steps[0].m_prop_kg, 1e-9)
    elapsed = time.perf_counter() - t0
    prog_pct = np.clip((1.0 - step.m_prop_kg / m_prop_0) * 100.0, 0.0, 100.0)

    print(
        f"{step_no:4d} {elapsed:6.3f} {prog_pct:5.1f} {step.time_s:6.3f} {step.burn_time_s:6.3f} "
        f"{step.dt_s:6.3f} {step.web_mm:6.2f} {step.r_throat_mm:6.2f} {step.pc_pa:8.0f} "
        f"{step.thrust_kn:6.2f} {step.total_impulse_ns:9.1f} {step.m_prop_kg:7.3f} "
        f"{step.burning_area_mm2:7.0f} {step.kn:6.1f} {int(step.flag_extinguished):>3} {int(step.flag_thrust_ended):>3}"
    )

def compute_sim_summary(cfg: MotorConfig, steps: list[Step]) -> SimSummary | None:
    """Compute scalar summary metrics and chart event/peak markers from completed steps."""
    if not steps:
        return None

    last = steps[-1]
    times = np.array([s.time_s for s in steps])
    pc_pa = np.array([s.pc_pa for s in steps])
    pc_mpa = pc_pa * 1e-6
    thrust_kn = np.array([s.thrust_kn for s in steps])
    m_prop = np.array([s.m_prop_kg for s in steps])
    webs_mm = np.array([s.web_mm for s in steps])
    kns = np.array([s.kn for s in steps])
    fixed_areas = np.array([s.fixed_area_mm2 for s in steps])

    burn_t = max(last.burn_time_s, 1e-9)
    m_consumed = max(steps[0].m_prop_kg - last.m_prop_kg, 1e-9)
    isp_s = last.total_impulse_ns / (m_consumed * 9.80665)
    f_avg_kn = (last.total_impulse_ns * 1e-3) / burn_t
    pc_avg_pa = np.trapz(pc_pa, times) / burn_t

    rt_final_mm = last.r_throat_mm
    rt_delta_mm = rt_final_mm - cfg.mot.throat_radius_mm

    idx_meop = int(np.argmax(pc_mpa))
    idx_fmax = int(np.argmax(thrust_kn))
    c1_points = [
        (times[idx_meop], pc_mpa[idx_meop], f"MEOP ({pc_mpa[idx_meop]:.2f} MPa)", "crimson", False),
        (times[idx_fmax], thrust_kn[idx_fmax], f"F_max ({thrust_kn[idx_fmax]:.2f} kN)", "navy", True),
    ]

    burnout_mask = m_prop <= 0.0
    time_events = []
    if np.any(burnout_mask):
        t_bo = times[int(np.argmax(burnout_mask))]
        time_events.append((t_bo, f"Burnout ({t_bo:.2f} s)", "black"))

    idx_kn_max = int(np.argmax(kns))
    t0, kn0 = times.item(0), kns.item(0)
    c2_points = [
        (t0, kn0, f"Kn_init ({kn0:.0f})", "teal", True),
        (times[idx_kn_max], kns[idx_kn_max], f"Kn_max ({kns[idx_kn_max]:.0f})", "crimson", True),
    ]

    web_events = []
    if len(fixed_areas) > 1:
        f0 = fixed_areas.item(0)
        sliver_mask = fixed_areas > f0 * 1.05 + 10.0
        if np.any(sliver_mask):
            w_sliver = webs_mm[int(np.argmax(sliver_mask))]
            web_events.append((w_sliver, f"Wall Contact / Sliver ({w_sliver:.1f} mm)", "purple"))

    return SimSummary(
        burn_time_s=burn_t,
        m_consumed_kg=m_consumed,
        pc_max_pa=np.max(pc_pa),
        pc_avg_pa=pc_avg_pa,
        thrust_max_kn=np.max(thrust_kn),
        thrust_avg_kn=f_avg_kn,
        total_impulse_ns=last.total_impulse_ns,
        isp_s=isp_s,
        rt_final_mm=rt_final_mm,
        rt_delta_mm=rt_delta_mm,
        time_events=time_events,
        c1_points=c1_points,
        c2_points=c2_points,
        web_events=web_events,
    )

def console_print_summary(summary: SimSummary | None) -> None:
    if summary is None:
        return
    print("-" * 124)
    print(
        f"Burn Time: {summary.burn_time_s:.3f} s | Propellant Burned: {summary.m_consumed_kg:.2f} kg"
    )
    print(
        f"          Pc max/avg: {summary.pc_max_pa:.0f} / {summary.pc_avg_pa:.0f} Pa | "
        f"Thrust max/avg: {summary.thrust_max_kn:.2f} / {summary.thrust_avg_kn:.2f} kN"
    )
    print(
        f"          Total Impulse: {summary.total_impulse_ns:.1f} N·s | "
        f"Delivered Isp: {summary.isp_s:.1f} s | Final Throat R: {summary.rt_final_mm:.2f} mm (+{summary.rt_delta_mm:.2f} mm)"
    )

# --- PyVista Visualization ---
def ui_update_actors(step: Step, state: dict, burn_actor, fixed_actor) -> None:
    """Update burning and fixed mesh actors in place for the active time step."""
    for actor, mesh, is_enabled in (
        (burn_actor, step.burn_mesh, state["show_burning"]),
        (fixed_actor, step.fixed_mesh, state["show_fixed"]),
    ):
        has_mesh = is_enabled and mesh is not None and mesh.n_points > 0
        actor.SetVisibility(has_mesh)
        if has_mesh:
            actor.mapper.dataset = mesh
            actor.prop.show_edges = state["show_edges"]

@dataclass
class MultiChart:
    chart: pv.Chart2D
    vline: object
    marker_a: object
    marker_b: object

def create_multi_chart(
    x_vals: np.ndarray,
    y1_vals: np.ndarray,
    y2_vals: np.ndarray,
    title: str,
    x_label: str,
    y1_label: str,
    y2_label: str,
    y1_color: str = "darkorange",
    y2_color: str = "royalblue",
    event_markers: list[tuple[float, str, str]] | None = None,
    point_markers: list[tuple[float, float, str, str, bool]] | None = None,
) -> MultiChart:
    chart = pv.Chart2D()
    chart.title, chart.x_label, chart.y_label, chart.grid = title, x_label, y1_label, True

    x0 = x_vals.item(0) if len(x_vals) > 0 else 0.0
    y1_0 = y1_vals.item(0) if len(y1_vals) > 0 else 0.0
    y2_0 = y2_vals.item(0) if len(y2_vals) > 0 else 0.0

    x_max = x_vals[-1] if len(x_vals) > 0 and x_vals[-1] > 0 else 1.0
    y1_max = max(np.max(y1_vals) * 1.15, 1e-3)
    y2_max = max(np.max(y2_vals) * 1.15, 1e-3)

    chart.x_range = [0.0, x_max]
    chart.y_range = [0.0, y1_max]
    chart.line(x_vals, y1_vals, color=y1_color, width=2.5, label=y1_label)
    chart.scatter(x_vals, y1_vals, color=y1_color, size=5, style="o")

    p2_line = chart.line(x_vals, y2_vals, color=y2_color, width=2.2, style="--", label=y2_label)
    p2_scat = chart.scatter(x_vals, y2_vals, color=y2_color, size=5, style="o")
    chart.SetPlotCorner(p2_line, 1)
    chart.SetPlotCorner(p2_scat, 1)

    right_axis = chart.GetAxis(2)
    right_axis.SetTitle(y2_label)
    right_axis.SetRange(0.0, y2_max)
    right_axis.SetBehavior(1)

    for x_ev, ev_label, ev_color in event_markers or ():
        if 0.0 < x_ev <= x_max:
            chart.line([x_ev, x_ev], [0.0, y1_max], color=ev_color, width=1.6, style=":", label=ev_label)

    for px, py, pt_label, pt_color, on_right in point_markers or ():
        pt = chart.scatter([px], [py], color=pt_color, size=11, style="d", label=pt_label)
        if on_right:
            chart.SetPlotCorner(pt, 1)

    vline = chart.line([x0, x0], [0.0, y1_max], color="dimgray", width=1.8, style="-.")
    m1 = chart.scatter([x0], [y1_0], color=y1_color, size=12, style="o")
    m2 = chart.scatter([x0], [y2_0], color=y2_color, size=12, style="o")
    chart.SetPlotCorner(m2, 1)
    return MultiChart(chart, vline, m1, m2)

def update_multi_chart(dc: MultiChart, x_val: float, y1_val: float, y2_val: float) -> None:
    dc.vline.update([x_val, x_val], dc.chart.y_range)
    dc.marker_a.update([x_val], [y1_val])
    dc.marker_b.update([x_val], [y2_val])

def ui_show_results(steps: list[Step], summary: SimSummary | None) -> None:
    """Display interactive 3D grain and three vertically stacked dual-axis charts in pure PyVista."""
    if not steps or summary is None:
        return

    times = np.array([s.time_s for s in steps])
    pc_mpa = np.array([s.pc_pa * 1e-6 for s in steps])
    thrust_kn = np.array([s.thrust_kn for s in steps])
    at_cm2 = np.array([s.throat_area_mm2 / 100.0 for s in steps])
    m_prop = np.array([s.m_prop_kg for s in steps])
    webs_mm = np.array([s.web_mm for s in steps])
    areas_cm2 = np.array([s.burning_area_mm2 / 100.0 for s in steps])
    kns = np.array([s.kn for s in steps])

    win_w, win_h = 1400, 900
    plotter = pv.Plotter(shape=(3, 2), groups=[(list(range(3)), 0), (0, 1), (1, 1), (2, 1)], window_size=(win_w, win_h))
    plotter.set_background("white")

    plotter.subplot(0, 1)
    c1 = create_multi_chart(
        times, pc_mpa, thrust_kn, "Chamber Pressure Pc(t) & Thrust F(t)",
        "Time [s]", "Pc [MPa]", "Thrust F [kN]", "darkorange", "royalblue",
        summary.time_events, summary.c1_points,
    )
    plotter.add_chart(c1.chart)

    plotter.subplot(1, 1)
    c2 = create_multi_chart(
        times, at_cm2, kns, "Throat Area At(t) & Klemmung Kn(t)",
        "Time [s]", "Throat Area At [cm²]", "Kn [-]", "firebrick", "slateblue",
        summary.time_events, summary.c2_points,
    )
    plotter.add_chart(c2.chart)

    plotter.subplot(2, 1)
    c3 = create_multi_chart(
        webs_mm, areas_cm2, m_prop, "Burning Area Ab(w) & Propellant Mass m_prop(w)",
        "Web Burned [mm]", "Area Ab [cm²]", "m_prop [kg]", "seagreen", "darkcyan",
        summary.web_events, None,
    )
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
        ui_update_actors(s, state, burn_actor, fixed_actor)

        pc_mpa_val = s.pc_pa * 1e-6
        at_val = s.throat_area_mm2 / 100.0
        plotter.add_text(
            f"t = {s.time_s:.2f} s | Web = {s.web_mm:.1f} mm | Pc = {pc_mpa_val:.2f} MPa | "
            f"F = {s.thrust_kn:.2f} kN | Kn = {s.kn:.0f} | At = {at_val:.2f} cm² | m_prop = {s.m_prop_kg:.2f} kg",
            name="hud", position="upper_left", font_size=10, color="black",
        )
        update_multi_chart(c1, s.time_s, pc_mpa_val, s.thrust_kn)
        update_multi_chart(c2, s.time_s, at_val, s.kn)
        update_multi_chart(c3, s.web_mm, s.burning_area_mm2 / 100.0, s.m_prop_kg)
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
    t0 = console_log_grid_ready(t0, grid)

    steps = solve_burnback(cfg, grid, t0, on_step=console_on_step)
    summary = compute_sim_summary(cfg, steps)
    console_print_summary(summary)
    ui_show_results(steps, summary)

if __name__ == "__main__":
    main()
