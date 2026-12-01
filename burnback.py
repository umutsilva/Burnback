# check if skfmm added anything of value. it made the visuals worse. 
# check if masking the calculation speeds up. it feels as if it made the code slower.

import skfmm
from dataclasses import dataclass
import time
from typing import Callable, Tuple
import numpy as np
import pyvista as pv
import shapely
from scipy.interpolate import interpn
from scipy.ndimage import map_coordinates
from shapely.geometry import Point, Polygon
from skimage.measure import marching_cubes

@dataclass(frozen=True)
class Parameters_Simulation:
    nx: int =  80
    ny: int =  80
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
    min_radial_samples: int = 120
    # Mesh classification tolerance multipliers
    wall_skin_tol_factor: float = 0.20
    envelope_margin_factor: float = 0.25
    fixed_tol_factor: float = 0.50

@dataclass(frozen=True)
class Parameters_Propellant:
    rho_p: float = 1720.0         # [kg/m^3]
    c_star: float = 1520.0        # [m/s]
    burn_a: float = 5.603087e-6   # [m/s / Pa^n]
    burn_n: float = 0.49887       # [-]
    gamma: float = 1.20           # [-] ratio of specific heats
    r_gas_j_kgk: float = 310.0    # [J/(kg·K)] combustion gas constant
    t_flame_k: float = 3100.0     # [K] flame temperature

    @property
    def rt(self) -> float:
        return self.r_gas_j_kgk * self.t_flame_k

    def burn_rate_m_s(self, pc_pa: float, p_amb_pa: float) -> float:
        return float(self.burn_a * (pc_pa ** self.burn_n)) if pc_pa >= p_amb_pa else 0.0

@dataclass(frozen=True)
class Parameters_SRM:
    throat_diam_mm: float = 50.0
    throat_erosion_ref_mm_s: float = 0.8   # radial erosion rate at reference pressure [mm/s]
    throat_erosion_p_ref_mpa: float = 7.0  # reference chamber pressure for erosion [MPa]
    throat_erosion_exp: float = 0.8        # pressure exponent (Bartz convective ~0.8)
    cf: float = 1.45
    chamber_vol_mm3: float = 3.5e7         # total internal casing + convergent nozzle volume [mm^3]
    p_amb_mpa: float = 0.1013              # ambient / initial chamber pressure [MPa]
    substeps_ode: int = 50                 # internal substeps per solver step for stiff dPc/dt

    @property
    def p_amb_pa(self) -> float:
        return self.p_amb_mpa * 1e6

    @property
    def v_chamber_m3(self) -> float:
        return self.chamber_vol_mm3 * 1e-9

    @property
    def r_throat_init_mm(self) -> float:
        return 0.5 * self.throat_diam_mm

    def nozzle_mdot_kg_s(self, pc_pa: float, at_m2: float, prop: Parameters_Propellant) -> float:
        p_amb = self.p_amb_pa
        if pc_pa <= p_amb or at_m2 <= 0.0:
            return 0.0
        g = prop.gamma
        p_crit = p_amb * ((0.5 * (g + 1.0)) ** (g / (g - 1.0)))
        if pc_pa >= p_crit:
            return float((pc_pa * at_m2) / prop.c_star)
        pr = p_amb / pc_pa
        term = (2.0 * g / ((g - 1.0) * prop.rt)) * ((pr ** (2.0 / g)) - (pr ** ((g + 1.0) / g)))
        return float(pc_pa * at_m2 * np.sqrt(max(0.0, term)))

    def erosion_rate_mm_s(self, pc_pa: float) -> float:
        if self.throat_erosion_ref_mm_s <= 0.0 or pc_pa <= self.p_amb_pa:
            return 0.0
        p_ref = max(self.throat_erosion_p_ref_mpa * 1e6, 1.0)
        return float(self.throat_erosion_ref_mm_s * ((pc_pa / p_ref) ** self.throat_erosion_exp))

@dataclass(frozen=True)
class Geometry_Envelope:
    length_mm: float = 1310.47
    radius_mm: float = 88.0

@dataclass(frozen=True)
class Geometry_Grain:
    # Closed 2D (z, r) [mm] polygon defining the base solid propellant cross-section
    solid_poly_zr: Tuple[Tuple[float, float], ...] = (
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
    void_polys_zr: Tuple[Tuple[Tuple[float, float], ...], ...] = (
        ((3.00, 58.94), (3.00, 90.00), (-16.00, 90.00), (-16.00, 39.94)),
        ((1326.47, 30.32), (1326.47, 90.00), (1297.47, 90.00), (1297.47, 64.88)),
    )
    # 2D (z_center, r_center, r_minor) [mm] circular voids subtracted from solid_poly_zr
    void_circles_zr: Tuple[Tuple[float, float, float], ...] = (
        (0.0, 71.5, 11.0),
        (1297.47, 73.40, 5.5),
    )
    # 2D (z, r) [mm] polylines marking inhibited surfaces (buffered by inhibitor_eps_mm)
    inhibitor_lines_zr: Tuple[Tuple[Tuple[float, float], ...], ...] = (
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
    inhibitor_polys_zr: Tuple[Tuple[Tuple[float, float], ...], ...] = ()

@dataclass(frozen=True)
class Geometry_Finocyl:
    num_fins: int = 5
    half_width_root_mm: float = 10.36
    half_width_tip_mm: float = 4.72
    tip_radius_mm: float = 64.49
    z_aft_mm: float = 1320.0
    z_taper_start_mm: float = 1060.47
    taper_angle_deg: float = 20.0
   
@dataclass(frozen=True)
class State_Grid:
    axes: Tuple[np.ndarray, np.ndarray, np.ndarray]
    spacing: Tuple[float, float, float]
    origin: np.ndarray
    phi_envelope: np.ndarray
    d_fixed: np.ndarray
    phi_burn_initial: np.ndarray

    @classmethod
    def build(
        cls,
        dims: Geometry_Envelope,
        sim: Parameters_Simulation,
        params: Geometry_Grain,
        finocyl: Geometry_Finocyl | None,
    ) -> "State_Grid":
        """Build the 3D Cartesian grid and SDF arrays."""
        dx = (2.0 * dims.radius_mm) / (sim.nx - 1)
        dy = (2.0 * dims.radius_mm) / (sim.ny - 1)
        dz = dims.length_mm / (sim.nz - 1)

        x = np.linspace(-dims.radius_mm - dx, dims.radius_mm + dx, sim.nx + 2)
        y = np.linspace(-dims.radius_mm - dy, dims.radius_mm + dy, sim.ny + 2)
        z = np.linspace(-dz, dims.length_mm + dz, sim.nz + 2)

        X, Y, Z = np.meshgrid(x, y, z, indexing="ij")
        phi_env, d_fixed, phi_burn = initialize_grain_sdfs(
            Z, np.hypot(X, Y), np.arctan2(Y, X), (dx, dy, dz), params, finocyl, sim,
        )

        return cls((x, y, z), (dx, dy, dz), np.array([x[0], y[0], z[0]]), phi_env, d_fixed, phi_burn)

    def extract_surface(self, web_mm: float, sim: Parameters_Simulation, build_meshes: bool = True) -> dict | None:
        """Extract burning area (mm^2), fixed area (mm^2), volume (mm^3), and optional PyVista meshes."""
        phi = np.minimum(self.phi_envelope, self.phi_burn_initial - web_mm)
        web_rem_mm = float(np.max(phi))
        if np.min(phi) >= 0.0 or web_rem_mm <= 0.0:
            return None

        band_mask = np.abs(phi) <= 1.5 * max(self.spacing)
        verts, faces, _, _ = marching_cubes(phi, level=0.0, spacing=self.spacing, mask=band_mask)

        verts += self.origin
        p1, p2, p3 = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
        centroids = (p1 + p2 + p3) / 3.0

        voxel_coords = ((centroids - self.origin) / np.asarray(self.spacing)).T
        interp = lambda arr: map_coordinates(arr, voxel_coords, order=1, mode="nearest")
        val_env = interp(self.phi_envelope)
        val_burn = interp(self.phi_burn_initial) - web_mm
        dist_fixed = interp(self.d_fixed)

        h_min, h_max = min(self.spacing), max(self.spacing)
        fixed_mask = (dist_fixed < sim.wall_skin_tol_factor * h_min) | (
            (val_env <= val_burn + sim.envelope_margin_factor * h_min)
            & (dist_fixed < sim.fixed_tol_factor * h_max)
        )
        burning_mask = ~fixed_mask

        tri_areas = 0.5 * np.linalg.norm(np.cross(p2 - p1, p3 - p1), axis=1)
        result = {
            "burning_area_mm2": float(np.sum(tri_areas * burning_mask)),
            "fixed_area_mm2": float(np.sum(tri_areas * fixed_mask)),
            "web_rem_mm": web_rem_mm,
            "vol_mm3": float(np.abs(np.sum(np.einsum("ij,ij->i", np.cross(p1, p2), p3) / 6.0))),
        }
        if build_meshes:
            result["burn_mesh"] = _mesh_to_polydata(verts, faces[burning_mask])
            result["fixed_mesh"] = _mesh_to_polydata(verts, faces[fixed_mask])
        return result

@dataclass
class State_Step:
    time_s: float
    dt_s: float
    web_mm: float
    web_rem_mm: float
    pc_pa: float
    r_throat_mm: float
    burning_area_mm2: float
    fixed_area_mm2: float
    vol_mm3: float
    rb_mm_s: float
    rt_dot_mm_s: float
    thrust_kn: float
    mdot_kg_s: float
    m_prop_kg: float
    total_impulse_ns: float
    burn_time_s: float
    geom_burned_out: bool
    flame_extinguished: bool
    burn_mesh: pv.PolyData | None = None
    fixed_mesh: pv.PolyData | None = None

    @property
    def pc_mpa(self) -> float:
        return self.pc_pa * 1e-6

    @property
    def throat_area_mm2(self) -> float:
        return np.pi * (self.r_throat_mm ** 2)

    @property
    def kn(self) -> float:
        return (self.burning_area_mm2 / self.throat_area_mm2) if self.throat_area_mm2 > 0.0 else 0.0

    @property
    def is_burning(self) -> bool:
        return (not self.geom_burned_out) and (not self.flame_extinguished) and (self.burning_area_mm2 > 0.0)

    def is_done(self, sim: Parameters_Simulation, srm: Parameters_SRM) -> bool:
        blowdown_done = (not self.is_burning) and (self.pc_pa <= srm.p_amb_pa * sim.blowdown_pc_ratio)
        return blowdown_done or np.isclose(self.time_s, sim.t_end, atol=sim.time_eps_s)

    @classmethod
    def _build(
        cls,
        t_new: float,
        dt_step: float,
        web_mm: float,
        pc_pa: float,
        r_throat_mm: float,
        geom: dict | None,
        prev: "State_Step | None",
        sim: Parameters_Simulation,
        prop: Parameters_Propellant,
        srm: Parameters_SRM,
    ) -> "State_Step":
        was_ext = prev.flame_extinguished if prev is not None else False
        if geom is None:
            burned_out, extinguished = True, was_ext
            vol_mm3, ab_mm2, fixed_mm2, w_rem = 0.0, 0.0, 0.0, 0.0
            burn_mesh, fixed_mesh = None, None
        else:
            burned_out = False
            vol_mm3, fixed_mm2, w_rem = geom["vol_mm3"], geom["fixed_area_mm2"], geom["web_rem_mm"]
            extinguished = was_ext or (geom["burning_area_mm2"] <= 0.0)
            ab_mm2 = 0.0 if extinguished else geom["burning_area_mm2"]
            burn_mesh = None if extinguished else geom["burn_mesh"]
            fixed_mesh = geom["fixed_mesh"]

        active = (not burned_out) and (not extinguished) and (ab_mm2 > 0.0)
        at_m2 = _circle_area_m2(r_throat_mm)
        thrust_kn = ((srm.cf * pc_pa * at_m2) * 1e-3) if pc_pa > srm.p_amb_pa else 0.0
        rb_mm_s = (prop.burn_rate_m_s(pc_pa, srm.p_amb_pa) * 1e3) if active else 0.0
        rt_dot = srm.erosion_rate_mm_s(pc_pa) if active else 0.0
        mdot = srm.nozzle_mdot_kg_s(pc_pa, at_m2, prop)
        m_prop = prop.rho_p * (vol_mm3 * 1e-9)

        if prev is None:
            impulse, burn_time = 0.0, (t_new if thrust_kn > sim.thrust_cutoff_kn else 0.0)
        else:
            impulse = prev.total_impulse_ns + 0.5 * (prev.thrust_kn + thrust_kn) * 1e3 * (t_new - prev.time_s)
            is_thrusting = (thrust_kn > sim.thrust_cutoff_kn) or (prev.thrust_kn > sim.thrust_cutoff_kn)
            burn_time = t_new if is_thrusting else prev.burn_time_s

        return cls(
            t_new, dt_step, web_mm, w_rem, pc_pa, r_throat_mm,
            ab_mm2, fixed_mm2, vol_mm3, rb_mm_s, rt_dot,
            thrust_kn, mdot, m_prop, impulse, burn_time,
            burned_out, extinguished, burn_mesh, fixed_mesh,
        )

    @classmethod
    def initial(
        cls, grid: State_Grid, sim: Parameters_Simulation, prop: Parameters_Propellant, srm: Parameters_SRM,
    ) -> "State_Step":
        geom = grid.extract_surface(0.0, sim, build_meshes=True)
        return cls._build(0.0, 0.0, 0.0, srm.p_amb_pa, srm.r_throat_init_mm, geom, None, sim, prop, srm)

    def _coupled_step(
        self,
        dt: float,
        ab_1_m2: float,
        v_free_1_m3: float,
        is_burning_1: bool,
        sim: Parameters_Simulation,
        prop: Parameters_Propellant,
        srm: Parameters_SRM,
    ) -> tuple[float, float, float]:
        ab_0_m2 = self.burning_area_mm2 * 1e-6
        v_free_0_m3 = max(srm.v_chamber_m3 - self.vol_mm3 * 1e-9, sim.min_free_vol_m3)
        at_0_m2 = _circle_area_m2(self.r_throat_mm)
        at_pred_m2 = _circle_area_m2(self.r_throat_mm + self.rt_dot_mm_s * dt)

        pc_pred = _integrate_chamber_pressure(
            self.pc_pa, dt, ab_0_m2, ab_1_m2, v_free_0_m3, v_free_1_m3, at_0_m2, at_pred_m2, sim, prop, srm,
        )
        rt_dot_pred = srm.erosion_rate_mm_s(pc_pred) if is_burning_1 else 0.0
        r_new = self.r_throat_mm + 0.5 * (self.rt_dot_mm_s + rt_dot_pred) * dt
        pc_new = _integrate_chamber_pressure(
            self.pc_pa, dt, ab_0_m2, ab_1_m2, v_free_0_m3, v_free_1_m3, at_0_m2, _circle_area_m2(r_new), sim, prop, srm,
        )
        return pc_new, pc_pred, r_new

    def advance(
        self, grid: State_Grid, sim: Parameters_Simulation, prop: Parameters_Propellant, srm: Parameters_SRM,
    ) -> "State_Step | None":
        t_rem = sim.t_end - self.time_s
        if not self.is_burning:
            dt = min(sim.dt_max * sim.blowdown_dt_factor, t_rem)
            if dt <= sim.time_eps_s:
                return None
            at_m2 = _circle_area_m2(self.r_throat_mm)
            pc_new = _integrate_chamber_pressure(
                self.pc_pa, dt, 0.0, 0.0, srm.v_chamber_m3, srm.v_chamber_m3, at_m2, at_m2, sim, prop, srm,
            )
            geom = None if self.geom_burned_out else grid.extract_surface(self.web_mm, sim, build_meshes=True)
            return self._build(self.time_s + dt, dt, self.web_mm, pc_new, self.r_throat_mm, geom, self, sim, prop, srm)

        pc_eq = (prop.rho_p * prop.burn_a * prop.c_star * self.kn) ** (1.0 / (1.0 - prop.burn_n)) if self.kn > 0.0 else srm.p_amb_pa
        rb_bound = max(self.rb_mm_s, prop.burn_rate_m_s(pc_eq, srm.p_amb_pa) * 1e3)
        dt_ign = sim.dt_ignition_s if self.pc_pa < sim.ignition_pc_fraction * pc_eq else sim.dt_max
        dt_web = (sim.dw_max_mm / rb_bound) if rb_bound > 0.0 else dt_ign
        dt = min(sim.dt_max, dt_ign, dt_web, t_rem)
        if dt <= sim.time_eps_s:
            return None

        if self.web_rem_mm <= self.rb_mm_s * dt:
            dt_sub = self.web_rem_mm / self.rb_mm_s
            pc_new, _, r_new = self._coupled_step(dt_sub, 0.0, srm.v_chamber_m3, True, sim, prop, srm)
            return self._build(self.time_s + dt_sub, dt_sub, self.web_mm + self.web_rem_mm, pc_new, r_new, None, self, sim, prop, srm)

        geom_pred = grid.extract_surface(self.web_mm + self.rb_mm_s * dt, sim, build_meshes=False)
        ab_pred_m2 = (geom_pred["burning_area_mm2"] * 1e-6) if geom_pred else 0.0
        v_pred_m3 = max(srm.v_chamber_m3 - (geom_pred["vol_mm3"] * 1e-9 if geom_pred else 0.0), sim.min_free_vol_m3)
        burning_pred = (geom_pred is not None) and (ab_pred_m2 > 0.0)

        pc_new, pc_pred, r_new = self._coupled_step(dt, ab_pred_m2, v_pred_m3, burning_pred, sim, prop, srm)
        rb_pred = (prop.burn_rate_m_s(pc_pred, srm.p_amb_pa) * 1e3) if burning_pred else 0.0
        web_new = self.web_mm + 0.5 * (self.rb_mm_s + rb_pred) * dt
        geom_new = grid.extract_surface(web_new, sim, build_meshes=True)
        return self._build(self.time_s + dt, dt, web_new, pc_new, r_new, geom_new, self, sim, prop, srm)

def initialize_2d_profiles(params: Geometry_Grain, sim: Parameters_Simulation):
    """Build physical 2D grain polygon, burning boundary, and inhibited boundary in [mm]."""
    grain_phys = Polygon(params.solid_poly_zr).buffer(0)

    voids = [Polygon(poly_pts).buffer(0) for poly_pts in params.void_polys_zr]
    voids.extend(
        Point(z_c, r_c).buffer(r_m, quad_segs=32)
        for z_c, r_c, r_m in params.void_circles_zr
    )
    if voids:
        grain_phys = grain_phys.difference(shapely.union_all(voids))

    eps = sim.inhibitor_eps_mm
    masks = [shapely.LineString(line_pts).buffer(eps) for line_pts in params.inhibitor_lines_zr]
    masks.extend(Polygon(poly_pts).buffer(0) for poly_pts in params.inhibitor_polys_zr)

    boundary = grain_phys.boundary
    if masks:
        fixed_geom = boundary.intersection(shapely.union_all(masks))
        burn_geom = boundary.difference(fixed_geom)
    else:
        fixed_geom = shapely.GeometryCollection()
        burn_geom = boundary

    return grain_phys, burn_geom, fixed_geom

def initialize_finocyl_sdf(Z: np.ndarray, rad: np.ndarray, theta: np.ndarray, fin: Geometry_Finocyl) -> np.ndarray:
    """Signed distance field for 3D tapered finocyl slots in [mm] (negative inside void)."""
    sector = 2.0 * np.pi / fin.num_fins
    alpha_sym = (theta + 0.5 * sector) % sector - 0.5 * sector
    y_rot = rad * np.cos(alpha_sym)
    x_rot = np.abs(rad * np.sin(alpha_sym))

    w0 = fin.half_width_root_mm
    w1 = fin.half_width_tip_mm
    r_tip = fin.tip_radius_mm
    z_aft = fin.z_aft_mm
    z_start = fin.z_taper_start_mm
    tan_a = np.tan(np.deg2rad(fin.taper_angle_deg))

    dx_w, dy_w = (w1 - w0), r_tip
    d_side = ((x_rot - w0) * dy_w - y_rot * dx_w) / np.hypot(dx_w, dy_w)
    d_tip_flat = y_rot - r_tip
    d_tip_ramp = ((y_rot - r_tip) + tan_a * (z_start - Z)) / np.hypot(1.0, tan_a)
    d_aft = Z - z_aft

    distances = [d_side, d_tip_flat, d_tip_ramp, d_aft]
    dist_out = np.sqrt(np.sum(np.square([np.maximum(d, 0.0) for d in distances]), axis=0))
    dist_in = np.minimum(0.0, np.maximum.reduce(distances, axis=0))
    return dist_out + dist_in

def initialize_grain_sdfs(
    Z: np.ndarray,
    rad: np.ndarray,
    theta: np.ndarray,
    spacing: Tuple[float, float, float],
    params: Geometry_Grain,
    finocyl: Geometry_Finocyl | None,
    sim: Parameters_Simulation,
):
    """Evaluate 3D (phi_envelope, d_fixed, phi_burn_initial) from 2D profile + optional 3D finocyl."""
    poly, burn_geom, fixed_geom = initialize_2d_profiles(params, sim)

    z_min, z_max = float(Z[0, 0, 0]), float(Z[0, 0, -1])
    r_max = float(np.max(rad))
    z_1d = np.linspace(z_min, z_max, max(Z.shape[2] * 4, 600))
    r_1d = np.linspace(0.0, r_max, max(int(r_max / 0.25), 400))

    Zg, Rg = np.meshgrid(z_1d, r_1d, indexing="ij")
    pts_2d = shapely.points(Zg.ravel(), Rg.ravel())

    sign_2d = np.where(shapely.contains(poly, pts_2d), 1.0, -1.0).reshape(Zg.shape)
    d_all_2d = shapely.distance(pts_2d, poly.boundary).reshape(Zg.shape)
    d_burn_2d = (
        shapely.distance(pts_2d, burn_geom).reshape(Zg.shape)
        if not burn_geom.is_empty
        else np.full(Zg.shape, sim.empty_geom_dist_mm)
    )
    d_fixed_2d = (
        shapely.distance(pts_2d, fixed_geom).reshape(Zg.shape)
        if not fixed_geom.is_empty
        else np.full(Zg.shape, sim.empty_geom_dist_mm)
    )

    phi_env_2d = sign_2d * d_all_2d - sim.envelope_offset_mm
    in_void_2d = (sign_2d < 0.0) & (d_burn_2d <= d_fixed_2d)
    phi_burn_2d = np.where(in_void_2d, -d_burn_2d, d_burn_2d)

    query_zr = np.column_stack((Z.ravel(), rad.ravel()))
    to_3d = lambda field: interpn((z_1d, r_1d), field, query_zr, bounds_error=False, fill_value=None).reshape(Z.shape)

    phi_envelope = to_3d(phi_env_2d)
    d_fixed = to_3d(d_fixed_2d)
    phi_burn_initial = to_3d(phi_burn_2d)

    if finocyl is not None:
        phi_fin = initialize_finocyl_sdf(Z, rad, theta, finocyl)
        phi_burn_initial = np.minimum(phi_burn_initial, phi_fin)

    masked_phi = np.ma.MaskedArray(phi_burn_initial, mask=(phi_envelope < -max(spacing)))
    phi_fmm = np.asarray(skfmm.distance(masked_phi, dx=spacing, order=2).filled(sim.empty_geom_dist_mm))
    phi_burn_initial = np.where(phi_burn_initial > 0.0, phi_fmm, phi_burn_initial)

    return phi_envelope, d_fixed, phi_burn_initial

def _mesh_to_polydata(verts: np.ndarray, faces: np.ndarray) -> None | pv.PolyData:
    """Convert triangle vertices and faces into a PyVista PolyData mesh."""
    if len(faces) == 0:
        return None
    pv_faces = np.column_stack((np.full(len(faces), 3), faces)).ravel()
    return pv.PolyData(verts, pv_faces)

def _circle_area_m2(radius_mm: float) -> float:
    return float(np.pi * ((radius_mm * 1e-3) ** 2))

def _integrate_chamber_pressure(
    pc_pa_0: float,
    dt_step: float,
    ab_0_m2: float,
    ab_1_m2: float,
    v_free_0_m3: float,
    v_free_1_m3: float,
    at_0_m2: float,
    at_1_m2: float,
    sim: Parameters_Simulation,
    prop: Parameters_Propellant,
    srm: Parameters_SRM,
) -> float:
    """Integrate 0D unsteady chamber pressure ODE over dt_step via RK4 sub-stepping."""
    if dt_step <= 0.0:
        return pc_pa_0

    p_amb = srm.p_amb_pa
    n_sub = max(1, srm.substeps_ode)
    h = dt_step / n_sub
    dv_dt = (v_free_1_m3 - v_free_0_m3) / dt_step

    def dp_dt(alpha: float, p_pa: float) -> float:
        p_eff = max(p_pa, p_amb)
        ab = ab_0_m2 + alpha * (ab_1_m2 - ab_0_m2)
        at = at_0_m2 + alpha * (at_1_m2 - at_0_m2)
        v_free = max(v_free_0_m3 + alpha * (v_free_1_m3 - v_free_0_m3), sim.min_free_vol_m3)

        rb = prop.burn_rate_m_s(p_eff, p_amb) if ab > 0.0 else 0.0
        mdot_gen = prop.rho_p * ab * rb
        mdot_noz = srm.nozzle_mdot_kg_s(p_eff, at, prop)
        return (prop.rt / v_free) * (mdot_gen - mdot_noz - (p_eff / prop.rt) * dv_dt)

    p = pc_pa_0
    for i in range(n_sub):
        a0, a_mid, a1 = i / n_sub, (i + 0.5) / n_sub, (i + 1) / n_sub
        k1 = dp_dt(a0, p)
        k2 = dp_dt(a_mid, p + 0.5 * h * k1)
        k3 = dp_dt(a_mid, p + 0.5 * h * k2)
        k4 = dp_dt(a1, p + h * k3)
        p = max(p_amb, p + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4))
    return float(p)

def solve_burnback(
    grid: State_Grid,
    sim: Parameters_Simulation,
    prop: Parameters_Propellant,
    srm: Parameters_SRM,
    on_step: Callable[[State_Step, bool], None] | None = None,
) -> list[State_Step]:
    """Step through time t = 0..t_end coupling 3D burnback, unsteady Pc, and Pc-coupled throat erosion."""
    step = State_Step.initial(grid, sim, prop, srm)
    steps = [step]

    while not step.is_done(sim, srm):
        next_step = step.advance(grid, sim, prop, srm)
        if next_step is None:
            break
        if on_step is not None:
            on_step(step, False)
        step = next_step
        steps.append(step)

    if on_step is not None:
        on_step(step, True)
    return steps

class _ConsoleReporter:
    """Tracks wall-clock runtime, prints live step progress with phase/event tags, and summarizes performance."""

    def __init__(self, sim: Parameters_Simulation, prop: Parameters_Propellant, srm: Parameters_SRM) -> None:
        self.sim = sim
        self.prop = prop
        self.srm = srm
        self.t0 = time.perf_counter()
        self.header_shown = False
        self.m_prop_0: float | None = None
        self.fixed_area_0: float | None = None
        self.wall_hit_seen = False
        self.burnout_seen = False

    def log_grid_ready(self, grid: State_Grid) -> None:
        dt_init = time.perf_counter() - self.t0
        dx, dy, dz = grid.spacing
        nx, ny, nz = grid.phi_burn_initial.shape
        print(
            f"\n[GRID] {nx}x{ny}x{nz} voxels (dx={dx:.2f}, dy={dy:.2f}, dz={dz:.2f} mm) "
            f"initialized in {dt_init:.2f} s"
        )
        self.t0 = time.perf_counter()

    def _format_status(self, step: State_Step, is_final: bool) -> str:
        events: list[str] = []
        if step.time_s == 0.0:
            events.append("[START]")

        if not step.is_burning:
            phase = "BLOWDOWN"
            if step.geom_burned_out and not self.burnout_seen:
                self.burnout_seen = True
                events.append("[BURNOUT]")
        else:
            pc_eq = (
                (self.prop.rho_p * self.prop.burn_a * self.prop.c_star * step.kn) ** (1.0 / (1.0 - self.prop.burn_n))
                if step.kn > 0.0
                else self.srm.p_amb_pa
            )
            wall_hit = (self.fixed_area_0 is not None) and (step.fixed_area_mm2 > self.fixed_area_0 * 1.05 + 10.0)
            if wall_hit and not self.wall_hit_seen:
                self.wall_hit_seen = True
                events.append("[WALL_HIT]")

            if wall_hit:
                phase = "SLIVER"
            elif step.pc_pa < self.sim.ignition_pc_fraction * pc_eq:
                phase = "IGN"
            else:
                phase = "BURN"

        if is_final:
            events.append("[END]")

        return f"{phase} {' '.join(events)}".strip()

    def on_step(self, step: State_Step, is_final: bool) -> None:
        if self.m_prop_0 is None:
            self.m_prop_0 = max(step.m_prop_kg, 1e-9)
            self.fixed_area_0 = step.fixed_area_mm2

        if not self.header_shown:
            print(
                f"{'Elapsed':>8} | {'Prog':>5} | {'t [s]':>7} | {'dt [ms]':>7} | {'Web [mm]':>8} | "
                f"{'Pc [MPa]':>8} | {'F [kN]':>7} | {'Ab [cm²]':>8} | {'Kn [-]':>6} | {'Status'}"
            )
            print("-" * 105)
            self.header_shown = True

        elapsed = time.perf_counter() - self.t0
        if step.geom_burned_out:
            prog_pct = 100.0
        else:
            prog_pct = float(np.clip((1.0 - step.m_prop_kg / self.m_prop_0) * 100.0, 0.0, 100.0))

        status = self._format_status(step, is_final)
        print(
            f"{elapsed:7.2f}s | {prog_pct:4.1f}% | {step.time_s:7.3f} | {step.dt_s * 1e3:7.2f} | "
            f"{step.web_mm:8.2f} | {step.pc_mpa:8.3f} | {step.thrust_kn:7.2f} | "
            f"{step.burning_area_mm2 / 100.0:8.1f} | {step.kn:6.1f} | {status}"
        )

    def print_summary(self, steps: list[State_Step]) -> None:
        if not steps:
            return
        total_elapsed = time.perf_counter() - self.t0
        last = steps[-1]
        pc_arr = np.array([s.pc_mpa for s in steps])
        f_arr = np.array([s.thrust_kn for s in steps])
        burn_t = max(last.burn_time_s, 1e-9)

        m_consumed = max((self.m_prop_0 or steps.m_prop_kg) - last.m_prop_kg, 1e-9)
        isp_s = last.total_impulse_ns / (m_consumed * 9.80665)
        f_avg_kn = (last.total_impulse_ns * 1e-3) / burn_t
        pc_avg_mpa = float(np.trapz(pc_arr, [s.time_s for s in steps]) / burn_t)

        dt_final_mm = 2.0 * last.r_throat_mm
        dt_delta_mm = dt_final_mm - self.srm.throat_diam_mm

        print("-" * 105)
        print(
            f"[SUMMARY] Completed {len(steps)} steps in {total_elapsed:.2f} s | "
            f"Burn Time: {burn_t:.3f} s | Propellant Burned: {m_consumed:.2f} kg"
        )
        print(
            f"          Pc max/avg: {np.max(pc_arr):.2f} / {pc_avg_mpa:.2f} MPa | "
            f"Thrust max/avg: {np.max(f_arr):.2f} / {f_avg_kn:.2f} kN"
        )
        print(
            f"          Total Impulse: {last.total_impulse_ns * 1e-3:.2f} kN·s | "
            f"Delivered Isp: {isp_s:.1f} s | Final Throat D: {dt_final_mm:.2f} mm (+{dt_delta_mm:.2f} mm)"
        )

def _ui_extract_markers(
    times: np.ndarray,
    pc_mpa: np.ndarray,
    thrust_kn: np.ndarray,
    m_prop: np.ndarray,
    webs_mm: np.ndarray,
    kns: np.ndarray,
    fixed_areas: np.ndarray,
):
    """Identify key ballistic and geometric transition markers for the 2D charts."""
    idx_meop = int(np.argmax(pc_mpa))
    idx_fmax = int(np.argmax(thrust_kn))
    c1_points = [
        (float(times[idx_meop]), float(pc_mpa[idx_meop]), f"MEOP ({pc_mpa[idx_meop]:.2f} MPa)", "crimson", False),
        (float(times[idx_fmax]), float(thrust_kn[idx_fmax]), f"F_max ({thrust_kn[idx_fmax]:.2f} kN)", "navy", True),
    ]

    burnout_mask = m_prop <= 0.0
    time_events = []
    if np.any(burnout_mask):
        t_bo = float(times[int(np.argmax(burnout_mask))])
        time_events.append((t_bo, f"Burnout ({t_bo:.2f} s)", "black"))

    idx_kn_max = int(np.argmax(kns))
    t0, kn0 = float(times.item(0)), float(kns.item(0))
    c2_points = [
        (t0, kn0, f"Kn_init ({kn0:.0f})", "teal", True),
        (float(times[idx_kn_max]), float(kns[idx_kn_max]), f"Kn_max ({kns[idx_kn_max]:.0f})", "crimson", True),
    ]

    web_events = []
    if len(fixed_areas) > 1:
        f0 = float(fixed_areas.item(0))
        sliver_mask = fixed_areas > f0 * 1.05 + 10.0
        if np.any(sliver_mask):
            w_sliver = float(webs_mm[int(np.argmax(sliver_mask))])
            web_events.append((w_sliver, f"Wall Contact / Sliver ({w_sliver:.1f} mm)", "purple"))

    return time_events, c1_points, c2_points, web_events

def _ui_update_actors(step: State_Step, state: dict, burn_actor, fixed_actor) -> None:
    """Update burning and fixed mesh actors in place for the active time step."""
    for actor, mesh, is_enabled in ((burn_actor, step.burn_mesh, state["show_burning"]), (fixed_actor, step.fixed_mesh, state["show_fixed"])):
        has_mesh = is_enabled and mesh is not None and mesh.n_points > 0
        actor.SetVisibility(has_mesh)
        if has_mesh:
            actor.mapper.dataset = mesh
            actor.prop.show_edges = state["show_edges"]

@dataclass
class _DualChart:
    chart: pv.Chart2D
    vline: object
    marker_a: object
    marker_b: object

    @classmethod
    def create(
        cls,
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
    ) -> "_DualChart":
        chart = pv.Chart2D()
        chart.title, chart.x_label, chart.y_label, chart.grid = title, x_label, y1_label, True

        x0 = float(x_vals.item(0)) if len(x_vals) > 0 else 0.0
        y1_0 = float(y1_vals.item(0)) if len(y1_vals) > 0 else 0.0
        y2_0 = float(y2_vals.item(0)) if len(y2_vals) > 0 else 0.0

        x_max = float(x_vals[-1]) if len(x_vals) > 0 and x_vals[-1] > 0 else 1.0
        y1_max = max(float(np.max(y1_vals)) * 1.15, 1e-3)
        y2_max = max(float(np.max(y2_vals)) * 1.15, 1e-3)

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
        return cls(chart, vline, m1, m2)

    def update(self, x_val: float, y1_val: float, y2_val: float) -> None:
        self.vline.update([x_val, x_val], self.chart.y_range)
        self.marker_a.update([x_val], [y1_val])
        self.marker_b.update([x_val], [y2_val])

def ui_show_results(steps: list[State_Step]) -> None:
    """Display interactive 3D grain and three vertically stacked dual-axis charts in pure PyVista."""
    if not steps:
        return

    times = np.array([s.time_s for s in steps])
    pc_mpa = np.array([s.pc_mpa for s in steps])
    thrust_kn = np.array([s.thrust_kn for s in steps])
    at_cm2 = np.array([s.throat_area_mm2 / 100.0 for s in steps])
    m_prop = np.array([s.m_prop_kg for s in steps])
    webs_mm = np.array([s.web_mm for s in steps])
    areas_cm2 = np.array([s.burning_area_mm2 / 100.0 for s in steps])
    kns = np.array([s.kn for s in steps])
    fixed_areas = np.array([s.fixed_area_mm2 for s in steps])

    time_events, c1_points, c2_points, web_events = _ui_extract_markers(
        times, pc_mpa, thrust_kn, m_prop, webs_mm, kns, fixed_areas,
    )

    win_w, win_h = 1400, 900
    plotter = pv.Plotter(shape=(3, 2), groups=[(list(range(3)), 0), (0, 1), (1, 1), (2, 1)], window_size=(win_w, win_h))
    plotter.set_background("white")

    plotter.subplot(0, 1)
    c1 = _DualChart.create(
        times, pc_mpa, thrust_kn, "Chamber Pressure Pc(t) & Thrust F(t)",
        "Time [s]", "Pc [MPa]", "Thrust F [kN]", "darkorange", "royalblue", time_events, c1_points,
    )
    plotter.add_chart(c1.chart)

    plotter.subplot(1, 1)
    c2 = _DualChart.create(
        times, at_cm2, kns, "Throat Area At(t) & Klemmung Kn(t)",
        "Time [s]", "Throat Area At [cm²]", "Kn [-]", "firebrick", "slateblue", time_events, c2_points,
    )
    plotter.add_chart(c2.chart)

    plotter.subplot(2, 1)
    c3 = _DualChart.create(
        webs_mm, areas_cm2, m_prop, "Burning Area Ab(w) & Propellant Mass m_prop(w)",
        "Web Burned [mm]", "Area Ab [cm²]", "m_prop [kg]", "seagreen", "darkcyan", web_events, None,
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
        _ui_update_actors(s, state, burn_actor, fixed_actor)

        at_val = s.throat_area_mm2 / 100.0
        plotter.add_text(
            f"t = {s.time_s:.2f} s | Web = {s.web_mm:.1f} mm | Pc = {s.pc_mpa:.2f} MPa | "
            f"F = {s.thrust_kn:.2f} kN | Kn = {s.kn:.0f} | At = {at_val:.2f} cm² | m_prop = {s.m_prop_kg:.2f} kg",
            name="hud", position="upper_left", font_size=10, color="black",
        )
        c1.update(s.time_s, s.pc_mpa, s.thrust_kn)
        c2.update(s.time_s, at_val, s.kn)
        c3.update(s.web_mm, s.burning_area_mm2 / 100.0, s.m_prop_kg)
        slider.GetRepresentation().SetValue(state["idx"])
        plotter.render()

    slider = plotter.add_slider_widget(
        lambda val: render_step(int(round(val))) if int(round(val)) != state["idx"] else None, [0, len(steps) - 1],
        value=0, title="Time Step", fmt="%.0f", pointa=(0.30, 0.05), pointb=(0.70, 0.05), interaction_event="always",
    )

    for label, key, default_val, y_pos in (("Edges", "show_edges", False, win_h - 70), ("Burning", "show_burning", True, win_h - 100), ("Fixed", "show_fixed", True, win_h - 130)):
        plotter.add_checkbox_button_widget(lambda flag, k=key: (state.update({k: flag}), render_step(state["idx"])), value=default_val, position=(15, y_pos), size=22)
        plotter.add_text(label, position=(45, y_pos + 2), font_size=9, color="black")

    plotter.add_key_event("Left", lambda: render_step(state["idx"] - 1))
    plotter.add_key_event("Right", lambda: render_step(state["idx"] + 1))

    render_step(0)
    plotter.reset_camera()
    plotter.add_axes()
    plotter.show()

def main():
    sim = Parameters_Simulation()
    prop = Parameters_Propellant()
    srm = Parameters_SRM()

    reporter = _ConsoleReporter(sim, prop, srm)
    grid = State_Grid.build(Geometry_Envelope(), sim, Geometry_Grain(), Geometry_Finocyl())
    reporter.log_grid_ready(grid)

    steps = solve_burnback(grid, sim, prop, srm, on_step=reporter.on_step)
    reporter.print_summary(steps)
    ui_show_results(steps)

if __name__ == "__main__":
    main()
