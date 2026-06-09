from math import sqrt, log, pi
from time import perf_counter
from typing import List, Sequence, Tuple
import numpy as np
from numpy.typing import NDArray

from scipy.special import ndtri

from ..enums.chain_length_mode import ChainLengthMode
from ..enums.deformation_type import DeformationType
from ..enums.distribution_type import DistributionType
from ..models.network_parameters import NetworkParameters
from ..geometry.sphere_triangulator import SphereTriangulator
from .chain_network import ChainNetwork
from .deformation_calculator import DeformationCalculator
from .force_calculator import ForceCalculator

class StressStrainAnalyzer:
    def __init__(self, params: NetworkParameters):
        self.params = params

    def _triangulate(self, dist_type: DistributionType):
        timings = {}
        t0 = perf_counter()
        if dist_type == DistributionType.UNIFORM_GRID:
            N0 = round(1 + (sqrt(self.params.N) / sqrt(2)))
            M = SphereTriangulator.sphere_triangulation_grid(N0, N0)
        else:
            N0 = round(log(self.params.N / 8) / (2 * log(2)))
            M = SphereTriangulator.sphere_triangulation_octahedron(N0, 1)
        timings["triangulation"] = perf_counter() - t0

        t0 = perf_counter()
        omega0 = ChainNetwork.solid_angle(M)
        timings["solid_angle"] = perf_counter() - t0

        t0 = perf_counter()
        Points = ChainNetwork.spherical_triangle_centroid(M)
        timings["centroid"] = perf_counter() - t0
        return omega0, Points, timings

    def _chain_population(self, omega0: NDArray, n_dirs: int, length_mode: ChainLengthMode):
        """Chain lengths n0 and per-chain weights; Q is the number of chains
        per direction (1 in Monte Carlo mode)."""
        mu = log(self.params.n / sqrt(1 + ((self.params.std ** 2) / (self.params.n ** 2))))
        sig = sqrt(log(1 + ((self.params.std ** 2) / (self.params.n ** 2))))
        if length_mode == ChainLengthMode.QUADRATURE:
            # Q deterministic chain lengths per direction at log-normal
            # quantiles, each carrying weight omega/Q: the exact expectation
            # over the length distribution (N -> infinity limit of the sampled
            # network). Each direction's quantile grid gets a low-discrepancy
            # phase offset so the damage cutoff crosses stratum boundaries at
            # different stretches per direction; with a shared grid those
            # crossings synchronize into a visible staircase and the error
            # drops from O(1/Q) to roughly O(1/(Q*sqrt(N)))
            Q = self.params.quadrature_points
            golden = 0.6180339887498949
            u = (np.arange(n_dirs) * golden + 0.5) % 1.0
            probs = (np.arange(Q)[None, :] + u[:, None]) / Q
            n0 = np.exp(mu + sig * ndtri(probs)).ravel()
            weights = np.repeat(omega0[0], Q).reshape(1, -1) / Q
        else:
            Q = 1
            n0 = np.random.lognormal(mean=mu, sigma=sig, size=n_dirs)
            weights = omega0
        return n0, weights, Q

    @staticmethod
    def _chain_stretches(rd_sq, Points, Q: int) -> NDArray:
        """r_ij = sqrt((lam3 x_j)^2 + (lam2 y_j)^2 + (lam1 z_j)^2) for step i
        and direction j, as a single matrix product of the squared factors;
        columns repeated Q times so each per-direction chain gets its own."""
        r = rd_sq @ (Points * Points)
        np.sqrt(r, out=r)
        if Q > 1:
            r = np.repeat(r, Q, axis=1)
        return r

    def calculate_relation(self, lam_max: float, def_type: DeformationType,
                         dist_type: DistributionType,
                         length_mode: ChainLengthMode = ChainLengthMode.MONTE_CARLO) -> Tuple[NDArray, NDArray, NDArray]:
        return self.calculate_relations([lam_max], def_type, dist_type, length_mode)[0]

    def calculate_relations(self, lam_maxes: Sequence[float], def_type: DeformationType,
                          dist_type: DistributionType,
                          length_mode: ChainLengthMode = ChainLengthMode.MONTE_CARLO) -> List[Tuple[NDArray, NDArray, NDArray]]:
        t_total = perf_counter()
        print(f"\n[PERF] ── calculate_relations  lam_maxes={[f'{x:.2f}' for x in lam_maxes]}  {def_type.name}  {dist_type.name}  {length_mode.name} ──")

        np.random.seed(1)
        # all lam grids share the same start and step, so every curve is a row
        # prefix of the computation at the largest lam_max
        lam = np.arange(1, max(lam_maxes) + self.params.h, self.params.h)
        n_steps = len(lam)

        omega0, Points, t_geometry = self._triangulate(dist_type)

        t0 = perf_counter()
        rd = DeformationCalculator.deform(lam, def_type)
        t_deform = perf_counter() - t0

        t0 = perf_counter()
        n0, weights, Q = self._chain_population(omega0, Points.shape[1], length_mode)
        r = self._chain_stretches((rd * rd).T, Points, Q)
        t_r_matrix = perf_counter() - t0
        print(f"  [PERF]   r matrix (GEMM+sqrt) ....... {t_r_matrix*1e3:7.2f} ms   r shape={r.shape}")

        t0 = perf_counter()
        wd, ln = r.shape[0], r.shape[1]
        r[r > np.sqrt(n0) * self.params.tolerance] = 0
        t_damage = perf_counter() - t0
        n_broken = int(np.sum(r[wd - 1, :] == 0))
        print(f"  [PERF]   chain sampling + damage .... {t_damage*1e3:7.2f} ms   ({n_broken}/{ln} chains broken at lam_max, {length_mode.name})")

        t0 = perf_counter()
        s, f, F = ForceCalculator.force(r, weights, n0, self.params.G, self.params.h, label="force  (loading )")
        t_force_load = perf_counter() - t0

        t0 = perf_counter()
        results = []
        for lam_max in lam_maxes:
            k = len(np.arange(1, lam_max + self.params.h, self.params.h))
            fk = f[:k - 1]
            Fk = (1 / (4 * pi)) * np.sum(fk, 1)
            survivors = r[k - 1, :] != 0
            Fnewk = ForceCalculator.unloading_force(fk, survivors)
            results.append((100 * lam[:k - 1], Fk, Fnewk))
        t_curves = perf_counter() - t0

        t_elapsed = perf_counter() - t_total

        timings = {
            **t_geometry,
            "deform":         t_deform,
            "r_matrix":       t_r_matrix,
            "damage":         t_damage,
            "force_loading":  t_force_load,
            "curve_extraction": t_curves,
        }
        print(f"\n  [PERF] ── BREAKDOWN (total = {t_elapsed*1e3:.1f} ms, {len(lam_maxes)} curves) ──────────────────────\n")
        for name, t in sorted(timings.items(), key=lambda x: -x[1]):
            bar = "█" * max(1, round(t / t_elapsed * 40))
            print(f"  [PERF]   {name:<20} {t*1e3:7.2f} ms  {t/t_elapsed*100:5.1f}%  {bar}")
        print(f"  [PERF] ───────────────────────────────────────────────────────────────────\n")

        return results

    def calculate_anisotropy(self, pre_stretch: float, angles_deg: Sequence[float],
                           dist_type: DistributionType, lam_max: float = None,
                           length_mode: ChainLengthMode = ChainLengthMode.MONTE_CARLO
                           ) -> Tuple[Tuple[NDArray, NDArray], List[Tuple[float, NDArray, NDArray]]]:
        """Induced anisotropy (thesis section 5.1.3 / fig. 5.5): the network is
        preconditioned by uniaxial loading along the z-axis to pre_stretch and
        unloaded, then reloaded uniaxially along an axis at angle theta from
        the preconditioning axis. Returns the virgin loading curve and one
        reload curve per angle, as (lam0, F) pairs."""
        t_total = perf_counter()
        if lam_max is None:
            lam_max = pre_stretch
        print(f"\n[PERF] ── calculate_anisotropy  pre_stretch={pre_stretch:.2f}  angles={list(angles_deg)}  {dist_type.name}  {length_mode.name} ──")

        np.random.seed(1)
        lam = np.arange(1, max(pre_stretch, lam_max) + self.params.h, self.params.h)
        k_pre = len(np.arange(1, pre_stretch + self.params.h, self.params.h))
        k_max = len(np.arange(1, lam_max + self.params.h, self.params.h))

        omega0, Points, _ = self._triangulate(dist_type)
        n0, weights, Q = self._chain_population(omega0, Points.shape[1], length_mode)
        break_threshold = np.sqrt(n0) * self.params.tolerance
        rd_sq = (DeformationCalculator.deform(lam, DeformationType.UNIAXIAL) ** 2).T

        # preconditioning: uniaxial loading along z to pre_stretch breaks the
        # chains around the stretch axis; the same pass yields the virgin curve
        r1 = self._chain_stretches(rd_sq, Points, Q)
        r1[r1 > break_threshold] = 0
        survivors = r1[k_pre - 1, :] != 0
        _, f1, _ = ForceCalculator.force(r1, weights, n0, self.params.G, self.params.h, label="force  (virgin   )")
        F_virgin = (1 / (4 * pi)) * np.sum(f1[:k_max - 1], 1)
        lam0 = 100 * lam[:k_max - 1]
        print(f"  [PERF]   preconditioned to {pre_stretch:.2f}: {int(np.sum(~survivors))}/{survivors.size} chains broken")

        curves = []
        for theta in angles_deg:
            a = np.deg2rad(theta)
            # directions expressed in the frame of the new stretch axis
            # u = (sin a, 0, cos a): a rotation about the y-axis
            q = np.vstack((np.cos(a) * Points[0] - np.sin(a) * Points[2],
                           Points[1],
                           np.sin(a) * Points[0] + np.cos(a) * Points[2]))
            r2 = self._chain_stretches(rd_sq[:k_max], q, Q)
            r2[:, ~survivors] = 0                 # broken during preconditioning
            r2[r2 > break_threshold] = 0          # breaking during reload
            _, f2, F2 = ForceCalculator.force(r2, weights, n0, self.params.G, self.params.h, label=f"force  (reload {theta:3g}°)")
            newly_broken = int(np.sum(survivors & (r2[k_max - 1, :] == 0)))
            print(f"  [PERF]   reload theta={theta:5.1f}°: {newly_broken}/{survivors.size} additional chains broken")
            curves.append((theta, lam0, F2))

        print(f"[PERF] calculate_anisotropy total: {(perf_counter()-t_total)*1e3:.1f} ms\n")
        return (lam0, F_virgin), curves