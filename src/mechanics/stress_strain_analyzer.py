from math import sqrt, log, pi
from time import perf_counter
from typing import List, Sequence, Tuple
import numpy as np
from numpy.typing import NDArray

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

    def calculate_relation(self, lam_max: float, def_type: DeformationType,
                         dist_type: DistributionType) -> Tuple[NDArray, NDArray, NDArray]:
        return self.calculate_relations([lam_max], def_type, dist_type)[0]

    def calculate_relations(self, lam_maxes: Sequence[float], def_type: DeformationType,
                          dist_type: DistributionType) -> List[Tuple[NDArray, NDArray, NDArray]]:
        t_total = perf_counter()
        print(f"\n[PERF] ── calculate_relations  lam_maxes={[f'{x:.2f}' for x in lam_maxes]}  {def_type.name}  {dist_type.name} ──")

        np.random.seed(1)
        # all lam grids share the same start and step, so every curve is a row
        # prefix of the computation at the largest lam_max
        lam = np.arange(1, max(lam_maxes) + self.params.h, self.params.h)
        n_steps = len(lam)

        t0 = perf_counter()
        if dist_type == DistributionType.UNIFORM_GRID:
            N0 = round(1 + (sqrt(self.params.N) / sqrt(2)))
            M = SphereTriangulator.sphere_triangulation_grid(N0, N0)
        else:
            N0 = round(log(self.params.N / 8) / (2 * log(2)))
            M = SphereTriangulator.sphere_triangulation_octahedron(N0, 1)
        t_triangulation = perf_counter() - t0

        t0 = perf_counter()
        omega0 = ChainNetwork.solid_angle(M)
        t_solid_angle = perf_counter() - t0

        t0 = perf_counter()
        Points = ChainNetwork.spherical_triangle_centroid(M)
        t_centroid = perf_counter() - t0

        t0 = perf_counter()
        rd = DeformationCalculator.deform(lam, def_type)
        t_deform = perf_counter() - t0

        t0 = perf_counter()
        # r_ij = sqrt((lam3 x_j)^2 + (lam2 y_j)^2 + (lam1 z_j)^2) for step i and
        # chain j, computed as a single matrix product of the squared factors
        r = (rd * rd).T @ (Points * Points)
        np.sqrt(r, out=r)
        t_r_matrix = perf_counter() - t0
        n_chains = r.shape[1]
        print(f"  [PERF]   r matrix (GEMM+sqrt) ....... {t_r_matrix*1e3:7.2f} ms   r shape=({n_steps}, {n_chains})")

        t0 = perf_counter()
        wd, ln = r.shape[0], r.shape[1]
        mu = log(self.params.n / sqrt(1 + ((self.params.std ** 2) / (self.params.n ** 2))))
        sig = sqrt(log(1 + ((self.params.std ** 2) / (self.params.n ** 2))))
        n0 = np.random.lognormal(mean=mu, sigma=sig, size=ln)
        r[r > np.sqrt(n0) * self.params.tolerance] = 0
        t_damage = perf_counter() - t0
        n_broken = int(np.sum(r[wd - 1, :] == 0))
        print(f"  [PERF]   chain sampling + damage .... {t_damage*1e3:7.2f} ms   ({n_broken}/{n_chains} chains broken at lam_max)")

        t0 = perf_counter()
        s, f, F = ForceCalculator.force(r, omega0, n0, self.params.G, self.params.h, label="force  (loading )")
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
            "triangulation":  t_triangulation,
            "solid_angle":    t_solid_angle,
            "centroid":       t_centroid,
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