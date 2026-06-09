from time import perf_counter
import numpy as np
from numpy.typing import NDArray
from ..geometry.geometry_utils import GeometryUtils

class ChainNetwork:
    @staticmethod
    def inverse_langevin(x: NDArray) -> NDArray:
        return (x < 0.99) * x * (3 - x ** 2) / (1 - x ** 2)

    @staticmethod
    def solid_angle(M: NDArray) -> NDArray:
        n_triangles = M.shape[2]
        t0 = perf_counter()
        R1, R2, R3 = M[:, 0, :], M[:, 1, :], M[:, 2, :]
        N = GeometryUtils.arsnorm(M)
        n1, n2, n3 = N[0], N[1], N[2]
        D = np.abs(GeometryUtils.det3(M))
        d12 = np.einsum('ct,ct->t', R1, R2)
        d13 = np.einsum('ct,ct->t', R1, R3)
        d23 = np.einsum('ct,ct->t', R2, R3)
        A = D / ((n1 * n2 * n3) + (d12 * n3) + (d13 * n2) + (d23 * n1))
        omega = (2 * np.arctan(A)).reshape(1, n_triangles)
        elapsed = (perf_counter() - t0) * 1e3
        print(f"  [PERF]   solid_angle ................. {elapsed:7.2f} ms   ({n_triangles} triangles, vectorized, {elapsed/n_triangles*1e3:.2f} µs/triangle)")
        return omega

    @staticmethod
    def spherical_triangle_centroid(M: NDArray) -> NDArray:
        n_triangles = M.shape[2]
        t0 = perf_counter()
        C = M.sum(axis=1) / 3
        C = C / GeometryUtils.arsnorm(C)
        elapsed = (perf_counter() - t0) * 1e3
        print(f"  [PERF]   centroid .................... {elapsed:7.2f} ms   ({n_triangles} triangles, vectorized, {elapsed/n_triangles*1e3:.2f} µs/triangle)")
        return C