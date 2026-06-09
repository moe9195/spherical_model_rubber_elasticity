from math import pi
from time import perf_counter
import numpy as np
from numpy.typing import NDArray
from ..geometry.geometry_utils import GeometryUtils

class SphereTriangulator:
    @staticmethod
    def sphere_triangulation_grid(n: int, m: int) -> NDArray:
        t0 = perf_counter()
        theta = np.linspace(0, 2 * pi, num=n)
        phi = np.linspace(0, pi, num=m)
        cos_t, sin_t = np.cos(theta), np.sin(theta)
        cos_p, sin_p = np.cos(phi), np.sin(phi)

        # triangle ordering: longitude index i ascending (outer), polar index j
        # descending (inner), upper triangle at even slots, lower at odd
        j = np.arange(m - 1, 0, -1)
        shape = (n - 1, m - 1)

        x1u = (cos_t[:-1, None] * sin_p[None, j]).ravel()
        y1u = (sin_t[:-1, None] * sin_p[None, j]).ravel()
        z1u = np.broadcast_to(cos_p[None, j], shape).ravel()
        x2u = (cos_t[1:, None] * sin_p[None, j]).ravel()
        y2u = (sin_t[1:, None] * sin_p[None, j]).ravel()
        x3u = (cos_t[:-1, None] * sin_p[None, j - 1]).ravel()
        y3u = (sin_t[:-1, None] * sin_p[None, j - 1]).ravel()
        z3u = np.broadcast_to(cos_p[None, j - 1], shape).ravel()
        x3l = (cos_t[1:, None] * sin_p[None, j - 1]).ravel()
        y3l = (sin_t[1:, None] * sin_p[None, j - 1]).ravel()

        n_triangles = (n - 1) * (m - 1) * 2
        M = np.empty((3, 3, n_triangles))
        # upper triangles: vertices (1u, 2u, 3u)
        M[0, 0, 0::2], M[0, 1, 0::2], M[0, 2, 0::2] = x1u, x2u, x3u
        M[1, 0, 0::2], M[1, 1, 0::2], M[1, 2, 0::2] = y1u, y2u, y3u
        M[2, 0, 0::2], M[2, 1, 0::2], M[2, 2, 0::2] = z1u, z1u, z3u
        # lower triangles: vertices (2u, 3u, 3l)
        M[0, 0, 1::2], M[0, 1, 1::2], M[0, 2, 1::2] = x2u, x3u, x3l
        M[1, 0, 1::2], M[1, 1, 1::2], M[1, 2, 1::2] = y2u, y3u, y3l
        M[2, 0, 1::2], M[2, 1, 1::2], M[2, 2, 1::2] = z1u, z3u, z3u
        print(f"  [PERF]   triangulation_grid ......... {(perf_counter()-t0)*1e3:7.2f} ms   (N0={n}, {n_triangles} triangles, vectorized)")
        return M

    @staticmethod
    def sphere_triangulation_octahedron(iterations: int, radius: float) -> NDArray:
        t0 = perf_counter()
        A = np.array([1, 0, 0])
        B = np.array([0, 1, 0])
        C = np.array([0, 0, 1])
        triangles = np.vstack((A, B, C, A, B, -C, -A, B, C, -A, B, -C, -A, -B, C, -A, -B, -C, A, -B, C, A, -B, -C))
        selector = np.arange(1, triangles.shape[0] - 1, 3)
        Ap = triangles[selector - 1]
        Bp = triangles[selector]
        Cp = triangles[selector + 1]

        for _ in range(1, iterations + 1):
            AB_2 = GeometryUtils.arsunit((Ap + Bp) / 2, radius)
            AC_2 = GeometryUtils.arsunit((Ap + Cp) / 2, radius)
            CB_2 = GeometryUtils.arsunit((Cp + Bp) / 2, radius)
            Ap = np.vstack((Ap, AB_2, AC_2, AC_2))
            Bp = np.vstack((AB_2, Bp, AB_2, CB_2))
            Cp = np.vstack((AC_2, CB_2, CB_2, Cp))

        M = np.array([Ap, Bp, Cp])
        result = np.transpose(M, (2, 0, 1))
        n_triangles = result.shape[0]
        print(f"  [PERF]   triangulation_octahedron ... {(perf_counter()-t0)*1e3:7.2f} ms   ({iterations} subdivisions, {n_triangles} triangles, vectorized)")
        return result