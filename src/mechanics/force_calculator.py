from math import pi
from time import perf_counter
from typing import Tuple
import numpy as np
from numpy.typing import NDArray

class ForceCalculator:
    @staticmethod
    def force(r: NDArray, omega: NDArray, n0: NDArray, G: float, h: float, label: str = "force") -> Tuple[NDArray, NDArray, NDArray]:
        indent = "  [PERF]       "
        print(f"  [PERF]     {label}  r={r.shape}")

        t0 = perf_counter()
        sqrtn = np.sqrt(n0)
        x = r / sqrtn
        valid = (x > 0) & (x < 0.99)
        # Pade approximant of the inverse Langevin (thesis eq. 4.9), computed
        # in place; x is consumed and becomes b
        x2 = np.square(x)
        b = x
        b *= 3.0 - x2
        np.subtract(1.0, x2, out=x2)
        b /= x2
        print(f"{indent}inverse_langevin ........... {(perf_counter()-t0)*1e3:7.2f} ms")

        t0 = perf_counter()
        # s = omega * G * sqrt(n0) * (r*b + log(b/sinh(b))), zeroed where broken
        with np.errstate(divide='ignore', invalid='ignore'):
            t = np.sinh(b)
            np.divide(b, t, out=t)
            np.log(t, out=t)
            b *= r
            t += b
            t *= omega
            t *= G * sqrtn
        s = np.where(valid, t, 0.0)
        print(f"{indent}entropy s .................. {(perf_counter()-t0)*1e3:7.2f} ms")

        t0 = perf_counter()
        f = np.diff(s, axis=0)
        f /= h
        # a force entry is zero when either finite-difference endpoint is a
        # broken chain (the original NaN-propagation semantics)
        np.multiply(f, valid[1:] & valid[:-1], out=f)
        print(f"{indent}finite diff f .............. {(perf_counter()-t0)*1e3:7.2f} ms")

        t0 = perf_counter()
        F = (1 / (4 * pi)) * np.sum(f, 1)
        print(f"{indent}sum F ...................... {(perf_counter()-t0)*1e3:7.2f} ms")

        return s, f, F

    @staticmethod
    def unloading_force(f: NDArray, survivors: NDArray) -> NDArray:
        # per-chain force columns are independent, so the unloading curve is the
        # loading f summed over surviving chains only (broken columns drop out)
        t0 = perf_counter()
        Fnew = (1 / (4 * pi)) * (f @ survivors.astype(f.dtype))
        print(f"  [PERF]     unloading_force  reused f, {int(survivors.sum())}/{survivors.size} chains  {(perf_counter()-t0)*1e3:7.2f} ms")
        return Fnew