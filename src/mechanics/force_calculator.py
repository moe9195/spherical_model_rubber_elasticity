from math import pi
from time import perf_counter
from typing import Tuple
import numpy as np
from numpy.typing import NDArray
from .chain_network import ChainNetwork

class ForceCalculator:
    @staticmethod
    def force(r: NDArray, omega: NDArray, n0: NDArray, G: float, h: float, label: str = "force") -> Tuple[NDArray, NDArray, NDArray]:
        indent = "  [PERF]       "
        print(f"  [PERF]     {label}  r={r.shape}")

        t0 = perf_counter()
        b = ChainNetwork.inverse_langevin(r / np.sqrt(n0))
        print(f"{indent}inverse_langevin ........... {(perf_counter()-t0)*1e3:7.2f} ms")

        t0 = perf_counter()
        s = (r > 0) * omega * (G * np.sqrt(n0) * ((r * b) + np.log(b / np.sinh(b)))) + (r <= 0) * 0
        print(f"{indent}entropy s .................. {(perf_counter()-t0)*1e3:7.2f} ms")

        t0 = perf_counter()
        f = np.diff(s, axis=0) / h
        f[np.isnan(f)] = 0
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