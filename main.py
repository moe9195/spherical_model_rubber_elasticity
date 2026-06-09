from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np

from src.enums.chain_length_mode import ChainLengthMode
from src.enums.deformation_type import DeformationType
from src.enums.distribution_type import DistributionType
from src.mechanics.stress_strain_analyzer import StressStrainAnalyzer
from src.models.network_parameters import NetworkParameters
from src.visualization.plot_manager import PlotManager

np.seterr(divide="ignore", invalid="ignore")

MODE = ChainLengthMode.QUADRATURE

"""
testing the model by plotting the stress-strain relation for an elastomer undergoing
uniaxial cyclic loading to 200%, 250%, and 300%.
"""

# Initialize network parameters
params = NetworkParameters(
    n=10,  # average number of links per chain
    N=1000
    if MODE == ChainLengthMode.QUADRATURE
    else 1_000_000,  # chain density per unit sphere
    G=0.135,  # shear modulus
    h=0.02,  # step size
    tolerance=0.9,  # maximum percent tolerance
    std=5,  # standard deviation
)

print(f"[PERF] params: N={params.N}, n={params.n}, h={params.h}, std={params.std}")

# Create analyzer
analyzer = StressStrainAnalyzer(params)

# Test different maximum stretch ratios; one call computes all curves in a
# single pass since each lam grid is a prefix of the largest one
lam_max = np.linspace(2, 3, 3)
fig = plt.figure()

t_run_start = perf_counter()

# finite sampled network (one random realization, seed-dependent)
if MODE == ChainLengthMode.MONTE_CARLO:
    results = analyzer.calculate_relations(
        lam_maxes=lam_max,
        def_type=DeformationType.UNIAXIAL,
        dist_type=DistributionType.UNIFORM_GRID,
    )
# exact expectation over chain lengths on the same mesh (smooth, seed-free)
if MODE == ChainLengthMode.QUADRATURE:
    results = analyzer.calculate_relations(
        lam_maxes=lam_max,
        def_type=DeformationType.UNIAXIAL,
        dist_type=DistributionType.UNIFORM_GRID,
        length_mode=ChainLengthMode.QUADRATURE,
    )

for i, (lam0, F, Fnew) in enumerate(results):
    PlotManager.plot_relation(
        lam0,
        F,
        Fnew,
        fig,
        style="k",
        label=f"{MODE.name} (N={params.N:,})" if i == 0 else None,
    )

plt.legend()

total_elapsed = perf_counter() - t_run_start
print(
    f"\n[PERF] ══ TOTAL wall time: {total_elapsed * 1e3:.1f} ms  ({total_elapsed:.2f} s) ══"
)
print(
    f"[PERF]   avg per curve: {total_elapsed / (2 * len(lam_max)) * 1e3:.1f} ms  ({2 * len(lam_max)} curves, 2 passes)"
)

# Induced anisotropy (thesis fig. 5.5): precondition by loading to lam = 2.5
# along the z-axis and unloading, then reload along an angle theta from the
# preconditioning axis. The octahedron mesh is used because the lat-long grid
# concentrates resolution at the poles and is only suited to z-axis loading.
fig2 = plt.figure()
virgin, angle_curves = analyzer.calculate_anisotropy(
    pre_stretch=2.5,
    angles_deg=[0, 15, 30, 45, 90],
    dist_type=DistributionType.OCTAHEDRON,
    length_mode=MODE,
)
PlotManager.plot_anisotropy(virgin, angle_curves, fig2)

plt.show()
