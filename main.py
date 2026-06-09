import numpy as np
import matplotlib.pyplot as plt
from time import perf_counter

from src.models.network_parameters import NetworkParameters
from src.enums.deformation_type import DeformationType
from src.enums.distribution_type import DistributionType
from src.mechanics.stress_strain_analyzer import StressStrainAnalyzer
from src.visualization.plot_manager import PlotManager

np.seterr(divide='ignore', invalid='ignore')

'''
testing the model by plotting the stress-strain relation for an elastomer undergoing
uniaxial cyclic loading to 200%, 250%, and 300%.
'''

# Initialize network parameters
params = NetworkParameters(
    n=10,           # average number of links per chain
    N=100_000,        # chain density per unit sphere
    G=0.135,        # shear modulus
    h=0.02,         # step size
    tolerance=0.9,   # maximum percent tolerance
    std=5           # standard deviation
)

print(f"[PERF] params: N={params.N}, n={params.n}, h={params.h}, std={params.std}")

# Create analyzer
analyzer = StressStrainAnalyzer(params)

# Test different maximum stretch ratios; one call computes all curves in a
# single pass since each lam grid is a prefix of the largest one
lam_max = np.linspace(2, 3, 3)
fig = plt.figure()

t_run_start = perf_counter()

results = analyzer.calculate_relations(
    lam_maxes=lam_max,
    def_type=DeformationType.UNIAXIAL,
    dist_type=DistributionType.UNIFORM_GRID
)
for lam0, F, Fnew in results:
    PlotManager.plot_relation(lam0, F, Fnew, fig)

total_elapsed = perf_counter() - t_run_start
print(f"\n[PERF] ══ TOTAL wall time: {total_elapsed*1e3:.1f} ms  ({total_elapsed:.2f} s) ══")
print(f"[PERF]   avg per curve: {total_elapsed/len(lam_max)*1e3:.1f} ms  ({len(lam_max)} curves, single pass)")

plt.show()
