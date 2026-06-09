from enum import Enum

class ChainLengthMode(Enum):
    # chain lengths drawn randomly from the log-normal: a finite network of N
    # discrete chains (one realization, depends on the random seed)
    MONTE_CARLO = 1
    # deterministic representative lengths at the quantile midpoints of the
    # log-normal: the seed-free N -> infinity limit of the sampled network
    QUADRATURE = 2
