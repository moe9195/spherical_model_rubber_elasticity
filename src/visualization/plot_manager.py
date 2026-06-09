import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import NDArray

class PlotManager:
    @staticmethod
    def plot_relation(lam0: NDArray, F: NDArray, Fnew: NDArray, fig: plt.Figure,
                      style: str = 'k', label: str = None) -> None:
        ymax = np.max(F) + 0.01
        if plt.gca().has_data():
            ymax = max(ymax, plt.gca().get_ylim()[1])
        plt.ylim([0, ymax])
        plt.margins(0, 0)
        plt.plot(lam0, F, style, label=label)
        plt.plot(lam0, Fnew, style)
        plt.grid(True)
        plt.xlabel('Stretch ratio (%)')
        plt.ylabel('Tensile force (N)')
        plt.title('Stress Strain Relation')

    @staticmethod
    def plot_anisotropy(virgin, angle_curves, fig: plt.Figure) -> None:
        plt.figure(fig.number)
        lam0, F_virgin = virgin
        plt.plot(lam0, F_virgin, 'k', linewidth=2, label='virgin loading')
        for theta, l0, F in angle_curves:
            plt.plot(l0, F, '--', label=f'reload θ = {theta:g}°')
        plt.margins(0, 0)
        plt.ylim(bottom=0)
        plt.grid(True)
        plt.xlabel('Stretch ratio (%)')
        plt.ylabel('Tensile force (N)')
        plt.title('Induced Anisotropy (reload after preconditioning)')
        plt.legend()