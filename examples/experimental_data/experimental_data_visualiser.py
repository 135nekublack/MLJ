"""
Plot measured temperature-dependent PL spectra.

Data file (csv): first row  = [ignored, E_1, E_2, ...]     photon energies in eV
                 next rows  = [T, I(E_1), I(E_2), ...]     one row per temperature in K
"""

import numpy as np
import matplotlib.pyplot as plt


def plot_pl_data(path, window=(1.02, 1.52), normalise=True, cmap="coolwarm", ax=None, save=None):
    """Plot every temperature as one curve, coloured from cold (blue) to hot (red).

    window:    (E_min, E_max) in eV to keep; None = all points. The default drops the
               linearly extrapolated edges of the example file.
    normalise: True -> each spectrum scaled to its own maximum.
    save:      file name (e.g. "pl_data.png") or None.
    Returns (energies, temperatures, intensities[n_E, n_T]) as plotted."""
    d = np.loadtxt(path, delimiter=",")
    E, T, intensity = d[0, 1:], d[1:, 0], d[1:, 1:].T
    if window is not None:
        keep = (E >= window[0] - 1e-9) & (E <= window[1] + 1e-9)
        E, intensity = E[keep], intensity[keep]
    if normalise:
        intensity = intensity / intensity.max(axis=0)

    order = np.argsort(T)  # cold -> hot
    colors = plt.get_cmap(cmap)(np.linspace(0, 1, len(T)))

    own_fig = ax is None
    if own_fig:
        fig, ax = plt.subplots(figsize=(3.4, 2.8))
    for c, j in zip(colors, order):
        ax.plot(E, intensity[:, j], color=c, lw=1.2, label=f"{T[j]:g} K")

    ax.set_xlabel("Photon energy (eV)")
    ax.set_ylabel("Normalised PL" if normalise else "PL intensity (arb. u.)")
    ax.set_xlim(E.min(), E.max())
    if normalise:
        ax.set_ylim(0, 1.05)
    ax.tick_params(direction="in", top=True, right=True)
    ax.legend(fontsize=7, frameon=False, ncol=1, loc="upper left")

    if own_fig:
        fig.tight_layout()
        if save:
            fig.savefig(save, dpi=300)
            print(f"saved {save}")
    return E, T, intensity


if __name__ == "__main__":
    plot_pl_data(
        "examples/experimental_data/Y5_PL_example_data.csv",
        save="examples/experimental_data/pl_data.png",
    )
