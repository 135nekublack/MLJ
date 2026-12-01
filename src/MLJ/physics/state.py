# src/MLJ/state.py
#####################################################################################
# MLJ Package
#
# Classes containing core parameters of quantum states.
# Author: Jolanda S Müller, Tim Rein, Imperial College London
# Copyright (c) 2025, Imperial College London, BSD 3-Clause License
# Date: November 2025
#####################################################################################

from MLJ.physics.basics import gaussian, gaussian_norm
from typing import Callable
from functools import cached_property
import numpy as np
from MLJ.helpers.caching import ReactiveModule

# A disorder distribution is called as f(state=..., x=...): it gets the State
# (for state.energy, state.disorder_sigma, ...) and the energy grid x in eV,
# and returns one weight per point of x.
DistributionFunction = Callable[["State", np.ndarray], np.ndarray]


class State(ReactiveModule):
    """
    Quantum state with vibronic structure and energetic disorder.

    Parameters
    ----------
    index : int, optional
        Integer identifier for the state.
    name : str, optional
        Human-readable label for the state.
    energy : float, optional
        Electronic energy of the state in eV.
    number_of_vibronic_modes : int, optional
        Number of vibronic levels included in the model.
    vib_spacing : float, optional
        Spacing between adjacent vibronic levels (eV).
    disorder_sigma : float, optional
        Standard deviation of the energetic disorder distribution (eV).
        If set to 0, disorder is disabled and a discrete delta single energy is assumed.
    disorder_number_of_states : int, optional
        Number of discrete disorder samples used for numerical integration.
        If set to 1, disorder is treated as absent.
    disorder_integration_cut_off : float, optional
        Symmetric cut-off in units of `sigma` for evaluating the disorder distribution.
        The integration bounds become: mean ± cut_off * sigma.
    disorder_distribution : DistributionFunction or None, optional
        Function ``f(state, x)`` that returns one weight per energy in ``x`` (eV).
        It is called with keyword arguments, so the parameters must be named
        ``state`` and ``x``. Use ``state.energy`` and ``state.disorder_sigma``
        inside it for the centre and width of the distribution.
        If ``None`` and disorder is active, a Gaussian is used by default.
        When disorder is disabled (sigma == 0 or number_of_states == 1),
        this parameter is ignored and a discrete delta single energy is assumed.
    """

    def __init__(
        self,
        index: int = None,
        name: str = None,
        energy: float = 0.0,
        number_of_vibronic_modes: int = 15,
        vib_spacing: float = 0.1500,
        disorder_sigma: float = 0.0,
        disorder_number_of_states: int = 21,
        disorder_integration_cut_off: float = 2.5,
        disorder_max_cut_off: float = 0.5,
        disorder_scaling_cut_off: bool = True,
        disorder_distribution: "DistributionFunction | None" = None,
    ) -> None:
        self.index: int = index
        self.energy: float = energy
        self.density_of_states: float = 1e5
        self.number_of_vibronic_modes: int = number_of_vibronic_modes
        self.vib_spacing: float = vib_spacing
        self.name = name or f"State_{energy}eV"

        if disorder_number_of_states == 1 or disorder_sigma == 0:
            self.disorder_number_of_states = 1
            self.disorder_sigma = 0
            self.disorder_distribution = single_value
        else:
            self.disorder_sigma = disorder_sigma
            self.disorder_number_of_states = disorder_number_of_states
            self.disorder_distribution = (
                gaussian_distribution if disorder_distribution is None else disorder_distribution
            )

        self.disorder_integration_cut_off = disorder_integration_cut_off
        self.disorder_max_cut_off = disorder_max_cut_off
        self.disorder_scaling_cut_off = disorder_scaling_cut_off

        self.start_caching()

    # Derived quantities are cached properties, so they are recalculated automatically
    # when e.g. `state.energy` or `state.disorder_sigma` is changed after creation.
    @cached_property
    def cut_off(self) -> float:
        """Half-width (eV) of the energy grid used to integrate over the disorder."""
        if self.disorder_sigma == 0:
            return 0.0
        if self.disorder_scaling_cut_off:
            cut_off = self.disorder_integration_cut_off * self.disorder_sigma
            return min(self.disorder_max_cut_off, cut_off)
        return self.disorder_integration_cut_off

    @cached_property
    def energy_grid(self) -> np.ndarray:
        return np.linspace(
            self.energy - self.cut_off,
            self.energy + self.cut_off,
            self.disorder_number_of_states,
        )

    @cached_property
    def disorder_weights(self) -> np.ndarray:
        return self.disorder_distribution(state=self, x=self.energy_grid)

    def __repr__(self) -> str:
        return f"State(Name='{self.name}', Energy={self.energy:.4f} eV)"


def single_value(state: State, x: np.ndarray) -> np.ndarray:
    """No disorder: weight 1 for every point (used when disorder_sigma is 0)."""
    return np.ones_like(x, dtype=float)


def gaussian_distribution(state: State, x: np.ndarray) -> np.ndarray:
    """
    Default energetic disorder distribution: Gaussian around `state.energy`
    with width `state.disorder_sigma`.
    """
    return gaussian_norm(x, state.energy, state.disorder_sigma)


def gaussian_distribution_nonnorm(state: State, x: np.ndarray) -> np.ndarray:
    """
    Non-normalised Gaussian around `state.energy` with width `state.disorder_sigma`
    (peak height 1 instead of area 1).
    """
    return gaussian(x, state.energy, state.disorder_sigma)
