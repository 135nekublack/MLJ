"""
Two-state example: a local exciton (LE) and a charge-transfer (CT) state.

The LE is bright (large oscillator strength, small reorganisation energy). The CT
state lies below it and is weakly emissive (small oscillator strength, larger
reorganisation energy and disorder). Excitations transfer from LE to CT with rate
k_transfer; the uphill CT -> LE rate follows from detailed balance.
"""

import matplotlib.pyplot as plt
import numpy as np

import MLJ as mlj

mlj.config.temperatures_K = np.linspace(150, 350, 9)  # K
mlj.config.photon_energies = np.linspace(0.9, 2.1, 400)  # eV
mlj.config.laser_mean_energy = 1.9  # eV, excite above the LE

# states
le = mlj.State(name="LE", energy=1.60, disorder_sigma=0.03)
ct = mlj.State(name="CT", energy=1.45, disorder_sigma=0.05)

# recombination to the ground state
trans_LE = mlj.Transition(le, oscillator_strength=1.0, lambda_inner=0.05, lambda_outer=0.03)
trans_CT = mlj.Transition(ct, oscillator_strength=0.01, lambda_inner=0.10, lambda_outer=0.10)

# transfer between the excited states (downhill LE -> CT, in s^-1)
trans_LECT = mlj.Transition(le, ct, k_transfer=1e11)

system = mlj.StateSystem([trans_LE, trans_CT, trans_LECT])

# system.rates holds one Rates object per excited state, sorted by energy
for state, rates in zip(system.sorted_states, system.rates):
    print(
        f"{state.name}: k_rad = {rates.rate_radiative_total[-1]:.2e} s^-1, "
        f"k_nr = {rates.rate_non_radiative_total[-1]:.2e} s^-1 "
        f"(at {system.temperatures[-1]:g} K)"
    )

mlj.plot_PL(system, normalise="each")
plt.title("PL of the LE/CT system")
mlj.show()
