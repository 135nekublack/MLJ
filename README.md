# MLJ
Marcus-Levich-Jortner formalism to calculate rate constants in organic semiconductors.
A Python implementation of the semi-classical MLJ theory for modeling charge and energy transfer in molecular systems.

---

## Contents

- [Features](#features)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [Key Physical Assumptions](#key-physical-assumptions)
- [Theoretical Background](#theoretical-background)
- [License](#license)

---

## Features

- Compute **radiative** and **non-radiative recombination** rates as well as resulting **absorption** and **emission** spectra within a single MLJ framework.
- Franck–Condon Weighted Density (FCWD) with a single effective high-frequency mode and a classical low-frequency bath.
- Support for **static energetic disorder** via a configurable distribution over electronic states.
- Supports **temperature-dependent** calculations.
- Clean object-oriented set-up (`State`, `Transition`, `StateSystem`) which allows for standalone use with built-in plotting helpers (`plot_Absorbance`, `plot_PL`).
- Can be used in further downstream tasks like fitting experimental data or transport modelling.


---

## Installation
The package can be installed via

```bash
pip install MLJ
```
and then be used as shown in the example below.

For running it in development mode it is recommended to install in editable mode (`-e`)
```bash
git clone https://github.com/Jenny-Nelson-Group/MLJ.git
cd MLJ
pip install -e .
```

To include the development dependencies (tests, linting, pre-commit hooks):

```bash
pip install -e ".[dev]"
```

---

## Quick Start

Ready-to-run examples can be found in the [`examples`](examples/) folder. The example below, available as
[`examples/example_minimal.py`](examples/example_minimal.py), simulates the transition from the
ground state to a local exciton state (LE).
```python
import MLJ as mlj

excited_state = mlj.State(name="S1", energy=1.6)
transition = mlj.Transition(excited_state)
one_state_system = mlj.StateSystem(transition)

# plot PL
mlj.plot_PL(one_state_system)
mlj.show()
```
---

## Key Physical Assumptions
The implementation of the Marcus-Levich-Jortner (MLJ) formalism in this library is based on the following physical framework:

* **Non-Adiabatic Perturbative Regime**: Electronic coupling ($J$) is assumed to be weak compared to the reorganisation energy ($J \ll \lambda$).
* **Harmonic Approximation**: Potential energy surfaces of initial and final states are treated as parabolas with identical curvatures (displaced harmonic oscillators).
* **Condon Approximation**: The electronic transition dipole moment (or coupling matrix element) is assumed to be independent of nuclear geometry.
* **Effective High-Frequency Mode**: All "inner-sphere" vibrations (e.g., carbon-carbon stretching) are summarized into a single effective mode ($\Omega$) with a combined Huang-Rhys factor ($S$).
* **Classical Low-Frequency Bath**: Intermolecular and solvent modes are treated classically as a single reorganization energy term ($\lambda_l$).
* **Detailed Balance**: The resulting rate equations maintain thermodynamic consistency and obey detailed balance.

---

## Theoretical Background

To model the physics of organic semiconductors, we need the rates at which a system transitions
between different electronic states.

### 1. General transition rate

Within perturbation theory, the rate of a transition from an initial state $\vert i \rangle$ to a
final state $\vert f \rangle$ is given by Fermi's Golden Rule:

$$
k_{i \to f} = \frac{2\pi}{\hbar}\,
\bigl\lvert \langle f \vert \hat{H}^{\prime} \vert i \rangle \bigr\rvert^{2}\,
\rho(E_f)
$$

- $k_{i \to f}$ — transition rate (probability per unit time)
- $\langle f \vert \hat{H}^{\prime} \vert i \rangle$ — matrix element of the perturbation $\hat{H}^{\prime}$
- $\rho(E_f)$ — density of final states at the energy of the transition

### 2. Born–Oppenheimer and Condon approximations

Within the Born–Oppenheimer approximation, each state is a product of an electronic and a
vibrational wavefunction. If, in addition, the electronic coupling is assumed to be independent of
the nuclear coordinates (Condon approximation), the rate factorises into an electronic coupling and
the Franck–Condon weighted density of states (FCWD). Including a distribution of electronic state
energies $g(E)$ (static disorder):

$$
k_{i \to f} = \frac{2\pi}{\hbar}\,\frac{1}{Z_\mathrm{norm}}
\int_{E_\mathrm{lower}}^{E_\mathrm{upper}}
\bigl\lvert \langle \psi_{\mathrm{el},f} \vert \hat{H}^{\prime} \vert \psi_{\mathrm{el},i} \rangle \bigr\rvert^{2}\,
\mathrm{FCWD}(E)\, g(E)\, \mathrm{d}E
$$

The FCWD describes the nuclear (vibrational) part:

$$
\mathrm{FCWD}(E) = \sum_{m,n} P_m^{(i)}\,
\bigl\lvert \langle \psi_{\mathrm{vib},n}^{(f)} \vert \psi_{\mathrm{vib},m}^{(i)} \rangle \bigr\rvert^{2}\,
\delta\bigl(E - \Delta E_{mn}\bigr)
$$

- $\langle \psi_{\mathrm{el},f} \vert \hat{H}^{\prime} \vert \psi_{\mathrm{el},i} \rangle$ — electronic coupling
- $g(E)$ — distribution of electronic state energies, normalised by $Z_\mathrm{norm}$
- $E_\mathrm{lower}$, $E_\mathrm{upper}$ — integration limits of the disorder distribution
- $P_m^{(i)}$ — Boltzmann population of the initial vibrational state $m$
- $\bigl\lvert \langle \psi_{\mathrm{vib},n}^{(f)} \vert \psi_{\mathrm{vib},m}^{(i)} \rangle \bigr\rvert^{2}$ — Franck–Condon factor (squared vibrational overlap)
- $\Delta E_{mn}$ — energy of the vibronic transition $m \to n$

### 3. Marcus-Levich-Jortner (MLJ) Expression
Under the assumption of a single high-frequency quantized mode ($\Omega$) and a classical low-frequency bath ($\lambda_l$), we utilize the following analytical expression for the FCWD:

$$
\begin{aligned}
\mathrm{FCWD}(E) = \frac{1}{\sqrt{4\pi\lambda_l k_B T}}
\sum_{w=0}^{\infty} \sum_{t=0}^{\infty}\;
& \frac{e^{-S}\, S^{\,w-t}\, t!}{w!} \bigl[ L_t^{\,w-t}(S) \bigr]^{2} \\
& \times \exp\!\left[ -\frac{\bigl(E + \lambda_l + (w-t)\hbar\Omega\bigr)^{2}}{4\lambda_l k_B T} \right]
\exp\!\left( -\frac{t\,\hbar\Omega}{k_B T} \right)
\end{aligned}
$$

**Parameters**

- $\lambda_l$, $\lambda_v$ — low-frequency (outer) and high-frequency (inner) reorganisation energies
- $S = \lambda_v / \hbar\Omega$ — Huang–Rhys factor (electron–vibration coupling strength)
- $\hbar\Omega$ — energy of the effective high-frequency mode
- $L_t^{\,w-t}(S)$ — associated Laguerre polynomials, arising from the vibrational overlaps
- $w$, $t$ — vibrational quantum numbers of the final and initial state
- The first exponential is the Marcus-type broadening of each vibronic transition; the second is the thermal population of the initial vibrational level $t$

The general expressions provided above can be tailored to specific physical processes by modifying, for example, the interaction Hamiltonian or the thermal population of the energetic states. These adaptations allow for the precise determination of absorption, radiative emission, and non-radiative decay rates.

For a comprehensive derivation and application of these modified frameworks to organic semiconductors, refer to the following literature:
* **[J. Yan et al. (2021)](https://www.nature.com/articles/s41467-021-23975-3)**: *Nature Communications*
* **[M. Azzouzi et al. (2018)](https://link.aps.org/pdf/10.1103/PhysRevX.8.031055)**: *Physical Review X*

---
## License
This project is licensed under the BSD 3-Clause License - see the [LICENSE](LICENSE) file for details.
