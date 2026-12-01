import pytest
import numpy as np
import MLJ as mlj
from MLJ.physics.spectral_response import absorption
from MLJ.physics.constants import BOLTZMANN_CONSTANT_EV


def test_absorption_output_shape():
    """Verify the output shape is (n_E, n_T)."""
    n_states, n_E, n_T = 2, 50, 5
    photon_energies = np.linspace(1.0, 3.0, n_E)
    temperatures = np.linspace(50, 350, n_T)
    rates = np.ones((n_states, n_E, n_T))

    # Setup real MLJ objects
    gs = mlj.State(name="S0", energy=0.0)
    le = mlj.State(name="LE", energy=1.5)
    trans_LE = mlj.Transition(le, gs, lambda_outer=0.05)
    transitions = [trans_LE]

    result = absorption(photon_energies, rates, temperatures, transitions=transitions)

    assert result.shape == (n_E, n_T)


def test_absorption_piecewise_logic():
    """Below and at threshold: MLJ part. Above: sqrt law matched at threshold."""
    photon_energies = np.linspace(0.5, 5.0, 100)
    temperatures = np.array([300.0])
    rates = (1e10 * np.exp(-((photon_energies - 1.8) ** 2) / (2 * 0.1**2)))[None, :, None]

    gs = mlj.State(name="S0", energy=0.0)
    le = mlj.State(name="LE", energy=1.5)
    transitions = [mlj.Transition(le, gs, lambda_outer=0.05)]
    optical_bandgap = 1.55

    alpha = absorption(
        photon_energies,
        rates,
        temperatures,
        transitions=transitions,
        device_thickness=None,
        apply_sqrt_law=True,
    )[:, 0]

    # Reference: same rates, gap far above the grid → pure MLJ (alpha_low)
    far = mlj.State(name="FAR", energy=10.0)
    alpha_low = absorption(
        photon_energies,
        rates,
        temperatures,
        transitions=[mlj.Transition(far, gs, lambda_outer=0.05)],
    )[:, 0]

    threshold = optical_bandgap + 2 * BOLTZMANN_CONSTANT_EV * temperatures[0]
    i = np.argmax(photon_energies >= threshold)

    # 1. below threshold: identical to the MLJ part
    np.testing.assert_allclose(alpha[:i], alpha_low[:i])
    # 2. continuity: at the threshold point the sqrt branch equals the MLJ value
    np.testing.assert_allclose(alpha[i], alpha_low[i])
    # 3. above threshold: alpha / sqrt(E - Eg) is constant
    ratio = alpha[i:] / np.sqrt(photon_energies[i:] - optical_bandgap)
    np.testing.assert_allclose(ratio, ratio[0])


def test_absorption_mismatched_dimensions():
    """Test that mismatched energy and rate dimensions raise a broadcasting error."""
    photon_energies = np.linspace(1.0, 3.0, 50)
    rates = np.ones((2, 40, 5))  # Mismatch: 40 vs 50
    temperatures = np.linspace(50, 350, 5)

    gs = mlj.State(name="S0", energy=0.0)
    le = mlj.State(name="LE", energy=1.5)
    transitions = [mlj.Transition(le, gs)]

    # This will raise a ValueError when applying energy_scaling (50,1) to rates (2,40,5)
    with pytest.raises(ValueError):
        absorption(photon_energies, rates, temperatures, transitions=transitions)


def test_absorption_wrong_rates_ndim():
    """Test that rates not being 3D raises the specific ValueError."""
    photon_energies = np.linspace(1.0, 3.0, 50)
    rates = np.ones((10, 2))  # 2D instead of 3D
    temperatures = np.linspace(50, 350, 5)

    gs = mlj.State(name="S0", energy=0.0)
    le = mlj.State(name="LE", energy=1.5)
    transitions = [mlj.Transition(le, gs)]

    with pytest.raises(ValueError, match="Expected 3D rates"):
        absorption(photon_energies, rates, temperatures, transitions=transitions)
