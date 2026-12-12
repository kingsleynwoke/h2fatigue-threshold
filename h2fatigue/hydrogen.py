"""Hydrogen in steel: gas-equilibrium concentration, grain-boundary coverage, toughness factor.

Equation labels in original comments refer to the archived draft.

Units: pressure in MPa, temperature in K, energies in J/mol, concentrations in wppm
(weight parts per million of hydrogen atoms in iron).
"""
from __future__ import annotations

import numpy as np

R_GAS = 8.314462618          # J/(mol K)
M_H = 1.008e-3               # kg/mol, hydrogen atoms
RHO_FE = 7850.0              # kg/m^3
B_ABEL_NOBLE = 15.84e-6      # m^3/mol, co-volume of H2 (San Marchi et al. 2008)
X_PER_WPPM = 5.54e-5         # lattice site fraction (H per Fe atom) per wppm
CHI = 0.89                   # first-principles toughness reduction at full coverage

# Solubility of the ferrite-pearlite steel SM490B adopted by Golahmar et al. (2022).
# S0 counts H2 molecules per m^3 and sqrt(MPa); the factor 2 in lattice_concentration
# converts to H atoms. With it, 0.0404 wppm at 115 MPa (Golahmar et al.) is reproduced.
S0_SM490B = 159.0            # mol/(m^3 sqrt(MPa))
ES_SM490B = 23.54e3          # J/mol


def fugacity(pressure, temperature=293.15, h2_fraction=1.0):
    """Fugacity of H2 in MPa, Abel-Noble real gas (Eq. sieverts).

    For a blend, the Lewis rule is used: the fugacity coefficient of H2 is taken as that of
    pure H2 at the total pressure, so that f = y p exp(b p / RT).
    """
    p = np.asarray(pressure, dtype=float)
    y = np.asarray(h2_fraction, dtype=float)
    if np.any(p < 0) or np.any((y < 0) | (y > 1)):
        raise ValueError("pressure must be >= 0 and h2_fraction within [0, 1]")
    return y * p * np.exp(B_ABEL_NOBLE * p * 1e6 / (R_GAS * temperature))


def lattice_concentration(pressure, temperature=293.15, h2_fraction=1.0,
                          s0=S0_SM490B, es=ES_SM490B, real_gas=True):
    """Lattice hydrogen in equilibrium with the gas, in wppm (Sieverts' law, Eq. sieverts)."""
    f = fugacity(pressure, temperature, h2_fraction) if real_gas else \
        np.asarray(h2_fraction, dtype=float) * np.asarray(pressure, dtype=float)
    c_mol_h2 = s0 * np.exp(-es / (R_GAS * temperature)) * np.sqrt(f)      # mol H2 / m^3
    return 2.0 * c_mol_h2 * M_H / RHO_FE * 1e6


def site_fraction(concentration_wppm):
    """Lattice hydrogen content x in H atoms per Fe atom."""
    return X_PER_WPPM * np.asarray(concentration_wppm, dtype=float)


def coverage(concentration_wppm, binding_energy, temperature=293.15):
    """Grain-boundary coverage, dilute Langmuir-McLean isotherm (Eq. theta).

    binding_energy is Delta g_b^0 in J/mol, positive for trapping.
    """
    x = site_fraction(concentration_wppm)
    return x / (x + np.exp(-binding_energy / (R_GAS * temperature)))


def toughness_factor(theta, chi=CHI):
    """f_C = 1 - chi theta (Eq. theta)."""
    return 1.0 - chi * np.asarray(theta, dtype=float)


def equivalent_binding_energy(binding_energy, concentration_factor, temperature=293.15):
    """Binding energy that gives the same coverage after the concentration changes by a factor.

    The coverage depends only on C exp(Delta g / RT) (Proposition ident), so a factor a in
    concentration equals a shift of RT ln a in binding energy.
    """
    return binding_energy + R_GAS * temperature * np.log(concentration_factor)
