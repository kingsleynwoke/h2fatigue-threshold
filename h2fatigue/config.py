"""Run settings: one case per run, stored as parameters.json in the run folder.

A case has fixed sections shared by both models and a `model_options` section for settings
that only one model uses. Every value has a documented default, so a case file needs to
state only what differs from the defaults. `check` lists every problem before a run starts.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

MODELS = ("boundary_layer", "gradient_flow")   # TEMPLATES below must have one entry per model


class ConfigError(ValueError):
    """Raised when a case file is invalid; the message lists every problem found."""


@dataclass
class Material:
    """Elastic, plastic and fracture properties.

    boundary_layer uses physical units (MPa, mm, N/mm); gradient_flow is non-dimensional.
    """
    youngs_modulus: float = 210.0e3
    poisson_ratio: float = 0.3
    yield_stress: float = 448.0
    hardening_modulus: float = 2000.0
    fracture_energy: float = 0.285
    length_scale: float = 0.005
    residual_stiffness: float = 1e-7


@dataclass
class Hydrogen:
    """Hydrogen environment and couplings. enabled = False gives the reference case in air."""
    enabled: bool = False
    pressure: float = 10.0              # MPa
    h2_fraction: float = 1.0
    temperature: float = 293.15         # K
    binding_energy: float = 30.0e3      # J/mol
    chi: float = 0.89
    concentration: float | None = None  # wppm; None = from Sieverts' law at the gas pressure
    diffusivity: float = 0.0127         # mm^2/s (boundary_layer) or non-dimensional
    partial_molar_volume: float = 2000.0  # mm^3/mol


@dataclass
class Fatigue:
    zeta: int = 0                        # 0: threshold of air; 1: consistent threshold
    threshold: float | None = None       # None = G_c / (12 ell)


@dataclass
class Loading:
    kind: str = "K"                      # "K": stress intensity (MPa sqrt(m)); "U": grip displacement
    maximum: float = 6.0
    ratio: float = 0.1
    period: float | None = None          # s; None = set by the model (e.g. from fbar)
    cycles: float = 1e7
    ramp_first: bool = True
    hold: bool = False


@dataclass
class Stepping:
    steps_per_cycle_min: int = 20
    grow: float = 1.2
    shrink: float = 0.8
    few_iterations: int = 3
    many_iterations: int = 5


@dataclass
class Mesh:
    h_over_ell: float = 0.5              # element size in the crack band divided by ell
    band: float = 0.12                   # half-width or radius of the refined band (model units)


@dataclass
class Output:
    folder: str = "runs"                 # not used: the command line sets the folder (--out)
    state_every_cycles: float = 0.0      # 0 = only at the end (gradient_flow; boundary_layer writes the end state)
    checkpoint_every_steps: int = 200
    record_every_steps: int = 1          # not used: every step is recorded


@dataclass
class Case:
    name: str = "case"
    model: str = "boundary_layer"
    material: Material = field(default_factory=Material)
    hydrogen: Hydrogen = field(default_factory=Hydrogen)
    fatigue: Fatigue = field(default_factory=Fatigue)
    loading: Loading = field(default_factory=Loading)
    stepping: Stepping = field(default_factory=Stepping)
    mesh: Mesh = field(default_factory=Mesh)
    output: Output = field(default_factory=Output)
    model_options: dict = field(default_factory=dict)

    # ------------------------------------------------------------------ checks
    def problems(self):
        """All problems found in the case, as plain sentences. Empty if the case is valid."""
        p = []
        if self.model not in MODELS:
            p.append(f"model must be one of {MODELS}, not '{self.model}'")
        m = self.material
        for name in ("youngs_modulus", "fracture_energy", "length_scale"):
            if getattr(m, name) <= 0:
                p.append(f"material.{name} must be positive")
        if not 0.0 <= m.poisson_ratio < 0.5:
            p.append("material.poisson_ratio must lie in [0, 0.5)")
        if m.yield_stress <= 0:
            p.append("material.yield_stress must be positive")
        if m.hardening_modulus < 0:
            p.append("material.hardening_modulus must not be negative")
        h = self.hydrogen
        if h.enabled:
            if h.pressure < 0:
                p.append("hydrogen.pressure must not be negative")
            if h.concentration is not None and h.concentration < 0:
                p.append("hydrogen.concentration must not be negative")
            if not 0.0 < h.h2_fraction <= 1.0:
                p.append("hydrogen.h2_fraction must lie in (0, 1]")
            if h.temperature <= 0:
                p.append("hydrogen.temperature must be positive (kelvin)")
            if not 0.0 < h.chi < 1.0:
                p.append("hydrogen.chi must lie in (0, 1)")
            if h.diffusivity <= 0:
                p.append("hydrogen.diffusivity must be positive")
        if self.fatigue.zeta not in (0, 1):
            p.append("fatigue.zeta must be 0 or 1")
        lo = self.loading
        if lo.kind not in ("K", "U"):
            p.append("loading.kind must be 'K' or 'U'")
        if lo.maximum <= 0:
            p.append("loading.maximum must be positive")
        if not -1.0 <= lo.ratio < 1.0:
            p.append("loading.ratio must lie in [-1, 1)")
        if lo.period is not None and lo.period <= 0:
            p.append("loading.period must be positive")
        if float(lo.cycles) <= 0:
            p.append("loading.cycles must be positive")
        if self.model == "boundary_layer":
            if lo.kind != "K":
                p.append("boundary_layer is loaded by K: loading.kind must be 'K'")
            if lo.hold:
                p.append("boundary_layer does not support loading.hold")
            if self.stepping.steps_per_cycle_min % 2:
                p.append("boundary_layer needs an even stepping.steps_per_cycle_min (peak at the middle)")
        if self.model == "gradient_flow" and (lo.kind != "U" or lo.period is None):
            p.append("gradient_flow is loaded by grip displacement: loading.kind must be 'U' with a loading.period")
        if self.stepping.steps_per_cycle_min < 4:
            p.append("stepping.steps_per_cycle_min must be at least 4, so that each cycle is resolved")
        if self.mesh.h_over_ell <= 0 or self.mesh.band <= 0:
            p.append("mesh.h_over_ell and mesh.band must be positive")
        if self.mesh.h_over_ell > 0.5:
            p.append(f"mesh.h_over_ell = {self.mesh.h_over_ell} is too coarse; use at most 0.5")
        return p

    def check(self):
        p = self.problems()
        if p:
            raise ConfigError("Invalid case '" + self.name + "':\n  - " + "\n  - ".join(p))
        return self

    # ------------------------------------------------------------------ JSON
    def to_dict(self):
        return asdict(self)

    def save(self, path):
        Path(path).write_text(json.dumps(self.to_dict(), indent=2, sort_keys=False) + "\n")

    @classmethod
    def from_dict(cls, d):
        d = dict(d)
        unknown = set(d) - {f.name for f in fields(cls)}
        if unknown:
            raise ConfigError(f"unknown top-level keys: {sorted(unknown)}")
        sections = {"material": Material, "hydrogen": Hydrogen, "fatigue": Fatigue,
                    "loading": Loading, "stepping": Stepping, "mesh": Mesh, "output": Output}
        for key, typ in sections.items():
            if key in d:
                sub = d[key] or {}
                bad = set(sub) - {f.name for f in fields(typ)}
                if bad:
                    raise ConfigError(f"unknown keys in '{key}': {sorted(bad)}")
                d[key] = typ(**sub)
        return cls(**d)

    @classmethod
    def load(cls, path):
        return cls.from_dict(json.loads(Path(path).read_text()))


def _template_boundary_layer():
    # The X65 set of the paper (run_case.sh): G_c = 173 N/mm, ell = 0.02 mm, R = 0.5,
    # 4 load increments per cycle, refined band 0.6 mm, cycle jump with delta = 0.05.
    return Case(
        name="x65_example", model="boundary_layer",
        material=Material(fracture_energy=173.0, length_scale=0.02),
        hydrogen=Hydrogen(enabled=True, concentration=0.01717, binding_energy=60.0e3,
                          temperature=293.0),   # the paper runs used 293 K
        loading=Loading(kind="K", maximum=20.0, ratio=0.5),
        stepping=Stepping(steps_per_cycle_min=4),
        mesh=Mesh(h_over_ell=0.5, band=0.6),
        output=Output(checkpoint_every_steps=20),
        model_options={"fbar": 0.37, "outer_radius": 50.0,
                       "cycle_jump_delta": 0.05, "crack_stop": 0.25},
    )


def _template_gradient_flow():
    # Landmark 2, Appendix B: reference parameters of the notched specimen (non-dimensional).
    return Case(
        name="notch_example", model="gradient_flow",
        material=Material(youngs_modulus=1.0, poisson_ratio=0.3, yield_stress=0.3,
                          hardening_modulus=0.1, fracture_energy=0.1, length_scale=0.04,
                          residual_stiffness=1e-4),
        hydrogen=Hydrogen(enabled=True, diffusivity=500.0, chi=0.89),
        loading=Loading(kind="U", maximum=0.30, ratio=0.1, period=3e-4, cycles=40),
        stepping=Stepping(steps_per_cycle_min=20),
        mesh=Mesh(h_over_ell=0.5, band=0.5),
        output=Output(state_every_cycles=1.0, checkpoint_every_steps=100),
        model_options={"couplings": ["decohesion", "expansion"], "c0": 1.0, "cs": 20.0,
                       "k1": 0.01, "k2": 2e-5, "theta0": 0.17, "beta": 0.02, "kappa": 0.1,
                       "alpha_E": -0.1, "m0": 2e4, "m1": 2e4, "eta": 1e-6,
                       "mesher": "thesis", "seed_radius": 0.2},
    )


# model name -> function that returns its default case
TEMPLATES = {"boundary_layer": _template_boundary_layer, "gradient_flow": _template_gradient_flow}


def template(model):
    """A case with sensible defaults for the given model."""
    if model not in TEMPLATES:
        raise ConfigError(f"model must be one of {sorted(TEMPLATES)}, not '{model}'")
    return TEMPLATES[model]()
