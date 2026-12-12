"""The simulation models. Each model has a `run(case, folder, resume=False)` function."""
from __future__ import annotations

from importlib import import_module

# model name -> module that holds its run function (imported only when needed: FEniCSx is optional)
MODELS = {
    "boundary_layer": "h2fatigue.models.boundary_layer",
    "gradient_flow": "h2fatigue.models.gradient_flow",
}


def get_runner(model):
    """The run function of a model."""
    if model not in MODELS:
        raise ValueError(f"unknown model '{model}'; choose one of {sorted(MODELS)}")
    try:
        return import_module(MODELS[model]).run
    except ImportError as err:
        raise ImportError(f"the {model} model could not be loaded: {err}. The gradient_flow model needs "
                          "FEniCSx (dolfinx) and Gmsh; in Colab run notebooks/0_setup.ipynb with "
                          "INSTALL_FENICSX = True") from err
