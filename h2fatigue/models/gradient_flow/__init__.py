"""Gradient-flow model of a notched specimen (FEniCSx). Importing it requires dolfinx."""
from .model import COLUMNS, DEFAULT_OPTIONS, GradientFlowModel, run

__all__ = ["GradientFlowModel", "run", "COLUMNS", "DEFAULT_OPTIONS"]
