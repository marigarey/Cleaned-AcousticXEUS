"""Trainable frozen-backbone representation fusion experiments."""

from .experiments import EXPERIMENTS, ExperimentSpec
from .model import Phase3BModel

__all__ = ["EXPERIMENTS", "ExperimentSpec", "Phase3BModel"]
