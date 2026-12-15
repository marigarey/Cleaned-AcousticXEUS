"""Experiment descriptions shared by independent Phase 9 suites."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Arm:
    reconstruction: bool = True
    boundary: bool = True
    spans: bool = True
    backbone: str = 'u5'
    shuffle: bool = False
    absolute: bool = False
    gradient: str = ''
    ratio: float = .25


U5 = Arm()
U7 = Arm(gradient='global')
