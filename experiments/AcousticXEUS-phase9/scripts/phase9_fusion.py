"""Recombine B2's layer-12 architecture with D7/U5 supervision.

B2-C uses the historical Phase 7 training pipeline rather than claiming to
reproduce every earlier B2 optimizer/configuration choice. U11/U15/U16 use
known spans; comparisons with full-only arms change the update budget too.
The inherited shuffle control shuffles reconstruction only; boundary targets
remain temporally aligned, as in the historical U5-S implementation.
"""
from dataclasses import replace
from phase9_suite import Arm,U5

B2=Arm(reconstruction=False,boundary=False,spans=False,backbone='b2')
ARMS={
    'B2-C':B2,
    'U11':replace(B2,spans=True),
    'U12':replace(B2,boundary=True),
    'U13':replace(B2,reconstruction=True),
    'U14':replace(B2,boundary=True,reconstruction=True),
    'U15':replace(B2,boundary=True,reconstruction=True,spans=True),
    'U16':replace(B2,boundary=True,reconstruction=True,spans=True,absolute=True),
    'U15-S':replace(B2,boundary=True,reconstruction=True,spans=True,shuffle=True),
    'U16-S':replace(B2,boundary=True,reconstruction=True,spans=True,shuffle=True,absolute=True),
    'U5':U5,
}
PAIRS=[('U11','B2-C'),('U12','B2-C'),('U13','B2-C'),('U14','B2-C'),
       ('U14','U12'),('U14','U13'),('U15','U14'),('U15','U11'),
       ('U16','U15'),('U15','U15-S'),('U16','U16-S'),('U15','U5'),('U16','U5')]
