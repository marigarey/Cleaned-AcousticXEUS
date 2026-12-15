"""Matched U5, symmetric PCGrad, and CTC-anchored surgery."""
from dataclasses import replace
from phase9_suite import U5

ARMS = {'U5': U5, 'U7-P': replace(U5,gradient='pcgrad'),
        'U7-PCTC': replace(U5,gradient='pcgrad_ctc')}
PAIRS = [('U7-P','U5'),('U7-PCTC','U5'),('U7-PCTC','U7-P')]
