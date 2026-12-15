"""Matched global/independent budgets at the same total cap."""
from dataclasses import replace
from phase9_suite import U5

ARMS={'U5':U5}
PAIRS=[]
for label,ratio in [('25',.25),('50',.50),('100',1.0)]:
    g='U7' if label=='25' else 'U7-G'+label
    i='U7-I'+label
    ARMS[g]=replace(U5,gradient='global',ratio=ratio)
    ARMS[i]=replace(U5,gradient='independent',ratio=ratio)
    PAIRS.extend([(g,'U5'),(i,'U5'),(i,g)])
