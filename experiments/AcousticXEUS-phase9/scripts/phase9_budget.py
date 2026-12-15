"""Global gradient budget sweep including the historical U7 threshold."""
from dataclasses import replace
from phase9_suite import U5

ARMS={'U5':U5,'U7-G10':replace(U5,gradient='global',ratio=.10),
      'U7':replace(U5,gradient='global',ratio=.25),
      'U7-G50':replace(U5,gradient='global',ratio=.50),
      'U7-G75':replace(U5,gradient='global',ratio=.75),
      'U7-G100':replace(U5,gradient='global',ratio=1.0)}
PAIRS=[(n,'U5') for n in ARMS if n!='U5']+[(n,'U7') for n in ARMS if n not in {'U5','U7'}]
