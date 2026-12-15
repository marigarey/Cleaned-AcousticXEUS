import importlib.util
from pathlib import Path


def load():
    path=Path(__file__).parents[1]/'scripts/phase7_unified.py'
    spec=importlib.util.spec_from_file_location('phase7_unified',path)
    module=importlib.util.module_from_spec(spec)
    import sys
    sys.path.insert(0,str(path.parent))
    spec.loader.exec_module(module)
    return module


def test_architecture_and_matrix():
    from src.phase3b.experiments import EXPERIMENTS
    from src.phase3d.experiments import select
    from src.phase3d.reliability import modes
    m=load(); m.register(); m.register()
    specs=select(m.ARMS)
    for n in m.ARMS:
        a=m.architecture(n,EXPERIMENTS['B2'])
        assert 'final' not in a.representations
        assert a.head_strategy=='replacement'
        assert a.known_span_training==(n not in ('U0','U1'))
    assert specs['U3'].acoustic_boundary and not specs['U3'].groups
    assert specs['U4'].groups and not specs['U4'].acoustic_boundary
    assert specs['U5'].groups and specs['U5'].acoustic_boundary
    assert specs['U6']==specs['U5']
    assert modes('U6')==('feature_isotonic','original')
    assert modes('U6-A')==('raw_absolute','original')
    assert specs['U5-S'].shuffle and specs['U5-S'].acoustic_boundary
