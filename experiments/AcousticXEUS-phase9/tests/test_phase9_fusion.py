import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from phase9_fusion import ARMS,PAIRS


def test_component_matrix():
    assert not ARMS['B2-C'].spans and ARMS['B2-C'].backbone=='b2'
    assert ARMS['U11'].spans and not ARMS['U11'].boundary and not ARMS['U11'].reconstruction
    assert ARMS['U12'].boundary and not ARMS['U12'].reconstruction
    assert ARMS['U13'].reconstruction and not ARMS['U13'].boundary
    assert ARMS['U14'].boundary and ARMS['U14'].reconstruction and not ARMS['U14'].spans
    assert ARMS['U15'].spans and not ARMS['U15'].absolute
    assert ARMS['U16'].absolute and ARMS['U16-S'].absolute
    assert ARMS['U15-S'].shuffle and ARMS['U16-S'].shuffle
    assert ARMS['U5'].backbone=='u5'
    assert all(a in ARMS and b in ARMS for a,b in PAIRS)
