import itertools
import unittest
from collections import defaultdict
import numpy as np
import torch
from scipy.special import softmax
from scripts.phase5_recognition import edits, nbest, Head, paired, feature_matrix, shuffled

class Tests(unittest.TestCase):
    def test_beam_exhaustive(self):
        logits=np.array([[0.,2.,1.],[1.,0.,2.],[0.,2.,1.]])
        probs=softmax(logits,axis=-1); mass=defaultdict(float)
        for path in itertools.product(range(3),repeat=3):
            seq=tuple(k for i,k in enumerate(path) if k and (not i or k!=path[i-1]))
            mass[seq]+=np.prod([probs[i,k] for i,k in enumerate(path)])
        self.assertEqual(nbest(logits,0,100,3),sorted(mass,key=lambda s:(-mass[s],s)))
        self.assertEqual(nbest(np.empty((0,3)),0,2,3),[()])
    def test_edits(self):
        self.assertEqual(edits(['a','b'],['a','c'])[0],1)
        self.assertEqual(edits(['a'],[])[1],[('del','a',None)])
        self.assertEqual(edits([],['a'])[1],[('ins',None,'a')])
    def test_residual(self):
        h=Head(4,3,8); x=torch.randn(2,5,4); b=torch.randn(2,5,3)
        self.assertTrue(torch.equal(h(x,b),b))
        loss=torch.nn.functional.ctc_loss(h(x,b).log_softmax(-1).transpose(0,1),torch.tensor([1,2,1]),[5,4],[2,1],blank=0)
        loss.backward(); self.assertTrue(torch.isfinite(h.net[-1].weight.grad).all())
    def test_paired(self):
        a=[dict(id='a',cluster='x',n=10,errors=2)]; b=[dict(id='a',cluster='x',n=10,errors=3)]
        self.assertEqual(paired(a,b,1)['ci95_pp'],[-10.,-10.])
        with self.assertRaises(ValueError): paired(a,[],1)
    def test_features(self):
        from types import SimpleNamespace
        t=SimpleNamespace(values=np.array([[1.,np.nan],[3.,8.]]),valid=np.array([[1,0],[1,1]],bool),reliability=np.ones((2,2)))
        f=feature_matrix(t); self.assertEqual(f.shape,(2,8)); self.assertTrue(np.isfinite(f).all()); self.assertEqual(f[0,1],0)
        np.testing.assert_array_equal(shuffled(f,'a',1),shuffled(f,'a',1))


class ConsolidatedTests(unittest.TestCase):
    def test_split(self):
        from scripts.phase5_support import split_dev
        rows=[dict(utt_id=str(i),recording_cluster=str(i//2),speaker_reliable=True,speaker_id=str(i//4)) for i in range(12)]
        a,b=split_dev(rows,3)
        self.assertEqual(len(a)+len(b),12)
        self.assertFalse({r['speaker_id'] for r in a}&{r['speaker_id'] for r in b})
        self.assertFalse({r['recording_cluster'] for r in a}&{r['recording_cluster'] for r in b})
    def test_feature_pair(self):
        from scripts.phase5_support import feature_pair, feature_summary
        a=[dict(id='a',cluster='x',n=10,fed=2),dict(id='b',cluster='y',n=5,fed=None,unsupported_ipa=['?'])]
        b=[dict(id='a',cluster='x',n=10,fed=3),dict(id='b',cluster='y',n=5,fed=1)]
        self.assertEqual(feature_summary(a)['pfer'],20)
        self.assertEqual(feature_pair(a,b,1)['pfer_delta_pp'],-10)
        self.assertEqual(feature_pair(a,b,1)['common_phones'],10)
    def test_segment_smoke(self):
        from scripts.phase5_support import segment_probes
        from pathlib import Path
        from tempfile import TemporaryDirectory
        with TemporaryDirectory() as d:
            paths={}; records=[]
            for i in range(4):
                r=dict(utt_id=str(i),recording_cluster=str(i),intervals=[dict(phone='a',start_sec=0,end_sec=.1),dict(phone='b',start_sec=.1,end_sec=.2)])
                records.append(r); p=Path(d)/f'{i}.npz'; paths[str(i)]=p
                np.savez(p,times=np.array([.02,.07,.12,.17]),acoustic=np.array([[1]*8,[1]*8,[-1]*8,[-1]*8],np.float32),layer_final=np.array([[1,0],[1,0],[0,1],[0,1]],np.float32))
            result=segment_probes(records[:2],records[2:],paths,{'a':[1],'b':[2]},lambda x:x,{'pitch':[0,1]},1,1,'cpu')
            self.assertEqual(result['status'],'scored'); self.assertEqual(result['evaluation_segments'],4)
            self.assertEqual(result['arms']['combined']['parameters'],result['arms']['layer-final']['parameters'])

if __name__=="__main__": unittest.main()
