import unittest
from types import SimpleNamespace
from core import example,parse,split,matched,score,pool,metrics
from audit import paired
class Tests(unittest.TestCase):
    def test_number(self):
        self.assertEqual(parse('worked 2+3\nFinal Answer: $1,204.00'),1204)
        self.assertEqual(parse('#### -4.'),-4)
        self.assertEqual(parse('Final Answer: 0'),0)
    def test_fail_closed(self):
        for s in ['The answer could be 42','Final Answer: 1/2','#### 3 or 2',
                  'Final Answer: 2\nFinal Answer: 4','#### 4 dollars','#### 1,2','#### 2+3','#### NaN']:
            self.assertIsNone(parse(s))
    def test_formatted(self):
        for s in [r'Final Answer: $\boxed{42}$','**Final Answer:** 42','Final Answer: **42**']:
            self.assertEqual(parse(s),42)
        for s in ['notfinal answer: 42','Final Answer: **4 or 42**','Final Answer: 42%']:
            self.assertIsNone(parse(s))
    def test_truncated(self):
        r=score([dict(text='#### 42',tokens=4,truncated=True)],[example('q',42)],1)
        self.assertFalse(pool(r))
    def test_placeholder(self):
        for t in ['<38>','<number> 38']:
            self.assertEqual(parse('Final Answer: '+t),38)
        for t in ['<number> 38x','<38+2>','<number> 3 or 38','<number> 38%']:
            self.assertIsNone(parse('Final Answer: '+t))
    def test_score(self):
        q=[example('x','solution 2+3 #### 5'),example('Y','3')]
        r=score([{'text':s,'tokens':1} for s in ['#### 5','#### 5.0','bad','#### 12']],q,2)
        self.assertEqual(metrics(r)['coverage'],.5)
        self.assertEqual(len(pool(r)),1)
        self.assertEqual(metrics(r)['parse_rate'],.75)
    def test_split(self):
        c=SimpleNamespace(toy=True,val=96,questions=96,probes=96,rounds=3,split_seed=1)
        d,t,p=split(c)
        self.assertEqual(len(set(x['id'] for x in d+sum(t,[])+p)),480)
    def test_common(self):
        data={'a':{'1':'A1','2':'A2'},'b':{'2':'B2','3':'B3'}}
        self.assertEqual(matched(data,10,1,True),{'a':['A2'],'b':['B2']})
        self.assertEqual(len(matched(data,10,1)['b']),2)
        with self.assertRaises(RuntimeError):
            matched({'a':{},'b':{}},1,1)
    def test_paired(self):
        a=[dict(id='1',correct=False),dict(id='2',correct=True)]
        b=[dict(id='1',correct=True),dict(id='2',correct=False)]
        self.assertEqual(paired(a,b)['gain_pp'],0)
        self.assertEqual(paired(a,b)['only_fixed'],1)
if __name__=='__main__':
    unittest.main()
