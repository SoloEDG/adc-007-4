import unittest, math
from training import initialize, samples, train_step, reference_step

class TrainingTests(unittest.TestCase):
    def test_reference_and_partition(self):
        p = initialize(3, 5, 7)
        data = samples(11, 3, 9)
        expected = reference_step(p, data, .03)
        for size in (1, 2, 4, 11, 20):
            actual = train_step(p, data, size, .03)
            self.assertEqual(actual['sample_ids'], list(range(11)))
            for key in ('loss',): self.assertAlmostEqual(actual[key], expected[key], places=13)
            for key in ('gradients', 'parameters', 'outputs'):
                for x, y in zip(actual[key], expected[key]): self.assertAlmostEqual(x,y,places=13)
        self.assertEqual(p, initialize(3, 5, 7))
    def test_gradient_finite_difference(self):
        p = initialize(2, 3, 2); data = samples(4, 2, 1)
        g = train_step(p, data, 3, 0)['gradients']
        for i in range(len(p['values'])):
            plus = {**p, 'values': p['values'].copy()}; minus = {**p, 'values': p['values'].copy()}
            plus['values'][i] += 1e-6; minus['values'][i] -= 1e-6
            d = (reference_step(plus,data,0)['loss']-reference_step(minus,data,0)['loss'])/2e-6
            self.assertAlmostEqual(g[i], d, places=8)
    def test_reordered_samples_and_training_trajectory(self):
        p=initialize(3,5,7); reference=initialize(3,5,7); data=samples(17,3,9)
        for step in range(20):
            actual=train_step(p,data,4,.03); expected=reference_step(reference,data,.03)
            for a,b in zip(actual['parameters'],expected['parameters']): self.assertAlmostEqual(a,b,places=12)
            p={**p,'values':actual['parameters']}; reference={**reference,'values':expected['parameters']}
        a=train_step(p,data,4,0); b=train_step(p,list(reversed(data)),3,0)
        self.assertEqual(dict(zip(a['sample_ids'],a['outputs'])),dict(zip(b['sample_ids'],b['outputs'])))
        for x,y in zip(a['gradients'],b['gradients']): self.assertAlmostEqual(x,y,places=13)

    def test_hand_calculated_gradient_and_normalization(self):
        # tanh(0)=0, derivative=1: two samples give an exact analytic oracle.
        p={'inputs':1,'hidden':1,'values':[0.,0.,2.,1.]}
        data=[(0,[3.],0.),(1,[5.],0.)]
        for size in (1,2,5):
            r=train_step(p,data,size,.25)
            self.assertEqual(r['loss'],1.)
            self.assertEqual(r['gradients'],[16.,4.,0.,2.])
            self.assertEqual(r['parameters'],[-4.,-1.,2.,.5])
    def test_finite_input_overflow_and_invalid_metadata_rejected(self):
        p={'inputs':1,'hidden':1,'values':[0.,0.,2.,1e308]}
        for run in (train_step,reference_step):
            with self.assertRaises((ValueError,OverflowError)): run(p,[(0,[3.],0.)])
            with self.assertRaises(ValueError): run({'inputs':0,'hidden':1,'values':[0.,2.,1.]},[(0,[],0.)])
    def test_boundaries(self):
        p=initialize(2,3,1); data=samples(1,2,1)
        self.assertTrue(math.isfinite(train_step(p,data,1,0)['loss']))
        for bad in (0,-1,1.5):
            with self.assertRaises(ValueError): train_step(p,data,bad,.01)
        for bad in ([], data+data, [(0,[1],0)], [(0,[float('nan'),0],0)]):
            with self.assertRaises(ValueError): train_step(p,bad,1,.01)
        with self.assertRaises(ValueError): train_step(p,data,1,float('nan'))
        with self.assertRaises(ValueError): initialize(0,3,1)

if __name__=='__main__': unittest.main()
