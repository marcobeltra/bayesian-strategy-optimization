import numpy as np
import pytest
from bayes_strategy.synthetic import generate_stationary
from bayes_strategy.strategy import Market
from bayes_strategy.robust import fast_sharpe,path_objective

@pytest.mark.parametrize('cost',[0,5,10])
def test_vectorized_matches_reference(cost):
    m=Market(generate_stationary(93001,650))
    for p in [(5,20,50.),(20,60,65.),(50,100,75.),(19,20,58.17)]:
        for start,stop in [(100,300),(301,650)]:
            assert fast_sharpe(m,p,start,stop,cost)==pytest.approx(m.run(p,start,stop,cost).objective,abs=1e-11)

def test_aggregation_and_future_invariance():
    frames=[generate_stationary(s,650) for s in [93002,93003]]; ms=[Market(f) for f in frames]; short=[Market({a:v.iloc[:350] for a,v in f.items()}) for f in frames]; p=(20,60,65.)
    ref=np.mean([m.run(p,100,350).objective for m in ms]); assert path_objective(ms,p,100,350)==pytest.approx(ref,abs=1e-11); assert path_objective(short,p,100,350)==pytest.approx(ref,abs=1e-11)
