import numpy as np
import pandas as pd

def generate(n=3000, seed=42):
    rng=np.random.default_rng(seed)
    amount=rng.lognormal(3,1,n)
    velocity=rng.poisson(3,n)
    device=rng.integers(0,500,n)
    risk=(amount>50).astype(int)+(velocity>6).astype(int)
    fraud=(risk+rng.random(n)>2.2).astype(int)
    return pd.DataFrame({'amount':amount,'velocity':velocity,'device':device,'fraud':fraud})
