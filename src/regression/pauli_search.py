"""Z-family random search, adapted to an observed matched reference and cached counts.
The released tester draws 1..31 nonempty masks with replacement, overwriting
weights on duplicate masks. Coefficients are independent uniforms.
"""
import numpy as np


def scores(batches,rng):
    differences=sum(b-a for cap,n,a,b in batches)/1024
    repetitions,inputs,size=differences.shape
    masks=np.arange(1,size)[:,None]
    words=np.arange(size)
    sign=np.array([(-1)**k.bit_count() for k in range(size)])
    parity=sign[masks & words]
    paulis=differences@parity.T
    # Share the same search across inputs within one trial. Since only the
    # last weight survives, generate one new weight for each distinct mask.
    count=rng.integers(1,32,size=(repetitions,100,1))
    selected=rng.integers(1,size,size=(repetitions,100,31))
    indices=np.where(np.arange(31)<count,selected,0)
    present=np.zeros((repetitions,100,size),bool)
    np.put_along_axis(present,indices,True,axis=2)
    weights=rng.random((repetitions,100,size-1))*present[:,:,1:]
    return abs(paulis@weights.transpose(0,2,1)).max(axis=(1,2))
