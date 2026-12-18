"""Propagate a certified scalar change through the evaluation register of phase estimation."""
import numpy as np


def phase_relation(reference,candidate,tolerance=1e-9):
    if reference.shape!=candidate.shape or reference.ndim!=2 or reference.shape[0]!=reference.shape[1]:
        raise ValueError('Expected unitary operators on matching registers')
    overlap=np.vdot(reference,candidate)
    phase=float(np.angle(overlap))
    residual=float(np.linalg.norm(candidate-np.exp(1j*phase)*reference,ord=2))
    return (phase if residual<=tolerance else None),residual


def operator_bound(phase,residual,cells):
    """Trace distance from the overlap of the two evaluation-register states."""
    coherent=abs(np.exp(1j*np.arange(cells)*phase).mean())
    slack=residual*np.sqrt((cells-1)*(2*cells-1)/6)
    return min(1.,np.sqrt(max(0.,1.-coherent**2))+slack)


def kernel(cells,phase):
    """A histogram and its half-bin shift sample all frequencies |k|<cells."""
    if cells<2 or cells&(cells-1):
        raise ValueError('Expected a power of two')
    # Shift the reference by -pi/cells so even and odd grids alternate.
    points=np.pi*np.arange(2*cells)/cells
    offsets=points[::2,None]-phase-points[None,:]
    # Dirichlet kernel via a periodic sinc quotient, including coincident nodes.
    turns=(offsets/(2*np.pi)+.5)%1-.5
    width=2*cells-1
    return width*np.sinc(width*turns)/(2*cells*np.sinc(turns))


def predict(reference,half_shift,phase):
    if reference.shape!=half_shift.shape:
        raise ValueError('The two evaluation grids must have identical shapes')
    grid=np.stack([reference,half_shift],axis=-1).reshape(*reference.shape[:-1],-1)
    return grid@kernel(reference.shape[-1],phase).T


def certified_mode(reference,half_shift,phase,shots,alpha,residual):
    """Certify the leading output category using independent finite-shot histograms.

    Hoeffding intervals are simultaneous over both reference and transported
    probabilities at each input. The caller splits alpha across the input suite.
    """
    cells=reference.shape[-1]
    if shots<1 or not 0<alpha<1:
        raise ValueError('Invalid confidence setting')
    coeff=kernel(cells,phase)
    candidate=predict(reference,half_shift,phase)
    constant=np.log(4*cells/alpha)/(2*shots)
    span=sum(np.ptp(coeff[:,k::2],axis=1)**2 for k in (0,1))
    slack=residual*np.sqrt((cells-1)*(2*cells-1)/6)
    def winner(means,radius):
        best=means.argmax(-1)
        lower=np.take_along_axis(means-radius,best[...,None],axis=-1)[...,0]
        masked=np.where(np.arange(cells)==best[...,None],-np.inf,means+radius)
        return best,lower>masked.max(-1)
    a,valid_a=winner(reference,np.sqrt(constant))
    b,valid_b=winner(candidate,np.sqrt(span*constant)+slack)
    return a,b,valid_a&valid_b
