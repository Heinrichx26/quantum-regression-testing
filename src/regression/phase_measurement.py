"""Output probabilities of a three-wire evaluation register under fixed readout channels."""
from functools import lru_cache
from simulate import np, hardware, normalize, split, transpile, AerSimulator, NoiseModel
from qiskit import QuantumCircuit
from qiskit.circuit.library import QFTGate
from qiskit.quantum_info import Operator
from client_impact import kernel


@lru_cache(None)
def backend(device):
    chip,noise,_=hardware(device)
    assert all(chip.target['rz'][q,].error==0 for q in range(3))
    decoder=QuantumCircuit(3)
    decoder.append(QFTGate(3).inverse(),range(3))
    decoder.measure_all()
    routed=transpile(decoder,initial_layout=[0,1,2],coupling_map=[[0,1],[1,0],[1,2],[2,1]],
                     basis_gates=['rz','sx','x','cx'],seed_transpiler=19764,optimization_level=1)
    body,wires=split(routed)
    readout=np.eye(1)
    for q in wires:
        readout=np.kron(noise._local_readout_errors[q,].probabilities,readout)
    body.save_probabilities(wires)
    return body,readout,AerSimulator(noise_model=noise,method='density_matrix',max_parallel_threads=1)


def simulate_decoder(device,states):
    body,readout,sim=backend(device)
    requests=[]
    for rho in states:
        circuit=QuantumCircuit(3)
        circuit.set_density_matrix(rho)
        circuit.compose(body,inplace=True)
        requests.append(circuit)
    result=sim.run(requests,shots=1,seed_simulator=19764).result()
    return normalize([np.asarray(result.data(i)['probabilities'])@readout for i in range(len(requests))])


@lru_cache(None)
def measurement(device):
    # Reconstruct the linear functional from a spanning set of density matrices.
    eye=np.eye(8,dtype=complex)
    inputs=list(eye)
    for i in range(8):
        for j in range(i):
            inputs.extend([(eye[i]+z*eye[j])/np.sqrt(2) for z in (1.,1j)])
    states=np.stack([np.outer(v,v.conj()) for v in inputs])
    if device=='ideal':
        unitary=Operator(QFTGate(3).inverse()).data
        values=np.diagonal(unitary@states@unitary.conj().T,axis1=1,axis2=2).real
    else:
        values=simulate_decoder(device,states)
    return np.linalg.solve(states.reshape(64,64),values)


def rotated(rho,angles):
    factors=np.exp(1j*np.outer(angles,np.arange(8)))
    return factors[:,:,None]*rho*factors[:,None,:].conj()


def histograms(rho,angles,device,cycle):
    offsets=np.arange(8 if cycle else 1)
    points=(np.asarray(angles)[:,None]+offsets*np.pi/4).ravel()
    states=rotated(rho,points)
    values=states.reshape(-1,64)@measurement(device)
    assert abs(values.imag).max()<1e-9
    table=normalize(values.real).reshape(len(angles),len(offsets),8)
    return np.mean([np.roll(table[:,j],-j,axis=1) for j in offsets],axis=0)


def weights(angles,mode):
    if mode=='direct':
        return np.eye(len(angles))[:,:,None,None]*np.eye(8)[None,None,:,:]
    if mode=='two':
        return np.stack([kernel(8,theta).reshape(8,8,2).transpose(2,0,1) for theta in angles])
    # Full trigonometric interpolation at all 15 independent phase offsets.
    grid=2*np.pi*np.arange(15)/15
    diff=np.asarray(angles)[:,None]-grid
    interpolation=np.cos(diff[:,:,None]*np.arange(-7,8)).mean(axis=2)
    return interpolation[:,:,None,None]*np.eye(8)[None,None,:,:]


def estimate(settings,coefficients,n,repeats,rng,bias_bound):
    counts=np.stack([rng.multinomial(n,p,repeats) for p in settings],axis=1)
    samples=np.einsum('rsk,tsjk->rtj',counts/n,coefficients,optimize=True)
    # Recycled histograms induce dependence across outputs and releases.
    # A simultaneous bound needs independence only across acquired shots.
    alpha=.05
    extent=(np.ptp(coefficients,axis=3)**2).sum(1)
    radius=np.sqrt(np.log(2*extent.size/alpha)*extent/(2*n))+bias_bound[:,None]
    lower=samples-radius
    upper=samples+radius
    best=samples.argmax(2)
    rivals=np.where(best[:,:,None]==np.arange(8),-np.inf,upper).max(2)
    valid=np.take_along_axis(lower,best[:,:,None],axis=-1)[:,:,0]>rivals
    return samples,best,valid
