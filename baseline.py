"""Sequential FedAvg reference. Requires Python >=3.10 and NumPy only.
This is an auditable simulator, NOT a security sandbox.
"""
import os
for key in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']:
    os.environ[key]='1'
import argparse, json, time
from pathlib import Path
import numpy as np

SHAPES=((561,32),(32,),(32,6),(6,))
PARAMETERS=sum(int(np.prod(s)) for s in SHAPES)
MODEL_BYTES=PARAMETERS*4

def initialize(seed):
    rng=np.random.default_rng(seed)
    return [(rng.normal(size=s)*np.sqrt(2/s[0])).astype('float32') if len(s)==2 else np.zeros(s,'float32') for s in SHAPES]

def encode(weights):
    return b''.join(np.asarray(w,dtype='<f4').tobytes() for w in weights)

def decode(payload):
    if len(payload)!=MODEL_BYTES: raise ValueError('Invalid model payload')
    flat=np.frombuffer(payload,dtype='<f4'); result=[]; offset=0
    for shape in SHAPES:
        n=int(np.prod(shape)); result.append(flat[offset:offset+n].reshape(shape).copy()); offset+=n
    return result

class Budget:
    def __init__(self,limit): self.limit=limit; self.used=0
    def send(self,payload):
        if self.used+len(payload)>self.limit: raise RuntimeError('Communication budget exceeded')
        self.used+=len(payload)
        return payload

def predict(w,x):
    return (np.maximum(x@w[0]+w[1],0)@w[2]+w[3]).argmax(1)

def local_train(w,x,y,rng,lr,steps_left):
    idx=rng.permutation(len(y)); steps=0
    for start in range(0,len(y),64):
        if steps>=steps_left: break
        b=idx[start:start+64]; xb=x[b]; yb=y[b]
        h=np.maximum(xb@w[0]+w[1],0); logits=h@w[2]+w[3]
        logits-=logits.max(1,keepdims=True)
        prob=np.exp(logits); prob/=prob.sum(1,keepdims=True)
        prob[np.arange(len(b)),yb]-=1; prob/=len(b)
        dw2=h.T@prob; db2=prob.sum(0)
        dh=(prob@w[2].T)*(h>0)
        grads=[xb.T@dh,dh.sum(0),dw2,db2]
        w=[a-lr*g for a,g in zip(w,grads)]; steps+=1
    return w,steps

def run(data,out,seed=0,rounds=40,budget_bytes=32*1024**2,max_steps=1500,lr=.03):
    if rounds<1 or max_steps<1 or budget_bytes<2*MODEL_BYTES*5: raise ValueError('Insufficient run budget')
    out.mkdir(parents=True,exist_ok=True)
    train=np.load(data/'train.npz'); val=np.load(data/'validation.npz')
    clients=np.unique(train['client_id']); groups={int(c):np.flatnonzero(train['client_id']==c) for c in clients}
    # Schedule randomness is independent of local minibatch randomness.
    schedule=np.random.default_rng(seed+10000); local_rng=np.random.default_rng(seed+20000)
    w=initialize(seed); meter=Budget(budget_bytes); steps=0; history=[]; start=time.perf_counter()
    for r in range(rounds):
        chosen=schedule.choice(clients,5,replace=False)
        # Atomic complete rounds; no partial-round update or over-budget final message.
        required_steps=sum((len(groups[int(c)])+63)//64 for c in chosen)
        if meter.used+10*MODEL_BYTES>meter.limit or steps+required_steps>max_steps: break
        updated=[]; counts=[]
        for c in chosen:
            idx=groups[int(c)]
            local=decode(meter.send(encode(w)))
            local,n=local_train(local,train['x'][idx],train['y'][idx],local_rng,lr,max_steps-steps)
            steps+=n; updated.append(decode(meter.send(encode(local)))); counts.append(len(idx))
        counts=np.asarray(counts,dtype='float32'); counts/=counts.sum()
        w=[sum(a[j]*q for a,q in zip(updated,counts)).astype('float32') for j in range(4)]
        pred=predict(w,val['x']); correct=pred==val['y']
        macro=float(np.mean([correct[val['client_id']==c].mean() for c in np.unique(val['client_id'])]))
        history.append({'round':r+1,'bytes':meter.used,'local_steps':steps,'validation_accuracy':float(correct.mean()),'validation_client_mean_accuracy':macro})
    if not history: raise ValueError('No full round fits the budgets')
    test=np.load(data/'test.npz'); pred=predict(w,test['x'])
    np.savetxt(out/'submission.csv',np.c_[test['id'],pred],fmt='%d',delimiter=',',header='id,activity',comments='')
    np.savez(out/'model.npz',**{f'w{i}':a for i,a in enumerate(w)})
    result={'algorithm':'FedAvg','seed':seed,'lr':lr,'parameters':PARAMETERS,'communication_bytes':meter.used,'local_steps':steps,'training_seconds':time.perf_counter()-start,'history':history}
    (out/'run.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='history'},indent=2)); print(history[-1])
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--data',type=Path,default=Path(__file__).resolve().parent); p.add_argument('--out',type=Path,default=Path('output')); p.add_argument('--seed',type=int,default=0); p.add_argument('--rounds',type=int,default=40)
    args=p.parse_args(); run(args.data,args.out,args.seed,args.rounds)
