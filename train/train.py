import os,sys,json,time,math,argparse
import numpy as np, torch, torch.nn as nn
sys.path.insert(0,'/downloads/rdd/work')
from det import *
from model import TinyDet

W='/downloads/rdd/work'
ap=argparse.ArgumentParser()
ap.add_argument('--steps',type=int,default=300)
ap.add_argument('--time',type=float,default=85)
ap.add_argument('--batch',type=int,default=16)
ap.add_argument('--lr',type=float,default=2e-3)
ap.add_argument('--total',type=int,default=8200)
ap.add_argument('--ckpt',default=W+'/ckpt.pt')
a=ap.parse_args()

torch.set_num_threads(1); torch.manual_seed(0); np.random.seed(0)
recs,split,names=load_meta()
if os.path.exists(W+'/anchors.json'):
    anchors=np.array(json.load(open(W+'/anchors.json')),dtype=np.float32)
else:
    anchors=compute_anchors(recs,split); json.dump(anchors.tolist(),open(W+'/anchors.json','w'))
print('anchors',np.round(anchors,2).tolist(),flush=True)

ds=DS(recs,split,names,'train',neg_cap=2000)
print('train imgs',len(ds),flush=True)
def _coll(b):
    return torch.stack([x[0] for x in b]),[x[1] for x in b],[x[2] for x in b]
dl=torch.utils.data.DataLoader(ds,batch_size=a.batch,shuffle=True,num_workers=0,drop_last=True,collate_fn=_coll)
m=TinyDet(c=20,na=A,nc=NC)
opt=torch.optim.AdamW(m.parameters(),lr=a.lr,weight_decay=1e-4)
start=0
if os.path.exists(a.ckpt):
    ck=torch.load(a.ckpt,map_location='cpu',weights_only=False)
    m.load_state_dict(ck['model']); opt.load_state_dict(ck['opt']); start=ck['step']
    print('resumed from step',start,flush=True)
m.train()
t0=time.time(); step=start; it=iter(dl); run=[]
while step-start < a.steps and time.time()-t0 < a.time:
    try: img,bx,cl=next(it)
    except StopIteration:
        it=iter(dl); img,bx,cl=next(it)
    lr=a.lr*min(1.0,(step+1)/150.0)*(0.5*(1+math.cos(math.pi*min(1.0,step/a.total))))
    for g in opt.param_groups: g['lr']=lr
    B=img.shape[0]
    obj=np.zeros((B,A,S,S),np.float32); ign=np.zeros((B,A,S,S),np.float32)
    cls=np.zeros((B,A,S,S,NC),np.float32); reg=np.zeros((B,A,S,S,4),np.float32)
    for i in range(B):
        o,ig,c,r=build_targets(bx[i].numpy(),cl[i].numpy(),anchors)
        obj[i]=o; ign[i]=ig; cls[i]=c; reg[i]=r
    po,pc,pr=m(img)                       # (B,A,S,S), (B,A*NC,S,S), (B,A*4,S,S)
    pc=pc.view(B,A,NC,S,S).permute(0,1,3,4,2)   # (B,A,S,S,NC)
    pr=pr.view(B,A,4,S,S).permute(0,1,3,4,2)    # (B,A,S,S,4)
    to=torch.from_numpy(obj)
    ti=torch.from_numpy(ign)
    tc=torch.from_numpy(cls)
    tr=torch.from_numpy(reg)
    lo=focal_loss(po,to,mask=(1-ti))
    pos=to>0.5
    if pos.sum()>0:
        lc=torch.nn.functional.binary_cross_entropy_with_logits(pc[pos],tc[pos])
        pred=decode(po,pc,pr,anchors)
        tgtb=decode(to,tc,tr,anchors)
        lr_=ciou_loss(pred[pos],tgtb[pos])
    else:
        lc=torch.tensor(0.0); lr_=torch.tensor(0.0)
    loss=lo+1.5*lc+3.0*lr_
    opt.zero_grad(); loss.backward()
    torch.nn.utils.clip_grad_norm_(m.parameters(),5.0)
    opt.step(); step+=1; run.append(float(loss))
    if (step-start)%20==0:
        print(f"step {step} loss {np.mean(run[-20:]):.3f} obj {float(lo):.3f} cls {float(lc):.3f} box {float(lr_):.3f} lr {lr:.4f} {time.time()-t0:.0f}s",flush=True)
torch.save({'model':m.state_dict(),'opt':opt.state_dict(),'step':step},a.ckpt)
print('saved step',step,'elapsed',round(time.time()-t0,1),'imgs/s',round((step-start)*a.batch/(time.time()-t0),1),flush=True)
