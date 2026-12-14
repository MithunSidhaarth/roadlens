import os,sys,json,time,argparse
import numpy as np, torch
sys.path.insert(0,'/downloads/rdd/work')
from det import *
from model import TinyDet
W='/downloads/rdd/work'
ap=argparse.ArgumentParser()
ap.add_argument('--ckpt',default=W+'/ckpt.pt'); ap.add_argument('--limit',type=int,default=0)
ap.add_argument('--conf',type=float,default=0.05); ap.add_argument('--cls',type=float,default=0.25)
ap.add_argument('--out',default='')
a=ap.parse_args()
torch.set_num_threads(1)
recs,split,names=load_meta()
anchors=np.array(json.load(open(W+'/anchors.json')),dtype=np.float32)
ds=DS(recs,split,names,'val')
keep_items=[(k,it) for k,it in enumerate(ds.items) if len(it[1])>0]
if a.limit: keep_items=keep_items[:a.limit]
m=TinyDet(c=20,na=A,nc=NC)
ck=torch.load(a.ckpt,map_location='cpu',weights_only=False); m.load_state_dict(ck['model']); m.eval()
print('eval on',len(keep_items),'annotated val images; ckpt step',ck.get('step'),flush=True)
dets={c:[] for c in range(NC)}; gts={c:{} for c in range(NC)}
t0=time.time()
with torch.no_grad():
    for n,(k,(i,boxes)) in enumerate(keep_items):
        x,_,_=ds[k]; x=x[None]
        po,pc,pr=m(x)
        pc=pc.view(1,A,NC,S,S).permute(0,1,3,4,2); pr=pr.view(1,A,4,S,S).permute(0,1,3,4,2)
        pb=decode(po,pc,pr,anchors)[0].reshape(-1,4).numpy()
        ps=torch.sigmoid(po).reshape(-1).numpy()
        pcls=torch.sigmoid(pc).reshape(-1,NC).numpy()
        for c in range(NC):
            idx=np.where((pcls[:,c]>a.cls)&(ps>a.conf))[0]
            if len(idx):
                kk=nms(pb[idx],ps[idx],0.45)
                for j in idx[kk]: dets[c].append((float(ps[j]),n,pb[j]))
        g=np.array([[b[0],b[1],b[2],b[3]] for b in boxes])/720.0
        gc=np.array([b[4] for b in boxes])
        for c in range(NC):
            gg=g[gc==c]
            if len(gg): gts[c][n]=gg
def iou_mat(d,g):
    x1=np.maximum(d[:,0][:,None],g[:,0][None]); y1=np.maximum(d[:,1][:,None],g[:,1][None])
    x2=np.minimum(d[:,2][:,None],g[:,2][None]); y2=np.minimum(d[:,3][:,None],g[:,3][None])
    iw=(x2-x1).clip(0); ih=(y2-y1).clip(0); inter=iw*ih
    da=(d[:,2]-d[:,0])*(d[:,3]-d[:,1]); ga=(g[:,2]-g[:,0])*(g[:,3]-g[:,1])
    return inter/(da[:,None]+ga[None]-inter+1e-9)
def ap_at(c,thr):
    D=sorted(dets[c],key=lambda x:-x[0]); G=gts[c]
    npos=sum(len(v) for v in G.values())
    if npos==0: return None
    used={k:np.zeros(len(v),bool) for k,v in G.items()}
    tp=np.zeros(len(D)); fp=np.zeros(len(D))
    for i,(s,n,b) in enumerate(D):
        if n not in G: fp[i]=1; continue
        g=G[n]; ov=iou_mat(b[None],g)[0]
        j=int(ov.argmax())
        if ov[j]>=thr and not used[n][j]: used[n][j]=True; tp[i]=1
        else: fp[i]=1
    if len(D)==0: return 0.0
    ctp=np.cumsum(tp); cfp=np.cumsum(fp)
    rec=ctp/npos; prec=ctp/np.maximum(ctp+cfp,1e-9)
    mrec=np.linspace(0,1,101); out=[]
    for r in mrec:
        p=prec[rec>=r]
        out.append(p.max() if len(p) else 0.0)
    return float(np.mean(out))
res={}
for c,name in enumerate(CLS):
    a50=ap_at(c,0.5); res[name]={'AP50':a50}
res['mAP50']=float(np.mean([v['AP50'] for k,v in res.items() if isinstance(v,dict) and v['AP50'] is not None]))
aps=[]
for t in np.arange(0.5,1.0,0.05):
    vals=[ap_at(c,t) for c in range(NC)]; vals=[v for v in vals if v is not None]
    aps.append(np.mean(vals))
res['mAP50_95']=float(np.mean(aps))
res['step']=ck.get('step'); res['n_images']=len(keep_items)
print(json.dumps(res,indent=1),flush=True)
if a.out: json.dump(res,open(a.out,'w'),indent=1)
