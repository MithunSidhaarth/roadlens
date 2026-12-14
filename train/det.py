import os,json,math,random
import numpy as np, torch, torch.nn as nn
from model import TinyDet

S=32; A=4; NC=4; INP=256; STORE=288
W='/downloads/rdd/work'
CLS=['D00','D10','D20','D40']

def load_meta():
    recs=json.load(open(W+'/recs.json')); split=json.load(open(W+'/split.json'))
    names=[r['f'] for r in recs]
    return recs,split,names

def compute_anchors(recs,split):
    wh=[]
    for r in recs:
        if split[r['f']]!='train': continue
        for b in r['boxes']:
            wh.append([(b[2]-b[0])/720*S,(b[3]-b[1])/720*S])
    wh=np.array(wh,dtype=np.float64)
    # k-means on log-shape, 1-IoU distance, k=A
    rng=np.random.RandomState(0)
    cent=wh[rng.choice(len(wh),A,replace=False)].copy()
    for _ in range(40):
        iw=np.minimum(wh[:,None,0],cent[None,:,0]); ih=np.minimum(wh[:,None,1],cent[None,:,1])
        inter=iw*ih; uni=wh[:,None,0]*wh[:,None,1]+cent[None,:,0]*cent[None,:,1]-inter
        iou=inter/np.maximum(uni,1e-9)
        lab=iou.argmax(1)
        for k in range(A):
            m=lab==k
            if m.sum()>0: cent[k]=wh[m].mean(0)
    return np.sort(cent,axis=0).astype(np.float32)

class DS(torch.utils.data.Dataset):
    def __init__(s,recs,split,names,mode='train',neg_cap=None):
        s.imgs=np.load(W+'/imgs.npy',mmap_mode='r')
        s.names=names; s.mode=mode
        idx={n:i for i,n in enumerate(names)}
        s.items=[]
        negs=[]
        for r in recs:
            if split[r['f']]!=mode: continue
            if r['boxes']: s.items.append((idx[r['f']],r['boxes']))
            else: negs.append(idx[r['f']])
        if mode=='train' and neg_cap is not None and len(negs)>neg_cap:
            random.Random(1).shuffle(negs); negs=negs[:neg_cap]
        s.items+= [(i,[]) for i in negs]
        s.aug=(mode=='train')
    def __len__(s): return len(s.items)
    def __getitem__(s,k):
        i,boxes=s.items[k]
        img=s.imgs[i].astype(np.float32)
        bx=np.array([[b[0],b[1],b[2],b[3]] for b in boxes],dtype=np.float32).reshape(-1,4)/720.0
        cl=np.array([b[4] for b in boxes],dtype=np.int64)
        if s.aug:
            sc=random.uniform(0.75,1.0)
            cs=int(round(STORE*sc)); cs=min(cs,STORE)
            ox=random.randint(0,STORE-cs); oy=random.randint(0,STORE-cs)
            img=img[oy:oy+cs,ox:ox+cs]
            # resize to INP
            t=torch.from_numpy(img).permute(2,0,1)[None]
            img=torch.nn.functional.interpolate(t,size=(INP,INP),mode='bilinear',align_corners=False)[0].numpy()
            img=img.transpose(1,2,0)
            # boxes to crop coords
            if len(bx):
                bx=bx*STORE
                bx[:,[0,2]]=(bx[:,[0,2]]-ox)/cs; bx[:,[1,3]]=(bx[:,[1,3]]-oy)/cs
                bx=np.clip(bx,0,1)
                keep=(bx[:,2]-bx[:,0]>0.01)&(bx[:,3]-bx[:,1]>0.01)
                bx=bx[keep]; cl=cl[keep]
            if random.random()<0.5:
                img=img[:,::-1,:]; 
                if len(bx): bx[:,[0,2]]=1.0-bx[:,[2,0]]
            # colour jitter
            img=img*(random.uniform(0.8,1.25))
            img=img+random.uniform(-18,18)
            img=np.clip(img,0,255)
        else:
            t=torch.from_numpy(img).permute(2,0,1)[None]
            img=torch.nn.functional.interpolate(t,size=(INP,INP),mode='bilinear',align_corners=False)[0].numpy()
            img=img.transpose(1,2,0)
        img=(img/255.0-0.45)/0.25
        return torch.from_numpy(img.transpose(2,0,1).astype(np.float32)), torch.from_numpy(bx), torch.from_numpy(cl)

def build_targets(bx,cl,anchors):
    obj=np.zeros((A,S,S),dtype=np.float32)
    ign=np.zeros((A,S,S),dtype=np.float32)
    cls=np.zeros((A,S,S,NC),dtype=np.float32)
    reg=np.zeros((A,S,S,4),dtype=np.float32)
    if len(bx)==0: return obj,ign,cls,reg
    aw=anchors[:,0]; ah=anchors[:,1]
    for b,c in zip(bx,cl):
        cx=(b[0]+b[2])/2; cy=(b[1]+b[3])/2; w=(b[2]-b[0]); h=(b[3]-b[1])
        gx=cx*S; gy=cy*S
        ci=min(int(gx),S-1); cj=min(int(gy),S-1)
        bw=w*S; bh=h*S
        iw=np.minimum(bw,aw); ih=np.minimum(bh,ah)
        inter=iw*ih; uni=bw*bh+aw*ah-inter
        iou=inter/np.maximum(uni,1e-9)
        a=int(iou.argmax())
        # ignore other anchors that overlap well
        for a2 in range(A):
            if a2!=a and iou[a2]>0.6: ign[a2,cj,ci]=1.0
        obj[a,cj,ci]=1.0; ign[a,cj,ci]=0.0
        cls[a,cj,ci,c]=1.0
        reg[a,cj,ci]=[gx-ci,gy-cj,math.log(max(bw,1e-6)/aw[a]),math.log(max(bh,1e-6)/ah[a])]
    return obj,ign,cls,reg

def focal_loss(logits,target,alpha=0.25,gamma=2.0,mask=None):
    p=torch.sigmoid(logits)
    ce=torch.nn.functional.binary_cross_entropy_with_logits(logits,target,reduction='none')
    pt=p*target+(1-p)*(1-target)
    w=alpha*target+(1-alpha)*(1-target)
    l=w*(1-pt).pow(gamma)*ce
    if mask is not None: l=l*mask
    npos=torch.clamp((target*(mask if mask is not None else 1.0)).sum(),min=1.0)
    return l.sum()/npos

def decode(o,c,r,anchors):
    # o,c: (B,A,S,S) r:(B,A,S,S,4)
    B=o.shape[0]
    dev=o.device
    gy,gx=torch.meshgrid(torch.arange(S,device=dev),torch.arange(S,device=dev),indexing='ij')
    aw=torch.tensor(anchors[:,0],device=dev).view(1,A,1,1)
    ah=torch.tensor(anchors[:,1],device=dev).view(1,A,1,1)
    cx=(gx.view(1,1,S,S)+r[...,0])/S
    cy=(gy.view(1,1,S,S)+r[...,1])/S
    w=torch.exp(torch.clamp(r[...,2],-4,4))*aw/S
    h=torch.exp(torch.clamp(r[...,3],-4,4))*ah/S
    x1=cx-w/2; y1=cy-h/2; x2=cx+w/2; y2=cy+h/2
    return torch.stack([x1,y1,x2,y2],-1)

def ciou_loss(pred,tgt):
    px1,py1,px2,py2=pred.unbind(-1); tx1,ty1,tx2,ty2=tgt.unbind(-1)
    pw=(px2-px1).clamp(min=1e-6); ph=(py2-py1).clamp(min=1e-6)
    tw=(tx2-tx1).clamp(min=1e-6); th=(ty2-ty1).clamp(min=1e-6)
    pcx=px1+pw/2; pcy=py1+ph/2; tcx=tx1+tw/2; tcy=ty1+th/2
    iw=(torch.min(px2,tx2)-torch.max(px1,tx1)).clamp(min=0)
    ih=(torch.min(py2,ty2)-torch.max(py1,ty1)).clamp(min=0)
    inter=iw*ih; uni=pw*ph+tw*th-inter
    iou=inter/uni.clamp(min=1e-9)
    cw=(torch.max(px2,tx2)-torch.min(px1,tx1)).clamp(min=1e-6)
    ch=(torch.max(py2,ty2)-torch.min(py1,ty1)).clamp(min=1e-6)
    rho2=((pcx-tcx)**2+(pcy-tcy)**2)
    c2=cw**2+ch**2
    v=(4/math.pi**2)*(torch.atan(tw/th)-torch.atan(pw/ph))**2
    with torch.no_grad(): alpha=v/((1-iou)+v+1e-9)
    return (1-iou+(rho2/c2)+alpha*v).mean()

def nms(boxes,scores,iou_thr=0.45):
    if len(boxes)==0: return np.array([],dtype=int)
    x1,y1,x2,y2=boxes[:,0],boxes[:,1],boxes[:,2],boxes[:,3]
    areas=(x2-x1).clip(0)*(y2-y1).clip(0)
    order=scores.argsort()[::-1]; keep=[]
    while order.size>0:
        i=order[0]; keep.append(i)
        xx1=np.maximum(x1[i],x1[order[1:]]); yy1=np.maximum(y1[i],y1[order[1:]])
        xx2=np.minimum(x2[i],x2[order[1:]]); yy2=np.minimum(y2[i],y2[order[1:]])
        w=(xx2-xx1).clip(0); h=(yy2-yy1).clip(0)
        inter=w*h; ov=inter/(areas[i]+areas[order[1:]]-inter+1e-9)
        order=order[1:][ov<=iou_thr]
    return np.array(keep)
