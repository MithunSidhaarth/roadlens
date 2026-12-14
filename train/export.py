import sys,json,numpy as np,torch
sys.path.insert(0,'/downloads/rdd/work')
from model import TinyDet
from det import A,NC
W='/downloads/rdd/work'
m=TinyDet(c=20,na=A,nc=NC)
ck=torch.load(W+'/ckpt.pt',map_location='cpu',weights_only=False)
m.load_state_dict(ck['model']); m.eval()
def fold(conv,bn):
    w=conv.weight.detach().numpy().astype(np.float64)
    g=bn.weight.detach().numpy(); b=bn.bias.detach().numpy()
    mu=bn.running_mean.detach().numpy(); var=bn.running_var.detach().numpy(); eps=bn.eps
    s=g/np.sqrt(var+eps)
    w=w*s.reshape(-1,1,1,1)
    b=b-mu*s
    return w.astype(np.float32), b.astype(np.float32)
layers=[]
for blk in m.b:
    dw,bn1,pw,bn2 = blk[0],blk[1],blk[3],blk[4]
    w1,b1=fold(dw,bn1); w2,b2=fold(pw,bn2)
    layers.append({'k':'dw','s':dw.stride[0],'c':w1.shape[0],'w':w1.reshape(-1).tolist(),'b':b1.tolist()})
    layers.append({'k':'pw','c':w2.shape[0],'w':w2[:,:,0,0].reshape(-1).tolist(),'b':b2.tolist()})
heads={}
for name,conv in [('obj',m.o),('cls',m.c),('reg',m.r)]:
    w=conv.weight.detach().numpy()[:,:,0,0].astype(np.float32)
    b=conv.bias.detach().numpy().astype(np.float32)
    heads[name]={'o':w.shape[0],'i':w.shape[1],'w':w.reshape(-1).tolist(),'b':b.tolist()}
anchors=json.load(open(W+'/anchors.json'))
out={'input':256,'stride':32,'S':32,'A':A,'NC':NC,'anchors':anchors,'layers':layers,'heads':heads,
     'classes':['D00','D10','D20','D40'],'step':ck.get('step')}
json.dump(out,open('/downloads/rdd/web/js/model.json','w'))
print('wrote model.json', round(len(json.dumps(out))/1024,1),'KB, step',ck.get('step'))
# dump reference logits for parity check
from PIL import Image
recs=json.load(open(W+'/recs.json'))
files=[r['f'] for r in recs if r['boxes']][:3]
ref=[]
for i,f in enumerate(files):
    im=Image.open('/downloads/rdd/india/India/train/images/'+f).convert('RGB').resize((256,256),Image.BILINEAR)
    im.save(W+'/ref%d.png'%i)
    open(W+'/ref%d.bin'%i,'wb').write(np.ascontiguousarray((np.asarray(im,dtype=np.float32)/255.0-0.45)/0.25).transpose(2,0,1).astype(np.float32).tobytes())
    x=(np.asarray(im,dtype=np.float32)/255.0-0.45)/0.25
    t=torch.from_numpy(x.transpose(2,0,1))[None]
    with torch.no_grad(): po,pc,pr=m(t)
    ref.append({'file':f,'png':'ref%d.png'%i,
                'obj':po.numpy().reshape(-1)[:8].tolist(),
                'cls':pc.numpy().reshape(-1)[:8].tolist(),
                'reg':pr.numpy().reshape(-1)[:8].tolist(),
                'objsum':float(po.sum()),'clssum':float(pc.sum()),'regsum':float(pr.sum())})
json.dump(ref,open(W+'/ref.json','w'))
print('ref dumped',[r['file'] for r in ref])
