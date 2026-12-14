import os,sys,glob,json,random,xml.etree.ElementTree as ET
import numpy as np
from PIL import Image
BASE='/downloads/rdd/india/India'
OUT='/downloads/rdd/work'
CLS={'D00':0,'D10':1,'D20':2,'D40':3}
S=288

def parse(xml):
    r=ET.parse(xml).getroot()
    f=r.find('filename').text
    boxes=[]
    for o in r.findall('object'):
        n=(o.find('name').text or '').strip()
        if n not in CLS: continue
        b=o.find('bndbox')
        x1=float(b.find('xmin').text);y1=float(b.find('ymin').text)
        x2=float(b.find('xmax').text);y2=float(b.find('ymax').text)
        boxes.append([x1,y1,x2,y2,CLS[n]])
    return f,boxes

if __name__=='__main__':
    mode=sys.argv[1]
    if mode=='meta':
        files=sorted(glob.glob(BASE+'/train/annotations/xmls/*.xml'))
        recs=[]
        for p in files:
            f,boxes=parse(p)
            recs.append({'f':f,'boxes':boxes})
        json.dump(recs,open(OUT+'/recs.json','w'))
        nb=sum(len(r['boxes']) for r in recs)
        print('images',len(recs),'with_boxes',sum(1 for r in recs if r['boxes']),'boxes',nb)
        # block split by sequential index
        def idx(f):
            return int(f.split('_')[1].split('.')[0])
        recs.sort(key=lambda r: idx(r['f']))
        BLOCK=25
        blocks={}
        for r in recs:
            blocks.setdefault(idx(r['f'])//BLOCK,[]).append(r)
        keys=sorted(blocks)
        random.Random(42).shuffle(keys)
        nval=max(1,int(len(keys)*0.15))
        valk=set(keys[:nval])
        split={}
        for k in keys:
            for r in blocks[k]:
                split[r['f']]='val' if k in valk else 'train'
        json.dump(split,open(OUT+'/split.json','w'))
        from collections import Counter
        c=Counter(split.values()); print('split',c,'blocks',len(keys),'valblocks',nval)
        print('val boxes',sum(len(r['boxes']) for r in recs if split[r['f']]=='val'))
        print('train boxes',sum(len(r['boxes']) for r in recs if split[r['f']]=='train'))
    elif mode=='pack':
        lo=int(sys.argv[2]); hi=int(sys.argv[3])
        recs=json.load(open(OUT+'/recs.json'))
        names=[r['f'] for r in recs]
        arr=np.lib.format.open_memmap(OUT+'/imgs.npy',mode='r+' if os.path.exists(OUT+'/imgs.npy') else 'w+',
                                      dtype=np.uint8,shape=(len(names),S,S,3)) if os.path.exists(OUT+'/imgs.npy') else None
        if arr is None:
            arr=np.lib.format.open_memmap(OUT+'/imgs.npy',mode='w+',dtype=np.uint8,shape=(len(names),S,S,3))
        for i in range(lo,min(hi,len(names))):
            p=os.path.join(BASE,'train/images',names[i])
            im=Image.open(p).convert('RGB').resize((S,S),Image.BILINEAR)
            arr[i]=np.asarray(im)
        arr.flush()
        print('packed',lo,hi,'of',len(names))
