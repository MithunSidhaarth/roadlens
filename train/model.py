import torch, torch.nn as nn, math

def sep(i,o,st=1):
    return nn.Sequential(
        nn.Conv2d(i,i,3,st,1,groups=i,bias=False), nn.BatchNorm2d(i), nn.SiLU(inplace=True),
        nn.Conv2d(i,o,1,1,0,bias=False), nn.BatchNorm2d(o), nn.SiLU(inplace=True))

class TinyDet(nn.Module):
    """Anchor-based single-stage detector, stride-8 head, depthwise-separable backbone."""
    def __init__(s,c=16,na=4,nc=4):
        super().__init__()
        s.na=na; s.nc=nc
        s.b=nn.Sequential(sep(3,c,2),sep(c,c*2,2),sep(c*2,c*4,2),sep(c*4,c*4,1),sep(c*4,c*4,1))
        s.o=nn.Conv2d(c*4,na,1)
        s.c=nn.Conv2d(c*4,na*nc,1)
        s.r=nn.Conv2d(c*4,na*4,1)
    def forward(s,x):
        f=s.b(x)
        return s.o(f), s.c(f), s.r(f)
