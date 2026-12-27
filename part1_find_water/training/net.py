"""The U-Net used by the ground station."""
import torch,torch.nn as nn
def cb(i,o): return nn.Sequential(nn.Conv2d(i,o,3,padding=1,bias=False),nn.BatchNorm2d(o),nn.ReLU(True),nn.Conv2d(o,o,3,padding=1,bias=False),nn.BatchNorm2d(o),nn.ReLU(True))
class UNet(nn.Module):
    def __init__(s,c=(12,24,48,96,128),i=3):
        super().__init__();s.d=nn.ModuleList([cb(a,b) for a,b in zip((i,)+c[:-1],c)])
        s.u=nn.ModuleList([cb(a+b,b) for a,b in zip(c[:0:-1],c[-2::-1])]);s.o=nn.Conv2d(c[0],1,1)
        s.p=nn.MaxPool2d(2)
    def forward(s,x):
        k=[]
        for j,m in enumerate(s.d):
            x=m(x if j==0 else s.p(x));k.append(x)
        k.pop()
        for m in s.u:
            x=m(torch.cat([nn.functional.interpolate(x,scale_factor=2.,mode='nearest'),k.pop()],1))
        return s.o(x)
