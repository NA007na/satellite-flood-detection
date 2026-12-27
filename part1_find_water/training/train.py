"""Training script for the ground U-Net, as it was run (26 rounds, best kept).

For reference only. It expects the images packed as .npy files and PyTorch.
Rounds 1-9 used an earlier 5-level version of the blurring and rounds 1-5 had
no JPEG 2000 examples. Round 18 was kept, by validation score.
"""
import numpy as np,torch,time,sys,os,torch.nn.functional as F
from net import UNet
torch.manual_seed(0);rng=np.random.default_rng(0);torch.set_num_threads(2)
X=np.load('train_x.npy',mmap_mode='r');Y=np.load('train_y.npy',mmap_mode='r');J=np.load('train_j.npy',mmap_mode='r');VX=np.load('valid_x.npy');VY=np.load('valid_y.npy')
EP=int(sys.argv[1]);LIM=float(sys.argv[2]);t0=time.time()
def degrade(x,lev):  # x B,2,H,W float codes; lev B,h,w in 0..5
    out=x.clone();L=F.interpolate(lev[:,None].float(),scale_factor=32.,mode='nearest')
    for l,k in((0,32),(1,16),(2,8),(3,4),(4,2)):
        m=F.interpolate(F.avg_pool2d(x,k),scale_factor=float(k),mode='nearest')
        out=torch.where(L==l,m,out)
    return out,L
def rlev(B,h):
    r=[]
    for _ in range(B):
        u=rng.random()
        if u<.15:a=np.full((h,h),5)
        elif u<.4:a=np.full((h,h),rng.integers(0,6))
        else:
            p=rng.dirichlet(np.array([1,1,1,.7,.4,.4]));a=rng.choice(6,(h,h),p=p)
        r.append(a)
    return torch.from_numpy(np.stack(r))
def inp(x,L): return torch.cat([(x-128)/50,L/5-.5],1)
net=UNet().to(memory_format=torch.channels_last);print(sum(p.numel() for p in net.parameters()))
opt=torch.optim.AdamW(net.parameters(),3e-3,weight_decay=1e-3);B=8;C=256;it=126
sch=torch.optim.lr_scheduler.OneCycleLR(opt,3e-3,total_steps=EP*it+1,pct_start=.15)
ep=0;best=0
if os.path.exists('ck.pt'):
    c=torch.load('ck.pt',weights_only=False);net.load_state_dict(c['n']);opt.load_state_dict(c['o']);sch.load_state_dict(c['s']);ep=c['e'];best=0;rng=np.random.default_rng(ep)
def val():
    net.eval();r={}
    with torch.no_grad():
        for l in(0,1,2,5):
            h=f=m=0
            for i in range(0,len(VX),4):
                x=torch.from_numpy(VX[i:i+4]).float();x,L=degrade(x,torch.full((len(x),16,16),l));p=(net(inp(x,L))[:,0]>0).numpy();y=VY[i:i+4]
                h+=(p&(y==1)).sum();f+=(p&(y==0)).sum();m+=(~p&(y==1)).sum()
            r[l]=h/(h+f+m)
    net.train();return r
while ep<EP:
    te=time.time();idx=np.tile(rng.permutation(252),4);ls=0
    for b in range(it):
        xs=[];ys=[];jp=rng.random(B)<.2
        for q,i in enumerate(idx[b*B:b*B+B]):
            a,c=rng.integers(0,(512-C)//32+1,2)*32;x=(J[rng.integers(4)] if jp[q] else X)[i,:,a:a+C,c:c+C];y=Y[i,a:a+C,c:c+C];k=rng.integers(4);x=np.rot90(x,k,(1,2));y=np.rot90(y,k)
            if rng.random()<.5:x=x[:,:,::-1];y=y[:,::-1]
            xs.append(x.copy());ys.append(y.copy())
        x=torch.from_numpy(np.stack(xs)).float();x=x+torch.randn(B,2,1,1)*6
        y=torch.from_numpy(np.stack(ys));x,L=degrade(x,torch.where(torch.from_numpy(jp)[:,None,None],5,rlev(B,C//32)))
        x=inp(x,L).to(memory_format=torch.channels_last);o=net(x)[:,0];w=(y>=0).float();t=(y==1).float()
        bce=(F.binary_cross_entropy_with_logits(o,t,reduction='none')*w).sum()/w.sum().clamp(min=1)
        p=torch.sigmoid(o)*w;dice=1-(2*(p*t).sum()+1)/(p.sum()+(t*w).sum()+1)
        loss=bce+dice;opt.zero_grad();loss.backward();opt.step();sch.step();ls+=loss.item()
        if ep==0 and b==5:print('it',(time.time()-te)/6,flush=True)
    ep+=1;v=val() if ep%3==0 or ep>=EP-4 else {}
    s=np.mean(list(v.values())) if v else 0
    if s>best:best=s;torch.save(net.state_dict(),'best.pt')
    torch.save(dict(n=net.state_dict(),o=opt.state_dict(),s=sch.state_dict(),e=ep,b=best),'ck.pt')
    print(ep,round(ls/it,3),{k:round(float(z),3) for k,z in v.items()},round(time.time()-te),flush=True)
    if time.time()-t0>LIM:break
