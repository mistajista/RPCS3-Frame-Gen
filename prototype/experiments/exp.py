import sys, glob, os, time, cv2, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import framegen as fg

def triplets(root, step=4):
    out=[]
    for sd in sorted(glob.glob(os.path.join(root,"seg_*"))):
        f=sorted(glob.glob(os.path.join(sd,"*.png")))
        for i in range(0,len(f)-2,2*step): out.append((f[i],f[i+1],f[i+2]))
    return out

def run(name, make, secs):
    res=[]
    for s in secs:
        P=[];G=[];T=[]
        ip=make()
        for fa,fg_,fb in triplets(s):
            a,gt,b=[cv2.imread(x) for x in (fa,fg_,fb)]
            t0=time.perf_counter(); o=ip.interpolate(a,b); T.append(time.perf_counter()-t0)
            P.append(fg.psnr(o,gt)); h=gt.shape[0]; G.append(fg.psnr(o[h*2//3:],gt[h*2//3:]))
        res.append((np.mean(P),np.mean(G),np.mean(T)))
    r=np.array(res); print(f"{name:<28}"+"  ".join(f"{p:5.2f}/{g:5.2f}" for p,g,_ in r)+f"   mean {r[:,0].mean():.2f}/{r[:,1].mean():.2f}  {r[:,2].mean()*1000:.0f}ms", flush=True)
