from est import *
base=fg.Interpolator(); new=Est("bm+dis")
E=[]
for fa,fm,fb in triplets("D:/FrameGen/frames/mspr_dust",6):
    g=[cv2.cvtColor(cv2.imread(x),cv2.COLOR_BGR2GRAY) for x in (fa,fm,fb)]
    h,w=g[0].shape; gx,gy=np.meshgrid(np.arange(w,dtype=np.float32),np.arange(h,dtype=np.float32))
    f_ag=base._flow(g[0],g[1]); f_gb=base._flow(g[1],g[2]); T=f_ag+base._warp(f_gb,gx,gy,f_ag)
    s=slice(int(h*.6),int(h*.8))
    E.append([np.median(np.linalg.norm((F-T)[s],axis=2)) for F in (base._flow(g[0],g[2]), new._flow(g[0],g[2]))])
print("rows 60-80%% median flow error: DIS %.1fpx, block search + DIS %.1fpx"%tuple(np.mean(E,0)))
