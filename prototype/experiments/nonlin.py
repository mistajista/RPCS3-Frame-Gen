from exp import *
ip=fg.Interpolator()
for n in ("mspr_dust","mspr_corners","lap2_jungle","lap2_cars"):
    E=[];M=[];G=[]
    for fa,fm,fb in triplets(f"D:/FrameGen/frames/{n}",6):
        g=[cv2.cvtColor(cv2.imread(x),cv2.COLOR_BGR2GRAY) for x in (fa,fm,fb)]
        h,w=g[0].shape; gx,gy=np.meshgrid(np.arange(w,dtype=np.float32),np.arange(h,dtype=np.float32))
        f_ag=ip._flow(g[0],g[1]); f_gb=ip._flow(g[1],g[2]); fab=f_ag+ip._warp(f_gb,gx,gy,f_ag)
        top=slice(0,h//2)   # far scenery: reliable flow
        dev=np.linalg.norm(f_ag-0.5*fab,axis=2)
        E.append(np.median(dev[top])); M.append(np.median(np.linalg.norm(fab[top],axis=2)))
        G.append(np.median(f_ag[top],axis=0)-np.median(f_gb[top],axis=0))
    G=np.abs(np.array(G))
    print(f"{n:<14} far-scene: motion per 30fps step {np.mean(M):5.1f}px, midpoint off by {np.mean(E):4.1f}px median (worst {np.max(E):4.1f}), 1st-vs-2nd half step diff x {G[:,0].mean():.1f} y {G[:,1].mean():.1f}px")
