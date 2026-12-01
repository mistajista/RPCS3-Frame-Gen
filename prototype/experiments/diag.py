from exp import *
ip=fg.Interpolator()
for n in ("mspr_dust","mspr_corners"):
    rows=[]
    for fa,fm,fb in triplets(f"D:/FrameGen/frames/{n}",6):
        g=[cv2.cvtColor(cv2.imread(x),cv2.COLOR_BGR2GRAY) for x in (fa,fm,fb)]
        h,w=g[0].shape; gx,gy=np.meshgrid(np.arange(w,dtype=np.float32),np.arange(h,dtype=np.float32))
        f_ag=ip._flow(g[0],g[1]); f_gb=ip._flow(g[1],g[2]); T=f_ag+ip._warp(f_gb,gx,gy,f_ag)
        D=ip._flow(g[0],g[2])
        r=[]
        for y0,y1 in ((.5,.6),(.6,.7),(.7,.8),(.8,.9)):
            s=slice(int(h*y0),int(h*y1)); t=T[s].reshape(-1,2); d=D[s].reshape(-1,2)
            mt=np.linalg.norm(t,axis=1); md=np.linalg.norm(d,axis=1)
            r+= [np.median(mt), np.median(md), np.median(np.linalg.norm(t-d,axis=1))]
        # homography fit on true-ish flow rows 50-80%: residual
        ys,xs=np.mgrid[int(h*.5):int(h*.8):8,0:w:8]; p=np.stack([xs.ravel(),ys.ravel()],1).astype(np.float32); q=p+T[ys.ravel(),xs.ravel()]
        H,inl=cv2.findHomography(p,q,cv2.RANSAC,1.5); r.append(inl.mean())
        rows.append(r)
    R=np.mean(rows,0)
    print(n); 
    for i,band in enumerate(("50-60%","60-70%","70-80%","80-90%")): print(f"  rows {band}: true {R[3*i]:5.1f}px  DIS {R[3*i+1]:5.1f}px  error {R[3*i+2]:5.1f}px")
    print(f"  plane model fits true motion (rows 50-80%, 1.5px): {R[-1]*100:.0f}% of points")
