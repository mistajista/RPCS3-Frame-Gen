from exp import *
ip=fg.Interpolator()
for n in ("mspr_dust","mspr_corners"):
    P=[];Q=[];R=[]
    for fa,fm,fb in triplets(f"D:/FrameGen/frames/{n}",6):
        a,gt,b=[cv2.imread(x) for x in (fa,fm,fb)]
        g=[cv2.cvtColor(x,cv2.COLOR_BGR2GRAY) for x in (a,gt,b)]
        h,w=g[0].shape; gx,gy=np.meshgrid(np.arange(w,dtype=np.float32),np.arange(h,dtype=np.float32))
        fta=ip._flow(g[1],g[0]); ftb=ip._flow(g[1],g[2])     # cheating: flow from the real middle frame
        aw=ip._warp(a,gx,gy,fta); bw=ip._warp(b,gx,gy,ftb)
        o=((aw.astype(np.float32)+bw)/2+.5).astype(np.uint8)
        bot=slice(h*2//3,None)
        P.append(fg.psnr(o,gt)); Q.append(fg.psnr(o[bot],gt[bot])); R.append(fg.psnr(aw[bot],gt[bot]))
    print(n,"oracle all %.2f bottom %.2f  (A-only warp bottom %.2f)"%(np.mean(P),np.mean(Q),np.mean(R)))
