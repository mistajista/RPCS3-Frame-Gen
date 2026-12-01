from exp import *
class Cheat(fg.Interpolator):
    def interpolate(self,a,b,t=0.5,gt=None):
        g=[cv2.cvtColor(x,cv2.COLOR_BGR2GRAY) for x in (a,gt,b)]
        h,w=g[0].shape; gx,gy=np.meshgrid(np.arange(w,dtype=np.float32),np.arange(h,dtype=np.float32))
        f_ag=super()._flow(g[0],g[1]); f_gb=super()._flow(g[1],g[2])
        f_bg=super()._flow(g[2],g[1]); f_ga=super()._flow(g[1],g[0])
        self.fab=f_ag+self._warp(f_gb,gx,gy,f_ag); self.fba=f_bg+self._warp(f_ga,gx,gy,f_bg)
        self.n=0
        return super().interpolate(a,b,t)
    def _flow(self,x,y):
        self.n+=1; return self.fab if self.n==1 else self.fba
ip=Cheat(); base=fg.Interpolator()
for n in ("mspr_dust","mspr_corners"):
    P=[];Q=[];B=[];E=[]
    for fa,fm,fb in triplets(f"D:/FrameGen/frames/{n}",6):
        a,gt,b=[cv2.imread(x) for x in (fa,fm,fb)]; h=a.shape[0]; bot=slice(h*2//3,None)
        o=ip.interpolate(a,b,gt=gt); P.append(fg.psnr(o,gt)); Q.append(fg.psnr(o[bot],gt[bot]))
        ag,bg=[cv2.cvtColor(x,cv2.COLOR_BGR2GRAY) for x in (a,b)]
        fd=base._flow(ag,bg); e=np.linalg.norm(fd-ip.fab,axis=2)
        E.append((np.median(e[:h//2]),np.median(e[bot]),np.median(np.linalg.norm(ip.fab[bot],axis=2))))
    E=np.array(E).mean(0)
    print(n,"true-ish flow thru normal pipeline: all %.2f bottom %.2f | DIS flow error median top %.1fpx bottom %.1fpx (motion %.1fpx)"%(np.mean(P),np.mean(Q),*E))
