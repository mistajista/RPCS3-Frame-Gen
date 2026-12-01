from exp import *
class Splat(fg.Interpolator):
    """Colour-only, but warp to time t by forward splatting like the depth
    path, using 'moves faster = closer' as a stand-in for depth."""
    def interpolate(self,a,b,t=0.5):
        h,w=a.shape[:2]; gx,gy=np.meshgrid(np.arange(w,dtype=np.float32),np.arange(h,dtype=np.float32))
        ag,bg=[cv2.cvtColor(x,cv2.COLOR_BGR2GRAY) for x in (a,b)]
        f_ab=self._flow(ag,bg); f_ba=self._flow(bg,ag)
        c_a=self._consistency(f_ab,f_ba,gx,gy); c_b=self._consistency(f_ba,f_ab,gx,gy)
        da=1.0/(1.0+np.linalg.norm(f_ab,axis=2)); db=1.0/(1.0+np.linalg.norm(f_ba,axis=2))
        out,trust=self._interpolate_depth(a,b,da.astype(np.float32),db.astype(np.float32),f_ab,f_ba,c_a,c_b,t,gx,gy)
        self.last_debug={"flow_ab":f_ab,"trust":trust}
        return np.clip(out+0.5,0,255).astype(np.uint8)
class CheatSplat(Splat):
    def interpolate(self,a,b,t=0.5,gt=None):
        g=[cv2.cvtColor(x,cv2.COLOR_BGR2GRAY) for x in (a,gt,b)]
        h,w=g[0].shape; gx,gy=np.meshgrid(np.arange(w,dtype=np.float32),np.arange(h,dtype=np.float32))
        F=fg.Interpolator._flow
        f_ag=F(self,g[0],g[1]); f_gb=F(self,g[1],g[2]); f_bg=F(self,g[2],g[1]); f_ga=F(self,g[1],g[0])
        self.q=[f_ag+self._warp(f_gb,gx,gy,f_ag), f_bg+self._warp(f_ga,gx,gy,f_bg)]
        return super().interpolate(a,b,t)
    def _flow(self,x,y): return self.q.pop(0)
if __name__=="__main__":
    secs=[f"D:/FrameGen/frames/{n}" for n in ("mspr_dust","mspr_corners")]
    run("splat, DIS flow", lambda: Splat(), secs)
    ip=CheatSplat()
    for n in secs:
        P=[]
        for fa,fm,fb in triplets(n,6):
            a,gt,b=[cv2.imread(x) for x in (fa,fm,fb)]; P.append(fg.psnr(ip.interpolate(a,b,gt=gt),gt))
        print("splat, true-ish flow",n,"%.2f"%np.mean(P))
