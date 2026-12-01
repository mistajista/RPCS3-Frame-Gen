from exp import *

class Ground(fg.Interpolator):
    """Add a 'ground plane' motion candidate: fit a homography to the lower
    part of the frame and let each pixel pick DIS or plane motion by
    photometric cost."""
    def __init__(self, src="dis", init=False, **kw):
        super().__init__(**kw); self.src=src; self.init=init
        self.orb=cv2.ORB_create(3000, fastThreshold=10)
        self.bf=cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)

    def _fit_H(self, a, b, f):
        h,w=a.shape; y0=int(h*0.5)
        if self.src=="orb":
            m=np.zeros_like(a); m[y0:]=255
            ka,da=self.orb.detectAndCompute(a,m); kb,db=self.orb.detectAndCompute(b,m)
            if da is None or db is None or len(ka)<20 or len(kb)<20: return None
            mt=self.bf.match(da,db)
            if len(mt)<20: return None
            p=np.float32([ka[x.queryIdx].pt for x in mt]); q=np.float32([kb[x.trainIdx].pt for x in mt])
        else:
            ys,xs=np.mgrid[y0:h:8,0:w:8]; p=np.stack([xs.ravel(),ys.ravel()],1).astype(np.float32)
            v=f[ys.ravel(),xs.ravel()]; keep=np.linalg.norm(v,axis=1)>1.0
            p=p[keep]; q=p+v[keep]
            if len(p)<50: return None
        H,inl=cv2.findHomography(p,q,cv2.RANSAC,2.0)
        if H is None or inl.sum()<30: return None
        return H

    def _flow(self, ag, bg):
        f=super()._flow(ag,bg)
        H=self._fit_H(ag,bg,f)
        if H is None: return f
        h,w=ag.shape
        gx,gy=np.meshgrid(np.arange(w,dtype=np.float32),np.arange(h,dtype=np.float32))
        pts=np.stack([gx,gy],-1).reshape(-1,1,2)
        fh=(cv2.perspectiveTransform(pts,H).reshape(h,w,2)-np.stack([gx,gy],-1)).astype(np.float32)
        if self.init:
            # refine plane motion with DIS starting from it
            sw,sh=int(w*self.flow_scale),int(h*self.flow_scale)
            a_s=cv2.resize(ag,(sw,sh),interpolation=cv2.INTER_AREA); b_s=cv2.resize(bg,(sw,sh),interpolation=cv2.INTER_AREA)
            init=cv2.resize(fh,(sw,sh))*self.flow_scale
            d=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM); d.setUseInitialFlow(True)
            fr=d.calc(a_s,b_s,init.copy()); fh2=cv2.resize(fr,(w,h))/self.flow_scale
        cands=[f,fh]+([fh2] if self.init else [])
        costs=[cv2.blur(np.abs(ag.astype(np.float32)-self._warp(bg,gx,gy,c).astype(np.float32)),(9,9)) for c in cands]
        k=np.argmin(np.stack(costs),0).astype(np.uint8)
        k=cv2.medianBlur(k,5)
        out=f.copy()
        for i,c in enumerate(cands[1:],1): out[k==i]=c[k==i]
        return out
if __name__=="__main__":
    secs=[f"D:/FrameGen/frames/{n}" for n in ("mspr_start","mspr_dust","mspr_corners","mspr_water")]
    run("ground H from DIS", lambda: Ground("dis"), secs)
    run("ground H from ORB", lambda: Ground("orb"), secs)
    run("ground H from DIS + refine", lambda: Ground("dis", True), secs)
