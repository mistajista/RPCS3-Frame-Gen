from exp import *

class Plane(fg.Interpolator):
    """Ground-plane pre-warp: fit a homography to motion of the mid-ground
    (where DIS is reliable), warp B by it so the near ground's stretch is
    undone, measure the small leftover motion with DIS, and combine."""
    def __init__(self, rows=(0.5,0.65), iters=2, pick=True, **kw):
        super().__init__(**kw); self.rows=rows; self.iters=iters; self.pick=pick
    def _fitH(self, f, h, w, y0, y1, thr=1.0):
        ys,xs=np.mgrid[int(h*y0):int(h*y1):6,0:w:6]
        p=np.stack([xs.ravel(),ys.ravel()],1).astype(np.float32); q=p+f[ys.ravel(),xs.ravel()]
        H,inl=cv2.findHomography(p,q,cv2.RANSAC,thr)
        return H if H is not None and inl.sum()>50 else None
    def _flow(self, ag, bg):
        h,w=ag.shape; f0=super()._flow(ag,bg)
        gx,gy=np.meshgrid(np.arange(w,dtype=np.float32),np.arange(h,dtype=np.float32))
        grid=np.stack([gx,gy],-1)
        f=f0; y1=self.rows[1]
        for it in range(self.iters):
            H=self._fitH(f,h,w,self.rows[0],y1)
            if H is None: break
            fh=cv2.perspectiveTransform(grid.reshape(-1,1,2),H).reshape(h,w,2)-grid
            bw=self._warp(bg,gx,gy,fh)                 # B pulled back by the plane motion
            r=super()._flow(ag,bw)                     # leftover motion A -> warped B
            f=r+self._warp(fh,gx,gy,r)                 # compose: plane motion at x+r
            y1=0.85
        if f is f0 or not self.pick: return f
        cost=lambda F: cv2.blur(np.abs(ag.astype(np.float32)-self._warp(bg,gx,gy,F).astype(np.float32)),(5,5))
        z=np.zeros_like(f0); C=np.stack([cost(f0),cost(f),cost(z)+0.5])
        k=cv2.medianBlur(np.argmin(C,0).astype(np.uint8),5)
        out=np.where((k==1)[...,None],f,f0); out[k==2]=0
        return out.astype(np.float32)
if __name__=="__main__":
    secs=[f"D:/FrameGen/frames/{n}" for n in ("mspr_start","mspr_dust","mspr_corners","mspr_water")]
    run("plane prewarp + static", lambda: Plane(), secs)
    run("baseline", lambda: fg.Interpolator(), [f"D:/FrameGen/frames/{n}" for n in ("lap2_bridge","lap2_cars")])
    run("plane prewarp + static", lambda: Plane(), [f"D:/FrameGen/frames/{n}" for n in ("lap2_bridge","lap2_cars")])
