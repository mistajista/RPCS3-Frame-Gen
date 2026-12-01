from exp import *

def block_search(a, b, rng=12, patch=7):
    """Brute-force search at low res: for every pixel and every shift in
    +-rng, cost = mean-removed abs difference over a patch. GPU-friendly
    (one pass per shift, all pixels in parallel)."""
    a=a.astype(np.float32); b=b.astype(np.float32)
    a=a-cv2.blur(a,(patch*2+1,)*2); b=b-cv2.blur(b,(patch*2+1,)*2)   # remove local brightness
    h,w=a.shape
    bp=cv2.copyMakeBorder(b,rng,rng,rng,rng,cv2.BORDER_REPLICATE)
    best=np.full((h,w),np.inf,np.float32); bx=np.zeros((h,w),np.float32); by=np.zeros((h,w),np.float32)
    for dy in range(-rng,rng+1):
        for dx in range(-rng,rng+1):
            c=cv2.blur(np.abs(a-bp[rng+dy:rng+dy+h,rng+dx:rng+dx+w]),(patch,patch))
            m=c<best; best[m]=c[m]; bx[m]=dx; by[m]=dy
    f=np.stack([bx,by],-1)
    f[...,0]=cv2.medianBlur(f[...,0],5); f[...,1]=cv2.medianBlur(f[...,1],5)
    return f

class Est(fg.Interpolator):
    def __init__(self, mode, coarsest=None, rng=12, **kw):
        super().__init__(**kw); self.mode=mode; self.rng=rng
        if coarsest is not None: self.dis.setCoarsestScale(coarsest)
    def _flow(self, ag, bg):
        h,w=ag.shape
        if self.mode=="dis": return super()._flow(ag,bg)
        sw,sh=int(w*self.flow_scale),int(h*self.flow_scale)
        a_s=cv2.resize(ag,(sw,sh),interpolation=cv2.INTER_AREA); b_s=cv2.resize(bg,(sw,sh),interpolation=cv2.INTER_AREA)
        # coarse search at 1/2 of flow res
        a4=cv2.resize(a_s,(sw//2,sh//2),interpolation=cv2.INTER_AREA); b4=cv2.resize(b_s,(sw//2,sh//2),interpolation=cv2.INTER_AREA)
        init=cv2.resize(block_search(a4,b4,self.rng),(sw,sh),interpolation=cv2.INTER_LINEAR)*2
        if self.mode=="bm": f=init
        else: f=self.dis.calc(a_s,b_s,init.copy())
        f=cv2.resize(f,(w,h),interpolation=cv2.INTER_LINEAR)/self.flow_scale
        return f
if __name__=="__main__":
    secs=[f"D:/FrameGen/frames/{n}" for n in ("mspr_start","mspr_dust","mspr_corners","mspr_water")]
    print("PSNR all/bottom-third: start dust corners water")
    run("DIS coarsest 3", lambda: Est("dis",3), secs)
    run("DIS coarsest 2", lambda: Est("dis",2), secs)
    run("block search only", lambda: Est("bm"), secs)
    run("block search + DIS", lambda: Est("bm+dis"), secs)
