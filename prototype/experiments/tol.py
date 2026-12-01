from exp import *
def tol_psnr(o,gt,m=16):
    a=cv2.cvtColor(o,cv2.COLOR_BGR2GRAY).astype(np.float32); b=cv2.cvtColor(gt,cv2.COLOR_BGR2GRAY).astype(np.float32)
    h=a.shape[0]; (dx,dy),_=cv2.phaseCorrelate(a[:h//2],b[:h//2]); dx,dy=np.clip([dx,dy],-6,6)
    M=np.float32([[1,0,dx],[0,1,dy]]); s=cv2.warpAffine(o,M,(o.shape[1],h),borderMode=cv2.BORDER_REPLICATE)
    return fg.psnr(s[m:-m,m:-m],gt[m:-m,m:-m]), np.hypot(dx,dy)
ip=fg.Interpolator()
for n in ("mspr_dust","mspr_corners","lap2_jungle","lap2_cars"):
    R=[]
    for fa,fm,fb in triplets(f"D:/FrameGen/frames/{n}",6):
        a,gt,b=[cv2.imread(x) for x in (fa,fm,fb)]
        bl=((a.astype(np.uint16)+b)//2).astype(np.uint8); o=ip.interpolate(a,b)
        R.append([fg.psnr(bl,gt),tol_psnr(bl,gt)[0],fg.psnr(o,gt),*tol_psnr(o,gt)])
    r=np.mean(R,0); print(f"{n:<14} blend {r[0]:.2f} -> {r[1]:.2f} tolerant | interp {r[2]:.2f} -> {r[3]:.2f} tolerant (avg global offset {r[4]:.1f}px)")
