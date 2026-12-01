from plane import *
base=fg.Interpolator(debug=True); new=Plane(debug=True)
fa,fm,fb=triplets("D:/FrameGen/frames/mspr_dust",6)[4]
a,gt,b=[cv2.imread(x) for x in (fa,fm,fb)]; h=a.shape[0]
o1=base.interpolate(a,b); t1=base.last_debug["trust"]; o2=new.interpolate(a,b); t2=new.last_debug["trust"]
bl=((a.astype(np.uint16)+b)//2).astype(np.uint8)
s=slice(int(h*.55),int(h*.85)); c=slice(200,1080)
print("bottom PSNR base %.2f plane %.2f blend %.2f | mean trust rows55-85: base %.2f plane %.2f"%(fg.psnr(o1[s],gt[s]),fg.psnr(o2[s],gt[s]),fg.psnr(bl[s],gt[s]),t1[s].mean(),t2[s].mean()))
tiles=[fg.label(x[s,c],n) for x,n in ((gt,"real"),(bl,"blend"),(o1,"current"),(o2,"plane pre-warp"))]
cv2.imwrite(f"{sys.argv[1]}",np.vstack(tiles))
