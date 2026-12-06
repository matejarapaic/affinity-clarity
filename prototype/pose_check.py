import json, sys, numpy as np
from PIL import Image
sys.path.insert(0,"/Users/matejarapaic/Desktop/Affinity/Affinity Clarity/prototype")
from lod_decoder import decode_level
tour="/Users/matejarapaic/Affinity Scan Studio Pro/viewer/faber-house-2026-05-06-172816-1"
V,C,T,origin=decode_level(tour,1)   # 6 cm level: denser for splatting
nodes=json.load(open(tour+"/nodes.json"))["nodes"]
W,H=900,450
def quat_R(q):
    w,x,y,z=q
    return np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],[2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],[2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])
def render(node,az_sign,R_mode):
    p=np.array([node["x"],node["y"],node["z"]])-origin
    R=quat_R(node["q"]); Rw2l=R.T if R_mode=="T" else R
    d=V-p; dist=np.linalg.norm(d,axis=1); ok=(dist>0.4)&(dist<30)
    d,dist,col=d[ok],dist[ok],C[ok]
    l=d@Rw2l.T
    az=np.arctan2(l[:,1],l[:,0]); el=np.arcsin(np.clip(l[:,2]/dist,-1,1))
    u=(0.5+az_sign*az/(2*np.pi))%1; v=np.clip(0.5-el/np.pi,0,.9999)
    idx=(v*H).astype(int)*W+(u*W).astype(int)%W
    o=np.argsort(-dist); img=np.zeros((W*H,3),np.float32); hit=np.zeros(W*H,bool)
    img[idx[o]]=col[o]; hit[idx[o]]=True
    return img.reshape(H,W,3),hit.reshape(H,W)
res=[]
for ni in [0,60,120,180]:
    n=nodes[ni]
    pano=np.asarray(Image.open(f"{tour}/{n['image']}").convert("RGB").resize((W,H)),np.float32)
    row={}
    for az in (-1,1):
        for rm in ("T","N"):
            img,hit=render(n,az,rm)
            # blur-insensitive score: compare coarse 8x8 block means where covered
            def blk(a): return a.reshape(H//15,15,W//15,15,-1).mean((1,3))
            hb=hit.reshape(H//15,15,W//15,15).mean((1,3))>0.3
            s=np.abs(blk(img*hit[...,None])[hb]/np.maximum(hb.sum()*0+1,1)-0).mean() if False else None
            hm=hit[...,None]
            bi=blk(img*hm)/np.maximum(blk(hm.astype(np.float32)),1e-3); bp=blk(pano)
            row[(az,rm)]=float(np.abs(bi[hb]-bp[hb]).mean()) if hb.sum()>50 else float("inf")
            if ni==60 and (az,rm)==min(row,key=row.get): pass
    print("node",ni,{f"az{k[0]},{k[1]}":round(v,1) for k,v in row.items()})
    best=min(row,key=row.get); res.append((ni,best,row[best]))
    if ni==60:
        img,hit=render(n,*best)
        Image.fromarray(np.concatenate([pano,img],0).astype(np.uint8)).save("posecheck_node60.png")
        print("best for node 60:",best)
print(res)
