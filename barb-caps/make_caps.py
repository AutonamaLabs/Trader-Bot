import manifold3d as m, numpy as np, trimesh, sys
S=128
def cyl(h,r,r2=None): return m.Manifold.cylinder(h,r,r if r2 is None else r2,S)
OD=13.4; DEPTH=12.0; TOP=2.0; H=DEPTH+TOP
def cap(bore, ribs):
    body=cyl(H,OD/2)
    # grip ribs on outside
    for i in range(16):
        a=i*360/16
        body=body+m.Manifold.cube([0.8,0.8,H-1.0],True).translate([OD/2,0,(H-1)/2+0.5]).rotate([0,0,a])
    # bore from open end (printed closed-top on bed: bore starts at z=TOP)
    hole=cyl(DEPTH+1,bore/2).translate([0,0,TOP])
    cham=cyl(1.0,bore/2,bore/2+0.8).translate([0,0,H-1.0+0.001])
    c=body-hole-cham
    if ribs:
        rr=bore/2
        for i in range(6):
            rib=m.Manifold.cube([1.2,1.0,DEPTH-1.5],True).rotate([0,0,45]).translate([rr,0,TOP+(DEPTH-1.5)/2]).rotate([0,0,i*60])
            c=c+rib
        c=c-cyl(DEPTH,9.6/2).translate([0,0,TOP])  # trim ribs to 9.6 effective ID
    return c
def save(man,fn):
    mm=man.to_mesh(); t=trimesh.Trimesh(mm.vert_properties[:,:3],mm.tri_verts)
    assert t.is_watertight; t.export(fn); print(fn,t.bounds.round(2).tolist())
out='/home/user/Trader-Bot/barb-caps/'
a=cap(10.4,True); b=cap(9.5,False)
save(a,out+'barb_cap_PLA_PETG.stl'); save(b,out+'barb_cap_TPU.stl')
save(a+a.translate([18,0,0]),out+'barb_caps_x2_PLA_PETG.stl')
save(b+b.translate([18,0,0]),out+'barb_caps_x2_TPU.stl')
import math
for name,c in [('PLA',a),('TPU',b)]:
    pts=[p for poly in c.slice(8.0).to_polygons() for p in poly]
    r=[math.hypot(*p) for p in pts]
    print(name,'inner diameter min %.2f, outer max %.2f'%(2*min(r),2*max(r)))
