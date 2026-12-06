# Push-on caps for 8 mm hose barbs (10 mm flare). Generates STL files with manifold3d + trimesh.
import manifold3d as m, trimesh, math
S = 128
def cyl(h, r, r2=None): return m.Manifold.cylinder(h, r, r if r2 is None else r2, S)

OD = 13.4; DEPTH = 14.0; TOP = 2.0; H = DEPTH + TOP
PLA_BORE, PLA_RIB_ID, PLA_RIBS = 9.4, 8.6, 12   # rib tips grip at PLA_RIB_ID
TPU_BORE = 8.5

def cap(bore, rib_id=None, n_ribs=0):
    body = cyl(H, OD / 2)
    for i in range(16):  # outer grip ribs
        body = body + m.Manifold.cube([0.8, 0.8, H - 1.0], True).translate([OD / 2, 0, (H - 1) / 2 + 0.5]).rotate([0, 0, i * 360 / 16])
    c = body - cyl(DEPTH + 1, bore / 2).translate([0, 0, TOP]) \
             - cyl(1.0, bore / 2, bore / 2 + 0.8).translate([0, 0, H - 1.0 + 0.001])
    if n_ribs:
        L = DEPTH - 1.2  # stop ribs below the mouth chamfer
        for i in range(n_ribs):
            rib = m.Manifold.cube([1.6, 1.6, L], True).rotate([0, 0, 45]).translate([bore / 2, 0, TOP + L / 2]).rotate([0, 0, i * 360 / n_ribs])
            c = c + rib
        c = c - cyl(DEPTH + 1, rib_id / 2).translate([0, 0, TOP])
    return c

def save(man, fn):
    mm = man.to_mesh(); t = trimesh.Trimesh(mm.vert_properties[:, :3], mm.tri_verts)
    assert t.is_watertight; t.export(fn); print(fn, t.bounds.round(2).tolist())

a = cap(PLA_BORE, PLA_RIB_ID, PLA_RIBS); b = cap(TPU_BORE)
save(a, 'barb_cap_PLA_PETG.stl'); save(b, 'barb_cap_TPU.stl')
save(a + a.translate([18, 0, 0]), 'barb_caps_x2_PLA_PETG.stl')
save(b + b.translate([18, 0, 0]), 'barb_caps_x2_TPU.stl')
for name, c in [('PLA', a), ('TPU', b)]:
    r = [math.hypot(*p) for poly in c.slice(8.0).to_polygons() for p in poly]
    print(name, 'inner diameter %.2f' % (2 * min(r)))
