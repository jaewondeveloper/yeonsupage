"""python check_open.py car.blend -> do door and hatch touch anything, closed and on the way up? (right door and hatch; seals, strikers and hinge pins may touch)"""
import bpy, sys, os, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import opening
from mathutils.bvhtree import BVHTree
from scipy.spatial.transform import Rotation
bpy.ops.wm.open_mainfile(filepath=sys.argv[1]); M = {}; total = 0
for o in bpy.data.objects:
    if o.type != 'MESH' or o.name.endswith('_L'): continue
    g = o
    while g.parent and g.parent.parent: g = g.parent
    n = len(o.data.vertices); v = np.empty(3*n); o.data.vertices.foreach_get('co', v); W = np.array(o.matrix_world); o.data.calc_loop_triangles(); f = np.empty(3*len(o.data.loop_triangles), int); o.data.loop_triangles.foreach_get('vertices', f); M[o.name] = (g.name, v.reshape(-1, 3)@W[:3, :3].T+W[:3, 3], f.reshape(-1, 3))
T = lambda v, f: BVHTree.FromPolygons(v.tolist(), f.tolist())
for grp, o, u, deg in (('Door_R', opening.DOOR_O, opening.DOOR_U/np.linalg.norm(opening.DOOR_U), opening.DOOR_DEG), ('Hatch', opening.HATCH_O, np.array([0, -1., 0]), opening.HATCH_DEG)):
    still = {n: (T(v, f), v.min(0), v.max(0)) for n, (g, v, f) in M.items() if g != grp and 'striker' not in n and 'seal' not in n and 'strut' not in n}; hits = {}
    for a in [x for x in (0, .5, 1, 2, 4, 7, 11, 16, 24, 34, 45, 58, 75) if x <= deg]:
        R = Rotation.from_rotvec(u*np.radians(a)).as_matrix()
        for n, (g, v, f) in M.items():
            if g != grp or 'strut' in n: continue
            w = (v-o)@R.T+o; lo, hi = w.min(0), w.max(0); t = None
            for m, (b, l, h) in still.items():
                if (lo > h).any() or (l > hi).any() or ('hinge' in n and m.split('_')[0] != 'Fender' and m not in ('Roof_panel', 'Body_uniside_R')): continue
                t = t or T(w, f); q = t.overlap(b)
                if q: p = w[f[[i for i, _ in q]]].reshape(-1, 3); hits.setdefault((n, m), []).append((a, len(q), p.min(0).round(2).tolist(), p.max(0).round(2).tolist()))
    for (n, m), k in hits.items(): j = max(k, key=lambda x: x[1]); print(f'{n} x {m}: at {[x[0] for x in k]} deg, most {j[1]} faces at {j[0]} deg, {j[2]} .. {j[3]}')
    total += len(hits)
print('contacts:', total)
for a, b in (('Hatch_strut_ball_R', 'Hatch_inner_trim'), ('Hatch_strut_ball_R', 'Hatch_strut_rod_R'), ('Body_strut_ball_R', 'Body_hatch_frame'), ('Body_strut_ball_R', 'Struts_strut_cylinder_R'), ('Hatch_hinge_arm_R', 'Hatch_inner_trim'), ('Hatch_hinge_arm_R', 'Body_hatch_hinge_R'), ('Door_hinge_arm_R', 'Door_card_R'), ('Door_hinge_arm_R', 'Door_hinge_pin_R'), ('Door_hinge_pin_R', 'Body_hinge_base_R')):
    p, q = (T(*M[n][1:]) for n in (a, b)); print('joined ' if p.overlap(q) else 'LOOSE  ', a, '-', b)
