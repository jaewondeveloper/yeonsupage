"""python check_crumbs.py car.blend -> loose slivers left over from a cut: tiny pieces lying away from the rest of their part"""
import bpy, sys, numpy as np
from scipy.sparse import coo_matrix; from scipy.sparse.csgraph import connected_components; from scipy.spatial import cKDTree
bpy.ops.wm.open_mainfile(filepath=sys.argv[1]); bad = 0
for o in bpy.data.objects:
    if o.type != 'MESH' or o.name.endswith('_L'): continue
    m = o.data; n = len(m.vertices); v = np.empty(3*n); m.vertices.foreach_get('co', v); v = v.reshape(-1, 3); m.calc_loop_triangles(); f = np.empty(3*len(m.loop_triangles), int); m.loop_triangles.foreach_get('vertices', f); f = f.reshape(-1, 3); _, w = np.unique(np.round(v, 5), axis=0, return_inverse=True); w = w.ravel()[f]; k = w.max()+1
    c, l = connected_components(coo_matrix((np.ones(2*len(w)), (np.r_[w[:, 0], w[:, 1]], np.r_[w[:, 1], w[:, 2]])), (k, k)), False)
    if c < 2: continue
    p = v[f]; A = np.linalg.norm(np.cross(p[:, 1]-p[:, 0], p[:, 2]-p[:, 0]), axis=1)/2; q = l[w[:, 0]]; T = np.bincount(q, A, c)
    for i in np.nonzero((T > 0) & (T < .004*T.max()))[0]:
        a = v[f[q == i]].reshape(-1, 3); r = v[f[q != i]].reshape(-1, 3); d = cKDTree(r[::3]).query(a)[0].min()
        if d > .03: bad += 1; print(f'{o.name}: {T[i]*1e4:.2f} cm2, {d*100:.0f} cm away, at {(a.mean(0)+np.array(o.matrix_world.translation)).round(2).tolist()}')
print('crumbs:', bad)
