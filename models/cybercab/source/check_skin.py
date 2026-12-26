"""python check_skin.py car.blend -> small flaws on the visible skin: pieces that lie off the true surface or point the wrong way, listed as spots"""
import bpy, sys, os, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import shape as SH
from scipy.spatial import cKDTree
bpy.ops.wm.open_mainfile(filepath=sys.argv[1]); names = ['Hood_skin', 'Fender_skin_R', 'Door_skin_R', 'Body_uniside_R', 'Roof_panel', 'Hatch_skin', 'Hatch_tail_panel', 'BumperFront_skin', 'Windscreen_glass', 'Windscreen_frit', 'Door_window_glass_R', 'Door_window_frit_R', 'Door_window_sail_R', 'Body_quarter_glass_R', 'BumperFront_lower', 'BumperRear_skin', 'Body_sill_R', 'Lightbar_cover']
total = 0; spots = []
for n in names:
    o = bpy.data.objects.get(n)
    if o is None: print('missing', n); continue
    m = o.data; v = np.empty(len(m.vertices)*3); m.vertices.foreach_get('co', v); v = v.reshape(-1, 3)+np.array(o.matrix_world.translation); f = np.empty(len(m.loops), int); m.loops.foreach_get('vertex_index', f); f = f.reshape(-1, 3); c_n = np.empty(len(m.loops)*3); m.corner_normals.foreach_get('vector', c_n); c_n = c_n.reshape(-1, 3, 3)
    v[:, 1] = np.abs(v[:, 1]) if n.endswith('_R') else v[:, 1]; p = v[f]; k = p[:, :, 1].min(1) >= -1e-6; f, p, c_n = f[k], p[k], c_n[k]
    e = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), 1); c = p.mean(1); g = np.cross(p[:, 1]-p[:, 0], p[:, 2]-p[:, 0]); a = np.linalg.norm(g, axis=1)/2; g /= np.maximum(2*a, 1e-15)[:, None]; F = SH.field(*c.T); t = SH.nrm(c)
    base = np.median(F[np.abs(F) < .004]); L = np.linalg.norm(p-p[:, [1, 2, 0]], axis=2).max(1); h = 2*a/np.maximum(L, 1e-9)          # h: height of the triangle; needles do not show
    skin = (np.abs(F-base) < .0045) & ((c_n*t[:, None]).sum(2).min(1) > .80) & (h > 2.5e-4); cr = SH.sharp(c); ang = np.degrees(np.arccos(np.clip((g*t).sum(1), -1, 1))); shade = np.degrees(np.arccos(np.clip((c_n*t[:, None]).sum(2).min(1), -1, 1)))
    bad = skin & (cr > .012) & ((np.abs(F-base) > 5e-4) | (ang > 9) | (shade > 14)) & (a > 2e-7); total += bad.sum(); q = c[bad]
    if not len(q): continue
    left = np.ones(len(q), bool); w = a[bad]
    while left.any():
        i = np.nonzero(left)[0][w[left].argmax()]; j = left & (np.linalg.norm(q-q[i], axis=1) < .03); spots.append((w[j].sum()*1e6, n, q[i].round(3).tolist(), int(j.sum()), round(float(np.abs(F[bad][j]-base).max()*1e3), 2), round(float(ang[bad][j].max()), 1), round(float(shade[bad][j].max()), 1))); left &= ~j
print('flawed pieces', total, 'in spots', len(spots)); [print('%7.1f mm2  %-22s %s  pieces %d  off %.2f mm  tilt %.0f  shade %.0f deg' % s) for s in sorted(spots, reverse=True)[:60]]
