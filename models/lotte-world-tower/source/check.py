"""python check.py roblox.glb -> triangle and size limits, closed shape, symmetry, and how far the model is from the published figures"""
import sys, os, json, struct, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import tower, form
P = tower.parts(); bad = []
for k, (m, _) in P.items():
    f = np.cross(m.v[:, 1]-m.v[:, 0], m.v[:, 2]-m.v[:, 0])
    if ((f*m.n.mean(1)).sum(1) < 0).mean() > .001 or not np.isfinite(m.v).all(): bad.append(k)
v = np.concatenate([m.v.reshape(-1, 3) for m, _ in P.values()]); print('parts', len(P), 'triangles', sum(len(m.v) for m, _ in P.values()), 'faces turned round', bad)
p = np.concatenate([form.half(100.)[0], -form.half(100.)[0]]); p = np.vstack([p, p[:, ::-1]]); print('width at 100 m', np.ptp(p[:, 0]).round(1), '(plan: 71.8)  edge columns end at', P['Crown_Edges_A'][0].v[..., 2].max().round(1), ' glass ends at', P['Glass_Top_A'][0].v[..., 2].max().round(1))
for a in [k[:-2] for k in P if k.endswith('_A') and k[:-2]+'_B' in P and 'Sky_Deck' not in k]: d = np.abs(P[a+'_A'][0].v*[-1, -1, 1]-P[a+'_B'][0].v).max(); assert d < 1e-9, a
b = open(sys.argv[1], 'rb').read(); n = struct.unpack('<I', b[12:16])[0]; j = json.loads(b[20:20+n]); ac = j['accessors']; T = []
for m in j['meshes']:
    for q in m['primitives']: a = ac[q['attributes']['POSITION']]; T.append((ac[q['indices']]['count']//3, max(np.array(a['max'])-np.array(a['min'])), m['name'], a['count']))
print('file: meshes', len(T), ' most triangles', max(T)[0::2][:2], ' longest part m', max(t[1] for t in T).round(1), ' most corners', max(t[3] for t in T), ' height m', round(max(ac[q['attributes']['POSITION']]['max'][1] for m in j['meshes'] for q in m['primitives']), 2))
s = max(t[1] for t in T)/.28; print(f'longest part {s:.0f} studs: can be scaled {2048/s:.1f} times before the 2048 stud limit')
