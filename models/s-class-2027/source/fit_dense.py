"""Dense photo fit: ~1700 sub-pixel silhouette points (contours.json) -> surface correction splines + cameras."""
import json, time, numpy as np, shape, cams, os
from scipy.optimize import least_squares
P = {k: np.array(v) for k, v in json.load(open('contours.json')).items()}; VS = list(P); Q0 = cams.load()
if os.path.exists('shape_fit.json'): pass
shape.T.setdefault('rp', 2.)
[setattr(c, 'g', None) for c in shape.CURVES.values()]                 # solve on the unfaired curves
CK = [k for k in shape.CURVES if k != 'SEC']; TK = [k for k in shape.T if k not in ('kr',)]; TS = dict(ta=.04, tb=.04, tp=.6, tz=.02, hs=.12, gb=.02, wt=.02, er=.02, na=.04, nb=.04, np=.6, nz=.02, g1=.08, g2=.12, re=.02, cw=.01, rc=.02, fc=.06, bc=.06, rp=.8, dish=.003)
QS = dict(side=np.array([.05, .12, .03, .004, .004, .003, .03]), front=np.array([.10, .12, .06, .006, .010, .003, .03]), rear=np.array([.25, .12, .20, .010, .030, .004, .10])); HUB = [((0, -.90, .366), (344.6, 682.)), ((3.216, -.905, .366), (1121.4, 677.6))]
c0 = {k: shape.CURVES[k].d.copy() for k in CK}; t0 = {k: shape.T[k] for k in TK}; SC = .012
nq = 21; nt = len(TK); sizes = [len(c0[k]) for k in CK]; N = nq+nt+sum(sizes)
# heights of features that are visible both from the rear and from the side: rear pixels <-> side pixels
TIE = [((1000, 530.5), (1341, 532)), ((1086, 526), (1326, 534.5)), ((1130, 523.5), (1303, 537.5)), ((1150, 687), (1368, 604)), ((1150, 757.5), (1368, 639)), ((1140, 592), (1346, 558))]
def cast(q, v, px):
    M = cams.R3(*q[v][3:6])@cams.BASE[v]; d = np.append((np.array(px)-[750, 500])/(1000*q[v][6]), 1)@M; return q[v][:3], d/np.linalg.norm(d)
def first(q, v, px):
    o, d = cast(q, v, px); t = np.linspace(3, 11, 1600); f = shape.field(*(o+d*t[:, None]).T); return t[(f < 0).argmax()]
def apply(u):
    q = {v: Q0[v]+u[7*i:7*i+7]*QS[v] for i, v in enumerate(VS)}
    for k, a in zip(TK, u[nq:nq+nt]): shape.T[k] = t0[k]+a*TS.get(k, .02)
    shape.T['re'] = max(shape.T['re'], .015); shape.T['kr'] = max(shape.T['kr'], 0); o = nq+nt
    for k, n in zip(CK, sizes): shape.CURVES[k].set(c0[k]+u[o:o+n]*SC); o += n
    return q
def rays(q, v):
    M = cams.R3(*q[3:6])@cams.BASE[v]; d = np.column_stack([(P[v]-[750, 500])/(1000*q[6]), np.ones(len(P[v]))])@M; return q[:3], d/np.linalg.norm(d, axis=1)[:, None]
def closest(q, tt):
    r = []; 
    for v in VS:
        o, d = rays(q[v], v); p = o+d[:, None]*tt[v][..., None]; r.append(shape.field(*np.moveaxis(p, -1, 0)))
    return r
def wide(q): 
    t = np.linspace(3.2, 13, 400); f = closest(q, {v: np.repeat(t[None], len(P[v]), 0) for v in VS}); return {v: t[a.argmin(1)] for v, a in zip(VS, f)}
u = np.zeros(N); t1 = time.time()
def soft(a):   # sub-sample minimum by parabola
    i = np.clip(a.argmin(1), 1, a.shape[1]-2); k = np.arange(len(a)); x, y, z = a[k, i-1], a[k, i], a[k, i+1]; den = np.maximum(x-2*y+z, 1e-9); return np.where(den > 1e-8, y-(x-z)**2/(8*den), y)
for it in range(int(__import__('sys').argv[1]) if len(__import__('sys').argv) > 1 else 3):
    q = apply(u); tc = wide(q); w = np.linspace(-.35, .35, 27); tt = {v: tc[v][:, None]+w for v in VS}
    th = [(first(q, 'rear', a), first(q, 'side', b)) for a, b in TIE]
    def tie(q):
        r = []
        for (a, b), (ta, tb) in zip(TIE, th): (o, d), (p, e) = cast(q, 'rear', a), cast(q, 'side', b); r.append((o+d*ta)[2]-(p+e*tb)[2])
        return np.array(r)
    def res(u):
        q = apply(u); r = np.concatenate([soft(a) for a in closest(q, tt)]); h = np.concatenate([(cams.project('side', q['side'], a)-b)*.004 for a, b in HUB])
        reg = u*.0035; reg[nq+nt+sum(sizes[:CK.index('NOSEZ')])] *= 6; o = nq+nt; sm = []
        for n in sizes: sm.append(np.diff(u[o:o+n], 2)*.0030); o += n
        return np.r_[r*(1700/len(r))**.5*.25, tie(q)*1.6, h*3, reg*.5, np.concatenate(sm)]
    s = least_squares(res, u, loss='soft_l1', f_scale=.0015, max_nfev=6, method='trf'); u = s.x; q = apply(u); r = [soft(a) for a in closest(q, tt)]
    print(it, round(time.time()-t1, 1), 's', {v: (round(1000*float(np.sqrt((a**2).mean())), 2), round(1000*float(np.percentile(np.abs(a), 95)), 2)) for v, a in zip(VS, r)}, 'tie mm', (1000*tie(q)).round(0), flush=True)
json.dump({k: v.tolist() for k, v in q.items()}, open(cams.F, 'w')); json.dump(dict(T=shape.T, curves={k: c.d.tolist() for k, c in shape.CURVES.items()}), open('shape_fit.json', 'w'))
for v, a in zip(VS, r):
    b = np.abs(a) > .005
    if b.any(): print(v, 'over 5 mm:', [(P[v][i].round().astype(int).tolist(), round(1000*a[i], 1)) for i in np.nonzero(b)[0][::max(1, b.sum()//8)]])
print({k: round(float(x), 3) for k, x in shape.T.items()}); print({k: (1000*shape.CURVES[k].d).round(0).astype(int).tolist() for k in CK}); print({v: (q[v]-Q0[v]).round(3).tolist() for v in VS})
