"""Fit the body surface to the photogrammetric survey (survey.json) and the photo silhouettes with the surveyed cameras held fixed."""
import json, sys, time, numpy as np, shape, cams
from scipy.optimize import least_squares
sv = json.load(open('survey.json')); json.dump({**sv['q'], '_base': sv['base']}, open(cams.F, 'w')); Q = cams.load()
OFF = dict(plate_f_t=.012, plate_f_b=.012, plate_r_t=.004, plate_r_b=.004, badge=.002, bar_t=.004, bar_b=.004, gr_r=-.004)      # how proud of the skin the point sits
SKIP = ('hub', 'sens', 'roof', 'fen_fl', 'fen_rl', 'star', 'rstar', 'sA', 'sB', 't1', 't2', 't3', 'slat', '_l', 'plate_r_tl', 'plate_r_bl', 'hnd_f2')
N = [n for n in sv['X'] if not any(n == k or (n.startswith(k) and k[0] != '_') or (k[0] == '_' and n.endswith(k)) for k in SKIP)]; XP = np.array([sv['X'][n] for n in N]); off = np.array([OFF.get(n, 0.) for n in N])
C = {k: np.array(v) for k, v in json.load(open('contours.json')).items()}; VS = list(C)
for c in shape.CURVES.values(): c.g = None
CK = [k for k in shape.CURVES if k != 'SEC']; TK = [k for k in shape.T if k != 'kr']; TS = dict(ta=.06, tb=.06, tp=.8, tz=.04, hs=.15, gb=.02, wt=.02, er=.02, na=.06, nb=.06, np=.8, nz=.04, g1=.08, g2=.12, re=.02, cw=.01, rc=.02, fc=.06, bc=.06, rp=.8, dish=.001, fk=.05, tk=.05)
SC = dict(NOSEZ=.05, TAILZ=.03, W=.02, H=.02); c0 = {k: shape.CURVES[k].d.copy() for k in CK}; t0 = {k: shape.T[k] for k in TK}; sizes = [len(c0[k]) for k in CK]; nt = len(TK); n_ = nt+sum(sizes)
def apply(u):
    for k, a in zip(TK, u): shape.T[k] = t0[k]+a*TS.get(k, .02)
    shape.T['re'] = max(shape.T['re'], .02); shape.T['fk'] = np.clip(shape.T['fk'], .03, .25); shape.T['tk'] = np.clip(shape.T['tk'], .03, .25); o = nt
    for k, n in zip(CK, sizes): shape.CURVES[k].set(c0[k]+u[o:o+n]*SC.get(k, .012)); o += n
R = {}
for v in VS: R[v] = cams.rays(v, Q[v], C[v])
O = np.concatenate([np.repeat(R[v][0][None], len(C[v]), 0) for v in VS]); D = np.concatenate([R[v][1] for v in VS])
def fld(t): return shape.field(*np.moveaxis(O[:, None]+D[:, None]*t[..., None], -1, 0))
def soft(a): i = np.clip(a.argmin(1), 1, a.shape[1]-2); k = np.arange(len(a)); x, y, z = a[k, i-1], a[k, i], a[k, i+1]; den = np.maximum(x-2*y+z, 1e-9); return np.where(den > 1e-8, y-(x-z)**2/(8*den), y)
W1 = {k: v for k, v in dict(width=(.55, .9605)).items()}
u = np.zeros(n_); t1 = time.time(); g = lambda: shape.field(*XP.T)-off
for it in range(int(sys.argv[1]) if len(sys.argv) > 1 else 3):
    apply(u); T = np.linspace(3.2, 14, 430); tc = T[np.concatenate([fld(np.repeat(T[None], len(j), 0)) if False else shape.field(*np.moveaxis(O[j][:, None]+D[j][:, None]*T[None, :, None], -1, 0)) for j in np.array_split(np.arange(len(O)), 6)]).argmin(1)]; tt = tc[:, None]+np.linspace(-.4, .4, 27)
    def res(u):
        apply(u); o = nt; sm = []
        for k, n in zip(CK, sizes): sm.append(np.diff(u[o:o+n], 2)*.0022); o += n
        x = np.linspace(-.3, 3.5, 40); w = np.maximum(shape.W(x)+.004-.9605, 0)
        return np.r_[soft(fld(tt))*.22, g()*1.8, w*2, u*.0014, np.concatenate(sm)]
    s = least_squares(res, u, loss='soft_l1', f_scale=max(.004, .02*.5**it), max_nfev=7); u = s.x; apply(u); a = soft(fld(tt)); i = 0; o = []
    for v in VS: o.append((v, round(1000*float(np.sqrt((a[i:i+len(C[v])]**2).mean())), 1))); i += len(C[v])
    print(it, round(time.time()-t1), 's sil mm', o, 'survey rms mm', round(1000*float(np.sqrt((g()**2).mean())), 1), flush=True)
json.dump(dict(T=shape.T, curves={k: c.d.tolist() for k, c in shape.CURVES.items()}), open('shape_fit.json', 'w'))
print('survey mm', {n: round(1000*float(x)) for n, x in zip(N, g())}); shape.fair_all(); print('after fairing', {n: round(1000*float(x)) for n, x in zip(N, g()) if abs(x) > .008}); print({k: round(float(v), 3) for k, v in shape.T.items()})
