"""Solve the residual shape parameters so that the model outline is tangent to the outlines traced in the photographs."""
import numpy as np, shape
from cams import *; from scipy.optimize import least_squares
Q = load()
PT = dict(side=[(1326,500),(1334,515),(1341,531),(1352,558),(1361,578),(1371,600),(1372,625),(1369,640),(200,569),(187,577),(181,588),(177,605),(176,620),(177,640),(262,541),(300,532),(340,524),(380,520),(480,508),(1180,467),(1140,451),(1100,434),(1240,484),(1300,494),(700,417),(620,455),(560,489),(870,400.5),(1000,407)],
 rear=[(1122,460),(1140,480),(1160,507),(1175,535),(1182,560),(1190,590),(1197,640),(1200,670),(1197,720),(1192,760),(981.5,270.5),(1040,338),(1094,423),(772,253)],
 front=[(923,295),(953,330),(984,373),(1012,425),(1075,500),(1095,520),(1107,555),(1113,580),(1115,740),(750,282)])
def rays(v, px):
    q = Q[v]; M = R3(*q[3:6])@BASE[v]; d = np.column_stack([(np.array(px)-[750, 500])/(1000*q[6]), np.ones(len(px))])@M
    return q[:3], d/np.linalg.norm(d, axis=1)[:, None]
def hit(v, px, depth=0.):
    """first intersection of photo pixels with the body surface (or a layer `depth` below it)"""
    o, d = rays(v, np.atleast_2d(np.asarray(px, float))); t = np.linspace(.8 if v in ('hl', 'tl') else 3, 13, 1100); p = o+d[:, None]*t[None, :, None]; f = shape.field(*np.moveaxis(p, -1, 0))+depth; i = (f < 0).argmax(1)
    lo, hi = t[np.maximum(i-1, 0)], t[i]
    for _ in range(25): m = (lo+hi)/2; ins = shape.field(*(o+d*m[:, None]).T)+depth < 0; lo, hi = np.where(ins, lo, m), np.where(ins, m, hi)
    r = o+d*hi[:, None]; r[~(f < 0).any(1)] = np.nan; return r
if __name__ == '__main__':
    S = []
    for v in PT:
        o, d = rays(v, PT[v]); t = np.linspace(3.4, 12.5, 520); S.append((o+d[:, None]*t[None, :, None]))
    A = np.concatenate(S); K = [k for k in shape.T]; x0 = np.array([shape.T[k] for k in K])
    sc = np.array([.05,.05,1,.03,.15,.03,.08,.03,.03,.05,.05,1,.03,.05,.08,.03,.01])
    lab = [(v, p) for v in PT for p in PT[v]]
    def res(u, reg=.004):
        for k, a in zip(K, x0+u*sc): shape.T[k] = a
        shape.T['kr'] = np.clip(shape.T['kr'], 0, .3); shape.T['re'] = np.clip(shape.T['re'], .04, .16)
        r = shape.field(*np.moveaxis(A, -1, 0)).min(1); return np.r_[r, reg*u] if reg else r
    r0 = res(np.zeros(len(K)), 0); s = least_squares(res, np.zeros(len(K)), loss='soft_l1', f_scale=.02, max_nfev=25, diff_step=.02); r = res(s.x, 0)
    print('rms before/after (mm)', 1000*np.sqrt((r0**2).mean()).round(4), 1000*np.sqrt((r**2).mean()).round(4)); print({k: round(float(v), 4) for k, v in shape.T.items()})
    print([(v[0], p, round(1000*a)) for (v, p), a in zip(lab, r) if abs(a) > .009])
