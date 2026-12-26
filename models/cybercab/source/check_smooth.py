"""Every visible line should bend one way: counts changes of bending direction (ignoring bends too slight to see)."""
import numpy as np, curves as CV, shape as SH
def flips(p, tol):
    p = np.asarray(p, float); d = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]; s = np.linspace(0, d[-1], 120); q = np.stack([np.interp(s, d, p[:, i]) for i in (0, 1)], 1)
    from scipy.ndimage import gaussian_filter1d as g; q = g(q, 4, axis=0, mode='nearest')[8:-8]; t = np.gradient(q, axis=0); a = np.unwrap(np.arctan2(t[:, 1], t[:, 0])); k = np.gradient(a); L = d[-1]; big = np.abs(k)*L/120 > tol*L/1e3*.02
    sg = np.sign(k[big]); return int((np.diff(sg) != 0).sum()) if len(sg) else 0
if __name__ == '__main__':
    x = np.linspace(-.8, 3.5, 300); r = np.linspace(.3, 3.5, 200)
    S = dict(roof_centre=(r, SH.F['roof'](r)), roof_y30=(r, SH.top(r, 0*r+.30)), roof_y50=(r[r > .9], SH.top(r[r > .9], 0*r[r > .9]+.50)), bonnet_centre=(x[x < .3], SH.F['hood'](x[x < .3])), shoulder=(x[x > .3], SH.crease(x[x > .3])))
    for z in (.35, .5, .65, .8): 
        X = np.linspace(-.35, 3.35, 150); lo, hi = 0*X, 0*X+1.
        for _ in range(30): m = (lo+hi)/2; k = SH.field(X, m, 0*X+z) < 0; lo, hi = np.where(k, m, lo), np.where(k, hi, m)
        S[f'side_z{int(z*100)}'] = (X, lo)
    for n, (a, b) in S.items(): print(f'{n:14s} bends {flips(np.stack([a, b], 1), 1.)+1}')
    for n in ('BELT', 'CANT', 'DOOR_R', 'DOOR_F', 'SILL', 'HATCH_SEAM', 'BAR_T', 'BAR_B', 'SCREEN_SIDE', 'HEADER', 'FENDER_SEAM'): print(f'{n:14s} bends {flips(CV.smooth(CV.BELT) if n == "BELT" else CV.smooth(CV.CANT) if n == "CANT" else getattr(CV, n), 1.)+1}')
