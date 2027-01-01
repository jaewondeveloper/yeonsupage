"""Shape of the tower in real metres (z up). The outline was solved from six photographs (cameras and shape together, about one pixel off),
the slot width and the plan from the published structural plan, the floor levels from the section."""
import numpy as np
from scipy.interpolate import PchipInterpolator as PC
from scipy.ndimage import gaussian_filter1d
K = [0, 70, 140, 200, 260, 320, 380, 430, 475, 515, 555]
def _smooth(x, y, w=14):
    z = np.arange(-80, 640, 2.); f = PC(x, y)(np.clip(z, 0, 555)); m = np.interp(z, [555, 640], [0, 1]); d = (y[-1]-y[-2])/(x[-1]-x[-2]); return lambda q, g=gaussian_filter1d(f+np.maximum(z-555, 0)*d, w/2): np.interp(q, z, g)
def _bow(x, y, stiff=60.):
    """like _smooth, but the curve may only bend inwards, never back out, as on the building: the measured values alone leave a faint wave"""
    from scipy.optimize import lsq_linear
    z = np.arange(0, 556, 5.); n = len(z); J = np.tril(np.ones((n, n)), -1)*5; H = np.column_stack([np.ones(n), z, -J@J]); M = np.array([np.interp(z, z, H[:, j])[np.searchsorted(z, x)] for j in range(n+2)]).T; D = np.zeros((n-1, n+2)); D[:, 2:] = np.diff(np.eye(n), axis=0)*stiff*100
    g = np.where(np.asarray(x) < 150, 8., 1.)          # the foot is known from the plan
    r = lsq_linear(np.vstack([M*g[:, None], D]), np.r_[np.asarray(y)*g, np.zeros(n-1)], bounds=(np.r_[-np.inf, -np.inf, np.zeros(n)], np.inf), max_iter=400); f = H@r.x; q = np.r_[-80, z, 640]; f = np.r_[f[0], f, f[-1]+85*(f[-1]-f[-2])/5]; return lambda v: PC(q, f)(v)
A = _bow(K, [35.9, 35.9, 35.9, 35.3, 32.2, 28.3, 23.6, 19.1, 15.1, 12.1, 9.05])          # largest half width of the glass; the photographs show the tips of the fins, 0.7 m further out, which puts the glass on the 71.8 m of the plan
C = _bow(K, [41.1, 41.3, 41.2, 40.8, 37.6, 33.3, 28.3, 23.6, 19.3, 15.5, 11.95])          # reach of the round corner
T = _bow(K, [45.0, 45.0, 44.6, 43.2, 40.9, 35.8, 29.2, 23.0, 18.4, 13.5, 7.75])          # reach of the slot edge, along the diagonal through both slots
S = _smooth([0, 150, 300, 430, 515, 555], [2.05, 2.3, 3.35, 4.1, 4.65, 4.7])          # half the slot
G = _smooth(K, [0, 0, 0, 0, .3, 1.5, 2.7, 3.7, 4.4, 4.8, 5.1], 60)          # where along the face the largest width lies
GLASS_TOP, ROOF, TOP = 507., 516., 555.
# floors: (first level, height, number) from the section and the published storey heights
def _floors():
    z = [0., 9.0, 14.7, 20.3, 26.2, 32.1, 38.2, 44.1, 49.6, 54.5, 59.0]; z += [z[-1]+4.5*i for i in range(1, 28)]          # shops, then offices to 180.5
    z += [184.4, 188.3, 192.2]; z += [192.2+3.9*i for i in range(1, 31)]          # plant, then apartments to 309.2
    z += [312.9, 316.6, 320.3, 324.0, 328.2, 332.4, 336.6, 340.8, 345.0, 348.9, 352.7, 356.5]; z += [356.5+3.62*i for i in range(1, 18)]          # hotel to 418
    z += [422.3, 426.6, 430.8, 435.0]; z += [435+4.34*i for i in range(1, 8)]; z += [468.7, 472.0, 478.0, 482.6, 487.2, 491.8, 496.4, 501.5, 507.0]; return np.array(z)
FLOORS = _floors()
PLANT = [(54.5, 1), (99.5, 3), (180.5, 3), (258, 2), (309.2, 4), (336.6, 1), (348.9, 2), (418, 4), (465.4, 2)]          # dark louvre bands: lowest level, number of storeys
BAY = 3.0
def half(z, m=90):
    """outline from the middle of the round corner (arc 0) to the slot edge, on the +x side: points, arc length"""
    a, c, t, s, g = (float(f(z)) for f in (A, C, T, S, G)); r2 = np.sqrt(2); k = np.clip((a-g)/(c/r2-g), 1.06, 1.9); n = np.log(2)/np.log(k)
    th = np.linspace(np.pi/4, 0, m); rr = (a-g)/(np.cos(th)**n+np.sin(th)**n)**(1/n); p = np.stack([g+rr*np.cos(th), g+rr*np.sin(th)], 1); xt, b = (t+s)/r2, (t-s)/r2; y = np.linspace(0, 1, m)[1:]; q = np.stack([a-(a-xt)*y**2.2, g-(b+g)*y], 1)
    p = np.vstack([p, q]); return p, np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
LZ = np.unique(np.r_[np.linspace(0, 160, 5), np.arange(180, 500, 16), 500, GLASS_TOP, np.arange(511, 556, 5.5), ROOF, TOP])
class Skin:
    """the curved wall: position and outward direction at bay number k (0 = round corner, + towards one slot, - towards the other) and height z"""
    def __init__(s):
        s.P, s.N, s.Kt = [], [], []; s.k = np.linspace(0, 27, 27*6+1)
        for z in LZ:
            p, L = half(z); d = BAY*float(A(z))/36.5; kt = L[-1]/d; q = np.minimum(s.k, kt)*d; x = np.stack([np.interp(q, L, p[:, i]) for i in (0, 1)], 1); g = np.gradient(p, L, axis=0); g = np.stack([gaussian_filter1d(g[:, i], 3, mode='nearest') for i in (0, 1)], 1); t = np.stack([np.interp(q, L, g[:, i]) for i in (0, 1)], 1); t[0] = [1, -1]; t /= np.linalg.norm(t, axis=1)[:, None]; s.P.append(x); s.N.append(np.stack([-t[:, 1], t[:, 0]], 1)); s.Kt.append(kt)
        s.P, s.N, s.Kt = map(np.array, (s.P, s.N, s.Kt))
    def tip(s, z): return np.interp(z, LZ, s.Kt)
    def at(s, k, z, off=0.):
        k, z, off = np.broadcast_arrays(np.asarray(k, float), np.asarray(z, float), np.asarray(off, float)); q = np.abs(k); i = np.clip(np.searchsorted(LZ, z, 'right')-1, 0, len(LZ)-2); f = (z-LZ[i])/(LZ[i+1]-LZ[i]); u = np.clip(q*6, 0, len(s.k)-1.001); j = u.astype(int); g = (u-j)[..., None]; f = f[..., None]
        R = lambda X: (X[i, j]*(1-g)+X[i, j+1]*g)*(1-f)+(X[i+1, j]*(1-g)+X[i+1, j+1]*g)*f; p, n = R(s.P), R(s.N); n = n/np.linalg.norm(n, axis=-1, keepdims=True); p = p+n*off[..., None]; neg = (k < 0)[..., None]
        p, n = np.where(neg, p[..., ::-1], p), np.where(neg, n[..., ::-1], n); return np.concatenate([p, z[..., None]], -1), np.concatenate([n, 0*z[..., None]], -1)
def diag(p, q, z): r = np.sqrt(.5); return np.stack([r*(np.asarray(q)+np.asarray(p)), r*(np.asarray(p)-np.asarray(q)), np.broadcast_to(z, np.broadcast(p, q).shape)], -1)          # p: across the slot axis, q: along it (towards the slot at +x, -y)
