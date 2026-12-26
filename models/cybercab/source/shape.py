"""Body surface of the Cybercab as one smooth implicit field built from a few low-order curves (metres; right half, mirrored)."""
import numpy as np, json, os
from scipy.interpolate import CubicSpline
WB, RF, RR = 2.667, .352, .381
FIT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'fit.json')
# curve name: (knots, hand-drawn start values)
C0 = dict(
 hood=([-.85,-.55,-.15,.35], [.585,.738,.872,.905]), hoodc=([-.75,-.3,.3], [.020,.030,.012]),
 roof=([.15,.50,.90,1.30,1.80,2.50,3.55], [.86,1.065,1.28,1.38,1.385,1.250,.872]), roofc=([.4,2.0,3.5], [.030,.062,.050]),
 cy=([-.55,-.10,.40,1.2,2.2,2.9,3.2,3.41], [.758,.866,.8595,.8475,.8425,.8405,.815,.706]), upa=([-.5,.0,.5,2.4,3.3], [.18,.06,.03,.02,.0]),
 lo=([-.2,.5,3.4], [.880,.850,.828]), lob=([.3,3.3], [.30,.30]), shc=([-.5,.4,2.2,3.4], [.70,.60,.96,1.50]),
 glg=([.5,1.2,1.9,2.25,2.55,3.4], [.36,.38,.45,.70,1.05,1.60]),
 sw=([.30,.60,1.10], [.170,.080,.070]),
 nose=([.15,.25,.33,.40,.47,.527,.553,.578,.65], [-.794,-.823,-.8455,-.862,-.8745,-.8795,-.871,-.862,-.850]), nosek=([.25,.62], [.52,.52]), nosec=([.25,.62], [.45,.45]),
 tail=([.20,.45,.70,.90,1.0], [3.545]*5), tailk=([.3,.9], [.325,.325]))
C = {}
def setp(V):
    for k, (x, _) in C0.items():
        n = len(x); C[k] = (np.array(x), np.array(V[k], float)); f = CubicSpline(x, V[k], bc_type='natural') if n > 2 else np.poly1d(np.polyfit(x, V[k], 1)); lo, hi = x[0], x[-1]
        if n > 2:
            a, b = float(f(lo, 1)), float(f(hi, 1)); F[k] = lambda t, f=f, lo=lo, hi=hi, a=a, b=b: f(np.clip(t, lo, hi))+a*np.minimum(np.asarray(t)-lo, 0)+b*np.maximum(np.asarray(t)-hi, 0)
        else: F[k] = lambda t, f=f, lo=lo, hi=hi: f(np.clip(t, lo, hi))
F = {}
def sstep(x, a, b): t = np.clip((np.asarray(x, float)-a)/(b-a), 0, 1); return t*t*(3-2*t)
def smax(a, b, k): h = np.maximum(k-np.abs(a-b), 0)/k; return np.maximum(a, b)+h*h*h*k/6
def smin(a, b, k): return -smax(-a, -b, k)
Z0, SL = .908, .083                                       # shoulder line at the door's rear edge (x = 1.9) and its fall towards the nose
def crease(x):
    """height of the shoulder line: dead straight along the door, one gentle arc over the rear wheel to the tail corner"""
    u = np.maximum(np.asarray(x, float)-1.9, 0)/1.51; return Z0+SL*(x-1.9)+(.886-Z0-SL*1.51)*u**2.2
def flank(x, z):
    """half width of the body side: sill, door and shoulder facets"""
    c = crease(x); y = F['cy'](x); up = y+F['upa'](x)*(c-z); lo = F['lo'](x)+F['lob'](x)*(z-.30)-.95*np.maximum(.50-z, 0)**2*(1-sstep(x, .0, 1.6)); sh = y-F['shc'](x)*(z-c)
    return smin(smin(up, lo, .16), sh, .020+.045*(1-sstep(x, .6, 2.3))+.13*(1-sstep(x, -.15, .75)))
def glass(x, z):
    """side glass plane, hinged on the belt line: it always starts exactly where the door ends"""
    c = crease(x); zb = c+.114; yb = F['cy'](x)-F['shc'](x)*(zb-c); return yb-F['glg'](x)*(z-zb)-(F['glg'](x)+1.2)*.012*np.logaddexp(0, (c-z)/.012)
def top(x, y):
    """windscreen, roof and hatch"""
    a = np.abs(y); xs = x-F['sw'](x)*(a/.74)**2*(1-sstep(x, 1.0, 2.7)); return F['roof'](xs)-F['roofc'](x)*(a/.6)**2.2-.007*(1-sstep(a, .180, .212))*sstep(x, 1.05, 1.5)*(1-sstep(x, 2.3, 2.9))
def bonnet(x, y):
    """bonnet height, with the fold that runs from the windscreen down to the light bar"""
    a = np.abs(y); e = a-(.452+.09*np.clip(x+.70, 0, .9)); return F['hood'](np.minimum(x, .35))-F['hoodc'](np.minimum(x, .35))*(a/.7)**2.4-.20*.004*np.logaddexp(0, e/.004)*(1-.6*sstep(x, -.6, .5))+.32*sstep(x, .45, 1.6)
def nose_x(y, z):
    """front face: furthest forward just under the light bar, leaning back towards the grille; the ledge follows the bar as it rises at the corners"""
    z = z-.115*.035*np.logaddexp(0, (np.abs(y)-.40)/.035)*sstep(z, .30, .50); w = sstep(np.abs(y), .25, .60); return (1-w)*F['nose'](z)+w*F['nose'](np.minimum(z, .515))+F['nosek'](z)*np.abs(y)**2.5+F['nosec'](z)*np.abs(y)**6
def tail_x(y, z): return F['tail'](z)-F['tailk'](z)*np.abs(y)**2.2
def belly(x): return .165+.095*sstep(x, 2.95, 3.25)-.050*np.exp(-((x+.395)/.085)**2)*(x < .5)+.010*sstep(-x, .50, .75)
def field(x, y, z):
    a = np.abs(y); lower = smax(smax((a-flank(x, z))*.92, (z-bonnet(x, y))*.9, .05+.10*(1-sstep(x, .0, .8))), nose_x(y, z)-x, .014+.096*sstep(a, .35, .75))          # one surface from the nose to the tail
    cabin = smax(smin(lower, (a-glass(x, z))*.92, 3e-3+.027*sstep(F['shc'](x)-F['glg'](x), .0, .34)), (z-top(x, y))*.86, .030); f = smin(lower+.5*sstep(x, .5, 1.0), cabin+.6*(1-sstep(x, -.45, -.10)), 1e-6+.030*sstep(.80-a, .0, .07)); f = smax(f, x-tail_x(y, z), .016); return smax(f, belly(x)-z, .03)
def grad(p, h=4e-4):
    p = np.atleast_2d(p); g = np.empty_like(p, float)
    for i in range(3): d = np.zeros(3); d[i] = h; g[:, i] = field(*(p+d).T)-field(*(p-d).T)
    return g/(2*h)
def nrm(p): g = grad(p); return g/np.linalg.norm(g, axis=1)[:, None]
def load(): setp(json.load(open(FIT)) if os.path.exists(FIT) else {k: v for k, (_, v) in C0.items()})
load()
def body_mesh(res):
    """marching cubes on the right half, vertices pulled onto the exact surface"""
    from skimage.measure import marching_cubes; import kit
    X, Y, Z = np.arange(-1.0, 3.75, res), np.arange(-2, int(.95/res)+2)*res, np.arange(.10, 1.46, res); V = np.stack([field(x, *np.meshgrid(Y, Z, indexing='ij')) for x in X])
    v, f, _, _ = marching_cubes(V, 0., spacing=(res,)*3); v += [X[0], Y[0], Z[0]]
    for _ in range(4): g = grad(v); v -= g*(field(*v.T)/np.maximum((g**2).sum(1), .05))[:, None]
    m = kit.Mesh(v, nrm(v), f); a, b, c = (v[f[:, i]] for i in range(3)); fn = np.cross(b-a, c-a)
    if (fn*m.n[f[:, 0]]).sum() < 0: m.f = f[:, ::-1]
    r = m.split(-v[:, 1])[0]; e = np.abs(r.v[:, 1]) < .16*res; r.v[e, 1] = 0; r.n[e, 1] = 0; r.n /= np.linalg.norm(r.n, axis=1)[:, None]
    from scipy.spatial import cKDTree; j = np.arange(len(r.v)); c = np.nonzero(e)[0]                                            # centreline points that all but coincide become one, so no sliver faces remain
    for p, q in sorted(cKDTree(r.v[c]).query_pairs(.30*res)): j[c[q]] = j[c[p]]
    f = j[r.f]; return kit.Mesh(r.v, r.n, f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])]).compact()
