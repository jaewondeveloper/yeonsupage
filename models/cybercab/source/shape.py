"""Body surface of the Cybercab as one smooth implicit field built from a few low-order curves (metres; right half, mirrored)."""
import numpy as np, json, os
from scipy.interpolate import CubicSpline
WB, RF, RR = 2.667, .352, .381
FIT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'fit.json')
# curve name: (knots, hand-drawn start values)
C0 = dict(
 hood=([-.85,-.55,-.15,.35], [.555,.738,.872,.908]), fw=([-.55,-.10,.40], [.84,.872,.862]), fp=([-.6,.3], [7.,9.]), fq=([-.6,.3], [5.5,6.]),
 roof=([.15,.60,1.05,1.40,1.80,2.20,2.60,3.00,3.55], [.87,1.12,1.33,1.392,1.400,1.345,1.235,1.085,.868]), roofc=([.4,1.3,2.2,3.5], [.05,.06,.07,.03]),
 cy=([.3,2.2,2.9,3.45], [.848,.844,.834,.738]), upa=([.4,2.6], [.03,.06]),
 lo=([.3,3.4], [.822,.775]), lob=([.3,3.3], [.25,.36]), shc=([.4,2.2,3.4], [.60,.96,1.50]),
 gl=([.5,1.9,2.6,3.4], [.728,.728,.655,.38]), glg=([.5,1.9,3.4], [.50,.385,.35]),
 nose=([.16,.26,.36,.48,.60,.72], [-.74,-.868,-.884,-.888,-.874,-.80]), nosek=([.25,.62], [.62,.62]),
 tail=([.20,.45,.70,.90,1.0], [3.52,3.55,3.57,3.58,3.56]), tailk=([.3,.9], [.35,.34]))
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
    c = crease(x); y = F['cy'](x); up = y+F['upa'](x)*(c-z); lo = F['lo'](x)+F['lob'](x)*(z-.30); sh = y-F['shc'](x)*(z-c)
    return smin(smin(up, lo, .16), sh, .026+.075*(1-sstep(x, 1.4, 3.0)))
def glass(x, z):
    """side glass plane; below the belt it tucks inside the body instead of running on through the door"""
    b = crease(x)+.092-z; return F['gl'](x)-F['glg'](x)*(z-1.0)-1.1*.020*np.logaddexp(0, b/.020)-.13*(1-sstep(x, .16, .56))
def top(x, y):
    """windscreen, roof and hatch"""
    a = np.abs(y); xs = x-.17*(a/.74)**2*(1-sstep(x, 1.2, 2.2)); return F['roof'](xs)-F['roofc'](x)*(a/.6)**2.2-.007*(1-sstep(a, .188, .204))*sstep(x, 1.2, 1.6)*(1-sstep(x, 2.3, 2.9))
def bow(x, y, z):
    """bonnet and front wings: one rounded section from the centreline down into the flank"""
    a = np.abs(y); w = F['fw'](x)+F['lob'](x)*np.minimum(z-.42, 0)*.5; e = a-(.452+.09*np.clip(x+.70, 0, .9)); h = F['hood'](x)-.28*.004*np.logaddexp(0, e/.004)*(1-sstep(x, -.50, .05)); p, q = F['fp'](x), F['fq'](x)
    g = (a/w)**p+(np.maximum(z-.40, 0)/np.maximum(h-.40, .05))**q; return (np.maximum(g, 1e-9)**(2/(p+q))-1)*.62
def nose_x(y, z): return F['nose'](z)+F['nosek'](z)*np.abs(y)**2.5
def tail_x(y, z): return F['tail'](z)-F['tailk'](z)*np.abs(y)**2.2
def belly(x): return .165+.095*sstep(x, 2.95, 3.25)+.045*sstep(-x, .50, .85)
def field(x, y, z):
    a = np.abs(y); w = sstep(x, .02, .80); lower = bow(x, y, z)*(1-w)+w*smax((a-flank(x, z))*.92, (z-crease(x)-.20)*.9, .05)          # bonnet section flows into the door section
    cabin = smax((a-glass(x, z))*.92, (z-top(x, y))*.86, .030); f = smin(lower, cabin, .030+.040*(1-sstep(x, .55, 1.5))); f = smax(f, (z-top(x, y))*.86-.6*(1-sstep(x, 1.2, 2.1)), .03); f = smax(f, nose_x(y, z)-x, .10); f = smax(f, x-tail_x(y, z), .028); return smax(f, belly(x)-z, .03)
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
    r = m.split(-v[:, 1])[0]; e = np.abs(r.v[:, 1]) < 1e-6; r.v[e, 1] = 0; r.n[e, 1] = 0; r.n /= np.linalg.norm(r.n, axis=1)[:, None]; return r
