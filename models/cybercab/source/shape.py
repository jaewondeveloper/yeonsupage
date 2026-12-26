"""Body surface of the Cybercab as one smooth implicit field built from a few low-order curves (metres; right half, mirrored)."""
import numpy as np, json, os
from scipy.interpolate import CubicSpline
WB, RF, RR = 2.667, .352, .381
FIT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'fit.json')
# curve name: (knots, hand-drawn start values)
C0 = dict(
 hood=([-.85,-.55,-.15,.35], [.605,.755,.880,.935]), fw=([-.55,-.10,.40], [.84,.872,.862]), fp=([-.6,.3], [5.,6.]), fq=([-.6,.3], [3.,4.5]),
 roof=([.15,.60,1.05,1.40,1.80,2.20,2.60,3.00,3.55], [.87,1.12,1.33,1.392,1.400,1.345,1.235,1.085,.868]), roofc=([.4,1.3,2.2,3.5], [.05,.06,.07,.03]),
 up=([-.5,.9,2.4,3.1,3.5], [.82,.868,.872,.850,.74]), upa=([-.4,2.6], [.02,.0]),
 lo=([-.5,1.4,3.4], [.82,.826,.76]), lob=([-.4,1.5,3.3], [.1,.30,.35]),
 sh=([.3,1.4,2.4,3.45], [.765,.803,.838,.700]), shc=([.4,2.4,3.4], [.72,.90,1.30]),
 gl=([.5,1.5,2.5,3.4], [.735,.735,.63,.30]), glg=([.5,1.5,2.5,3.4], [.55,.43,.36,.4]),
 nose=([.16,.26,.36,.48,.60,.72], [-.74,-.872,-.890,-.893,-.872,-.79]), nosek=([.25,.62], [.62,.90]),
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
def side(x, z):
    """half width at height z: sill, flank, shoulder and glasshouse facets blended into one another"""
    up = F['up'](x)-F['upa'](x)*(z-.62); lo = F['lo'](x)+F['lob'](x)*(z-.30); sh = F['sh'](x)-F['shc'](x)*(z-.90); gl = F['gl'](x)-F['glg'](x)*(z-1.0)
    r = .035+.05*(1-sstep(x, .8, 2.4)); return smin(smin(up, lo, .16), smax(sh, gl, .035+.05*sstep(x, 1.6, 2.6)), r)
def top(x, y):
    """windscreen, roof and hatch"""
    a = np.abs(y); xs = x-.17*(a/.74)**2*(1-sstep(x, 1.2, 2.2)); return F['roof'](xs)-F['roofc'](x)*(a/.6)**2.2-.007*(1-sstep(a, .185, .215))*sstep(x, 1.2, 1.6)*(1-sstep(x, 2.3, 2.9))
def bow(x, y, z):
    """bonnet and front wings: one rounded section from the centreline down into the flank"""
    a = np.abs(y); w = F['fw'](x)+F['lob'](x)*np.minimum(z-.42, 0)*.5; h = F['hood'](x)+.005*(1-sstep(a, .40, .46))*(1-sstep(x, .0, .4)); p, q = F['fp'](x), F['fq'](x)
    g = (a/w)**p+(np.maximum(z-.40, 0)/np.maximum(h-.40, .05))**q; return (np.maximum(g, 1e-9)**(2/(p+q))-1)*.62+.16*sstep(x, .42, 1.1)
def nose_x(y, z): return F['nose'](z)+F['nosek'](z)*np.abs(y)**2.5
def tail_x(y, z): return F['tail'](z)-F['tailk'](z)*np.abs(y)**2.2
def belly(x): return .165+.095*sstep(x, 2.95, 3.25)+.045*sstep(-x, .50, .85)
def field(x, y, z):
    a = np.abs(y); sd = (a-side(x, z))*.90; tp = (z-top(x, y))*.86
    f = smax(sd, tp, .045)+.16*(1-sstep(x, -.15, .38)); f = smin(f, bow(x, y, z), .10); f = smax(f, nose_x(y, z)-x, .07); f = smax(f, x-tail_x(y, z), .028); return smax(f, belly(x)-z, .03)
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
