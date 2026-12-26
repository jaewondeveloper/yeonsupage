"""Body surface of the Cybercab as one smooth implicit field built from a few low-order curves (metres; right half, mirrored)."""
import numpy as np, json, os
from scipy.interpolate import CubicSpline
WB, RF, RR = 2.667, .352, .381
FIT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'fit.json')
# curve name: (knots, hand-drawn start values)
C0 = dict(
 hood=([-.86,-.72,-.55,-.35,-.15,.35], [.576,.665,.749,.823,.877,.911]), hoodc=([-.75,-.3,.3], [.058,.044,.042]),
 roof=([.15,.50,.90,1.30,1.80,2.50,3.55], [.86,1.065,1.28,1.38,1.385,1.250,.872]), roofc=([.4,2.0,3.5], [.030,.062,.050]),
 cy=([-.55,-.32,-.12,.10,.40,.80,1.2,1.7,2.2,3.1], [.782,.848,.8725,.8785,.8762,.8706,.8640,.8551,.8460,.8290]), upa=([-.5,-.1,.4,.9,1.4,1.9,3.3], [.10,.165,.215,.155,.085,.035,.0]),
 lo=([-.2,.5,3.4], [.884,.874,.834]), lob=([.3,3.3], [.30,.30]), shc=([-.5,.4,.9,1.4,1.9,3.4], [.52,.52,.64,.80,.93,1.50]),
 glg=([.5,1.2,1.9,2.25,2.55,3.4], [.36,.38,.45,.70,1.05,1.60]),
 sw=([.30,.60,1.10], [.170,.080,.070]),
 nose=([.25,.42,.60], [-.8275,-.8545,-.864]), nosek=([.25,.62], [.52,.52]), nosec=([.25,.62], [.45,.45]),
 tail=([.20,.45,.70,.90,1.0], [3.5655,3.553,3.5405,3.5305,3.5255]), tailk=([.3,.9], [.325,.325]))
C = {}
XC = 3.385
def setp(V):
    for k, (x, _) in C0.items():
        n = len(x); C[k] = (np.array(x), np.array(V[k], float)); f = CubicSpline(x, V[k], bc_type='natural') if n > 2 else np.poly1d(np.polyfit(x, V[k], 1)); lo, hi = x[0], x[-1]
        if k == 'nose': F[k] = np.poly1d(np.polyfit(x, V[k], 2)); continue                  # a parabola: the same bend from top to bottom, so reflections stay clean
        if n > 2:
            a, b = float(f(lo, 1)), float(f(hi, 1)); F[k] = lambda t, f=f, lo=lo, hi=hi, a=a, b=b: f(np.clip(t, lo, hi))+a*np.minimum(np.asarray(t)-lo, 0)+b*np.maximum(np.asarray(t)-hi, 0)
        else: F[k] = lambda t, f=f, lo=lo, hi=hi: f(np.clip(t, lo, hi))
    global XC
    for _ in range(30): e = float(edge(XC)); XC = .5*XC+.5*float(tail_x(e, float(top(XC, e))))               # the tail corner: hatch edge, tail and shoulder all run through it
F = {}
def sstep(x, a, b): t = np.clip((np.asarray(x, float)-a)/(b-a), 0, 1); return t*t*(3-2*t)
def smax(a, b, k): h = np.maximum(k-np.abs(a-b), 0)/k; return np.maximum(a, b)+h*h*h*k/6
def smin(a, b, k): return -smax(-a, -b, k)
def bend(x, y, deg):
    """one smooth curve through hand-measured points (least squares, low order, so it cannot wobble)"""
    c = np.polynomial.Polynomial.fit(x, y, deg); d = c.deriv(); lo, hi = x[0], x[-1]
    return lambda t: c(np.clip(t, lo, hi))+d(lo)*np.minimum(np.asarray(t, float)-lo, 0)+d(hi)*np.maximum(np.asarray(t, float)-hi, 0)
SHOULDER = bend([.40,.80,1.20,1.60,1.90,2.30,2.66,2.99,3.20,3.41], [.783,.816,.850,.884,.908,.929,.934,.926,.911,.887], 4)
XC = globals().get('XC', 3.385)                                                  # station of the tail corner: shoulder, hatch edge and tail meet in this one point
def crease(x):
    """height of the shoulder line: a single arc from the front door edge to the tail corner"""
    return SHOULDER(x)+(top(XC, edge(XC))-SHOULDER(XC))*sstep(x, 2.6, XC)
EDGE = bend([.90,1.20,1.50,1.90,2.243,2.494,2.80,3.10,3.41], [.655,.626,.611,.602,.598,.604,.625,.657,.704], 4)
def edge(x):
    """plan line of the cabin edge: roof rail, hatch edge and tail corner are one curve"""
    return EDGE(x)
def belt(x):
    """height of the glass base above the shoulder line"""
    return .124+.225*np.maximum(np.asarray(x, float)-1.78, 0)**2.2
def cyb(x):
    """widest line of the side less what it leans in up to the shoulder"""
    return F['cy'](x)-.14*np.maximum(F['upa'](x), 0)
def cy(x):
    """half width along the shoulder line; behind the rear wheel it closes in one steady curve to the tail corner"""
    return cyb(x)-(cyb(XC)-edge(XC))*(np.maximum(np.asarray(x, float)-2.5, 0)/(XC-2.5))**5
_T = np.linspace(.3, 3.7, 400)
def lean(x, name):
    """slopes of the side: shoulder facet ('shc') and glass plane ('glg'). The glass always lands on the cabin edge; behind it one facet joins shoulder and hatch edge"""
    t = _T; e = edge(t); c = crease(t); zr = top(t, e); r = (cy(t)-e)/np.maximum(zr-c, .004); facet = np.interp(t, t[(t > 1.7) & (t < 3.36)], r[(t > 1.7) & (t < 3.36)]); sh = F['shc'](t)+(facet-F['shc'](t))*sstep(t, 1.85, 2.55)
    if name == 'shc': return np.interp(x, t, sh)
    b = belt(t); ok = (zr-c-b > .035) | (t < 1.5); g = np.interp(t, t[ok & (t < 2.8)], np.clip((flank(t, c+b)-e)/np.maximum(zr-c-b, .03), .2, 1.9)[ok & (t < 2.8)]); return np.interp(x, t, F['glg'](t)+(g-F['glg'](t))*sstep(t, .55, 1.0))
def flank(x, z, part=None):
    """half width of the body side: sill, door and shoulder facets"""
    c = crease(x); y = cy(x); t_ = np.clip((c-z)/.28, -1, 1); up = y+.14*np.maximum(F['upa'](x), 0)*(1-(1-t_)**2)+.16*sstep(x, 2.88, 3.38)*(c-z); lo = F['lo'](x)+F['lob'](x)*(z-.30)-.95*np.maximum(.50-z, 0)**2*(1-sstep(x, .0, 3.0)); dh = np.maximum(top(x, edge(x))-c, .003); u = np.clip((z-c)/dh, 0, 1); sh = y-lean(x, 'shc')*(z-c)+.040*np.minimum(dh/.12, 1)**2*u*(1-u)*sstep(x, 1.7, 2.75)*(1-sstep(x, 2.8, 3.4))
    if part: return sh if part == 'up' else smin(up, lo, .16)                                       # one side of the shoulder line on its own
    return smin(smin(up, lo, .16), sh, .004+.061*(1-sstep(x, .45, 1.40))+.035*(1-sstep(x, -.45, .75)))
def glass(x, z):
    """side glass plane: it stands on the shoulder facet along the belt line and falls away behind it below that line"""
    zb = crease(x)+belt(x); return flank(x, zb)-lean(x, 'glg')*(z-zb)-(lean(x, 'glg')+1.2)*.012*np.logaddexp(0, (zb-.035-z)/.012)
def ridge(x):
    """where the side really meets roof and hatch: the panel seam lies exactly on this edge"""
    t = np.linspace(1.9, 3.45, 160); a = edge(t)
    for _ in range(60): z = top(t, a); a = .5*a+.5*np.maximum(flank(t, z), glass(t, z))
    return np.interp(x, t, a)
def cabin_side(x, y, z): a = np.abs(y); return smin((a-flank(x, z))*.92, (a-glass(x, z))*.92, .005)
def corner(z):
    """half width of the tail corner at height z: where side and tail meet"""
    z = np.asarray(z, float); y = 0*z+.72
    for _ in range(50): y = .5*y+.5*flank(tail_x(y, z), z)
    return y
def top(x, y):
    """windscreen, roof and hatch"""
    a = np.abs(y); xs = x-F['sw'](x)*(a/.74)**2*(1-sstep(x, 1.0, 2.7)); return F['roof'](xs)-F['roofc'](x)*(a/.6)**2.2-.007*(1-sstep(a, .180, .212))*sstep(x, 1.05, 1.5)*(1-sstep(x, 2.3, 2.9))
def bonnet(x, y):
    """bonnet height, with the fold that runs from the windscreen down to the light bar"""
    a = np.abs(y); e = a-(.452+.09*np.clip(x+.70, 0, .9)); return F['hood'](np.minimum(x, .35))-F['hoodc'](np.minimum(x, .35))*(a/.7)**2.4-.20*.004*np.logaddexp(0, e/.004)*(1-.6*sstep(x, -.6, .5))+.60*sstep(x, .45, 1.6)
def nose_x(y, z):
    """front face: one plain convex surface that leans back towards the grille"""
    return F['nose'](z)+F['nosek'](z)*np.abs(y)**2.5+F['nosec'](z)*np.abs(y)**6
def tail_x(y, z): return F['tail'](z)-F['tailk'](z)*np.abs(y)**2.2
def belly(x): return .165+.095*sstep(x, 2.95, 3.25)-.050*np.exp(-((x+.395)/.085)**2)*(x < .5)+.010*sstep(-x, .50, .75)
def parts(x, y, z):
    """the two solids of the body: the lower car with bonnet and wings, and the cabin that stands on it. Both share one side wall, so the outside runs flush, while the pillar lands on the wing with a clean corner"""
    a = np.abs(y); wall = smin((a-flank(x, z))*.92, (a-glass(x, z))*.92, .005+.055*(1-sstep(x, .50, 1.20)))
    lid = (z-bonnet(x, y)-.227*np.clip((x+.35)/1.3, 0, .62)**2*sstep(a, .46, .92))*.9; kk = .0032+.0330*np.maximum(sstep(a, .52, .80), sstep(x, -.85, -.15))-.0265*sstep(x, -.05, .55)
    lower = kk*np.logaddexp(np.logaddexp(wall/kk, lid/kk), (nose_x(y, z)-x)/kk); cabin = smax(wall, (z-top(x, y))*.86, .004+.026*(1-sstep(x, 1.2, 1.95)))
    return lower, cabin
def field(x, y, z):
    lower, cabin = parts(x, y, z); f = smin(lower+1.5*sstep(x, .5, 1.0), cabin+.6*(1-sstep(x, -.45, -.10)), 1e-6); f = smax(f, x-tail_x(y, z), .006); return smax(f, belly(x)-z, .03)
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
