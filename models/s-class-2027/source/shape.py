"""Implicit body surface + mesh cutting kernel (numpy only, metres).
x: rearward (front axle = 0), y: right half (mirrored), z: up (ground = 0)."""
import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.ndimage import gaussian_filter1d
from skimage.measure import marching_cubes

WB, X0, X1, ZW, RW = 3.216, -0.899, 4.404, 0.366, 0.366   # wheelbase, nose, tail, axle height, tyre radius
ARCH = 0.402

def curve(pts, s=.05):
    p = np.array(pts, float); lo, hi = p[0, 0]-.6, p[-1, 0]+.6
    t = np.arange(lo, hi, .005); f = PchipInterpolator(p[:, 0], p[:, 1])
    v = np.where(t < p[0, 0], p[0, 1]+f(p[0, 0], 1)*(t-p[0, 0]), np.where(t > p[-1, 0], p[-1, 1]+f(p[-1, 0], 1)*(t-p[-1, 0]), f(np.clip(t, p[0, 0], p[-1, 0]))))
    v = gaussian_filter1d(v, s/.005, mode='nearest')
    c = CubicSpline(t[::4], v[::4]); a, b = t[0], t[::4][-1]
    return lambda x: c(np.clip(x, a, b))

def smax(a, b, k):
    h = np.maximum(k-np.abs(a-b), 0)/k
    return np.maximum(a, b)+h*h*h*k/6
def smin(a, b, k): return -smax(-a, -b, k)
def sstep(x, a, b):
    t = np.clip((x-a)/(b-a), 0, 1); return t*t*t*(10-15*t+6*t*t)      # curvature-continuous

# --- profile curves digitised from the 4-view drawing (x, value) ---
W = curve([(-1.0,.945),(-.6,.955),(-.4,.963),(-.15,.967),(.2,.969),(.33,.968),(.52,.957),(.7,.955),(2.5,.955),(2.75,.959),(3.0,.973),(3.2,.980),(3.45,.979),(3.6,.972),(3.75,.955),(3.95,.925),(4.15,.893),(4.5,.835)], .07)
H = curve([(-.98,.755),(-.86,.792),(-.70,.843),(-.55,.878),(-.4,.908),(-.25,.934),(-.1,.956),(.05,.974),(.2,.990),(.35,1.003),(.5,1.014),(.7,1.025),(1,1.03),(3,1.10),(3.6,1.133),(3.80,1.128),(3.95,1.106),(4.1,1.079),(4.25,1.055),(4.45,1.030)], .035)
E = curve([(-1.0,.63),(-.76,.735),(-.47,.803),(-.3,.842),(0,.888),(.25,.918),(.5,.944),(.8,.964),(1.3,.988),(1.9,1.006),(2.6,1.017),(3.2,1.024),(3.6,1.024),(4.0,1.004),(4.28,.975),(4.45,.955)], .09)
CL = curve([(-.9,.70),(-.5,.775),(-.2,.828),(.3,.888),(.8,.926),(1.3,.953),(1.8,.968),(2.4,.979),(2.9,.990),(3.4,.981),(3.9,.946),(4.4,.90)], .10)    # shoulder line
ROOF = curve([(.40,.880),(.64,1.028),(.80,1.130),(.95,1.216),(1.1,1.297),(1.25,1.367),(1.40,1.424),(1.55,1.463),(1.7,1.486),(1.85,1.498),(2.0,1.504),(2.3,1.507),(2.6,1.498),(2.75,1.485),(2.9,1.463),(3.05,1.429),(3.2,1.380),(3.35,1.323),(3.5,1.262),(3.65,1.196),(3.80,1.124),(4.0,1.02)], .035)
GB = curve([(.2,.74),(.62,.800),(.9,.838),(1.2,.850),(2.2,.853),(2.9,.848),(3.25,.822),(3.6,.768),(3.8,.720),(4.2,.62)], .10)
NOSEZ = curve([(.10,.060),(.20,.012),(.28,0),(.50,0),(.56,.006),(.62,.015),(.68,.028),(.74,.048),(.80,.078),(.90,.15)], .02)
TAILZ = curve([(.16,.10),(.24,.012),(.30,.003),(.38,.002),(.46,0),(.61,0),(.68,.016),(.80,.043),(.92,.070),(.99,.092),(1.05,.115),(1.2,.16)], .014)
BOT = curve([(-.95,.225),(-.7,.195),(-.4,.182),(.5,.174),(2.7,.186),(3.55,.192),(3.7,.205),(4.15,.246),(4.45,.250)], .06)
_sec = curve([(-.90,.115),(-.80,.034),(-.74,.012),(-.69,.013),(-.62,.017),(-.55,.015),(-.47,.009),(-.34,.001),(-.24,0),(-.15,.005),(-.09,.014),(-.045,.026),(0,.045),(.05,.090),(.10,.16)], .024)   # inset vs. height below the shoulder

class Tuned:
    """digitised curve + small spline correction solved from the photographs (shape_fit.json)"""
    def __init__(s, f, k): s.f, s.k, s.d = f, np.array(k, float), np.zeros(len(k)); s.set(s.d)
    def set(s, d): s.d = np.array(d, float); s.c = CubicSpline(s.k, s.d, bc_type='natural'); s.g = None
    def raw(s, x): return s.f(x)+s.c(np.clip(x, s.k[0], s.k[-1]))
    def fair(s, spans):
        """replace the measured curve by low-order splines: [(from, to, interior knots, degree)], blended where they meet"""
        from scipy.interpolate import LSQUnivariateSpline
        s.g = []
        for a, b, k, d in spans: x = np.linspace(a, b, 500); s.g.append((a, b, LSQUnivariateSpline(x, s.raw(x), k, k=d)))
    def _ev(s, g, x):
        a, b, f = g; q = np.clip(x, a, b); return f(q)+f(a, 1)*np.minimum(x-a, 0)+f(b, 1)*np.maximum(x-b, 0)
    def __call__(s, x):
        if s.g is None: return s.raw(x)
        y = s._ev(s.g[0], x)
        for p, q in zip(s.g[:-1], s.g[1:]): w = sstep(x, p[1], q[0]); y = y*(1-w)+s._ev(q, x)*w
        return y
ROOF = Tuned(ROOF, [.58,.75,.95,1.15,1.35,1.55,1.8,2.1,2.4,2.7,2.95,3.2,3.45,3.65,3.82,3.98])
H = Tuned(H, [-.92,-.82,-.70,-.55,-.35,-.1,.15,.4,.62,1.2,2.6,3.6,3.78,3.92,4.06,4.20,4.32])
E = Tuned(E, [-.8,-.4,0,.4,.8,1.6,2.6,3.0,3.4,3.8,4.2]); GB = Tuned(GB, [.6,1.0,1.6,2.4,3.0,3.4,3.8]); W = Tuned(W, [-.7,-.35,0,.4,1.5,2.7,3.0,3.3,3.6,3.9,4.2])
NOSEZ = Tuned(NOSEZ, [.30,.42,.52,.62,.70,.77,.84]); TAILZ = Tuned(TAILZ, [.30,.40,.50,.60,.68,.76,.84,.92,.99,1.05])
_sec = Tuned(_sec, [-.62,-.45,-.30,-.20,-.12,-.05,0,.05,.10]); CURVES = dict(ROOF=ROOF, H=H, E=E, GB=GB, W=W, NOSEZ=NOSEZ, TAILZ=TAILZ, SEC=_sec)

ARCHES = [[0.0073, 0.3589, 0.4069, 1.0158], [3.2158, 0.377, 0.433, 1.1265]]   # centre x, centre z, radius, vertical scale (traced)
# centre-line sections of nose and tail, drawn by eye through the surveyed points (height, x)
NOSEX = curve([(0.17,-0.8117),(0.21,-0.8553),(0.26,-0.8788),(0.32,-0.8796),(0.42,-0.8709),(0.52,-0.8678),(0.62,-0.8621),(0.7,-0.8470),(0.76,-0.8231),(0.8,-0.7953),(0.9,-0.7034)], .016)
TAILX = curve([(.20,4.24),(.24,4.330),(.29,4.372),(.36,4.390),(.45,4.393),(.54,4.399),(.61,4.414),(.650,4.425),(.685,4.410),(.73,4.372),(.79,4.340),(.86,4.324),(.935,4.316),(1.0,4.286),(1.062,4.255),(1.2,4.190)], .008)
def archd(x, z, r=None):
    """distance-like fn to the wheel-arch openings (ellipse + straight-down skirt)"""
    out = None
    for cx, cz, rr, k in ARCHES:
        dx = x-cx; dz = np.maximum(z-cz, 0)*k
        d = np.sqrt(dx*dx+dz*dz+1e-9)-rr
        out = d if out is None else np.minimum(out, d)
    return out

# --- residual shape parameters, solved against the photo silhouettes (fit_shape.py) ---
T = dict(ta=0.156, tb=0.1106, tp=2.4583, tz=0.0412, hs=0.357, gb=-0.032, kr=0.0281, wt=-0.007, er=-0.0184, na=0.1953, nb=-0.0003, np=2.4323, nz=-0.0064, g1=0.4017, g2=0.3831, re=0.04, cw=0.0032, rc=.075, fc=.26, bc=.24, fk=.15, tk=.16)
def side(x, z):
    u = z-CL(x)
    rear = sstep(x, 2.7, 3.2)
    low = 1-sstep(x, .30, .55)+sstep(x, 2.75, 3.0)      # bumpers/fenders have no rocker hollow
    g = _sec(u); b_ = low*sstep(-u, .16, .42); w_ = np.maximum(-u-.24, 0); g = g*(1-b_)+low*.22*w_*w_
    q = u+.20
    y = W(x)+T['wt']*sstep(x, 3.5, 4.2)-g-T['hs']*rear*.5*(q+np.sqrt(q*q+.004))
    # straight character line low on the doors: the skin flares out to it, then tucks under
    m_ = sstep(x, .35, .85)*(1-sstep(x, 2.45, 2.80)); zc_ = .392+.040*(x-.54); a_ = z-zc_; hyp = np.sqrt(a_*a_+.00006); y += m_*(.016*np.clip(1-np.abs(a_)/.26, 0, 1)**2-.030*np.maximum(.5*(hyp-a_), 0))
    t_ = (.565+.115*np.clip((x-3.67)/.66, 0, 1))-z; y -= .060*sstep(x, 3.45, 3.95)*.5*(t_+np.sqrt(t_*t_+.0002))     # bumper crease running into the tail
    d = archd(x, z)
    y += .005*sstep(-d, -.115, -.050)                   # wide flat wheel-arch lip
    return y

def top(x, y):
    a = np.abs(y)/.88
    t = H(x)-(H(x)-E(x))*(.35*a**2+.65*a**4)
    hood = (1-sstep(x, .3, .75))*sstep(x, -.80, -.40)
    c = .30+.46*np.clip((x+.73)/1.35, 0, 1)**.55        # crease 131 of the plan view
    t += hood*.010*(1-sstep(np.abs(y)-c, -.05, .03))
    t -= .060*y*y*sstep(x, 3.70, 4.20)                  # the boot-lid lip is a gentle arch, not a straight edge
    return t

def field(x, y, z):
    ay = np.abs(y)
    b = smax(ay-side(x, z), z-top(x, y), .085)
    zh = np.clip((z-.55)/.3, 0, 1.4)
    nose = NOSEX(z)+(T['na']+T['nb']*zh)*(ay/.8)**(T['np']+T.get('nq', 0.)*zh)-x
    zt = np.clip((z-.60)/.4, 0, 1.3)
    tail = x-(TAILX(z)-(T['ta']+T['tb']*zt)*(ay/.8)**T['tp'])
    b = smax(b, nose, T['fk']-(T['fk']-.06)*sstep(z, .66, .80))
    b = smax(b, smax(ay-side(x, z), tail, T['tk']), .024)      # crisp boot-lid lip, generously rounded body corner
    b = smax(b, BOT(x)-z, .05-.036*sstep(x, 3.6, 4.0))
    rr = sstep(x, 2.9, 3.7); zb = E(x)+T['er']*rr
    v = z-zb
    vp = .5*(v+np.sqrt(v*v+.0009))                      # below the belt the glass-house side folds inwards, clear of the skin
    gs = GB(x)+T['gb']*rr+T['cw']-T['g1']*vp-T['g2']*vp*vp-.75*(vp-v)
    xs = x-T['fc']*ay**2*(1-sstep(x, 1.2, 2.1))+T['bc']*ay**2*sstep(x, 2.2, 3.1)
    gt = ROOF(xs)-T['rc']*(ay/.65)**T.get('rp', 2.)*sstep(x, 1.0, 1.8)*(1-sstep(x, 2.6, 3.3))-5*np.maximum(.56-x, 0)**2
    slope = 1/np.sqrt(1+((ROOF(xs+.01)-ROOF(xs-.01))/.02)**2)
    g = smax((ay-gs)*.88, (z-gt)*slope, T['re'])
    g = np.maximum(np.maximum(g, zb-.32-z), np.maximum(.30-x, x-4.1))
    return smin(b, g, .030+T['kr']*rr)

def grad(p, h=.0015):
    g = np.empty_like(p)
    for i in range(3):
        d = np.zeros(3); d[i] = h
        g[:, i] = (field(*(p+d).T)-field(*(p-d).T))/(2*h)
    return g

def body_mesh(res):
    xs = np.arange(X0-.05, X1+.05, res); ys = np.arange(-2.5*res, 1.02, res); zs = np.arange(.12, 1.55, res)
    vol = np.empty((len(xs), len(ys), len(zs)), np.float32)
    Y, Z = np.meshgrid(ys, zs, indexing='ij')
    for i in range(0, len(xs), 16):
        c = xs[i:i+16]; vol[i:i+16] = field(c[:, None, None], Y[None], Z[None])
    v, f, _, _ = marching_cubes(vol, 0)
    v = v*res+np.array([xs[0], ys[0], zs[0]]); v = v.astype(float)
    for _ in range(4):
        g = grad(v); s = field(*v.T)/np.maximum((g*g).sum(1), 1e-6)
        v -= g*np.clip(s, -.01, .01)[:, None]
    n = grad(v); n /= np.linalg.norm(n, axis=1)[:, None]
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    if ((np.cross(b-a, c-a))*n[f[:, 0]]).sum(1).mean() < 0: f = f[:, ::-1]
    m = Mesh(v, n, f).split(v[:, 1])[1]
    e = m.v[:, 1] < 1e-6; m.v[e, 1] = 0; m.n[e, 1] = 0
    return m

class Mesh:
    def __init__(s, v, n, f): s.v, s.n, s.f = v, n, np.asarray(f, int)
    def compact(s):
        u, i = np.unique(s.f, return_inverse=True)
        return Mesh(s.v[u], s.n[u], i.reshape(-1, 3))
    def split(s, d):
        """clip along d=0 -> (inside d<0, outside d>=0) with exact edge cuts"""
        d = np.where(np.abs(d) < 1e-7, 1e-7, d); neg = d < 0; k = neg[s.f].sum(1)
        F = s.f; e = []
        outn, outp = [F[k == 3]], [F[k == 0]]
        base = len(s.v); nv, nn, off = [], [], base
        key = {}
        for cnt in (1, 2):
            G = F[k == cnt]
            if not len(G): continue
            lone = neg[G] if cnt == 1 else ~neg[G]
            r = lone.argmax(1); i = np.arange(len(G))
            a, b, c = G[i, r], G[i, (r+1) % 3], G[i, (r+2) % 3]
            e.append((cnt, a, b, c))
        if not e: return (Mesh(s.v, s.n, outn[0].reshape(-1, 3)).compact(), Mesh(s.v, s.n, outp[0].reshape(-1, 3)).compact())
        E_ = np.concatenate([np.sort(np.stack([a, q], 1), 1) for _, a, b, c in e for q in (b, c)])
        U, inv = np.unique(E_, axis=0, return_inverse=True); inv = inv.ravel()
        t = d[U[:, 0]]/(d[U[:, 0]]-d[U[:, 1]]); t = t[:, None]
        V = s.v[U[:, 0]]*(1-t)+s.v[U[:, 1]]*t; N = s.n[U[:, 0]]*(1-t)+s.n[U[:, 1]]*t
        N /= np.maximum(np.linalg.norm(N, axis=1), 1e-9)[:, None]
        o = 0
        for cnt, a, b, c in e:
            m = len(a); ab = base+inv[o:o+m]; ac = base+inv[o+m:o+2*m]; o += 2*m
            tip = np.stack([a, ab, ac], 1); quad = np.concatenate([np.stack([ab, b, c], 1), np.stack([ab, c, ac], 1)])
            (outn if cnt == 1 else outp).append(tip); (outp if cnt == 1 else outn).append(quad)
        V = np.vstack([s.v, V]); N = np.vstack([s.n, N])
        return Mesh(V, N, np.concatenate(outn)).compact(), Mesh(V, N, np.concatenate(outp)).compact()
    def cut(s, fn, gap=0.):
        """-> (inside, outside, backing strip for the shut line)"""
        a, rest = s.split(fn(*s.v.T)+gap)
        if not gap: return a, rest, None
        strip, out = rest.split(fn(*rest.v.T)-gap)
        w = s.split(fn(*s.v.T)-.010)[0]; w = w.split(fn(*w.v.T)+.010)[1]
        return a, out, w
    def moved(s, d): return Mesh(s.v+s.n*d, s.n, s.f)
    def flip(s): return Mesh(s.v, -s.n, s.f[:, ::-1])
    def boundary(s):
        e = np.concatenate([s.f[:, [0, 1]], s.f[:, [1, 2]], s.f[:, [2, 0]]])
        k = np.sort(e, 1); _, i, c = np.unique(k, axis=0, return_index=True, return_counts=True)
        b = e[i[c == 1]]
        return b[~((s.v[b[:, 0], 1] < 1e-6) & (s.v[b[:, 1], 1] < 1e-6))]
    def panel(s, depth=.012, r=.0016, up=0.):
        """rounded, returned edge around every cut -> real shut-line depth"""
        m = s.moved(up) if up else s
        b = m.boundary()
        if not len(b): return m
        t = m.v[b[:, 1]]-m.v[b[:, 0]]
        o = np.cross(t, m.n[b[:, 0]]); acc = np.zeros_like(m.v)
        np.add.at(acc, b[:, 0], o); np.add.at(acc, b[:, 1], o)
        u = np.unique(b); o = acc[u]; o /= np.maximum(np.linalg.norm(o, axis=1), 1e-9)[:, None]
        n, p = m.n[u], m.v[u]; idx = -np.ones(len(m.v), int); idx[u] = np.arange(len(u))
        rings = [(p, n)]
        for a in (45, 90): 
            a = np.radians(a); rings.append((p+o*r*np.sin(a)-n*r*(1-np.cos(a)), n*np.cos(a)+o*np.sin(a)))
        rings.append((rings[-1][0]-n*depth, o))
        V, N, F = [m.v], [m.n], [m.f]; off = len(m.v); L = len(u)
        ctr = p[:, 1] < 1e-6
        for (q, w) in rings:
            q = q.copy(); q[ctr, 1] = 0; V.append(q); N.append(w)
        i, j = idx[b[:, 0]], idx[b[:, 1]]
        for k in range(len(rings)-1):
            a0, a1 = off+k*L, off+(k+1)*L
            F += [np.stack([a0+i, a1+i, a0+j], 1), np.stack([a0+j, a1+i, a1+j], 1)]
        return Mesh(np.vstack(V), np.vstack(N), np.vstack(F))
    def mirror(s): 
        k = np.array([1, -1, 1]); return Mesh(s.v*k, s.n*k, s.f[:, ::-1])
    def both(s):
        m = s.mirror(); return Mesh(np.vstack([s.v, m.v]), np.vstack([s.n, m.n]), np.vstack([s.f, m.f+len(s.v)]))

def chaikin(p, n=3, k=.25, closed=True):
    p = np.array(p, float)
    for _ in range(n):
        q = np.roll(p, -1, 0) if closed else p[1:]; a = p if closed else p[:-1]
        r = np.stack([a*(1-k)+q*k, a*k+q*(1-k)], 1).reshape(-1, p.shape[1])
        p = r if closed else np.vstack([p[:1], r, p[-1:]])
    return p
def segfit(q, m, tol, dmax=5):
    """single polynomial arc through traced points: lowest degree within `tol`; fitted to the densified polyline so it cannot swing between points"""
    q = np.asarray(q, float); n = len(q); L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]; u = L/L[-1]; t = np.linspace(0, 1, m); base = lambda t: q[0]*(1-t)[:, None]+q[-1]*t[:, None]
    if n == 2: return base(t)
    v = np.linspace(0, 1, 90); D = np.stack([np.interp(v, u, q[:, i]) for i in range(q.shape[1])], 1)
    for d in range(2, dmax+1):
        A = lambda t: np.stack([t*(1-t)*np.polynomial.legendre.Legendre.basis(k)(2*t-1) for k in range(d-1)], 1)
        c = np.linalg.lstsq(np.vstack([A(v), 4*A(u)]), np.vstack([D-base(v), 4*(q-base(u))]), rcond=None)[0]
        if np.linalg.norm(A(u)@c+base(u)-q, axis=1).max() < tol: break
    return A(t)@c+base(t)
def fair(P, closed=True, ang=34, tol=1.4, m=36, sig=5.):
    """turn a hand-traced outline into clean curves: polynomial arcs between real corners, one smooth loop when there are none"""
    P = np.asarray(P, float); n = len(P); per = np.linalg.norm(np.diff(P, axis=0), axis=1).sum(); tol = min(tol, .0045*per); sig = min(sig, .014*per)
    if not closed:
        d = np.diff(P, axis=0); a = np.degrees(np.arccos(np.clip((d[1:]*d[:-1]).sum(1)/np.linalg.norm(d[1:], axis=1)/np.linalg.norm(d[:-1], axis=1), -1, 1))); c = [0]+[i+1 for i in np.nonzero(a > 45)[0]]+[n-1]
        return np.vstack([segfit(P[i:j+1], m, tol)[(1 if i else 0):] for i, j in zip(c[:-1], c[1:])])
    d0 = P-np.roll(P, 1, 0); d1 = np.roll(P, -1, 0)-P; a = np.degrees(np.arccos(np.clip((d0*d1).sum(1)/np.linalg.norm(d0, axis=1)/np.linalg.norm(d1, axis=1), -1, 1))); c = np.nonzero(a > ang)[0]
    if len(c) < 2:
        from scipy.interpolate import splprep, splev
        Q = np.vstack([P, P[:1]]); u = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Q, axis=0), axis=1)**.5)]; k, _ = splprep(Q.T, u=u/u[-1], per=1, s=n*(tol*.55)**2); X = np.array(splev(np.linspace(0, 1, 600), k)).T
        L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(X, axis=0), axis=1))]; t = np.linspace(0, L[-1], 401)[:-1]; X = np.stack([np.interp(t, L, X[:, i]) for i in range(2)], 1); w = sig/(L[-1]/400); return gaussian_filter1d(X, w, axis=0, mode='wrap')
    out = []
    for i, j in zip(c, np.r_[c[1:], c[0]+n]): out.append(segfit(P[np.arange(i, j+1) % n], m, tol)[:-1])
    return np.vstack(out)
def sdpoly(u, v, P):
    u, v = np.ravel(u), np.ravel(v); d = np.full(u.shape, 1e9); s = np.ones(u.shape)
    for a, b in zip(P, np.roll(P, -1, 0)):
        ex, ey = b-a; wx, wy = u-a[0], v-a[1]
        t = np.clip((wx*ex+wy*ey)/(ex*ex+ey*ey+1e-15), 0, 1)
        d = np.minimum(d, (wx-ex*t)**2+(wy-ey*t)**2)
        c1, c2 = v >= a[1], v < b[1]; c3 = ex*wy > ey*wx
        s = np.where((c1 & c2 & c3) | (~c1 & ~c2 & ~c3), -s, s)
    return s*np.sqrt(d)

def solve(axis, a, b, lo, hi, outward=1):
    """coordinate on `axis` where the surface lies, for the other two coords a,b"""
    a, b = np.broadcast_arrays(np.asarray(a, float), np.asarray(b, float)); lo = np.full(a.shape, lo); hi = np.full(a.shape, hi)
    def f(t): return field(*((t, a, b) if axis == 0 else (a, t, b) if axis == 1 else (a, b, t)))
    for _ in range(40):
        m = (lo+hi)/2; ins = f(m) < 0
        lo, hi = np.where(ins, m, lo), np.where(ins, hi, m)
    return (lo+hi)/2
nose_x = lambda y, z: solve(0, y, z, 0.3, -1.1)
tail_x = lambda y, z: solve(0, y, z, 3.6, 4.6)
side_y = lambda x, z: solve(1, x, z, .1, 1.1)
top_z = lambda x, y: solve(2, x, y, .6, 1.6)

def fair_all():
    ROOF.fair([(.60, 3.92, [1.15, 1.75, 2.6, 3.3], 4)])
    H.fair([(-.90, .72, [-.55, .0], 4), (3.55, 4.34, [3.95], 3)])
    E.fair([(-.85, 4.35, [.1, 1.4, 2.8, 3.6], 4)]); GB.fair([(.60, 3.85, [1.3, 2.8], 4)])
    W.fair([(-.75, 4.30, [-.1, .6, 1.3, 2.2, 2.8, 3.4], 4)])
    NOSEZ.fair([(.24, .88, [.45, .66], 3)]); TAILZ.fair([(.24, .60, [], 3), (.66, 1.08, [], 3)])
def load_fit():
    import json, os
    p = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'shape_fit.json')
    if os.path.exists(p):
        j = json.load(open(p)); T.update(j['T'])
        for k, d in j['curves'].items(): CURVES[k].set(d)
        fair_all()
load_fit()
T.update({'na': 0.1756, 'nb': 0.1517, 'np': 2.0788, 'fk': 0.2377, 'nq': 0.8372})          # nose plan shape, solved separately
