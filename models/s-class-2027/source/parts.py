"""All car parts as {name: (Mesh, material)}; geometry only, no Blender dependency."""
import numpy as np
from shape import *
P = {}
def add(name, m, mat, sides=False):
    if sides:
        P[name+'_R'] = (m, mat); P[name+'_L'] = (m.mirror(), mat)
    else: P[name] = (m.both(), mat)
def raw(name, m, mat): P[name] = (m, mat)

# ---------- small geometry helpers ----------
def merge(ms):
    o = 0; V, N, F = [], [], []
    for m in ms: V.append(m.v); N.append(m.n); F.append(m.f+o); o += len(m.v)
    return Mesh(np.vstack(V), np.vstack(N), np.vstack(F))
def flat(v, f):
    v = np.asarray(v, float)[np.asarray(f)]; n = np.cross(v[:, 1]-v[:, 0], v[:, 2]-v[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1), 1e-12)[:, None]
    return Mesh(v.reshape(-1, 3), np.repeat(n, 3, 0), np.arange(len(v)*3).reshape(-1, 3))
def grid(v, wrapu=False, wrapv=False, flip=False):
    """smooth surface through an (a,b,3) array"""
    a, b, _ = v.shape; p = v
    def d(ax, w):
        if w: return np.roll(p, -1, ax)-np.roll(p, 1, ax)
        return np.gradient(p, axis=ax)
    n = np.cross(d(0, wrapu), d(1, wrapv)); n /= np.maximum(np.linalg.norm(n, axis=2), 1e-12)[..., None]
    i, j = np.meshgrid(np.arange(a if wrapu else a-1), np.arange(b if wrapv else b-1), indexing='ij')
    q = lambda i, j: ((i % a)*b+(j % b)).ravel()
    f = np.vstack([np.stack([q(i, j), q(i+1, j), q(i+1, j+1)], 1), np.stack([q(i, j), q(i+1, j+1), q(i, j+1)], 1)])
    m = Mesh(p.reshape(-1, 3), n.reshape(-1, 3), f)
    return m.flip() if flip else m
def tube(path, r, k=10, closed=False, squash=(1, 1), up=(0, 0, 1)):
    p = np.asarray(path, float); t = (np.roll(p, -1, 0)-np.roll(p, 1, 0)) if closed else np.gradient(p, axis=0)
    t /= np.linalg.norm(t, axis=1)[:, None]; up = np.broadcast_to(np.asarray(up, float), p.shape)
    a = np.cross(up, t); a /= np.maximum(np.linalg.norm(a, axis=1), 1e-9)[:, None]; b = np.cross(t, a)
    th = np.linspace(0, 2*np.pi, k, endpoint=False); r = np.broadcast_to(r, len(p))[:, None, None]
    v = p[:, None]+r*(a[:, None]*np.cos(th)[None, :, None]*squash[0]+b[:, None]*np.sin(th)[None, :, None]*squash[1])
    m = grid(v, closed, True)
    if ((m.n*(m.v-np.repeat(p, k, 0))).sum(1)).mean() < 0: m = m.flip()
    if not closed:
        caps = []
        for e, s in ((0, -1), (-1, 1)):
            ring = v[e]; n = t[e]*s; q = np.vstack([ring, p[e]]); f = [[i, (i+1) % k, k] for i in range(k)]
            c = flat(q, f); c = c if (c.n[0]*n).sum() > 0 else c.flip(); caps.append(c)
        m = merge([m]+caps)
    return m
def lathe(prof, seg=96):
    """revolve (r, y) profile about the y axis; profile order gives outward normals to its left"""
    pr = np.asarray(prof, float); th = np.linspace(0, 2*np.pi, seg, endpoint=False)
    v = np.stack([pr[:, None, 0]*np.cos(th), np.repeat(pr[:, 1:2], seg, 1), pr[:, None, 0]*np.sin(th)], 2)
    return grid(v, False, True)
def rbox(c, h, r, n=5, R=None):
    c, h = np.array(c, float), np.array(h, float); r = min(r, h.min()); ms = []
    for ax in range(3):
        for sg in (-1, 1):
            i, j = [(1, 2), (2, 0), (0, 1)][ax]
            def rc(k):  # border samples concentrated in the rounding
                e = np.tan(np.linspace(0, 1, n)*np.pi/4); return np.concatenate([-(h[k]-r)-r*e[::-1], (h[k]-r)+r*e])
            A, B = np.meshgrid(rc(i), rc(j), indexing='ij'); q = np.zeros(A.shape+(3,)); q[..., i], q[..., j], q[..., ax] = A, B, sg*h[ax]
            core = np.clip(q, -(h-r), h-r); d = q-core; d /= np.maximum(np.linalg.norm(d, axis=2), 1e-9)[..., None]
            m = grid(core+d*r); m.n = d.reshape(-1, 3)
            if sg < 0: m.f = m.f[:, ::-1]
            ms.append(m)
    m = merge(ms)
    if R is not None: m.v, m.n = m.v@R.T, m.n@R.T
    m.v = m.v+c; return m
def rot(axis, deg):
    a = np.radians(deg); c, s = np.cos(a), np.sin(a); i, j = [(1, 2), (2, 0), (0, 1)][axis]
    R = np.eye(3); R[i, i] = R[j, j] = c; R[i, j] = -s; R[j, i] = s; return R
def star(R, h=.18, w=.155, back=.12):
    """faceted three-pointed star, local u,v,w"""
    v = [[0, 0, h*R]]
    for k in range(6):
        a = np.pi/2+k*np.pi/3; q = R if k % 2 == 0 else R*w; v.append([q*np.cos(a), q*np.sin(a), 0])
    v += [[x, y, -back*R] for x, y, _ in v[1:]]
    f = []
    for k in range(6):
        a, b = 1+k, 1+(k+1) % 6; f += [[0, a, b], [a, a+6, b+6], [a, b+6, b]]
    return flat(v, f)
def place(m, p, n, up=(0, 0, 1)):
    n = np.asarray(n, float); n /= np.linalg.norm(n); v = np.asarray(up, float)-n*np.dot(up, n); v /= np.linalg.norm(v); u = np.cross(v, n)
    B = np.stack([u, v, n], 1); return Mesh(m.v@B.T+np.asarray(p), m.n@B.T, m.f)
def nrm(p): 
    g = grad(np.atleast_2d(p)); return g/np.linalg.norm(g, axis=1)[:, None]
def corner(s, z, rear=False):
    """surface point at wrap coordinate s (0 = centreline) and height z"""
    s, z = np.broadcast_arrays(np.atleast_1d(np.asarray(s, float)), np.asarray(z, float)); cx, sg = (3.25, 1) if rear else (.35, -1); th = np.linspace(0, 1.45, 260); dx, dy = sg*np.cos(th), np.sin(th); out = np.empty((len(s), 3))
    lo, hi = np.zeros((len(s), 260)), np.full((len(s), 260), 1.7); Zg = np.repeat(z[:, None], 260, 1)
    for _ in range(26): m = (lo+hi)/2; ins = field(cx+dx*m, dy*m, Zg) < 0; lo, hi = np.where(ins, m, lo), np.where(ins, hi, m)
    x, y = cx+dx*lo, dy*lo; t = y+.9*((X1-x) if rear else (x-X0)); t = np.maximum.accumulate(t+1e-9*np.arange(260), 1)
    for i in range(len(s)): out[i] = np.interp(s[i], t[i], x[i]), np.interp(s[i], t[i], y[i]), z[i]
    return out
def resample(P_, n):
    P_ = np.asarray(P_, float); d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P_, axis=0), axis=1))]; t = np.linspace(0, d[-1], n)
    return np.stack([np.interp(t, d, P_[:, i]) for i in range(P_.shape[1])], 1)
def wall(m, depth):
    b = m.boundary(); u = np.unique(b); idx = np.zeros(len(m.v), int); idx[u] = np.arange(len(u)); i, j = idx[b[:, 0]], idx[b[:, 1]]; L = len(u)
    t = m.v[b[:, 1]]-m.v[b[:, 0]]; o = np.cross(t, m.n[b[:, 0]]); a = np.zeros_like(m.v); np.add.at(a, b[:, 0], -o); np.add.at(a, b[:, 1], -o); a = a[u]; a /= np.maximum(np.linalg.norm(a, axis=1), 1e-12)[:, None]
    return Mesh(np.vstack([m.v[u], m.v[u]-m.n[u]*depth]), np.vstack([a, a]), np.vstack([np.stack([i, j, L+i], 1), np.stack([j, L+j, L+i], 1)]))

SF = lambda x, y: y+.9*(x-X0)
SR = lambda x, y: y+.9*(X1-x)
sym = lambda h: np.array(h+[(-a, b) for a, b in h[::-1]])

DLO = chaikin([(.79,.978),(1.05,1.140),(1.31,1.293),(1.50,1.368),(1.75,1.403),(2.1,1.416),(2.4,1.409),(2.7,1.377),(2.95,1.320),(3.16,1.240),(3.345,1.135),(3.30,1.060),(3.0,1.036),(2.6,1.022),(2.1,1.010),(1.6,1.001),(1.1,.990)], 3)
GRI = chaikin(sym([(0,.808),(.445,.803),(.512,.772),(.530,.700),(.478,.492),(.425,.434),(0,.428)]), 3, .12)
HL = chaikin([(.625,.690),(.645,.742),(.90,.786),(1.16,.806),(1.35,.800),(1.36,.775),(1.24,.715),(1.02,.662),(.74,.640),(.645,.650)], 3, .22)
TL = chaikin([(.36,.958),(.41,.905),(.72,.866),(1.0,.846),(1.24,.846),(1.42,.905),(1.44,.962),(1.30,.985),(1.0,.988),(.6,.976)], 3, .2)

def build(res=.012):
    import cams, fit_shape as FS, curves as CV; bz = CV.bez; pts = lambda *c: [tuple(q) for k in c for q in (bz(k) if isinstance(k, list) and isinstance(k[0], tuple) else k)]
    Q = cams.load(); M = body_mesh(res); M0 = M; g = .0024; _, M, _ = M.cut(lambda x, y, z: archd(x, z)); backs = []
    SG = dict(front=-1, side=-1, rear=1, q46=-1, q47=1); Z46 = lambda q: [(640+X/3.71, 540+Y/3.71) for X, Y in q]
    def uv(v, x, y, z):
        p = np.stack([x, SG[v]*np.abs(y), z], -1); q = Q[v]; w = ((p-q[:3])@(cams.R3(*q[3:6])@cams.BASE[v]).T)[..., 2]
        t = cams.project(v, q, p); return t[..., 0], t[..., 1], w/(1000*q[6])
    MASK = dict(q46=lambda x, y, z: np.where((x > .10) | (y < .2), 9., 0), q47=lambda x, y, z: np.where((x < 3.4) | (y < .1), 9., 0), front=lambda x, y, z: np.where(x > .15, 9., 0), rear=lambda x, y, z: np.where(x < 3.5, 9., 0), side=lambda x, y, z: np.where(y < .30, 9., 0))
    def reg(v, poly, n=2, k=.2, mask=True):
        """region bounded by an outline traced in photograph `v` (pixels), as a metric distance function"""
        P_ = fair(poly) if n else np.array(poly, float)
        def f(x, y, z): a, b, s = uv(v, x, y, z); return sdpoly(a, b, P_)*s+(MASK[v](x, y, z) if mask else 0)
        return f
    def half(v, a, b):
        """signed side of the traced line a->b"""
        a, b = np.array(a, float), np.array(b, float); d = (b-a)/np.linalg.norm(b-a)
        def f(x, y, z): u, w, s = uv(v, x, y, z); return ((u-a[0])*d[1]-(w-a[1])*d[0])*s
        return f
    def trace(v, pts, n=40, it=2, off=0.):
        """3-D path on the body under a traced photo line"""
        q = resample(fair(pts, False) if it else pts, n); p = FS.hit(v, q); p = p[np.isfinite(p).all(1)]; p[:, 1] = np.abs(p[:, 1]); return p+nrm(p)*off
    def loop(v, pts, n=90, it=3, off=0.): q = fair(pts); q = resample(np.vstack([q, q[:1]]), n+1)[:-1]; p = FS.hit(v, q); p[:, 1] = np.abs(p[:, 1]); return p+nrm(p)*off
    def cut(fn, gap=g, back=True):
        nonlocal M
        a, M, w = M.cut(fn, gap)
        if back and w is not None and len(w.f): backs.append(w.moved(-.013))
        return a
    C = lambda *p: [(a*.62+160, b*.62+380) for a, b in p]           # coordinates read in the 2000 px side crop
    # ------------------------------------------------------------------ side glass
    dlo = lambda *q: reg('side', bz(CV.WINDOW_OUTER)[:-1], 0)(*q)+np.where(q[2] < .9, 9, 0); din = lambda *q: reg('side', bz(CV.WINDOW_INNER)[:-1], 0)(*q)+np.where(q[2] < .9, 9, 0)
    glass = cut(dlo, .0014); inner, trim, _ = glass.cut(din)
    BL_ = bz(CV.B_LINE); dl_ = reg('side', [*map(tuple, BL_), (300,712), (300,392)], 0, .2, False); split = lambda *q: dl_(*q)            # B-pillar shut line
    cf, cr, _ = trim.cut(split, .0015)
    add('DoorFront/window_trim', cf.panel(.010, .0025, .002), 'trim_dark', True); add('DoorRear/window_trim', cr.panel(.010, .0025, .002), 'trim_dark', True)
    add('DoorFront/window_frame', cf.moved(-.014).panel(.024, .003), 'black_plastic', True); add('DoorRear/window_frame', cr.moved(-.014).panel(.024, .003), 'black_plastic', True)
    b1, b2 = half('side', *CV.B_FRONT), half('side', *CV.B_REAR)
    ms = half('side', C((712,236))[0], C((668,170))[0]); sgn = 1 if ms(np.array([.80]), np.array([.85]), np.array([1.0]))[0] < 0 else -1; sail, inner, _ = inner.cut(lambda *q: sgn*ms(*q)); add('DoorFront/mirror_sail', sail.panel(.006, .001), 'gloss_black', True)
    fg, rest, _ = inner.cut(lambda *q: -b1(*q)); pil, rg, _ = rest.cut(lambda *q: -b2(*q)); bf, br, _ = pil.cut(split, .002)
    add('DoorFront/pillar_cover', bf.panel(.008, .002, .001), 'gloss_black', True); add('DoorRear/pillar_cover', br.panel(.008, .002, .001), 'gloss_black', True)
    d1, d2_ = half('side', *CV.DIV_FRONT), half('side', *CV.DIV_REAR)
    rg, rest, _ = rg.cut(lambda *p: -d1(*p)); dv, qg, _ = rest.cut(lambda *p: -d2_(*p))
    add('DoorRear/quarter_divider', dv.panel(.008, .002, .001), 'gloss_black', True)
    for n, m in (('DoorFront/glass', fg), ('DoorRear/glass', rg), ('DoorRear/quarter_glass', qg)): add(n, m.moved(-.003), 'glass', True)
    # ------------------------------------------------------------------ screens and roof
    yw = lambda x, z: GB(x)-T['g1']*(z-E(x))-T['g2']*(z-E(x))*np.abs(z-E(x)); xf = lambda x, y: x-.17*y*y; hi = lambda z, h: np.where(z < h, 9, 0)
    ws = lambda x, y, z: smax(smax(y-yw(x, z)+.066, .645-xf(x, y), .04), xf(x, y)-1.335, .05)+hi(z, .8)
    w = cut(ws, 0); i, o, _ = w.cut(lambda *p: ws(*p)+.028); add('Windscreen/glass', i.moved(-.002), 'glass'); add('Windscreen/frit', o.panel(.006, .001, -.002), 'gloss_black')
    add('Windscreen/cowl', cut(lambda x, y, z: np.maximum(np.maximum(y-yw(x, z)+.055, .545-xf(x, y)), xf(x, y)-.66)+hi(z, .8), 0).moved(-.010), 'black_plastic')
    xr = lambda x, y: x+.28*y*y; ry = curve([(3.0,.585),(3.2,.605),(3.45,.655),(3.65,.690),(3.9,.72)], .06)
    rs = lambda x, y, z: smax(smax(y-ry(x)+.018, 3.115-x, .09), xr(x, y)-3.785, .05)+hi(z, .8)
    w = cut(rs, 0); i, o, _ = w.cut(lambda *p: rs(*p)+.026); add('RearScreen/glass', i.moved(-.002), 'glass_dark'); add('RearScreen/frit', o.panel(.006, .001, -.002), 'gloss_black')
    pan = lambda x, y, z: smax(smax(y-.548+.02*(x-2.1)**2, 1.343-xf(x, y), .03), x-2.86+.05*y*y, .05)+hi(z, 1.2)
    p = cut(pan); h_, p, _ = p.cut(lambda x, y, z: xf(x, y)-1.425, .002); a, b, _ = p.cut(lambda x, y, z: x-2.09, .003)
    add('Roof/header', h_.panel(.008, .002), 'roof_glass'); add('Roof/glass_front', a.panel(.008, .002), 'roof_glass'); add('Roof/glass_rear', b.panel(.008, .002), 'roof_glass')
    # ------------------------------------------------------------------ headlamps: front photo (inner part) + side photo (wrap)
    SZ = lambda p, rear=False: np.stack([np.abs(p[:, 1])+.9*((X1-p[:, 0]) if rear else (p[:, 0]-X0)), p[:, 2]], 1)
    fz = lambda *q: SZ(trace('front', q, len(q), 0)); sz = lambda *q: SZ(trace('side', q, len(q), 0)); rz = lambda *q: SZ(trace('rear', q, len(q), 0), True); szr = lambda *q: SZ(trace('side', q, len(q), 0), True)
    # head-lamp outline: three single arcs, each through front- and side-photo points together
    f3 = lambda q, tol: segfit(q*1000, 60, tol, 4)/1000
    h46 = lambda *q: SZ(trace('q46', Z46(q), len(q), 0))
    tp_ = f3(h46((195,225),(360,187),(530,146),(697,108),(760,104),(812,112),(868,140)), 5); bt_ = f3(h46((868,140),(845,190),(800,252),(745,293),(690,318),(600,344),(480,368),(350,386),(243,405)), 5); in_ = f3(h46((243,405),(205,348),(180,300),(176,262),(195,225)), 5)
    HL = np.vstack([tp_[:-1], bt_[:-1], in_[:-1]]); hl = lambda x, y, z: sdpoly(SF(x, y), z, HL)+np.where(x > .3, 9, 0)
    lamp = cut(hl); add('Headlight/cover', lamp.panel(.006, .0025), 'lamp_glass', True)
    bzl, ins, _ = lamp.cut(lambda *p: -(hl(*p)+.006)); add('Headlight/bezel', bzl.moved(-.007), 'gloss_black', True)
    add('Headlight/bucket', merge([lamp.moved(-.070), wall(lamp.moved(-.005), .066)]), 'lamp_dark', True)
    import lamps, closeup; wh, wt = closeup.warps(); lamps.head(add, lamp, hl, wh)
    # ------------------------------------------------------------------ tail lamps
    top_ = np.vstack([rz((773,529.3),(900,528.7),(1000,527.2),(1088,525)), szr((1340,530.7),(1325,532.2),(1308.6,534),(1293,537.4))]); top_ = np.vstack([top_[1:3][::-1]*[-1, 1], top_[:1]*[0, 1], top_[1:]]); top_ = f3(top_, 12); zc = lambda s: np.interp(s, *top_.T); se = float(top_[-1, 0])      # upper edge of the chrome moulding, z(s)
    th = lambda s: .0105+.0075*sstep(s, .75, 1.10); th_ = lambda s: th(s)*np.clip((se-s)/.17, 0, 1)**.8; brow = lambda s: .0125*(1-sstep(s, .62, 1.0))
    lt = lambda s: zc(s)-th_(s)-brow(s)-.001; ss = np.linspace(.50, se-.010, 80); inn = np.stack([np.linspace(.415, .50, 12), 0*np.zeros(12)], 1); z0 = float(rz((921,546.5))[0, 1]); inn[:, 1] = z0+(lt(.50)-z0)*np.sin(np.linspace(0, np.pi/2, 12))
    tip = szr((1282.5,547))[0]; bo = f3(np.vstack([[tip], szr((1315.7,553.3),(1335,557)), rz((1160,585.5),(1141.7,591.7),(1121.7,593.8),(1100,592.8),(1069,588),(1000,570.3),(950,557.5),(921,548))]), 12)
    RP_ = np.vstack([inn[:-1], np.stack([ss, lt(ss)], 1), bo[:-1]]); TL = RP_; tl = lambda x, y, z: sdpoly(SR(x, y), z, TL)+np.where(x < 2.5, 9, 0)
    TRK = [(772,300),(1055,300)]+pts(CV.TRUNK)+[(680,680),(400,560),(400,300)]
    trk = reg('rear', TRK, 0)
    chs = lambda x, y, z: np.maximum(np.maximum(reg('rear', [(300,527.5),(772,531.5),(1010,527),(1095,524),(1150,519),(1160,522),(1150,528),(1095,530),(1010,533),(772,537.5),(300,533)], 0)(x, y, z), 4.05-x), -9)
    def strip(hi, lo_, s0, s1, off, crown, k=9):
        s_ = np.linspace(s0, s1, 170); a_, b_ = [corner(s_, h(s_), True) for h in (hi, lo_)]; na, nb = nrm(a_), nrm(b_); m = grid(np.stack([a_*(1-t)+b_*t+(na*(1-t)+nb*t)*(off+crown*np.sin(np.pi*t)**.6) for t in np.linspace(0, 1, k)], 1)); return m if (m.n*np.repeat(na, k, 0)).sum(1).mean() > 0 else m.flip()
    for nm, m, mt in (('chrome', strip(zc, lambda s: zc(s)-th_(s), 0., se, .0012, .0038), 'chrome_satin'), ('brow', strip(lambda s: zc(s)-th_(s), lambda s: zc(s)-th_(s)-brow(s)-.001, 0., .99, .0008, .0004, 5), 'gloss_black')):
        a, b_ = m.split(trk(*m.v.T)+.0015)[0], m.split(trk(*m.v.T)-.0015)[1]; add('Trunk/'+nm, a, mt); add('Taillight/'+nm, b_, mt, True)
    lamp = cut(tl); inner, outer, _ = lamp.cut(trk, .002)
    add('Trunk/taillight_cover', inner.panel(.006, .0025), 'tail_glass', True); add('Taillight/cover', outer.panel(.006, .0025), 'tail_glass', True)
    sk_ = wall(inner.moved(-.001), .064).flip(); sk_.v = sk_.v+sk_.n*.0055; add('Trunk/taillight_skirt', sk_, 'paint', True)      # painted flank where the lamp stands clear of the hollow
    seam = lambda m, n, mt: [add(a+n, q, mt, True) for a, q in zip(('Trunk/taillight_', 'Taillight/'), m.split(trk(*m.v.T))) if len(q.f)]
    seam(merge([lamp.moved(-.045), wall(lamp.moved(-.005), .043)]), 'bucket', 'tail_dark')
    lamps.tail(add, lamp, trk, wt, lambda P_: reg('rear', P_, 0), lambda P_: reg('q47', P_, 0))
    # ------------------------------------------------------------------ grille
    # the insert lies on a plane leaning back 0.139 m/m with a slight sweep, independent of the bumper's curvature
    xg = lambda y, z: -0.8713+.004+0.1391*(z-0.4149)+0.1558*np.asarray(y)**2
    ong = lambda f: (lambda x, y, z: f(np.where(x > .15, x, xg(y, z)), y, z)); go, gi = ong(reg('front', CV.GRILLE_OUT, 0)), ong(reg('front', CV.GRILLE_IN, 0))
    def lay(m, d):
        n = np.stack([-np.ones(len(m.v)), 2*0.1558*m.v[:, 1], np.full(len(m.v), 0.1391)], 1); n /= np.linalg.norm(n, axis=1)[:, None]; return Mesh(np.stack([xg(m.v[:, 1], m.v[:, 2]), m.v[:, 1], m.v[:, 2]], 1)+n*d, n, m.f)
    G = cut(go, 0); core, frame, _ = G.cut(gi); fr_ = lay(frame, 0).panel(.075, .0065, .004); add('Grille/frame', fr_, 'chrome_grille')
    con, core2, _ = core.cut(lambda *q: -(gi(*q)+.0042)); core3 = lay(core2, 0); add('Grille/light_contour', lay(con, .0030), 'light_white'); add('Grille/back', merge([core3.moved(-.036), wall(core3.moved(-.001), .035)]), 'grille_black')
    inside = lambda p, m=.008: gi(p[:, 0], np.abs(p[:, 1]), p[:, 2]) < -m
    xg_ = lambda y, z: xg(y, z); ZG_ = np.linspace(.35, .85, 400); PY_ = uv('front', xg(0*ZG_, ZG_), 0*ZG_, ZG_)[1]; Z = lambda py: float(np.interp(-py, -PY_[::1], ZG_)) if PY_[0] < PY_[-1] else float(np.interp(py, PY_[::-1], ZG_[::-1]))
    ys = np.linspace(-.56, .56, 161); bars, thin, vert = [], [], []
    def blade(z, pr, out):
        x = xg_(np.abs(ys), 0*ys+z); p = np.stack([x, ys, 0*ys+z], 1); k = inside(p, .004); q = p[k]; n_ = len(q); pr = np.array(pr); V = np.stack([q[:, None, 0]+pr[None, :, 0], np.repeat(q[:, None, 1], len(pr), 1), z+np.repeat(pr[None, :, 1], n_, 0)], 2); F = []; j_ = len(pr)
        for i_ in range(n_-1):
            for j in range(j_): a, b = i_*j_+j, i_*j_+(j+1) % j_; F += [[a, b, a+j_], [b, b+j_, a+j_]]
        m = flat(V.reshape(-1, 3), F); o_ = np.stack([np.interp(m.v[:, 1], q[:, 1], q[:, 0])+pr[:, 0].mean(), m.v[:, 1], 0*m.v[:, 1]+z], 1); out.append(m if (m.n*(m.v-o_)).sum(1).mean() > 0 else m.flip())
    for py in (601.5, 638.5, 674, 707.5): blade(Z(py), [(-.012,-.0030),(-.0108,.0030),(-.002,.0042),(.020,.0036),(.020,-.0036),(-.002,-.0046)], bars)
    for py in (576.5, 588.5, 594.5, 610, 624.5, 630, 646, 660.5, 666, 681, 694.5, 700.5): blade(Z(py), [(.008,-.0009),(.008,.0009),(.016,.0009),(.016,-.0009)], thin)
    for y in np.arange(.092, .50, .092):
        zz = np.linspace(Z(719), Z(568), 60); xx = xg_(0*zz+y, zz)+.012; q = np.stack([xx, 0*zz+y, zz], 1); q = q[inside(q, .004)]
        if len(q) > 3: t_ = tube(q, .0010, 5, up=(0, 1, 0)); thin += [t_, t_.mirror()]
    raw('Grille/louvres', merge(bars), 'chrome_grille'); raw('Grille/lamellas', merge(thin), 'grille_line')
    zz = np.linspace(Z(711), Z(567), 40); xx = xg_(0*zz, zz)-.0155; cb = grid(np.stack([np.stack([xx+dx, 0*zz+dy, zz], 1) for dx, dy in ((.020,-.0068),(.002,-.0066),(0,-.0052),(0,.0052),(.002,.0066),(.020,.0068))], 1)); cb = cb if cb.n[:, 0].mean() < 0 else cb.flip(); raw('Grille/centre_bar', cb, 'chrome_grille')
    st = star(.0128, .06, .17); ss = []
    for r_, py in enumerate((585, 620, 656.5, 690.5)):
        z = Z(py)
        for y in np.arange(.026, .52, .0315):
            x = float(xg_(y, z)); p = np.array([[x, y, z]])
            if inside(p, .018)[0]: m = place(st, p[0]+[.006, 0, 0], [-1., -.6*y, .10]); ss += [m, m.mirror()]
    raw('Grille/stars', merge(ss), 'grille_star')
    sp = reg('front', [(753,607),(799,607),(799,671),(753,671)], 0); pn = core3.split(ong(sp)(*core3.v.T))[0]; add('Grille/sensor_panel', pn.moved(-.017).panel(.004, .001), 'sensor_black')
    # ------------------------------------------------------------------ front bumper
    SUR = Z46([(38,745),(60,690),(110,630),(180,578),(240,553),(330,543),(480,540),(560,549),(622,578),(682,643),(725,720),(741,785),(735,832),(700,880),(640,915),(560,934),(480,940),(300,935),(232,918),(160,870),(90,815),(45,772)])
    LOOP = Z46([(50,745),(75,700),(130,645),(200,597),(270,575),(330,571),(490,575),(560,590),(612,640),(660,720),(688,790),(688,832),(665,875),(620,900),(560,912),(480,917),(330,917),(250,908),(190,880),(120,820),(70,780)])
    a = cut(reg('q46', SUR, 2), 0); in46 = reg('q46', LOOP, 2); a, rim, _ = a.cut(lambda *q: in46(*q)+.006)
    add('BumperFront/intake_surround', rim.panel(.030, .003), 'gloss_black', True); add('BumperFront/intake_back', merge([a.moved(-.050), wall(a, .050)]), 'grille_black', True)
    lp = loop('q46', LOOP, 130, 2, .003); add('BumperFront/intake_chrome_loop', tube(lp, .0050, 10, True, up=nrm(lp)), 'chrome_dark', True)
    sl, st_ = [], []
    for q in ([(190,685),(380,681),(570,677)], [(232,780),(410,776),(592,771)]):
        p_ = trace('q46', Z46(q), 30, 1); st_.append(tube(p_-nrm(p_)*.010, .0026, 8, squash=(1.5, 1))); sl.append(tube(p_-nrm(p_)*.024-[0, 0, .007], np.sin(np.linspace(.25, np.pi-.4, len(p_)))**.4*.012, 10, squash=(1.5, .7)))
    add('BumperFront/intake_blades', merge(sl), 'gloss_black', True); add('BumperFront/intake_blade_chrome', merge(st_), 'chrome_dark', True)
    low = reg('front', [(300,744),(900,744),(944,747),(965,764),(992,784),(1003,789),(1003,800),(300,800)], 0); a = cut(lambda x, y, z: np.maximum(low(x, y, z), x+.45), 0); deep, lip, _ = a.cut(reg('front', [(300,763),(905,763),(938,767),(966,782),(300,783)], 0))
    add('BumperFront/lower_trim', lip.panel(.010, .002), 'gloss_black'); add('BumperFront/lower_intake', merge([deep.moved(-.055), wall(deep, .055)]), 'grille_black')
    ch = [tube(np.vstack([(lambda p: p*[1, -1, 1])(p)[::-1], p]), r, 8) for p, r in ((trace('front', [(750,757),(859,758),(910,757),(940,760.5),(960,769),(981,783)], 50, 1, .003), .0032), (trace('front', [(750,787),(850,786),(930,784),(965,786),(990,789)], 50, 1, .003), .0042), (trace('front', [(750,750),(890,750)], 20, 0, .003), .0026))]; raw('BumperFront/lower_chrome', merge(ch), 'chrome_dark')
    blk = reg('q46', [*Z46([(60,232),(195,222)]), *map(tuple, segfit(Z46([(195,225),(176,262),(180,300),(205,348),(243,405)]), 20, 1.)), *map(tuple, segfit(Z46([(243,405),(192,455),(140,520),(85,592),(40,652),(-5,708),(-60,752),(-130,775),(-210,782)]), 40, 1.2)), *Z46([(-260,640),(-100,300)])], 0); add('Grille/lower_surround', cut(blk, 0).panel(.010, .002, -.002), 'gloss_black')
    import json as _j, os as _o; _X = _j.load(open(_o.path.join(_o.path.dirname(_o.path.abspath(__file__)), 'survey.json')))['X']; t_, b_ = np.array(_X['plate_f_t']), np.array(_X['plate_f_b']); u_ = (t_-b_)*[1, 0, 1]; u_ /= np.linalg.norm(u_)
    global PFC, PFN; PFN = np.array([-u_[2], 0, u_[0]]); PFC = (t_+b_)/2*[1, 0, 1]-[.006, 0, 0]; raw('BumperFront/plate', place(rbox([0, 0, 0], [.260, .0555, .003], .0025, 4), PFC, PFN), 'plate'); raw('BumperFront/plate_holder', place(rbox([0, 0, 0], [.267, .0610, .012], .004, 4), PFC-PFN*.013, PFN), 'gloss_black')
    chin = cut(lambda x, y, z: np.maximum(np.maximum(z-.212, x+.55), y-.62)); add('BumperFront/splitter', chin.panel(), 'gloss_black')
    # ------------------------------------------------------------------ rear bumper
    ex = [(1009,833),(1018,826),(1060,821.5),(1120,820.5),(1144,826),(1159,840),(1151,852),(1120,857.5),(1060,858),(1036,852),(1018,843)]; eo = reg('rear', bz(CV.EXHAUST_OUT)[:-1], 0); ei = reg('rear', bz(CV.EXHAUST_IN)[:-1], 0)
    o = cut(eo, 0); hole, ring, _ = o.cut(ei); add('BumperRear/exhaust_tip', ring.panel(.05, .003, .007), 'chrome_satin', True); add('BumperRear/exhaust_inner', merge([hole.moved(-.09), wall(hole, .09)]), 'grille_black', True)
    kk = lambda x, y, z: np.minimum(reg('rear', [(400,789.5),(850,788.5),(950,784),(1000,775.5),(1060,765),(1118,758),(1150,757.5),(1171,767),(1183,785),(1190,808),(1190,900),(400,900)], 0)(x, y, z)+np.where(x < 4.02, 9, 0), np.maximum(np.maximum(-half('side', (1226,700), (1372,637))(x, y, z), 3.55-x), 0-9)+np.where(y < .55, 9, 0)+np.where(z > .52, 9, 0))
    sidel = np.vstack([bz(CV.DIFFUSER_SIDE), [(1200,706),(1200,760),(1400,760),(1400,614)]])
    kk2 = lambda x, y, z: np.minimum(reg('rear', bz(CV.DIFFUSER_REAR), 0)(x, y, z)+np.where(x < 4.12, 9, 0), reg('side', sidel, 0)(x, y, z)+np.where((x < 3.5) | (y < .5), 9, 0))
    dif = cut(kk2); add('BumperRear/diffuser', dif.panel(), 'gloss_black')
    cs = trace('rear', bz(CV.REAR_CHROME), 110, 0, .004); raw('BumperRear/chrome', tube(np.vstack([(cs*[1, -1, 1])[::-1], cs[1:]]), .0068, 12, squash=(.7, 1.35)), 'chrome_satin')
    up_ = trace('rear', [(1003,820.5),(1040,815.5),(1090,812.5),(1135,812),(1150,817)], 40, 1, .003); add('BumperRear/exhaust_finisher', tube(up_, np.interp(np.linspace(0, 1, len(up_)), [0,.25,.8,1], [.0015,.0055,.0065,.002]), 10, squash=(.8, 1.3)), 'chrome_satin', True)
    fn = []
    for px in (772.5, 902.5, 642.5): p = np.array(FS.hit('rear', [(px, 838), (px, 846), (px, 854)])); fn.append(tube(p+[.004, 0, 0], .0075, 4, squash=(.8, 1), up=(0, 1, 0)))
    raw('BumperRear/diffuser_fins', merge(fn), 'gloss_black')
    rf = cut(reg('rear', [(1043,707.5),(1100,704),(1155,702),(1169,706),(1150,713),(1060,717),(1050,715)], 1, .2), 0); add('BumperRear/reflector', rf.moved(-.004).panel(.01, .001), 'tail_glass_solid', True)
    # plate, band between the lamps
    # the handle is a real slot between the moulding and the painted hollow
    slot = lambda *q: np.maximum(reg('rear', bz(CV.SLOT), 0)(*q), 4.05-q[0]); sl_ = cut(slot, 0); add('Trunk/handle_slot', merge([sl_.moved(-.034), wall(sl_, .034)]), 'band_black')
    import json as _j, os as _o; _X = _j.load(open(_o.path.join(_o.path.dirname(_o.path.abspath(__file__)), 'survey.json')))['X']; t_, b_ = np.array(_X['plate_r_t']), np.array(_X['plate_r_b']); u_ = (t_-b_)*[1, 0, 1]; u_ /= np.linalg.norm(u_)
    global PLC, PLN; PLN = np.array([u_[2], 0, -u_[0]]); PLC = (t_+b_)/2*[1, 0, 1]
    raw('Trunk/plate_holder', place(rbox([0, 0, 0], [.266, .0600, .008], .004, 4), PLC-PLN*.010, PLN), 'gloss_black'); raw('Trunk/license_plate', place(rbox([0, 0, 0], [.260, .0555, .003], .0025, 4), PLC, PLN), 'plate')
    # ------------------------------------------------------------------ body panels
    HF = [(748.5,300),(500,300),(500,534.5)]+pts(CV.HOOD)[:-39]+[(1200,482),(1200,300)]
    yh = curve([(-.9,.86),(-.44,.838),(-.2,.846),(.2,.856),(.42,.858),(.52,.835),(.58,.79),(.62,.74)], .035); hf = reg('front', HF, 0)
    hood = cut(lambda x, y, z: smax(np.maximum(hf(x, y, z)-np.where(x > .15, 9, 0) if False else np.where(x > .1, -9, hf(x, y, z)), y-yh(x)), np.maximum(xf(x, y)-.538, .6-z), .02), g, False); add('Hood/skin', hood.panel(), 'paint'); inner_hood(hood, yh, xf)
    ba = FS.hit('front', [(748.5, 543)])[0]; ba[1] = 0; n = nrm(ba)[0]; th = np.linspace(0, 2*np.pi, 48, endpoint=False); c_ = place(Mesh(np.stack([.0175*np.cos(th), .0175*np.sin(th), 0*th], 1), np.zeros((48, 3)), np.zeros((0, 3), int)), ba+n*.002, n).v; raw('Grille/badge', merge([tube(c_, .0022, 8, True, up=n), place(star(.0155, .14, .13), ba+n*.001, n)]), 'chrome')
    FC = C((605,-40),(600,240),(585,262),(576,300),(571,345),(570,400),(575,455),(584,500),(593,521)); BC = C((1026,511),(1018,440),(1015,375),(1019,310),(1028,252),(1040,170),(1052,115),(1064,66),(1072,20)); RC = C((1360,499),(1371,494),(1377,470),(1383,437),(1397,405),(1420,371),(1450,344),(1482,319),(1510,298),(1530,278),(1541,256),(1543,238),(1536,212),(1520,180),(1500,100),(1420,30),(1200,20))
    lowz = lambda z: np.where(z < .20, 9., 0); topw = bz(CV.WINDOW_OUTER[:4])[::-1]
    OUT = pts(CV.DOOR_F)+[tuple(q) for q in bz(CV.DOOR_BOTTOM)[::-1][1:]]+[tuple(q) for q in bz(CV.DOOR_R)[::-1][1:]]+[tuple(q) for q in topw[1:-1]]; ot = reg('side', OUT, 0); allf = lambda *q: ot(*q)+lowz(q[2])
    dfn = lambda *p: np.maximum(allf(*p), split(*p)); drn = lambda *p: np.maximum(allf(*p), -split(*p))
    HX = lambda q: [((835+a/8.333)/1.2, (640+b/8.333)/1.2) for a, b in q]
    PK = [(205,241),(214,221),(268,186),(370,164),(560,151),(770,142),(783,150),(778,180),(731,230),(700,244),(560,253),(240,263),(210,256)]; BLD = [(214,243),(226,231),(286,206),(380,189),(560,176),(764,167),(772,172),(766,186),(724,224),(696,236),(560,245),(242,255),(218,251)]
    for n, sh in (('Front', (0, 0)), ('Rear', (284.6, -5.6))):
        mv = lambda q: [(a+sh[0], b+sh[1]) for a, b in HX(q)]; pk = reg('side', mv(PK), 1, .2); bd = reg('side', mv(BLD), 1, .2); q = lamps.subdiv(cut(pk, 0), 2)
        add(f'Door{n}/handle_pocket', merge([q.moved(-.020), wall(q, .020)]), 'black_plastic', True); b_ = q.split(bd(*q.v.T))[0]; add(f'Door{n}/handle', b_.panel(.012, .0022, .0012), 'paint', True)
        ln = trace('side', mv([(232,222),(290,193),(390,175),(560,162),(766,154)]), 30, 1, -.004); add(f'Door{n}/handle_chrome', tube(ln, .0011, 6), 'chrome_dark', True)
    VX = lambda q: [((520+a/10)/1.2, (650+b/10)/1.2) for a, b in q]
    vr = lamps.subdiv(cut(reg('side', VX([(160,292),(180,262),(300,240),(560,216),(740,207),(776,230),(779,300),(750,346),(700,358),(330,376),(288,372),(218,340),(164,306)]), 1, .2), 0), 2); f_ = lambda q, n_=1: reg('side', VX(q), n_, .15)
    ins = vr.split(f_([(176,292),(192,272),(304,250),(560,227),(734,219),(764,236),(767,297),(742,336),(698,347),(330,365),(292,361),(228,332),(180,305)])(*vr.v.T)); add('Fender/badge', ins[1].panel(.008, .0015, .003), 'gloss_black', True)
    cap = ins[0].split(half('side', VX([(322,380)])[0], VX([(352,230)])[0])(*ins[0].v.T)); a_, b_ = cap if cap[0].v[:, 0].mean() < cap[1].v[:, 0].mean() else cap[::-1]
    add('Fender/badge_cap', a_.panel(.008, .002, .0025), 'chrome_dark', True); add('Fender/badge_vent', merge([b_.moved(-.012), wall(b_, .012)]), 'grille_black', True)
    bars_ = [tube(trace('side', VX(q), 14, 1, -.003), r, 6, squash=(1, .8)) for q, r in (([(420,325),(520,318),(600,300),(720,290)], .0022), ([(560,285),(640,280),(745,272)], .0016), ([(735,240),(752,260),(752,310),(715,338),(690,340)], .0028), ([(388,262),(392,300),(378,335)], .0024))]; add('Fender/badge_chrome', merge(bars_), 'chrome_dark', True)
    kb = len(backs); df = cut(dfn); dr = cut(drn); wd = backs[kb:]; del backs[kb:]; [add(n, w, 'black_plastic', True) for n, w in zip(('DoorFront/edge_seal', 'DoorRear/edge_seal'), wd)]; add('DoorFront/skin', df.panel(), 'paint', True); add('DoorRear/skin', dr.panel(), 'paint', True)
    da = lambda *p: np.minimum(dfn(*p), drn(*p)); ap = M0.split(np.maximum(da(*M0.v.T), .5-M0.v[:, 1]))[0]; bl_ = lambda p: np.abs(p[:, 0]-BX(p[:, 2]))
    ring = ap.split(np.minimum(-(da(*ap.v.T)+np.where(ap.v[:, 2] > .97, .030, .050)), bl_(ap.v)-.055))[0]; ring = ring.split(np.maximum(-9, -da(*ring.v.T)*0-1))[0]; add('Frame/door_aperture', ring.moved(-.056).panel(.03, .004), 'paint', True)
    sl = ap.split(np.maximum(-(da(*ap.v.T)+.030), da(*ap.v.T)+.022))[0]; add('Body/door_seal', sl.moved(-.050).panel(.004, .003), 'rubber', True)
    # side skirt, black shadow strip between door and skirt
    SKB = bz(CV.SKIRT); sk = cut(lambda x, y, z: np.maximum(np.maximum(reg('side', [*map(tuple, SKB), (1040,760), (430,760)], 0)(x, y, z), z-.42), np.where((x < .25) | (x > 2.95), 9., -9.)), .0012); add('Body/side_skirt', sk.panel(), 'paint', True)
    gp = cut(reg('side', [tuple(q) for q in bz(CV.DOOR_BOTTOM)[::-1]]+[tuple(q) for q in SKB[::-1] if 526 < q[0] < 1009], 0), 0); add('Body/sill_strip', gp.moved(-.006), 'gloss_black', True)
    ln = trace('side', [tuple(q) for q in bz(CV.SILL_BLACK)[::6]], 70, 1, .001); add('Body/sill_moulding', tube(ln, .0032, 8, squash=(.7, 1)), 'trim_dark', True)
    trunk = cut(lambda x, y, z: np.maximum(trk(x, y, z), 3.80-xr(x, y)), g, False); tp = hollow(lamps.subdiv(trunk.panel(), 1), tl); add('Trunk/skin', tp, 'paint'); add('Trunk/inner_panel', hollow(merge([trunk.moved(-.062).flip(), wall(trunk.moved(-.012), .05)]), tl), 'carpet')
    TR = cut(lambda x, y, z: np.maximum(np.maximum(y-.70, z-.26), np.maximum(-.50-x, x-3.60)), .003); t1, t2, _ = TR.cut(lambda x, y, z: x-.75, .003); t2, t3, _ = t2.cut(lambda x, y, z: x-2.80, .003)
    for n, t in (('front', t1), ('mid', t2), ('rear', t3)): add('Underbody/tray_'+n, t.panel(.01), 'black_plastic')
    rl = curve([(1.2,.60),(1.5,.600),(2.1,.572),(2.9,.572),(3.15,.585)], .1); RP = cut(lambda x, y, z: np.maximum(np.maximum(y-rl(x), 1.28-z), 0-9)); add('Roof/panel', RP.panel(), 'paint')
    RBL = [tuple(q) for q in bz(CV.REAR_BUMPER)[::-1]]+[(1300,545),(1352,549),(1420,552),(1420,800),(1160,800)]; RB = cut(lambda x, y, z: np.where(y > .45, reg('side', RBL, 0)(x, y, z), 9.)*1. if False else np.maximum(reg('side', RBL, 0, .2, False)(x, y, z), 3.2-x)); add('BumperRear/skin', RB.panel(), 'paint')
    FBL = [(100,586),(190,584),(214,577),(244,574),(258,578)]+pts(CV.FRONT_BUMPER)+[(330,612),(330,800),(100,800)]; FB = cut(lambda x, y, z: np.maximum(reg('side', FBL, 0, .2, False)(x, y, z), x+.02)); add('BumperFront/skin', FB.panel(), 'paint')
    fp_ = reg('side', [(60,380),(470,380),(531,511),(543,517.5),(546,535),(546,770),(60,770)], 0); FE = cut(lambda x, y, z: np.maximum(np.maximum(fp_(x, y, z), x-.95), .15-z)); add('Fender/skin', FE.panel(), 'paint', True)
    fl = reg('side', bz(CV.FUEL)[:-1], 0); fuel, rest, w = M.cut(fl, g); add('Body/fuel_flap', fuel.panel(), 'paint', True); add('Body/fuel_flap_back', w.moved(-.013), 'black_plastic', True); add('Body/side_outer', rest.panel(), 'paint', True)
    add('Body/shutline_backing', hollow(merge(backs), tl), 'black_plastic')
    details(); interior(M, df, dr); wheels(); import mech; mech.build(); return P
BX = lambda z: np.interp(z, [.25,.42,.57,.71,.85,.99,1.13,1.28,1.45], [1.87,1.825,1.82,1.835,1.858,1.888,1.918,1.948,1.985])   # B-pillar centre line

def hollow(m, tl):
    """number-plate hollow: deepest under the handle slot, its floor running out to a crisp U-shaped rim"""
    rim = lambda y, z: (np.abs(y/.412)**3.0+np.abs(np.minimum(z-.938, 0)/.214)**3.0+1e-12)**(1/3.0)-1
    def depth(y, z): s = np.maximum(-rim(y, z), 0); return (.007+.036*np.clip((z-.724)/.214, 0, 1)**1.15)*(1-np.exp(-(s/.13)**1.15))*(1-sstep(z, .938, .950))
    on = lambda q: np.where((q[:, 0] > 4.0) & (q[:, 2] < .951), rim(q[:, 1], q[:, 2]), 1.); a, b = m.split(on(m.v)); y, z = a.v[:, 1], a.v[:, 2]; h = 5e-4
    gy = (depth(y+h, z)-depth(y-h, z))/(2*h); gz = (depth(y, z+h)-depth(y, z-h))/(2*h); n = a.n+a.n[:, :1]*np.stack([0*y, gy, gz], 1); a.n = n/np.linalg.norm(n, axis=1)[:, None]; a.v = a.v-np.stack([depth(y, z), 0*y, 0*y], 1); return merge([a, b])
def mc(fn, b, res):
    ax = [np.arange(l-2*res, h+2*res, res) for l, h in b]; vol = fn(*np.meshgrid(*ax, indexing='ij')); v, f, _, _ = marching_cubes(vol.astype(np.float32), 0)
    v = v*res+np.array([a[0] for a in ax]); g = np.empty_like(v, float)
    def G(v):
        for i in range(3): d = np.zeros(3); d[i] = 1e-3; g[:, i] = (fn(*(v+d).T)-fn(*(v-d).T))/2e-3
        return g
    v = v.astype(float)
    for _ in range(3): q = G(v); v = v-q*np.clip(fn(*v.T)/np.maximum((q*q).sum(1), 1e-3), -.004, .004)[:, None]
    n = G(v).copy(); n /= np.linalg.norm(n, axis=1)[:, None]; a, b_, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    if (np.cross(b_-a, c-a)*n[f[:, 0]]).sum(1).mean() < 0: f = f[:, ::-1]
    return Mesh(v, n, f)

def details():
    # mirrors
    def hs(x, y, z):
        u = (y-.955)/.112; t = np.clip((u+1)/2, 0, 1)
        cx = 1.085+.030*t; cz = 1.062+.010*t
        hz = np.where(z > cz, np.interp(t, [0,.12,.30,.55,.8,1], [.050,.071,.075,.062,.046,.032]), np.interp(t, [0,.3,1], [.040,.043,.041])); front = .150-.045*t**2
        X = x-cx; e = (np.abs(np.minimum(X, 0)/front)**2.3+np.abs((z-cz)/hz)**2.7+np.abs(u)**6+1e-9)**(1/2.4)
        return smax((e-1)*.05, X-.034, .012)
    m = mc(hs, [(.88, 1.18), (.82, 1.09), (.96, 1.17)], .005)
    glassf = lambda x, y, z: np.maximum(np.maximum(np.abs(y-.955)-.090, np.abs(z-1.069)-.043), 1.085-x)+np.maximum(0, np.abs(y-.955)/.090+np.abs(z-1.069)/.043-1.65)*.05
    gl, m, _ = m.cut(lambda *p: np.where(p[0] > 1.105, glassf(*p), .05), .0015); add('DoorFront/mirror_glass', gl, 'mirror', True)
    lo, up, _ = m.cut(lambda x, y, z: z-1.040); sig, up, _ = up.cut(lambda x, y, z: np.maximum(np.abs(z-1.0455)-.0035, x-1.085)); add('DoorFront/mirror_cap', up, 'gloss_black', True); add('DoorFront/mirror_base', lo, 'gloss_black', True); add('DoorFront/mirror_signal', sig, 'gloss_black', True)
    y0 = side_y(.90, .955); p = np.array([[.985, .835, .990], [1.000, .865, .996], [1.025, .895, 1.008], [1.045, .925, 1.028]]); add('DoorFront/mirror_stalk', tube(resample(p, 14), .018, 12, squash=(1.8, .7), up=(0, 0, 1)), 'gloss_black', True)
    # wipers
    ws = []
    for a, b in (((.735, .62), (.80, -.02)), ((.70, -.05), (.80, -.60))):
        t = np.linspace(0, 1, 26); y = a[1]+(b[1]-a[1])*t; x = np.interp(t, [0, 1], [a[0], b[0]])*0+.680+.17*y*y+.045*np.sin(np.pi*t)*.6
        z = top_z(x, np.abs(y)); ws += [tube(np.stack([x, y, z+.010], 1), .0045, 6), tube(np.stack([x, y, z+.003], 1), .003, 6)]
    raw('Windscreen/wipers', merge(ws), 'black_plastic')
    # standing star ornament
    x = -.640; z = float(top_z(x, 0.)); th = np.linspace(0, 2*np.pi, 64, endpoint=False); c = np.stack([0*th+x, .0365*np.cos(th), z+.056+.0365*np.sin(th)], 1)
    s = star(.0350, .16, .13, 0); s2 = place(s, [x, 0, z+.056], [-1, 0, 0]); s3 = place(s, [x, 0, z+.056], [1, 0, 0])
    base = lathe([(.0001, .013), (.005, .012), (.008, .006), (.018, .003), (.022, 0), (.022, -.006)], 40); base = Mesh(base.v[:, [0, 2, 1]]+[x, 0, z], base.n[:, [0, 2, 1]], base.f[:, ::-1])
    if (base.n[:, 2]).mean() < 0: base.n = -base.n; base.f = base.f[:, ::-1]
    raw('Hood/star', merge([tube(c, .0030, 10, True, up=(1, 0, 0)), s2, s3, base, tube(np.array([[x, 0, z], [x, 0, z+.012], [x, 0, z+.021]]), .0038, 10, up=(1, 0, 0))]), 'chrome')
    # rear emblem
    import fit_shape as FS; z = float(FS.hit('rear', [(772, 502)])[0][2]); x = float(tail_x(0., z)); n = nrm([x, 0, z])[0]; p = np.array([x, 0, z]); r = .0415; c = np.stack([np.cos(th)*r, np.sin(th)*r, 0*th], 1); c = place(Mesh(c, c*0, np.zeros((0, 3), int)), p+n*.004, n).v
    raw('Trunk/star', merge([tube(c, .0032, 10, True, up=n), place(star(.0400, .16, .13), p+n*.003, n)]), 'chrome')
    global PLZ, PLX; q = FS.hit('rear', [(772, 562), (772, 620)]); PLZ = float(q[:, 2].mean()); PLX = float(tail_x(0., PLZ))
    # wheel houses
    ms = []
    for c in (0, WB):
        a = np.linspace(-.32, np.pi+.32, 48); y = np.array([.885, .80, .60, .56]); r = np.array([ARCH+.006, ARCH+.018, ARCH+.018, ARCH+.01])
        v = np.stack([c+r[None]*np.cos(a)[:, None], np.repeat(y[None], 48, 0), ZW+r[None]*np.sin(a)[:, None]], 2); m = grid(v)
        ctr = np.array([c, 0, ZW]); 
        if (m.n*(m.v*[1, 0, 1]-ctr)).sum(1).mean() > 0: m = m.flip()
        d = np.vstack([v[:, -1], [[c, .56, ZW]]]); f = [[i, i+1, 48] for i in range(47)]; k = flat(d, f); k = k if k.n[0, 1] > 0 else k.flip(); ms += [m, k]
    add('Body/wheel_houses', merge(ms), 'black_plastic')

def interior(M, df, dr):
    B, L2, D = 'leather', 'leather_dark', 'interior_dark'
    seats, flutes, dark = [], [], []
    for x, rear in ((1.62, 0), (2.74, 1)):
        y = .39; zb = .52 if not rear else .55; tiltb = 22 if not rear else 28
        seats.append(rbox([x, y, zb], [.27, .20, .075], .055, 6, rot(1, 5)))
        for s in (-1, 1): seats.append(rbox([x+.01, y+s*.215, zb+.03], [.25, .042, .075], .040, 5, rot(1, 5)))
        R = rot(1, tiltb); o = np.array([x+.26, y, zb+.06])
        L = lambda u, v, w: o+R@np.array([u, v, w])
        seats.append(rbox(L(.04, 0, .30), [.055, .19, .30], .05, 6, R))
        for s in (-1, 1): seats.append(rbox(L(.01, s*.205, .27), [.075, .045, .26], .042, 5, R))
        for k in range(6): seats.append(rbox(L(-.018, 0, .10+.075*k), [.018, .155, .034], .017, 4, R))
        for k in range(6): seats.append(rbox([x-.20+.075*k, y, zb+.072-.0066*(k-3)], [.034, .155, .016], .015, 4, rot(1, 5)))
        seats.append(rbox(L(.030, 0, .665), [.045, .145, .075], .043, 6, R)); flutes.append(rbox(L(-.035, 0, .655), [.030, .13, .055], .029, 5, R))
    add('Interior/seats', merge(seats), B); add('Interior/headrests', merge(flutes), B)
    raw('Interior/console', merge([rbox([1.72, 0, .52], [.62, .125, .13], .035, 5), rbox([2.84, 0, .60], [.38, .12, .10], .04, 5)]), D)
    ys = np.linspace(-.76, .76, 40); pr = np.array([(.80,1.005),(.95,1.022),(1.03,1.012),(1.075,.975),(1.085,.93),(1.06,.86),(1.10,.80),(1.09,.70),(1.00,.60)]); pr = np.vstack([chaikin(pr, 2, closed=False)])
    v = np.stack([np.repeat(pr[None, :, 0], 40, 0)-.10*np.abs(ys[:, None]/.76)**3, np.repeat(ys[:, None], len(pr), 1), np.repeat(pr[None, :, 1], 40, 0)], 2); m = grid(v)
    if m.n[:, 2].mean() < 0: m = m.flip()
    raw('Interior/dash', m, D)
    raw('Interior/screen_frame', rbox([1.088, .0, .905], [.008, .70, .085], .008, 4, rot(1, 12)), 'gloss_black')
    raw('Interior/screens', merge([rbox([1.098, y, .905], [.003, w, .073], .003, 3, rot(1, 12)) for y, w in ((-.43, .235), (0, .175), (.43, .235))]), 'screen')
    th = np.linspace(0, 2*np.pi, 64, endpoint=False); R = rot(1, -66); c = np.stack([.185*np.cos(th), .19*np.sin(th), 0*th], 1)@rot(1, 66).T; o = np.array([1.30, -.39, .845])
    raw('Interior/wheel', merge([tube(c+o, .0155, 12, True, up=rot(1, 66)@np.array([0, 0, 1.])), rbox(o-np.array([.02, 0, 0]), [.075, .085, .018], .017, 5, rot(1, 66)), tube(np.array([[1.29, -.39, .84], [1.29, -.30, .84], [1.295, -.21, .845]]), .012, 8), tube(np.array([[1.29, -.39, .84], [1.29, -.48, .84], [1.295, -.57, .845]]), .012, 8)]), L2)
    # shell: headliner, door cards, floor, bulkheads
    for nm, d, xs, sx in (('DoorFront/', df, (1.05, 1.74), .98), ('DoorRear/', dr, (2.02, 2.72), 2.10)):
        inn = d.moved(-.048).flip(); up, lo = inn.split(.985-inn.v[:, 2]); add(nm+'inner_frame', merge([up, wall(d.moved(-.010), .038)]), 'paint', True); add(nm+'card', lo, B, True)
        t = np.linspace(*xs, 24); off = lambda z, o: np.stack([t, side_y(t, 0*t+z)-o, 0*t+z], 1)
        add(nm+'card_wood', tube(off(.90, .058), .024, 10, squash=(.4, 1)), 'wood', True)
        add(nm+'card_ambient', tube(off(.868, .056), .004, 6), 'light_ambient', True)
        add(nm+'armrest', tube(off(.735, .085), .045, 14, squash=(1, .75)), L2, True)
        add(nm+'pocket', tube(off(.42, .072), .042, 12, squash=(.7, 1.3)), L2, True)
        c = np.array([sx, float(side_y(sx, .52))-.052, .52]); n = np.array([0, -1., 0]); q = [lathe([(.0001, .010), (.03, .009), (.066, .004), (.070, 0)], 40)]; q = q[0] if q[0].n[:, 1].mean() > 0 else q[0].flip(); th = np.linspace(0, 2*np.pi, 40, endpoint=False)
        add(nm+'speaker', merge([Mesh(q.v*[1, -1, 1]+c, q.n*[1, -1, 1], q.f[:, ::-1])]+[tube(np.stack([r*np.cos(th), 0*th-.007+r*.05, r*np.sin(th)], 1)+c, .0018, 6, True, up=(0, 1, 0)) for r in (.02, .035, .05, .067)]), 'steel', True)
        add(nm+'pull', tube(np.array([[xs[0]+.10+.012*k, float(side_y(xs[0]+.1, .80))-.075, .80+.0*k] for k in range(10)]), .009, 8), 'chrome', True)
    X, Y = np.meshgrid(np.linspace(1.42, 3.0, 30), np.linspace(-.60, .60, 24), indexing='ij'); Z = top_z(X, np.abs(Y))-.040; m = grid(np.stack([X, Y, Z], 2)); m = m if m.n[:, 2].mean() < 0 else m.flip()
    e = np.array([[1.40, 0, 0]]); keep = pan_mask(m); raw('Interior/headliner', keep, 'headliner')
    X, Y = np.meshgrid([.75, 3.2], [-.86, .86], indexing='ij'); m = grid(np.stack([X, Y, X*0+.30], 2)); raw('Interior/floor', m if m.n[0, 2] > 0 else m.flip(), D)
    raw('Interior/shelf', rbox([3.38, 0, 1.03], [.32, .62, .012], .01, 3), D)
def inner_hood(hood, yh, xf):
    inn = hood.moved(-.030).flip(); q = lambda m: np.abs(m.v[:, 1])
    add('Hood/inner_panel', merge([inn, wall(hood.moved(-.010), .020)]), 'paint')
    pad = hood.split(np.maximum(np.maximum(q(hood)-yh(hood.v[:, 0])+.09, xf(*hood.v[:, :2].T)-.46), -.60-hood.v[:, 0]))[0]
    p2 = []
    for x0, x1 in ((-.60, -.26), (-.22, .10), (.14, .46)):
        for y0, y1 in ((-1, .20), (.24, 1)): 
            m = pad.split(np.maximum(np.maximum(x0-pad.v[:, 0], pad.v[:, 0]-x1), np.maximum(y0-pad.v[:, 1], pad.v[:, 1]-y1)))[0]
            if len(m.f): p2.append(m.moved(-.036).flip().panel(.008, .003))
    add('Hood/insulation', merge(p2), 'insulation')
def pan_mask(m):
    x, y = np.abs(m.v[:, 1]), m.v[:, 0]
    return m.split(np.maximum(np.maximum(x-.45, 1.62-y), y-2.70))[1]

def wheels():
    sec = []
    ro, w = RW, .1225
    ty = [(.262,-.100),(.272,-.113),(.292,-.1215),(.318,-.1235),(.340,-.1185),(.354,-.109),(.3615,-.096),(.3645,-.080)]
    tr = []
    for c in (-.055, -.018, .018, .055):
        tr += [(ro-.0008*abs(c)/.05, c-.0052), (ro-.007, c-.0044), (ro-.007, c+.0044), (ro-.0008*abs(c)/.05, c+.0052)]
    prof = ty+tr+[(r, -y) for r, y in ty[::-1]]
    def out(m): # normals away from tyre core circle
        rr = np.hypot(m.v[:, 0], m.v[:, 2]); return m
    v = np.array(prof); d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(v, axis=0), axis=1))]
    segs = [lathe(chaikin(v[:9], 2, closed=False), 128), lathe(v[8:-8], 128), lathe(chaikin(v[-9:], 2, closed=False), 128)]
    a, b = segs[1].v[segs[1].f[:, 0]], 0; mid = flat(segs[1].v, segs[1].f); tyre = merge([segs[0], mid, segs[2]])
    core = np.stack([tyre.v[:, 0], 0*tyre.v[:, 1], tyre.v[:, 2]], 1); core *= (.30/np.linalg.norm(core, axis=1))[:, None]
    if ((tyre.v-core)*tyre.n).sum(1).mean() < 0: tyre = tyre.flip()
    side = []
    for r, y in ((.2865, .1203), (.334, .1206)):
        t = lathe([(r-.0018, y-.001), (r-.0008, y+.0009), (r+.0008, y+.0009), (r+.0018, y-.001)], 128); side.append(t if t.n[:, 1].mean() > 0 else t.flip())
    tyre = merge([tyre]+side)
    # rim (outer face = +y)
    lip = lathe(chaikin([(.252,.080),(.262,.100),(.2665,.1125),(.2735,.1165),(.2765,.111),(.274,.100)], 2, closed=False), 128); lip = lip if lip.n[:, 1].mean() > 0 else lip.flip()
    bar = lathe([(.262,.100),(.254,.078),(.246,.05),(.243,-.02),(.250,-.09),(.268,-.112)], 96)
    if (bar.n*bar.v*[1, 0, 1]).sum(1).mean() > 0: bar = bar.flip()
    face, dark = [], []
    yf = lambda r: np.interp(r, [.03,.06,.10,.16,.22,.258], [.082,.083,.081,.086,.096,.104])
    def spoke(p0, p1, w0, w1, n=10):
        """p in polar (r,deg)->xz plane; bevelled bar, bright face + dark flanks"""
        a = np.array([p0[0]*np.cos(np.radians(p0[1])), p0[0]*np.sin(np.radians(p0[1]))]); b = np.array([p1[0]*np.cos(np.radians(p1[1])), p1[0]*np.sin(np.radians(p1[1]))])
        t = np.linspace(0, 1, n)[:, None]; c = a*(1-t)+b*t; d = (b-a)/np.linalg.norm(b-a); s = np.array([-d[1], d[0]]); h = (w0*(1-t)+w1*t)/2; y = yf(np.hypot(*c.T))[:, None]
        def pt(k, dy): q = c+s*k*h; return np.hstack([q[:, :1], y+dy, q[:, 1:]])
        rows = [pt(-1.45, -.034), pt(-1.25, -.0035), pt(-1, 0), pt(1, 0), pt(1.25, -.0035), pt(1.45, -.034)]
        def strip(p, q):
            V = np.vstack([p, q]); F = []
            for i in range(n-1): F += [[i, i+1, n+i], [i+1, n+i+1, n+i]]
            return flat(V, F)
        ctr = np.hstack([c, y])[:, [0, 2, 1]]; ctr[:, 1] -= .03
        for k in range(5):
            m = strip(rows[k], rows[k+1]); o = m.v.mean(0)-ctr.mean(0); m = m if (m.n*o).sum(1).mean() > 0 else m.flip(); (face if k in (1, 2, 3) else dark).append(m)
    for k in range(5):
        a = 72*k+90
        for q in (-1, 1): spoke((.040, a+q*24), (.134, a+q*14.0), .0115, .0145, 8); spoke((.128, a+q*13.4), (.2605, a+q*26), .0205, .0125, 14)
        spoke((.131, a-11), (.131, a+11), .014, .014, 6)
    yf0 = yf; yf = lambda r: yf0(r)-.030; f0 = face; face = []
    for k in range(5):
        a = 72*k+126
        for q in (-1, 1): spoke((.150, a+q*2.5), (.2585, a+q*9.0), .0085, .0085, 10); spoke((.060, a), (.155, a), .010, .012, 6) if q > 0 else None
    dark += face; face = f0; yf = yf0
    hub = lathe(chaikin([(.0001,.0865),(.034,.0865),(.037,.0862),(.046,.0850),(.0495,.081),(.0505,.050)], 1, closed=False), 72); hub = hub if hub.n[:, 1].mean() > 0 else hub.flip()
    lugs = [];
    for k in range(5): 
        a = np.radians(72*k+18); q = lathe([(.0001,.081),(.0055,.081),(.0068,.079),(.0068,.070)], 6); q = flat(q.v, q.f); q = q if q.n[:, 1].mean() > 0 else q.flip(); q.v = q.v*[1, 1, 1]+[.0420*np.cos(a), .0050, .0420*np.sin(a)]; lugs.append(q)
    cap = lathe([(.0001,.0895),(.029,.0895),(.032,.0885),(.0335,.086)], 48); cap = cap if cap.n[:, 1].mean() > 0 else cap.flip()
    cs = [place(star(.027, .12, .13), [0, .0895, 0], [0, 1, 0], (0, 0, 1))]; th = np.linspace(0, 2*np.pi, 48, endpoint=False); cs.append(tube(np.stack([.0295*np.cos(th), 0*th+.0895, .0295*np.sin(th)], 1), .0016, 8, True, up=(0, 1, 0)))
    disc = []
    for y0, y1 in ((.030, .022), (.008, 0.)):
        for y, s in ((y0, 1), (y1, -1)): t = lathe([(.095, y), (.197, y)], 96); disc.append(t if t.n[0, 1]*s > 0 else t.flip())
        t = lathe([(.197, y0), (.197, y1)], 96); disc.append(t if (t.n*t.v*[1, 0, 1]).sum(1).mean() > 0 else t.flip())
    hat = lathe(chaikin([(.03,.058),(.088,.056),(.096,.045),(.096,.0)], 1, closed=False), 72); hat = hat if hat.n[:, 1].mean() > 0 else hat.flip(); disc.append(hat)
    a = np.linspace(-.52, .52, 22); pr = np.array([(.118,-.028),(.118,.052),(.135,.060),(.190,.060),(.209,.050),(.209,-.028)]); v = np.stack([pr[None, :, 0]*np.cos(a)[:, None], np.repeat(pr[None, :, 1], 22, 0), pr[None, :, 0]*np.sin(a)[:, None]], 2); F = []
    for i in range(21):
        for j in range(6): p, q = i*6+j, i*6+(j+1) % 6; F += [[p, q, p+6], [q, q+6, p+6]]
    F += [[0, j, j+1] for j in range(1, 5)]+[[126, 126+j+1, 126+j] for j in range(1, 5)]; cal = flat(v.reshape(-1, 3), F); cc = v.reshape(-1, 3).mean(0)
    k = (cal.n*(cal.v-np.array([1, 0, 0])*.163)).sum(1); cal = cal if k.mean() > 0 else cal.flip()
    parts = {'tyre': (tyre, 'rubber'), 'rim_face': (merge([lip, hub]+face), 'rim'), 'rim_dark': (merge([bar]+dark), 'rim_dark'), 'lugs': (merge(lugs), 'steel'), 'cap': (cap, 'gloss_black'), 'cap_star': (merge(cs), 'chrome'), 'disc': (merge(disc), 'steel'), 'caliper': (cal, 'caliper')}
    global WHEEL; WHEEL = parts
