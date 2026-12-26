"""Exterior: the body surface cut into separate panels along the photographed shut lines. {name: (Mesh, material)}"""
import numpy as np, cams, curves as CV
from kit import *
from scipy.interpolate import CubicSpline
from scipy.spatial import cKDTree
import shape as SH
from opening import REG, fold
from shape import WB, RF, RR, sstep, nrm, field
Q = cams.load(); P = {}
def tidy(m, frac=.02):
    """drop crumbs: loose slivers a cut may leave beside a panel"""
    from scipy.sparse import coo_matrix; from scipy.sparse.csgraph import connected_components
    _, w = np.unique(np.round(m.v, 6), axis=0, return_inverse=True); f = w.ravel()[m.f]; n = f.max()+1; _, l = connected_components(coo_matrix((np.ones(2*len(f)), (np.r_[f[:, 0], f[:, 1]], np.r_[f[:, 1], f[:, 2]])), (n, n)), False)
    p = m.v[m.f]; A = np.linalg.norm(np.cross(p[:, 1]-p[:, 0], p[:, 2]-p[:, 0]), axis=1); c = l[f[:, 0]]; T = np.bincount(c, A); return Mesh(m.v, m.n, m.f[T[c] > frac*T.max()]).compact()
def add(n, m, mt, sides=False):
    if m is None or not len(m.f): print('EMPTY', n); return
    if mt == 'paint' and 'blade' not in n: m = tidy(m)
    if sides: P[n+'_R'] = (m, mt); P[n+'_L'] = (m.mirror(), mt)
    else: P[n] = (m.both(), mt)
def raw(n, m, mt): P[n] = (m, mt)
def hit(v, px, far=False):
    """photo pixels -> points on the body surface"""
    o, d = cams.rays(v, Q[v], np.atleast_2d(np.array(px, float))); t0 = np.linalg.norm(o-[1.35, 0, .7]); t = np.linspace(max(t0-3.2, .3), t0+3, 700); p = o+d[:, None]*t[None, :, None]; f = field(*np.moveaxis(p, -1, 0)); ins = f < 0; i = np.where(ins.any(1), ins.argmax(1), 0)
    a, b = t[np.maximum(i-1, 0)], t[i]
    for _ in range(30): m = (a+b)/2; s = field(*(o+d*m[:, None]).T) < 0; b = np.where(s, m, b); a = np.where(s, a, m)
    r = o+d*b[:, None]; r[~ins.any(1)] = np.nan; r[:, 1] *= cams.SIDE[v]; return r
def uv(v, x, y, z): return cams.project(v, Q[v], np.stack([x, cams.SIDE[v]*np.abs(y), z], -1), True)
MASK = dict(side=lambda x, y, z: np.where(y < .30, 9., 0), front=lambda x, y, z: np.where(x > 1.6, 9., 0), top=lambda x, y, z: np.where(z < .5, 9., 0), r34=lambda x, y, z: np.where(x < 2.5, 9., 0))
def true_gap(v, pts, f, closed):
    """keep the side of the traced line, but measure the distance on the car itself, so every shut line has one even width"""
    q = resample(np.vstack([pts, pts[:1]]) if closed else pts, 1400); p = hit(v, q); ok = np.isfinite(p).all(1); p = p[ok]; T = cKDTree(p); n = len(p)-1
    def g(x, y, z):
        d = f(x, y, z); sh = np.shape(d); d = np.ravel(d).copy(); near = np.abs(d) < .05
        if near.any():
            w = np.stack([np.ravel(np.broadcast_to(a, sh))[near] for a in (x, np.abs(y), z)], 1); k, i = T.query(w); keep = (k < .08) & (closed | ((i > 0) & (i < n))); e = d[near]; d[near] = np.where(keep, np.sign(e)*k, e)
        return d.reshape(sh)
    return g
def reg(v, poly, even=True):
    """metric distance function of a region outlined in photograph v"""
    R = np.array(poly, float)
    def f(x, y, z): a, s = uv(v, x, y, z); return sdpoly(a[..., 0], a[..., 1], R)*s+MASK[v](x, y, z)
    return true_gap(v, R, f, True) if even else f
def line(v, pts, inside):
    """signed side of a traced open line; `inside` is a pixel on the negative side"""
    L = np.array(pts, float); a, b = L[0]-(L[1]-L[0])*400, L[-1]+(L[-1]-L[-2])*400; L = np.vstack([a, L, b]); s0 = 1.
    def sd(p):
        d = np.full(len(p), 1e9); s = np.zeros(len(p))
        for u, w in zip(L[:-1], L[1:]):
            e = w-u; q = p-u; t = np.clip((q@e)/(e@e), 0, 1); r = q-t[:, None]*e; k = np.hypot(*r.T); c = np.sign(e[0]*q[:, 1]-e[1]*q[:, 0]); s = np.where(k < d-1e-9, c, s); d = np.minimum(d, k)
        return d*s
    s0 = -sd(np.array([inside], float))[0]
    def f(x, y, z): a, s = uv(v, x, y, z); return sd(a.reshape(-1, 2)).reshape(a.shape[:-1])*s*np.sign(s0)
    return true_gap(v, np.array(pts, float), f, False)
def path(v, pts, n=60, off=0.):
    p = hit(v, resample(pts, n)); p = p[np.isfinite(p).all(1)]; return p+nrm(p)*off
ARCH = ((.025, .350, .405), (WB, .393, .421))
def arch_r(th):
    """front wheel arch: one round line measured on the side photograph (3 mm), radius over the angle about (-.02, .36)"""
    return .4599+sum(a*np.cos(k*th)+b*np.sin(k*th) for k, a, b in ((1, .0218, -.0826), (2, -.0326, .0087), (3, .0049, .0122)))
def arch(x, z): return np.minimum(np.where(x < 1.2, np.hypot(x+.02, z-.36)-arch_r(np.arctan2(z-.36, x+.02)), 1.), np.hypot(x-ARCH[1][0], z-ARCH[1][1])-ARCH[1][2])
def sweep_plan(X, s, prof, z0=0):
    """sweep a (outward, z) profile along the plan curve X(s) = (x, y)"""
    t = np.gradient(X, axis=0); t /= np.linalg.norm(t, axis=1)[:, None]; n = np.stack([t[:, 1], -t[:, 0]], 1)*s; pr = np.array(prof, float)
    m = grid(np.stack([np.stack([X[:, 0]+n[:, 0]*a, X[:, 1]+n[:, 1]*a, np.full(len(X), b)], 1) for a, b in pr], 1), False, True); c = np.stack([X[:, 0], X[:, 1], np.full(len(X), pr[:, 1].mean())], 1)+np.stack([n[:, 0], n[:, 1], 0*n[:, 0]], 1)*pr[:, 0].mean()
    return m if (m.n*(m.v-np.repeat(c, len(pr), 0))).sum() > 0 else m.flip()
def script(v, strokes, size=None, frame=None, w=.0058):
    """the CYBERCAB lettering as tapered ribbons, laid on the body (photo) or on a flat frame (origin, u, v, width)"""
    out = []
    for st in strokes:
        q = resample(np.array(st, float), 34 if len(st) > 2 else 16)
        if frame is None: p = path(v, q, len(q), .0012); r = w
        else: o, a, b, wd = frame; k = wd/250.; p = o+np.outer((q[:, 0]-1178)*k, a)-np.outer((q[:, 1]-1108)*k, b); r = w
        if len(p) > 3: n = nrm(np.abs(p)) if frame is None else np.tile(np.cross(frame[1], frame[2]), (len(p), 1)); out.append(tube(p, r*(.75+.25*np.sin(np.linspace(0, np.pi, len(p)))), 6, squash=(1, .22), up=n))
    return merge(out)
def own(p, f, n=4, h=3e-4):
    """move points onto one single surface f = 0 and return them with its normals"""
    for _ in range(n):
        g = np.stack([f(*(p+d).T)-f(*(p-d).T) for d in np.eye(3)*h], 1)/(2*h); p = p-g*(f(*p.T)/(g**2).sum(1))[:, None]
    return p, g/np.linalg.norm(g, axis=1)[:, None]
def crisp(m, fn, on, snap, fa, fb, near=.013, w=None, soft=None):
    """a truly sharp edge: split the skin along fn = 0, lay each half on its own surface (fa inside, fb outside), pin the edge points to the exact line, join again"""
    out = []
    for h, f in zip(m.split(fn(*m.v.T)), (fa, fb)):
        d = np.where(on(*h.v.T), np.abs(fn(*h.v.T)), 9.); e = d < 5e-4; h.v[e] = snap(h.v[e]); k = np.nonzero(d < near)[0]; p, n = own(h.v[k], f); q = e[k]; 
        if w is not None:                                                                  # where w falls to 0 the sharp line softens into the round shoulder
            g = w(h.v[k][:, 0])[:, None]; r = h.v[k].copy(); r[q] = soft(r[q]); nr = nrm(r); p = np.where(q[:, None], h.v[k], p)*g+r*(1-g); n = n*g+nr*(1-g); n /= np.linalg.norm(n, axis=1)[:, None]; h.v[k[q]] = p[q]
        h.v[k[~q]] = p[~q]; h.n[k] = n; out.append(h)
    return merge(out)
def edges(M):
    """shoulder line, hatch edge, tail lip and tail corner of the rear wing"""
    T = lambda x, y, z: x-SH.tail_x(y, z); U = lambda x, y, z: z-SH.top(x, y); off = lambda c, v: np.where(c, v, 9.); st = np.stack
    rx = np.linspace(1.9, 3.45, 300); rg = SH.ridge(rx); R = lambda x: np.interp(x, rx, rg); zc = np.linspace(.17, .95, 260); yc = SH.corner(zc); K = lambda z: np.interp(z, zc, yc); Zk = float(SH.crease(SH.XC))
    def lip(p):
        x, y, z = p.T
        for _ in range(40): x = SH.tail_x(y, z); z = .5*z+.5*SH.top(x, y)
        return st([x, y, z], 1)
    M = crisp(M, lambda x, y, z: off((x > 3.1) & (z > .75), U(x, y, z)-T(x, y, z)), lambda x, y, z: (y <= K(z)+3e-4) & (np.maximum(U(x, y, z), T(x, y, z)) > -.02), lip, T, U)
    M = crisp(M, lambda x, y, z: off((x > 3.1) & (z > .18) & (y > .5), (y-SH.flank(x, z, 'low'))-T(x, y, z)), lambda x, y, z: (z <= Zk+3e-4) & (z > .30), lambda p: st([SH.tail_x(K(p[:, 2]), p[:, 2]), K(p[:, 2]), p[:, 2]], 1), T, lambda x, y, z: y-SH.flank(x, z, 'low'))
    M = crisp(M, lambda x, y, z: off((x > 1.97) & (x < SH.XC+.02) & (z > .87), y-R(np.minimum(x, SH.XC))), lambda x, y, z: (x > 2.03) & (x <= SH.XC+3e-4) & (T(x, y, z) < -1e-4) & (z > SH.crease(x)), lambda p: st([p[:, 0], R(p[:, 0]), SH.top(p[:, 0], R(p[:, 0]))], 1), U, SH.cabin_side)
    return crisp(M, lambda x, y, z: off((x > .70) & (y > .5), z-SH.crease(x)), lambda x, y, z: (x > .72) & (x <= SH.XC+3e-4) & (T(x, y, z) < -1e-4) & ((z < SH.crease(x)+1e-6) | (x < 2.03) | (y > R(x)-1e-5)), lambda p: st([p[:, 0], SH.cy(p[:, 0]), SH.crease(p[:, 0])], 1), lambda x, y, z: y-SH.flank(x, z, 'low'), lambda x, y, z: y-SH.flank(x, z, 'up'), w=lambda x: sstep(x, .80, 1.35), soft=lambda p: st([p[:, 0], SH.flank(p[:, 0], p[:, 2]), p[:, 2]], 1))
def slab(a, b, h, r):
    """flat plate with rounded corners (half sizes a, b, h; corner radius r)"""
    t = np.linspace(0, np.pi/2, 9); c = np.concatenate([np.stack([sx*(a-r)+r*np.cos(t+q), sy*(b-r)+r*np.sin(t+q)], 1) for q, sx, sy in ((0, 1, 1), (np.pi/2, -1, 1), (np.pi, -1, -1), (1.5*np.pi, 1, -1))])
    R = [np.column_stack([c*k, np.full(len(c), z)]) for k, z in ((0, -h), (1, -h), (1, h-.002), (.99, h), (0, h))]; m = grid(np.stack(R), False, True); m = m if (m.n*m.v).sum() > 0 else m.flip()
    from mech import crease; return crease(m, 30)
def build(res=.012):
    P.clear(); M = SH.body_mesh(res); g = .0027; backs = []; M = edges(M)
    M = M.split(np.where(M.v[:, 1] > .44, arch(M.v[:, 0], M.v[:, 2]), 1.))[1]; REG['skin'] = M
    def cut(fn, gap=g, back=True):
        nonlocal M
        a, M, w = M.cut(fn, gap)
        if back and w is not None and len(w.f): backs.append(w.moved(-.012))
        return a
    # ---- side glass: one flush sheet, split at the B-pillar and the front sail
    glass = cut(reg('side', CV.WINDOW), .0024); gb = line('side', CV.GLASS_B, (1000, 880)); sl = line('side', CV.SAIL, (1280, 950))
    df, qg, _ = glass.cut(gb, .0016); sail, df, _ = df.cut(sl, .0008); rim = lambda m, t: (lambda a, b: (a, b))(*m.split(-(reg('side', CV.WINDOW)(*m.v.T)+t)))
    fr, df = rim(df, .013); pil, df = df.split(-(gb(*df.v.T)+.030)); add('Door/window_glass', df.panel(.004, .0005), 'glass', True); add('Door/window_frit', merge([fr, pil]).panel(.004, .0005), 'gloss_black', True); add('Door/window_sail', sail.panel(.005, .0008), 'gloss_black', True)
    add('Body/quarter_glass', qg.panel(.004, .0008), 'glass_dark', True)
    # ---- windscreen
    # Lines on the upper surfaces are single smooth curves in plan that share their end points, so they always meet in one spot.
    good = lambda v, px: (lambda p: p[np.isfinite(p).all(1)])(hit(v, px)); C0 = np.array([.381, .735])                              # C0: windscreen base corner
    xc = lambda y: C0[0]-.128*(1-(np.abs(y)/C0[1])**2.2)                                                                           # base of the windscreen
    xh = lambda y: 1.135-.115*(1-(np.abs(y)/.555)**2)          # its top edge: a shallow arc, as on the straight-down picture
    e = good('front', CV.PILLAR_IN); A = np.stack([e[:, 0]-C0[0], (e[:, 0]-C0[0])**2], 1); ec = np.linalg.lstsq(A, e[:, 1]-C0[1], rcond=None)[0]; C1 = np.array([1.13, .555])
    ye = lambda x: (lambda t: C0[1]+ec[0]*t+ec[1]*t*t)(np.clip(np.asarray(x, float), .2, 1.45)-C0[0])                                 # its side edge
    for _ in range(40): C1 = np.array([float(xh(C1[1])), float(ye(C1[0]))])
    L_ = C1-C0; print('screen corners', C0, C1.round(3), 'edge', ec.round(3))
    sp = L_[1]/L_[0]; wf = lambda x, y, z: np.where((x < 1.5) & (z > .8), np.maximum(np.maximum(xc(y)+.014-x, (y-ye(x))/np.hypot(1, sp)), x-xh(y)), 9)
    wi = lambda x, y, z: np.where((x < 1.5) & (z > .8), SH.smax(SH.smax(xc(y)+.014-x, (y-ye(x))/np.hypot(1, sp), .10), x-xh(y), .10), 9)
    ws = cut(wf, .0022); fr, ws = ws.split(-(wi(*ws.v.T)+.022)); add('Windscreen/glass', ws.panel(.005, .0008), 'glass'); add('Windscreen/frit', fr.panel(.005, .0008), 'gloss_black')
    pod = cut(reg('side', CV.POD, False), .0006); add('Fender/camera_window', pod.panel(.003, .0004), 'gloss_black', True)
    # ---- hatch, roof
    s = hit('top', CV.HATCH_SEAM); s = s[np.isfinite(s).all(1) & (s[:, 1] > .02)]; c = np.polyfit(s[:, 1]**2, s[:, 0], 1); seam = lambda y: np.polyval(c, y*y)
    R1 = np.array([seam(.50), .505]); R1[0] = seam(R1[1]); ym = lambda x: (lambda t: C1[1]*(1-t)**2+2*(C1[1]+.004)*t*(1-t)+R1[1]*t*t)(np.clip((x-C1[0])/(R1[0]-C1[0]), 0, 1))
    rg = SH.ridge(np.linspace(1.9, 3.45, 160)); yh = lambda x: np.interp(x, np.linspace(1.9, 3.45, 160), rg); zc = np.linspace(.40, .95, 120); yc = SH.corner(zc); hs = lambda x, y, z: y-np.where(x-SH.tail_x(y, z) > z-SH.top(x, y), np.interp(z, zc, yc), yh(np.clip(x, 2.0, 3.7))); zb = lambda x: np.interp(x, [3.0, 3.08, 3.37, 3.5], [.482, .485, .500, .504])
    ht = lambda x, y, z: np.where(x > 2.0, np.maximum(np.maximum(hs(x, y, z), seam(y)-x), zb(x)-z), 9); hatch = cut(ht); REG.update(ye=ye, xh=xh, seam=seam, hatch=ht, hatch_skin=hatch, screen=wf)
    roof = cut(lambda x, y, z: np.where((x > .9) & (z > 1.1), np.maximum(np.maximum(x-seam(y), y-ym(x)), xh(y)-x), 9)); add('Roof/panel', roof.panel(), 'paint')
    yl = np.linspace(0, .74, 40); cl = np.polyfit(yl[:36]**2, SH.top(SH.tail_x(yl[:36], .87), yl[:36]), 1); zl = lambda y: np.polyval(cl, np.asarray(y)**2)-.026; ze = lambda y: zl(y)-.050
    up, dn = hatch.split(zl(hatch.v[:, 1])-hatch.v[:, 2]); up2, dn = np.array([up, None], object), dn; up = up2[0]
    band, tail, _ = dn.cut(lambda x, y, z: ze(y)-z, .001); add('Hatch/skin', up.panel(.010, .002, turn=lambda p, n: -fold(p, np.ones(len(p)))), 'paint'); add('Hatch/tail_panel', tail.panel(.0045, .0016, turn=lambda p, n: np.tile([1., 0, 0], (len(p), 1))), 'paint'); add('Hatch/band', band.moved(-.010).panel(.010, .001), 'gloss_black')
    y = np.linspace(0, .676, 90); zz = ze(y)+.0075; x = SH.tail_x(y, zz); lb = np.stack([x-.002, y, zz], 1); add('Hatch/light_bar', tube(lb, .0052, 8, squash=(1, .8)), 'light_red'); add('Hatch/light_channel', tube(lb-[.006, 0, 0], .0085, 8), 'tail_dark')
    # ---- nose
    fx = lambda f: (lambda x, y, z: np.where(x < .2, f(x, y, z), 9)); BAR = np.vstack([CV.BAR_T, [(760, 408.5), (760, 413.75)], CV.BAR_B[::-1]]); bar = cut(fx(reg('front', BAR)), .0010); add('Lightbar/cover', bar.panel(.004, .0006), 'lamp_glass')
    bi = bar.split(fx(reg('front', BAR))(*bar.v.T)+.0025)[0]; bed = merge([bi.moved(-.034), wall(bi.moved(-.003), .031)]); add('Lightbar/housing', bed, 'lamp_dark')
    tb = lambda u, t: np.interp(u, *CV.BAR_T.T)*(1-t)+np.interp(u, *CV.BAR_B.T)*t                                      # t = 0 upper edge, 1 lower edge
    u_ = 451.8+(600-451.8)*np.linspace(0, 1, 120); gl_ = hit('front', np.stack([u_, np.interp(u_, *CV.BAR_T.T)+2.3], 1)); add('Lightbar/light_guide', tube(gl_-nrm(gl_)*.006, .0024, 10), 'light_white')          # daytime line hugging the upper edge
    for i, (u, w_) in enumerate(((541.5, 598.2), (551.5, 601.2), (561.5, 602.3), (572, 603.4), (583, 604.7), (596, 606.0))):          # lamp units, placed where the picture "low" shows them
        k = (.62, 1.12, 1.12, 1.12, 1.12, 1.55)[i]; u = float(cams.project('front', Q['front'], hit('low', [(u, w_)]))[0, 0]); p, q = hit('front', [(u, tb(u, .50)), (u+1, tb(u+1, .50))]); n = nrm(p)[0]; t = (q-p)/np.linalg.norm(q-p); up = np.cross(n, t); up *= np.sign(up[2])
        add(f'Lightbar/bezel_{i+1}', place(rbox([0, 0, 0], [.0074*k, .0066*k, .006], .0012, 3), p-n*.020, n, up), 'gloss_black', True); add(f'Lightbar/led_{i+1}', place(rbox([0, 0, 0], [.0050*k, .0044*k, .0012], .0009, 3), p-n*.0136, n, up), 'light_white', True)
    gr = [*CV.GRILLE[:2], (720, 456.6), (720, 478), *CV.GRILLE[2:]]; grille = cut(fx(reg('front', gr)), .0012); add('BumperFront/grille_back', merge([grille.moved(-.050), wall(grille.moved(-.001), .049)]), 'grille_black')
    low = [*CV.BUMP_LOW, (720, 456.6), (720, 540), (380, 540), (380, 457)]; lo = cut(lambda x, y, z: np.where(x < -.05, fx(reg('front', low, False))(x, y, z), 9), .0010); add('BumperFront/lower', lo.panel(.012, .0014), 'trim_black')
    for i, t in enumerate((.10, .27, .44, .61, .78, .94)):
        a = np.array([(483.5-8.0*t, 455.6+15*t), (520, 456.6+18*t), (600, 457.2+20*t)]); p = path('front', CV.smooth(a, 60), 60); p = p-nrm(p)*.016; add(f'BumperFront/grille_slat_{i+1}', tube(p, .0026, 6, squash=(2.6, .8)), 'grille_bar', False)
    for i, u in enumerate((498, 519, 540, 561, 582)): p = path('front', [(u, 456.8), (u-1.5, 476)], 14); add(f'BumperFront/grille_rib_{i+1}', tube(p-nrm(p)*.024, .0034, 6), 'grille_bar')
    mk = cut(reg('side', CV.MARKER, False), .0008); add('BumperFront/side_marker', mk.panel(.006, .0006), 'amber', True)
    h_ = good('front', CV.HOOD); h_ = h_[h_[:, 0] < .30]; F1 = h_[np.argmin(h_[:, 0])]; B_ = lambda x: np.clip((x-F1[0])/(C0[0]-F1[0]), -.2, 1.); t = B_(h_[:, 0]); k, k2 = np.linalg.lstsq(np.stack([t*(1-t), t*(1-t)*(1-2*t)], 1), h_[:, 1]-(F1[1]+(C0[1]-F1[1])*t), rcond=None)[0]
    ys = lambda x: (lambda t: F1[1]+(C0[1]-F1[1])*t+k*t*(1-t)+k2*t*(1-t)*(1-2*t))(B_(x)); print('bonnet joint', F1.round(3), 'bow', round(float(k), 3), round(float(k2), 3), 'miss mm', np.abs(1000*(h_[:, 1]-ys(h_[:, 0]))).max().round(1))
    def over(x, y, z): a, m = uv('front', x, y, z); return (a[..., 1]-np.interp(a[..., 0], *CV.BAR_T.T)-.45)*m
    hood = cut(lambda x, y, z: np.where((x < .45) & (z > .45), np.maximum(np.maximum((y-ys(x))*.97, x-xc(y)+.007), over(x, y, z)), 9)); add('Hood/skin', hood.panel(), 'paint')
    cw = cut(lambda x, y, z: np.where((x < .5) & (z > .8), np.maximum(np.maximum(xc(y)-.0045-x, x-xc(y)-.022), y-C0[1]+.001), 9), 0, False); add('Body/cowl', cw.moved(-.004).panel(.012, .001), 'black_plastic')
    # ---- doors, sills, rear bumper, wings
    bl = line('side', CV.smooth(CV.BELT), (1000, 1100)); dr, df_, si = line('side', CV.DOOR_R, (1100, 1050)), line('side', CV.DOOR_F, (1100, 1050)), line('side', CV.SILL, (1000, 1300)); sd = lambda f: (lambda x, y, z: np.where(y > .35, f(x, y, z), 9))
    sill = cut(lambda x, y, z: np.where((x > .2) & (x < 2.5), np.where(y > .3, si(x, y, z), z-.25), 9)); add('Body/sill', sill.panel(.010, .0014), 'trim_black', True)
    door = cut(sd(lambda x, y, z: np.maximum(np.maximum(dr(x, y, z), df_(x, y, z)), np.where(x > 2.1, 9, bl(x, y, z))))); add('Door/skin', door.panel(.0045), 'paint', True); SKIN = door
    wr = reg('side', CV.WINDOW); REG.update(door=door, quarter=lambda x, y, z: np.where(y > .35, np.maximum(wr(x, y, z), -gb(x, y, z)), 9), aperture=lambda x, y, z: np.where(y > .35, np.minimum(np.maximum(np.maximum(np.maximum(dr(x, y, z), df_(x, y, z)), -si(x, y, z)), np.where(x > 2.1, 9, bl(x, y, z))), np.maximum(wr(x, y, z), gb(x, y, z))), 9)-.003)
    rb = cut(lambda x, y, z: np.where(x > 2.7, z-zb(x), 9), .0014); add('BumperRear/skin', rb.panel(.012, .0016), 'trim_black')
    q0, q1 = hit('side', [(1550, 1037.2)])[0], hit('front', [tuple(CV.BAR_T[0])])[0]; fs = lambda x, y, z: (q1[2]+(q0[2]-q1[2])*np.clip((x-q1[0])/(q0[0]-q1[0]), 0, 2)-z)*.95          # wing joint: straight from the wheel arch to the lamp tip
    def ab(x, y, z): a, m = uv('front', x, y, z); return (a[..., 1]-np.interp(a[..., 0], *CV.BAR_T.T)-3*np.clip((a[..., 0]-450.6)/5, 0, 1))*m          # beyond the lamp tip the lamp itself is the joint
    wing = cut(lambda x, y, z: np.where((x < .55) & (y > .2), np.maximum(df_(x, y, z)*-1-.0001, np.where(x < -.1, np.where(x < q1[0], ab(x, y, z), fs(x, y, z)), -9)), 9)); fd = wing
    add('Fender/skin', fd.panel(), 'paint', True); bp = cut(lambda x, y, z: x-.1, 0, False); add('BumperFront/skin', bp.panel(), 'paint')
    def fl(p, n):
        k = np.abs(ht(*p.T)) < .0045; q = n.copy(); q[k] = -fold(p[k], np.ones(k.sum())); return q/np.linalg.norm(q, axis=1)[:, None]
    add('Body/uniside', M.panel(turn=fl), 'paint', True)
    bk = merge(backs); bk = bk.split(np.minimum(REG['aperture'](*bk.v.T), ht(*bk.v.T))-.012)[1]; f_ = field(*bk.v.T); bk.f = bk.f[(f_[bk.f] < -.0065).all(1) & (np.abs(bk.v[bk.f] - bk.v[bk.f][:, :1]).max((1, 2)) < .06)]; add('Body/shutline_backing', tidy(bk.compact(), .002), 'black_plastic')
    # ---- splitter lip and rear shelf
    def outline(z, rear, xe, n=90):
        """plan outline of the body at height z, from the centreline round the corner to station xe"""
        c, sg = (2.6, 1) if rear else (.30, -1); a = np.linspace(0, 1.45, 400); lo, hi = np.zeros(400), np.full(400, 1.5)
        for _ in range(28): m = (lo+hi)/2; k = field(c+sg*m*np.cos(a), m*np.sin(a), np.full(400, z)) < 0; lo, hi = np.where(k, m, lo), np.where(k, hi, m)
        p = np.stack([c+sg*lo*np.cos(a), lo*np.sin(a)], 1); return resample(p[(p[:, 0]-xe)*sg > 0], n)
    def lip(z, rear, xe, prof):
        X = outline(z, rear, xe); t = np.gradient(X, axis=0); t /= np.linalg.norm(t, axis=1)[:, None]; n = np.stack([-t[:, 1], t[:, 0]], 1); n *= np.sign((n*(X-[1.3, 0])).sum(1).mean()); u = np.linspace(0, 1, len(X)); k = 1-sstep(u, .22, .98); sink = .003*sstep(u, .80, 1.); pr = np.array(prof)
        m = grid(np.stack([np.stack([X[:, 0]+n[:, 0]*(a*(k if a > 0 else 1)-sink), X[:, 1]+n[:, 1]*(a*(k if a > 0 else 1)-sink), np.full(len(X), b)], 1) for a, b in pr], 1), False, True); c = np.repeat(np.stack([X[:, 0], X[:, 1], np.full(len(X), pr[:, 1].mean())], 1), len(pr), 0); return m if (m.n*(m.v-c)).sum() > 0 else m.flip()
    add('BumperFront/splitter', lip(.216, 0, -.447, [(-.02, .254), (.006, .251), (.040, .243), (.072, .231), (.081, .221), (.074, .210), (.034, .192), (-.02, .174)]), 'trim_black')
    add('BumperRear/shelf', lip(.480, 1, 3.40, [(-.02, .4985), (.016, .4985), (.030, .4955), (.032, .489), (.022, .480), (.002, .470), (-.02, .468)]), 'trim_black')
    rf = CV.REFL; R34 = lambda q: [(380+a/1.9565, 380+b/1.9565) for a, b in q]
    for n, q, mt in (('reflector', CV.REFL, 'reflector_red'), ('reverse_light', CV.REV, 'lens')):
        a = path('r34', [R34(q)[1], R34(q)[2]], 40); a = a[np.argsort(a[:, 0]*0+a[:, 1])[::-1]]; O = outline(.458, 1, 2.95, 900); q0, q1 = sorted(int(np.hypot(*(O-a[k_, :2]).T).argmin()) for k_ in (0, -1)); O = O[q0:q1+1]; from_ = np.linspace(0, len(O)-1, 160).round().astype(int); O = O[from_]; t_ = np.gradient(O, axis=0); t_ /= np.linalg.norm(t_, axis=1)[:, None]; o_ = np.stack([-t_[:, 1], t_[:, 0]], 1); o_ *= np.sign((o_*(O-[1.3, 0])).sum()); o_ = np.stack([np.convolve(np.pad(o_[:, i_], 4, 'edge'), np.ones(9)/9, 'valid') for i_ in (0, 1)], 1); o_ /= np.linalg.norm(o_, axis=1)[:, None]; O = O+o_*.0035; add('BumperRear/'+n, tube(np.column_stack([O, np.full(len(O), .458)]), .0105, 8, squash=(.3, 1)), mt, True)
    # ---- camera blades on the front wings, plates, lettering, wiper
    p = hit('side', CV.POD); n = nrm(p); a, b, c_ = p+n*.0006;
    e_ = hit('side', [(1402, 1016)])[0]; o = nrm(p.mean(0))[0]; q = np.array([b, c_, e_, b+o*.020, c_+o*.013, e_+o*.001]); fin = flat(q, [[0, 1, 4], [0, 4, 3], [0, 3, 5], [0, 5, 2], [1, 2, 5], [1, 5, 4], [3, 4, 5]]); ct = q.mean(0); k = (fin.n[fin.f[:, 0]]*(fin.v[fin.f].mean(1)-ct)).sum(1) < 0; fin.f[k] = fin.f[k][:, ::-1]; fin.n[fin.f[k].ravel()] *= -1
    add('Fender/camera_blade', fin, 'paint', True); add('Fender/camera_lens', place(rbox([0, 0, 0], [.004, .004, .002], .0018, 3), p.mean(0)-n.mean(0)*.001, n.mean(0)), 'lens', True)
    X_ = np.array([float(SH.nose_x(0, .44))-.014, 0, .440]); N_ = np.array([-1, 0, .06]); N_ /= np.linalg.norm(N_); raw('BumperFront/plate', place(slab(.156, .079, .010, .015), X_-N_*.006, N_), 'plate'); raw('BumperFront/plate_script', script('side', CV.SCRIPT, frame=(X_+N_*.0045, np.array([0., -1, 0]), np.cross(N_, [0., -1, 0]), .235), w=.0022), 'plate_text')
    X_ = np.array([float(SH.tail_x(0, .33))+.002, 0, .335]); raw('BumperRear/plate', place(rbox([0, 0, 0], [.156, .079, .008], .006, 4), X_, [1, 0, 0]), 'plate'); raw('BumperRear/plate_script', script('side', CV.SCRIPT, frame=(X_+[.0085, 0, 0], np.array([0., 1, 0]), np.array([0., 0, 1]), .235), w=.0022), 'plate_text')
    sc = script('side', CV.SCRIPT); P['Door/script_R'] = (sc, 'decal'); k = sc.v.copy(); xm = (k[:, 0].min()+k[:, 0].max()); m = sc.mirror(); m.v[:, 0] = xm-m.v[:, 0]; m.n[:, 0] *= -1; m.f = m.f[:, ::-1]
    f = SH.field(*np.stack([m.v[:, 0], -m.v[:, 1], m.v[:, 2]])); h = nrm(np.abs(m.v)*[np.sign(m.v[0, 0]) if 0 else 1, 1, 1]); f0 = SH.field(*sc.v.T); m.v -= (h*[1, -1, 1])*(f-f0)[:, None]; P['Door/script_L'] = (m, 'decal')
    ts = []
    for st in CV.SCRIPT:
        q = resample(np.array(st, float), 24); yv = (q[:, 0]-1178)*.52/250; xv = 3.18+(q[:, 1]-1108)*.52/250; zv = SH.top(xv, yv); pp = np.stack([xv, yv, zv], 1); nn = nrm(np.abs(pp))*np.stack([0*yv+1, np.where(yv < 0, -1., 1), 0*yv+1], 1); f = field(*pp.T); ts.append(tube(pp-nn*(f-.0012)[:, None], 0.0078, 6, squash=(1, .10), up=nn))
    raw('Hatch/script', merge(ts), 'decal')
    # two wipers as on an ordinary car: parked low on the glass, the driver's longer one in front, both sweeping the same way
    on = lambda y, d, h: (lambda X: np.stack([X, y, SH.top(X, y)+h], 1))(xc(y)+d)
    for n, p, y0, y1, d0 in (('driver', -.545, -.500, .130, .052), ('passenger', -.020, .060, .560, .040)):
        yb = np.linspace(y0, y1, 44); ym = y0+.50*(y1-y0); rub = on(yb, d0, .0055); spine = on(yb, d0+.001, .0135); w = np.clip(np.minimum(yb-y0, y1-yb)/.05, .25, 1)
        raw(f'Wipers/{n}_blade', merge([tube(rub, .0022, 6, squash=(.8, 2.2)), tube(spine, .0060*w, 8, squash=(1.5, .75))]), 'black_plastic')
        ya = np.linspace(p, ym, 30); u = (ya-p)/(ym-p); da = .012+(d0-.010)*sstep(u, .05, 1.)
        arm = on(ya, da, .016+.011*np.sin(np.pi*np.clip(u*1.05, 0, 1))**.8+.004*u); raw(f'Wipers/{n}_arm', tube(arm, .0085-.0032*u, 8, squash=(1.35, .60)), 'black_plastic')
        c_ = arm[-1]; raw(f'Wipers/{n}_clip', rbox(c_-[0, 0, .003], [.0075, .022, .0065], .003, 4), 'black_plastic'); q_ = on(np.array([p]), .012, .010)[0]; raw(f'Wipers/{n}_pivot', rbox(q_, [.015, .015, .012], .007, 5), 'black_plastic')
    # ---- wheel-house liners
    for k, (cx, cz, r_) in enumerate(ARCH):
        th = np.linspace(-.42, np.pi+.42, 90); R_ = arch_r(th) if k == 0 else np.full(90, r_); cx, cz = (-.02, .36) if k == 0 else (cx, cz); e_ = (-.003, .004)[k]; X_, Z_ = cx+(R_+e_)*np.cos(th), cz+(R_+e_)*np.sin(th); lo, hi = np.full(90, .45), np.full(90, 1.0)
        for _ in range(26): m_ = (lo+hi)/2; i_ = field(X_, m_, Z_) < 0; lo, hi = np.where(i_, m_, lo), np.where(i_, hi, m_)
        yo = np.clip(lo-.013, .56, .84); m = grid(np.stack([np.stack([X_, .52+(yo-.52)*u_, Z_], 1) for u_ in (0, .3, .65, 1)], 1)); m = m if (m.n*(m.v-[cx, 0, cz])).sum() < 0 else m.flip()
        d = grid(np.stack([np.stack([cx+(X_-cx)*u_, np.full(90, .52), cz+(Z_-cz)*u_], 1) for u_ in (.001, .5, 1)], 1)); d = d if d.n[:, 1].mean() > 0 else d.flip(); add(('Fender/liner', 'Body/rear_liner')[k], merge([m, d]), 'liner', True)
    return P, SKIN
if __name__ == '__main__':
    p, _ = build(.02); print(len(p), sum(len(m.f) for m, _ in p.values())); [print(n, len(m.f), m.v.min(0).round(2), m.v.max(0).round(2)) for n, (m, _) in p.items() if not n.endswith('_L')]
