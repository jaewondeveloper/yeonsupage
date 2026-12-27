"""Exterior: the body surface cut into separate panels along the photographed shut lines. {name: (Mesh, material)}"""
import numpy as np, cams, curves as CV, wipers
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
            w = np.stack([np.ravel(np.broadcast_to(a, sh))[near] for a in (x, np.abs(y), z)], 1); k, i = T.query(w)
            for s_ in (-1, 0):                                                              # distance to the line itself, not to its nearest sample, or every edge comes out ragged
                a, b = p[(i+s_) % len(p)] if closed else p[np.clip(i+s_, 0, n)], p[(i+s_+1) % len(p)] if closed else p[np.clip(i+s_+1, 0, n)]; e_ = b-a; u = np.clip(((w-a)*e_).sum(1)/np.maximum((e_**2).sum(1), 1e-14), 0, 1); k = np.minimum(k, np.linalg.norm(w-a-u[:, None]*e_, axis=1))
            keep = (k < .08) & (closed | ((i > 0) & (i < n))); e = d[near]; d[near] = np.where(keep, np.sign(e)*k, e)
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
        d = np.where(on(*h.v.T), np.abs(fn(*h.v.T)), 9.); e = d < 5e-4; v0 = h.v.copy(); h.v[e] = snap(h.v[e]); k = np.nonzero(d < near)[0]; p, n = own(h.v[k], f); q = e[k]; 
        if w is not None:                                                                  # where w falls to 0 the sharp line softens into the round shoulder
            g = (w(h.v[k][:, 0])*(1-sstep(d[k], .45*near, near)))[:, None]; r = v0[k]; r = r if soft is None else np.where(q[:, None], soft(h.v[k]), r); nr = nrm(r); p = np.where(q[:, None], h.v[k], p)*g+r*(1-g); n = n*g+nr*(1-g); n /= np.linalg.norm(n, axis=1)[:, None]; h.v[k[q]] = p[q]
        h.v[k[~q]] = p[~q]; h.n[k] = n; out.append(h)
    return merge(out)
def weld(m, tol=7e-4):
    """close hairline slits left where several sharp lines meet"""
    from scipy.spatial import cKDTree; from scipy.sparse import coo_matrix; from scipy.sparse.csgraph import connected_components
    b = np.unique(m.boundary()); T_ = cKDTree(m.v[b])
    for i, j in sorted(T_.query_pairs(tol)): m.v[b[j]] = m.v[b[i]]
    def alive(): w = np.unique(np.round(m.v, 6), axis=0, return_inverse=True)[1].ravel(); g = w[m.f]; m.f = m.f[(g[:, 0] != g[:, 1]) & (g[:, 1] != g[:, 2]) & (g[:, 0] != g[:, 2])]; return w
    for _ in range(3):                                                                       # pinholes of a few millimetres are drawn together into one point
        w = alive(); b = m.boundary()
        if not len(b): break
        n, l = connected_components(coo_matrix((np.ones(len(b)), w[b].T), (w.max()+1,)*2), False); l = l[w]; hole = np.unique(l[b[:, 0]])
        for i in hole:
            k = np.nonzero(l == i)[0]
            if np.ptp(m.v[k], axis=0).max() < .012: m.v[k] = m.v[k].mean(0)
    alive(); return m
def refine(m, lo, hi, times, bend=None):
    """halve the edges of every triangle inside a box, or several boxes at once; neighbours are split to match, so the skin stays closed. With `bend` only triangles whose surface turns by more than so many degrees are split, and the new points are put on the true surface"""
    for _ in range(times):
        k = np.any([((m.v > a) & (m.v < b)).all(1) for a, b in zip(np.atleast_2d(lo), np.atleast_2d(hi))], 0)[m.f].any(1); N_ = m.n[m.f]; turn = np.minimum.reduce([(N_[:, i]*N_[:, i-1]).sum(1) for i in range(3)]); k &= bend is None or bend < 0 or turn < np.cos(np.radians(bend or 0));
        if bend is not None and bend < 0: k &= np.linalg.norm(m.v[m.f]-m.v[m.f][:, [1, 2, 0]], axis=2).max(1) > .0030
        _, w = np.unique(np.round(m.v, 6), axis=0, return_inverse=True); w = w.ravel(); F = m.f; n0 = len(w)
        key = np.stack([np.sort(w[F[:, [i, (i+1) % 3]]], 1)@[n0, 1] for i in range(3)], 1); M_ = np.isin(key, np.unique(key[k])); keep = ~M_.any(1); out = [F[keep]]; F, M_ = F[~keep], M_[~keep]
        r = np.where(M_.sum(1) == 1, M_.argmax(1), np.where(M_.sum(1) == 2, ((~M_).argmax(1)+1) % 3, 0)); i = np.arange(len(F)); F = np.stack([F[i, (r+j) % 3] for j in range(3)], 1); c = M_.sum(1)          # first edge split first
        E = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), 1); U, inv = np.unique(E, axis=0, return_inverse=True); inv = inv.ravel().reshape(3, -1)+n0; v = (m.v[U[:, 0]]+m.v[U[:, 1]])/2; n = m.n[U[:, 0]]+m.n[U[:, 1]]; n /= np.maximum(np.linalg.norm(n, axis=1), 1e-9)[:, None]
        if bend is not None:
            on = np.abs(field(*m.v.T)) < 1.5e-4; twin = np.bincount(w)[w] > 1; j = np.nonzero(on[U].all(1) & ~twin[U].all(1) & (SH.sharp(v) > .016) & ((m.n[U[:, 0]]*m.n[U[:, 1]]).sum(1) > .3))[0]; v[j], n[j] = own(v[j], field, 3)
        a, b, d = F.T; p, q, s = inv; T = lambda z, *t: np.stack([x[z] for x in t], 1); z1, z2, z3 = c == 1, c == 2, c == 3
        out += [T(z1, a, p, d), T(z1, p, b, d), T(z2, p, b, q), T(z2, a, p, q), T(z2, a, q, d), T(z3, a, p, s), T(z3, p, b, q), T(z3, s, q, d), T(z3, p, q, s)]; m = Mesh(np.vstack([m.v, v]), np.vstack([m.n, n]), np.concatenate(out)).compact()
    return m
def corner_fan(m, q):
    """the point where lid, tail and wing meet: the tangled bits round it are replaced by a clean fan of flat pieces"""
    best = None
    for r in np.arange(.008, .0171, .001):
        k = (np.linalg.norm(m.v-q, axis=1) < r)[m.f].any(1); h = Mesh(m.v, m.n, m.f[~k]).compact(); b = h.boundary(); b = b[np.linalg.norm(h.v[b].mean(1)-q, axis=1) < .04] if len(b) else b
        if not len(b): continue
        p, n = h.v[b], h.n[b]; c = n.mean(1); c /= np.linalg.norm(c, axis=1)[:, None]; L = len(b)
        a = np.cross(p[:, 0]-p[:, 1], q-p[:, 1]); w = ((a*c).sum(1)/np.maximum(np.linalg.norm(a, axis=1), 1e-12)).min()                    # how well the pieces lie in their own surface
        if best is None or w > best[0]+1e-3: best = w, merge([h, Mesh(np.concatenate([p[:, 1], p[:, 0], np.tile(q, (L, 1))]), np.concatenate([n[:, 1], n[:, 0], c]), np.arange(3*L).reshape(3, L).T)]), r
    print('lid corner pieces within deg', round(float(np.degrees(np.arccos(min(best[0], 1)))), 1), 'radius', round(best[2], 3)); return best[1]
def edges(M):
    """shoulder line, hatch edge, tail lip and tail corner of the rear wing"""
    T = lambda x, y, z: x-SH.tail_x(y, z); U = lambda x, y, z: z-SH.top(x, y); off = lambda c, v: np.where(c, v, 9.); st = np.stack
    rx = np.linspace(1.42, 3.45, 400); rg = SH.ridge(rx); R = lambda x: np.interp(x, rx, rg); zc = np.linspace(.17, .95, 260); yc = SH.corner(zc); K = lambda z: np.interp(z, zc, yc); Zk = float(SH.crease(SH.XC))
    def lip(p):
        x, y, z = p.T
        for _ in range(40): x = SH.tail_x(y, z); z = .5*z+.5*SH.top(x, y)
        return st([x, y, z], 1)
    M = crisp(M, lambda x, y, z: off((x > 3.1) & (z > .75), U(x, y, z)-T(x, y, z)), lambda x, y, z: (y <= K(z)+3e-4) & (np.maximum(U(x, y, z), T(x, y, z)) > -.02), lip, T, U)
    M = crisp(M, lambda x, y, z: off((x > 3.1) & (z > .18) & (y > .5), (y-SH.flank(x, z, 'low'))-T(x, y, z)), lambda x, y, z: (z <= Zk+3e-4) & (z > .30), lambda p: st([SH.tail_x(K(p[:, 2]), p[:, 2]), K(p[:, 2]), p[:, 2]], 1), T, lambda x, y, z: y-SH.flank(x, z, 'low'))
    M = crisp(M, lambda x, y, z: off((x > 1.47) & (x < SH.XC+.02) & (z > .87), y-R(np.minimum(x, SH.XC))), lambda x, y, z: (x > 1.50) & (x <= SH.XC+3e-4) & (T(x, y, z) < -1e-4) & (z > SH.crease(x)), lambda p: st([p[:, 0], R(p[:, 0]), SH.top(p[:, 0], R(p[:, 0]))], 1), U, SH.cabin_side, w=lambda x: sstep(x, 1.55, 2.0))          # roof edge: rounded over the door, sharpening smoothly towards the lid
    M = weld(crisp(M, lambda x, y, z: off((x > .70) & (y > .5), z-SH.crease(x)), lambda x, y, z: (x > .72) & (x <= SH.XC+3e-4) & (T(x, y, z) < -1e-4) & ((z < SH.crease(x)+1e-6) | (x < 2.03) | (y > R(x)-1e-5)), lambda p: st([p[:, 0], SH.cy(p[:, 0])-SH.tuck(p[:, 0], SH.crease(p[:, 0])), SH.crease(p[:, 0])], 1), lambda x, y, z: y+SH.tuck(x, z)-SH.flank(x, z, 'low'), lambda x, y, z: y+SH.tuck(x, z)-SH.flank(x, z, 'up'), w=lambda x: sstep(x, .80, 1.35), soft=lambda p: st([p[:, 0], SH.flank(p[:, 0], p[:, 2])-SH.tuck(p[:, 0], p[:, 2]), p[:, 2]], 1)))
    ex = np.linspace(-.76, 1.02, 500); ez = SH.front_edge_z(ex); E = lambda x: np.interp(x, ex, ez)          # bonnet joint and pillar: one crisp line from the lamp to the roof
    M = weld(crisp(M, lambda x, y, z: off((x < 1.02) & (z > .50) & (y > .4), y-SH.front_edge(x)), lambda x, y, z: (x > -.738) & (x < 1.0) & (z > E(x)-.03), lambda p: st([p[:, 0], SH.front_edge(p[:, 0]), E(p[:, 0])], 1), lambda x, y, z: field(x, y, z, 'in'), lambda x, y, z: field(x, y, z, 'out')))
    fz = lambda y: SH.top(SH.foot(y), y)          # the glass ends on the bonnet in one sharp line
    M = weld(crisp(M, lambda x, y, z: off((x > .15) & (x < .60) & (z > .80) & (y < SH.front_edge(x)+2e-4), x-SH.foot(y)), lambda x, y, z: (y < SH.FOOT[1]-.001) & (z > .84), lambda p: st([SH.foot(p[:, 1]), p[:, 1], fz(p[:, 1])], 1), lambda x, y, z: field(x, y, z, 'lid'), lambda x, y, z: field(x, y, z, 'screen')))
    q = np.array([3.38, .7007, .899])
    for _ in range(60): q[0] = SH.tail_x(q[1], q[2]); q[2] = .5*q[2]+.5*SH.top(q[0], q[1])
    return corner_fan(M, q)
def lid_way(p, z0):
    """edge returns round the boot lid: down beside the top, forward beside the tail, with no in-between at the corner"""
    return np.where(p[:, 2:] < z0-2e-4, [[1., 0, 0]], [[0, 0, 1.]])
def slab(a, b, h, r):
    """flat plate with rounded corners (half sizes a, b, h; corner radius r)"""
    t = np.linspace(0, np.pi/2, 9); c = np.concatenate([np.stack([sx*(a-r)+r*np.cos(t+q), sy*(b-r)+r*np.sin(t+q)], 1) for q, sx, sy in ((0, 1, 1), (np.pi/2, -1, 1), (np.pi, -1, -1), (1.5*np.pi, 1, -1))])
    R = [np.column_stack([c*k, np.full(len(c), z)]) for k, z in ((0, -h), (1, -h), (1, h-.002), (.99, h), (0, h))]; m = grid(np.stack(R), False, True); m = m if (m.n*m.v).sum() > 0 else m.flip()
    from mech import crease; return crease(m, 30)
def camera(H=.023):
    """wing camera as in Tesla's own drawing: a painted three-sided pyramid standing on the wing, its rear side a black window with the round lens in it"""
    from scipy.interpolate import RectBivariateSpline as Sp
    F, R, B, T = (np.array(CV.POD[k], float) for k in 'FRBP'); lo, hi = np.array([1345., 994.]), np.array([1416., 1043.]); gu, gv = np.linspace(lo[0], hi[0], 13), np.linspace(lo[1], hi[1], 10)
    G = hit('side', np.stack(np.meshgrid(gu, gv, indexing='ij'), -1).reshape(-1, 2)).reshape(13, 10, 3); G = [Sp(gu, gv, G[..., a], kx=3, ky=3) for a in range(3)]
    def side(q, a, b, c, bow):                                                              # 0 on the edge a-b of the base, 1 under the peak; the edges bow outwards a little
        e = b-a; L = np.linalg.norm(e); n = np.array([-e[1], e[0]])/L; n = n*np.sign((c-a)@n); f = lambda p: (p-a)@n+bow*(lambda t: 4*t*(1-t))(np.clip((p-a)@e/L**2, 0, 1)); return f(q)/f(T[None])[0]
    def rise(q): f, t, r = side(q, F, B, R, .5), side(q, F, R, B, .7), side(q, R, B, F, .3); return -SH.smax(SH.smax(-f, -t, .30), -r, .14)
    top = rise(T[None])[0]
    def skin(q, d=0.):                                                                     # point of the pyramid seen at pixel q in the side photograph
        g = np.stack([s_.ev(q[:, 0], q[:, 1]) for s_ in G], 1); g, _ = own(g, field, 2); o, r = cams.rays('side', Q['side'], q); return g-r*(H*rise(q)/top+d)[:, None]
    ends = lambda a, b, n: a+(b-a)*(.5-.5*np.cos(np.pi*np.arange(n)/n))[:, None]; loop = np.vstack([ends(F, R, 46), ends(R, B, 40), ends(B, F, 40)]); up_ = np.array([(F-R)[1], -(F-R)[0]]); up_ *= np.sign(up_@(T-B))/np.linalg.norm(up_); k_ = .5-.5*np.cos(np.pi*np.arange(46)/46); loop[:46] += up_*(1.5+4.2*4*k_*(1-k_))[:, None]          # the narrow top face too must reach the wing: the peak sits only a millimetre under its edge
    S = np.linspace(0, 1, 36)[:, None, None]*1.30          # rays from the peak to the base, so every ridge runs along the mesh
    q = T+(loop[None]-T)*S; nu, nv = q.shape[:2]; m = grid(skin(q.reshape(-1, 2)).reshape(nu, nv, 3), False, True); m = m if m.n[:, 1].mean() > 0 else m.flip(); tn = m.n[nv:2*nv].mean(0); m.n[:nv] = tn/np.linalg.norm(tn); p = m.v[m.f]; m.f = m.f[np.linalg.norm(np.cross(p[:, 1]-p[:, 0], p[:, 2]-p[:, 0]), axis=1) > 1e-12]
    px = lambda k: cams.project('side', Q['side'], k.v)                                    # pixels stay exact through every cut
    m = m.split(-(rise(px(m))+.028+.16*top))[0]          # its foot reaches 4 mm into the wing
    c = (T+R+B)/3; W = np.array([T+(c-T)*.20, R+(c-R)*.17, B+(c-B)*.20]); W = np.vstack([chaikin(np.array([W[0]+(W[2]-W[0])*.22, W[0], W[0]+(W[1]-W[0])*.20]), 4, closed=False), W[1:]]); w = lambda k: sdpoly(*px(k).T, W)
    gold = m.split(-(w(m)-.22))[0]; pane = m.split(w(m))[0]; add('Fender/camera_housing', gold.panel(.0022, .0005), 'paint', True); add('Fender/camera_pane', pane.moved(-.0002).panel(.0016, .0004), 'gloss_black', True); add('Fender/camera_gap', m.split(w(m)-.7)[0].moved(-.0016), 'black_plastic', True)
    A, C, D = skin(np.array([T+(c-T)*.2, R+(c-R)*.17, B+(c-B)*.2])); n = np.cross(C-A, D-A); n /= np.linalg.norm(n); n *= np.sign(n[0]); e = skin((T+.235*(R-T)+.36*(B-T))[None])[0]; e1 = np.cross(n, [0, 0, 1.]); e1 /= np.linalg.norm(e1); e2 = np.cross(n, e1)
    def turned(p):                                                                          # (radius, height) profile spun about the lens axis
        th = np.linspace(0, 2*np.pi, 40, endpoint=False); p = np.array(p); g = grid(np.stack([e+n*h+r*(np.outer(np.cos(th), e1)+np.outer(np.sin(th), e2)) for r, h in p]), False, True); return g if (g.n@n).sum() > 0 else g.flip()
    add('Fender/camera_ring', turned([(.0092, -.0006), (.0092, .0005), (.0087, .0010), (.0070, .0010), (.0064, .0001)]), 'lamp_dark', True); f = np.linspace(np.pi/2, .02, 9)
    add('Fender/camera_lens', turned([(.0064*np.sin(a), .0001+.0016*np.cos(a)) for a in f]), 'gloss_black', True); add('Fender/camera_iris', turned([(.0017*np.sin(a), .0016+.0003*np.cos(a)) for a in f]), 'tail_dark', True)
def pillar_camera(glass, D=.021):
    """camera sunk into the fixed glass behind the door (Tesla's drawing of the outside door button and a close photograph): a black hollow that runs out to a point, the lens at its deep end looking out and forward"""
    B = np.array(CV.GLASS_B, float); W = np.array(CV.WINDOW, float); m = len(CV.smooth(CV.BELT)); up = W[W[:, 1] < 900]; up = up[np.argsort(up[:, 0])]; lo = np.array(CV.smooth(CV.BELT), float)
    def at(u, f):                                                                            # u pixels behind the front edge of the glass, f = 0 at the roof rail .. 1 at the belt
        x = 830.
        for _ in range(30): a, b = np.interp(x, *up.T), np.interp(x, *lo.T); y = a+f*(b-a); x = np.interp(y, B[:, 1], B[:, 0])-u
        return [x, y]
    c = np.array([at(*k) for k in ((17.2, .172), (34.3, .178), (33.9, .255), (18.2, .380))]); T = np.array(at(26.6, .228)); E = np.roll(c, -1, 0); PV = np.roll(c, 1, 0); r = np.array([.24, .20, .30, .05])[:, None]; t = np.linspace(0, 1, 9)[:, None]
    loop = np.vstack([(p+(a-p)*k)*(1-t)**2+2*p*t*(1-t)+(p+(b-p)*k)*t*t for p, a, b, k in zip(c, PV, E, r)]); loop = resample(np.vstack([loop, loop[:1]]), 121)[:-1]
    ids = np.linspace(0, 120, 25)[:-1].astype(int); G = hit('side', np.vstack([loop[ids], T[None]])); lo3, hi3 = G.min(0)-.012, G.max(0)+.012; lo3[1] = .3; hi3[1] = 1.
    glass = refine(glass, lo3, hi3, 3); w = lambda x, y, z: sdpoly(*cams.project('side', Q['side'], np.stack([x, np.abs(y), z], 1)).T, loop); REG['hollow'] = w; glass = glass.split(w(*glass.v.T))[1]
    S = np.linspace(0, 1, 16)[:, None, None]; q = (T+(loop[None]-T)*S).reshape(-1, 2); per = np.vstack([hit('side', loop[::4])]); per = np.stack([np.interp(np.arange(120), np.arange(0, 121, 4), np.r_[per[:, i], per[0, i]]) for i in range(3)], 1); g = (G[-1]+(per[None]-G[-1])*S).reshape(-1, 3); g, n = own(g, field, 3)
    s_ = np.repeat(S.ravel(), 120); h = D*(1-s_)**.85; v = (g-n*(h+.0012)[:, None]).reshape(16, 120, 3); m = grid(v, False, True); m = m if (m.n*n).sum() > 0 else m.flip(); k = m.n[120:240].mean(0); m.n[:120] = k/np.linalg.norm(k); p = m.v[m.f]; m.f = m.f[np.linalg.norm(np.cross(p[:, 1]-p[:, 0], p[:, 2]-p[:, 0]), axis=1) > 1e-12]
    add('Body/pillar_camera_hollow', m, 'gloss_black', True); o = n[0]; e = g[0]-o*.0085; d = o*.80+np.array([-.55, 0, -.10]); d /= np.linalg.norm(d); e1 = np.cross(d, [0, 0, 1.]); e1 /= np.linalg.norm(e1); e2 = np.cross(d, e1); th = np.linspace(0, 2*np.pi, 40, endpoint=False); f = np.linspace(np.pi/2, .02, 9)
    def turned(p): a = grid(np.stack([e+d*h_+r_*(np.outer(np.cos(th), e1)+np.outer(np.sin(th), e2)) for r_, h_ in p]), False, True); return a if (a.n@d).sum() > 0 else a.flip()
    add('Body/pillar_camera_barrel', turned([(.0080, -.014), (.0080, .0000), (.0076, .0006), (.0060, .0006), (.0054, -.0004)]), 'lamp_dark', True); add('Body/pillar_camera_lens', turned([(.0054*np.sin(a), -.0004+.0015*np.cos(a)) for a in f]), 'gloss_black', True); add('Body/pillar_camera_iris', turned([(.0016*np.sin(a), .0010+.0003*np.cos(a)) for a in f]), 'tail_dark', True)
    return glass
def build(res=.012):
    P.clear(); M = SH.body_mesh(res); g = .0027; backs = []; M = edges(M)
    M = M.split(np.where(M.v[:, 1] > .44, arch(M.v[:, 0], M.v[:, 2]), 1.))[1]; M = refine(M, np.array([-9., -9, -9]), np.array([9., 9, 9]), 3, 4.)
    tops = np.array([list(SH.FOOT), [SH.FOOT[0]+.011, SH.FOOT[1]-.005], [1.144, .577], [2.2444, .505], [2.2303, .598]]); spots = np.vstack([np.column_stack([tops, SH.top(tops[:, 0], tops[:, 1])]), hit('side', [(632, 867), (638, 882), (1296, 962), (817, 916.5), (1400, 1085), (1208, 888), *CV.MARKER]), hit('front', [*CV.GRILLE[:2], *CV.GRILLE[2:], CV.BAR_T[0], CV.BAR_B[0]])])
    spots = spots[np.isfinite(spots).all(1)]; M = refine(M, spots-.017, spots+.017, 3, -1.)          # fine pieces where outlines turn a corner
    REG['skin'] = M
    def cut(fn, gap=g, back=True):
        nonlocal M
        a, M, w = M.cut(fn, gap)
        if back and w is not None and len(w.f): backs.append(w.moved(-.012))
        return a
    # ---- side glass: one flush sheet, split at the B-pillar and the front sail
    glass = cut(reg('side', CV.WINDOW), .0024); gb = line('side', CV.GLASS_B, (1000, 880)); sl = line('side', CV.SAIL, (1280, 950))
    df, qg, _ = glass.cut(gb, .0016); sail, df, _ = df.cut(sl, .0008); rim = lambda m, t: (lambda a, b: (a, b))(*m.split(-(reg('side', CV.WINDOW)(*m.v.T)+t)))
    fr, df = rim(df, .013); pil, df = df.split(-(gb(*df.v.T)+.030)); add('Door/window_glass', df.panel(.004, .0005), 'glass', True); add('Door/window_frit', merge([fr, pil]).panel(.004, .0005), 'gloss_black', True); add('Door/window_sail', sail.panel(.005, .0008), 'gloss_black', True)
    add('Body/quarter_glass', pillar_camera(qg).panel(.004, .0008), 'glass_dark', True)
    # ---- windscreen
    # Lines on the upper surfaces are single smooth curves in plan that share their end points, so they always meet in one spot.
    good = lambda v, px: (lambda p: p[np.isfinite(p).all(1)])(hit(v, px)); C0 = np.array(SH.FOOT)                              # C0: windscreen base corner
    xc = SH.foot                                                                           # base of the windscreen
    xh = lambda y: 1.135-.115*(1-(np.abs(y)/.555)**2)          # its top edge: a shallow arc, as on the straight-down picture
    C1 = np.array([1.13, .555]); ye = lambda x: SH.front_edge(np.clip(np.asarray(x, float), .2, 1.45))          # its side edge
    for _ in range(40): C1 = np.array([float(xh(C1[1])), float(ye(C1[0]))])
    L_ = C1-C0; e = good('front', CV.PILLAR_IN); print('screen corners', C0, C1.round(3), 'pillar edge off the photograph mm', np.abs(1000*(e[:, 1]-ye(e[:, 0]))).max().round(1))
    sp = L_[1]/L_[0]; wf = lambda x, y, z: np.where((x < 1.5) & (z > .8), np.maximum(np.maximum(xc(y)+.006-x, (y-ye(x))/np.hypot(1, sp)), x-xh(y)), 9)
    wi = lambda x, y, z: np.where((x < 1.5) & (z > .8), SH.smax(SH.smax(xc(y)+.006-x, (y-ye(x))/np.hypot(1, sp), .10), x-xh(y), .10), 9)
    ws = cut(wf, .0022); fr, ws = ws.split(-(wi(*ws.v.T)+.022)); add('Windscreen/glass', ws.panel(.005, .0008), 'glass'); add('Windscreen/frit', fr.panel(.005, .0008), 'gloss_black')
    # ---- hatch, roof
    s = hit('top', CV.HATCH_SEAM); s = s[np.isfinite(s).all(1) & (s[:, 1] > .02)]; c = np.polyfit(s[:, 1]**2, s[:, 0], 1); seam = lambda y: np.polyval(c, y*y)
    R1 = np.array([seam(.50), .505]); R1[0] = seam(R1[1]); print('roof and lid meet at', R1.round(4)); ym = lambda x: (lambda t: C1[1]*(1-t)**2+2*(C1[1]+.004)*t*(1-t)+R1[1]*t*t)(np.clip((x-C1[0])/(R1[0]-C1[0]), 0, 1))
    rg = SH.ridge(np.linspace(1.9, 3.45, 160)); yh = lambda x: np.interp(x, np.linspace(1.9, 3.45, 160), rg); zc = np.linspace(.40, .95, 120); yc = SH.corner(zc); on_ = lambda f, t, a, b: np.where((t-b)*(b-a) > 0, f(b)+(f(b)-f(a))/(b-a)*(t-b), f(t)); cn = lambda z: np.interp(z, zc, yc)
    def lidc(o, y=.70):          # corner of the boot lid, o metres outside the joint line
        x, z = 3.38, .90
        for _ in range(60): x = SH.tail_x(y, z); z = .5*z+.5*SH.top(x, y); y = on_(yh, x, 3.340, 3.366)+o
        return float(x), float(y), float(z)
    k0 = lidc(0); dk = k0[1]-on_(cn, k0[2], .868, .886); ZL = lidc(-g)[2], lidc(g)[2]; print('lid corner', np.round(k0, 4), 'lines apart by mm', round(1000*float(dk), 2))
    hs = lambda x, y, z: y-np.where(x-SH.tail_x(y, z) > z-SH.top(x, y), on_(cn, z, .868, .886)+dk*np.clip((z-.80)/(k0[2]-.80), 0, 1.3), on_(yh, np.clip(x, 2.0, 3.7), 3.340, 3.366)); zb = lambda x: np.interp(x, [3.0, 3.08, 3.37, 3.5], [.482, .485, .500, .504])
    ht = lambda x, y, z: np.where(x > 2.0, np.maximum(np.maximum(hs(x, y, z), seam(y)-x), zb(x)-z), 9); hatch = cut(ht); REG.update(ye=ye, xc=xc, xh=xh, seam=seam, hatch=ht, hatch_skin=hatch, screen=wf)
    roof = cut(lambda x, y, z: np.where((x > .9) & (z > 1.1), np.maximum(np.maximum(x-seam(y), y-ym(x)), xh(y)-x), 9)); add('Roof/panel', roof.panel(), 'paint')
    yl = np.linspace(0, .74, 40); cl = np.polyfit(yl[:36]**2, SH.top(SH.tail_x(yl[:36], .87), yl[:36]), 1); zl = lambda y: np.polyval(cl, np.asarray(y)**2)-.026; ze = lambda y: zl(y)-.050
    up, dn = hatch.split(zl(hatch.v[:, 1])-hatch.v[:, 2]); up2, dn = np.array([up, None], object), dn; up = up2[0]
    band, tail, _ = dn.cut(lambda x, y, z: ze(y)-z, .001); add('Hatch/skin', up.panel(.010, .002, turn=lambda p, n: lid_way(p, ZL[0])), 'paint'); add('Hatch/tail_panel', tail.panel(.0045, .0016, turn=lambda p, n: np.tile([1., 0, 0], (len(p), 1))), 'paint'); add('Hatch/band', band.moved(-.010).panel(.010, .001), 'gloss_black')
    y = np.linspace(0, .676, 90); zz = ze(y)+.0075; x = SH.tail_x(y, zz); lb = np.stack([x-.002, y, zz], 1); add('Hatch/light_bar', tube(lb, .0052, 8, squash=(1, .8)), 'light_red', True); add('Hatch/light_channel', tube(lb-[.006, 0, 0], .0085, 8), 'tail_dark', True)          # every lamp is a left and a right part
    # ---- nose
    fx = lambda f: (lambda x, y, z: np.where(x < .2, f(x, y, z), 9)); BAR = np.vstack([CV.BAR_T, [(760, 408.5), (760, 413.75)], CV.BAR_B[::-1]]); bar = cut(fx(reg('front', BAR)), .0022); add('Lightbar/cover', bar.panel(.004, .0006), 'lamp_glass', True)
    bi = bar.split(fx(reg('front', BAR))(*bar.v.T)+.0025)[0]; bed = merge([bi.moved(-.034), wall(bi.moved(-.003), .031)]); add('Lightbar/housing', bed, 'lamp_dark', True)
    tb = lambda u, t: np.interp(u, *CV.BAR_T.T)*(1-t)+np.interp(u, *CV.BAR_B.T)*t                                      # t = 0 upper edge, 1 lower edge
    u_ = 451.8+(600-451.8)*np.linspace(0, 1, 120); gl_ = hit('front', np.stack([u_, np.interp(u_, *CV.BAR_T.T)+2.3], 1)); gl_ = gl_-nrm(gl_)*.0125          # daytime line; thicker than on the photographs, on request, so it reads at the size of a Roblox car
    for i, (u, w_) in enumerate(((541.5, 598.2), (551.5, 601.2), (561.5, 602.3), (572, 603.4), (583, 604.7), (596, 606.0))):          # lamp units, placed where the picture "low" shows them
        k = (.62, 1.12, 1.12, 1.12, 1.12, 1.55)[i]; u = float(cams.project('front', Q['front'], hit('low', [(u, w_)]))[0, 0]); h_ = (.52, .54, .56, .58, .60, .68)[i]; p, q = hit('front', [(u, tb(u, h_)), (u+1, tb(u+1, h_))])          # just clear of the light line
        n = nrm(p)[0]; t = (q-p)/np.linalg.norm(q-p); up = np.cross(n, t); up *= np.sign(up[2])
        add(f'Lightbar/bezel_{i+1}', place(rbox([0, 0, 0], [.0074*k, .0066*k, .006], .0012, 3), p-n*.020, n, up), 'gloss_black', True); add(f'Lightbar/led_{i+1}', place(rbox([0, 0, 0], [.0050*k, .0044*k, .0012], .0009, 3), p-n*.0136, n, up), 'light_white', True)
    gr = [*CV.GRILLE[:2], (720, 456.6), (720, 478), *CV.GRILLE[2:]]; grille = cut(fx(reg('front', gr)), .0012); add('BumperFront/grille_back', merge([grille.moved(-.050), wall(grille.moved(-.001), .049)]), 'grille_black')
    low = [*CV.BUMP_LOW, (720, 456.6), (720, 540), (380, 540), (380, 457)]; lo = cut(lambda x, y, z: np.where(x < -.05, fx(reg('front', low, False))(x, y, z), 9), .0010); add('BumperFront/lower', lo.panel(.012, .0014), 'trim_black')
    for i, t in enumerate((.10, .27, .44, .61, .78, .94)):
        a = np.array([(483.5-8.0*t, 455.6+15*t), (520, 456.6+18*t), (600, 457.2+20*t)]); p = path('front', CV.smooth(a, 60), 60); p = p-nrm(p)*.016; add(f'BumperFront/grille_slat_{i+1}', tube(p, .0026, 6, squash=(2.6, .8)), 'grille_bar', False)
    for i, u in enumerate((498, 519, 540, 561, 582)): p = path('front', [(u, 456.8), (u-1.5, 476)], 14); add(f'BumperFront/grille_rib_{i+1}', tube(p-nrm(p)*.024, .0034, 6), 'grille_bar')
    mk = cut(reg('side', CV.MARKER, False), .0008); add('BumperFront/side_marker', mk.panel(.006, .0006), 'amber', True)
    h_ = good('front', CV.HOOD); h_ = h_[h_[:, 0] < .30]; F1 = np.array(SH.SEAM[:2]); ys = SH.front_edge
    o_ = np.argsort(gl_[:, 1]); gc = gl_[o_]; cutp = np.array([np.interp(F1[1], gc[:, 1], gc[:, i_]) for i_ in range(3)]); gc[0, 1] = 0          # the light line comes in three pieces, parted where the bonnet joints meet it
    add('Lightbar/light_line_centre', tube(np.vstack([gc[gc[:, 1] < F1[1]-.002], cutp]), .0066, 12), 'light_white'); add('Lightbar/light_line_side', tube(np.vstack([cutp, gc[gc[:, 1] > F1[1]+.002]]), .0066, 12), 'light_white', True)
    print('bonnet joint off the photograph mm', np.abs(1000*(h_[:, 1]-ys(h_[:, 0]))).max().round(1))
    def over(x, y, z): a, m = uv('front', x, y, z); return (a[..., 1]-np.interp(a[..., 0], *CV.BAR_T.T)-1.8)*m
    hood = cut(lambda x, y, z: np.where((x < .45) & (z > .45), np.maximum(np.maximum((y-ys(x))*.97, x-xc(y)+.007), over(x, y, z)), 9)); add('Hood/skin', hood.panel(), 'paint')
    cw = cut(lambda x, y, z: np.where((x < .5) & (z > .8), np.maximum(np.maximum(xc(y)-.0045-x, x-xc(y)-.022), y-ye(x)-.0024), 9), 0, False); add('Body/cowl', cw.moved(-.004).panel(.012, .001), 'black_plastic')
    # ---- doors, sills, rear bumper, wings
    bl = line('side', CV.smooth(CV.BELT), (1000, 1100)); dr, df_, si = line('side', CV.DOOR_R, (1100, 1050)), line('side', CV.DOOR_F, (1100, 1050)), line('side', CV.SILL, (1000, 1300)); sd = lambda f: (lambda x, y, z: np.where(y > .35, f(x, y, z), 9))
    sill = cut(lambda x, y, z: np.where((x > .2) & (x < 2.5), np.where(y > .3, si(x, y, z), z-.25), 9)); add('Body/sill', sill.panel(.010, .0014), 'trim_black', True)
    door = cut(sd(lambda x, y, z: np.maximum(np.maximum(dr(x, y, z), df_(x, y, z)), np.where(x > 2.1, 9, bl(x, y, z))))); add('Door/skin', door.panel(.0045), 'paint', True); SKIN = door
    wr = reg('side', CV.WINDOW); REG.update(door=door, quarter=lambda x, y, z: np.where(y > .35, np.maximum(wr(x, y, z), -gb(x, y, z)), 9), aperture=lambda x, y, z: np.where(y > .35, np.minimum(np.maximum(np.maximum(np.maximum(dr(x, y, z), df_(x, y, z)), -si(x, y, z)), np.where(x > 2.1, 9, bl(x, y, z))), np.maximum(wr(x, y, z), gb(x, y, z))), 9)-.003)
    rb = cut(lambda x, y, z: np.where(x > 2.7, z-zb(x), 9), .0014); add('BumperRear/skin', rb.panel(.012, .0016), 'trim_black')
    q0 = hit('side', [(1550, 1037.2)])[0]; q1 = hit('front', [tuple(CV.BAR_T[0])])[0]-[0, 0, .0012];          # the joint runs to the real tip of the lamp opening; the wing's lower edge carries on as the upper edge of that opening
    fs = lambda x, y, z: (q1[2]+(q0[2]-q1[2])*np.clip((x-q1[0])/(q0[0]-q1[0]), 0, 2)-z)*.95          # wing joint: straight from the wheel arch to the lamp tip
    def ab(x, y, z): a, m = uv('front', x, y, z); return (a[..., 1]-np.interp(a[..., 0], *CV.BAR_T.T))*m          # beyond the lamp tip the lamp itself is the joint
    M = refine(M, q1-[.02, .04, .03], q1+[.03, .04, .03], 2)
    wing = cut(lambda x, y, z: np.where((x < .55) & (y > .2), np.maximum(df_(x, y, z)*-1-.0001, np.where(x < -.1, (lambda w: (ab(x, y, z)-.0019-.0030*sstep(q1[0]-x, 0, .012))*(1-w)+fs(x, y, z)*w)(sstep(x, q1[0]-.006, q1[0])), -9)), 9)); fd = wing
    add('Fender/skin', fd.panel(), 'paint', True); bp = cut(lambda x, y, z: x-.1, 0, False); add('BumperFront/skin', bp.panel(), 'paint')
    def fl(p, n):
        k = np.abs(ht(*p.T)) < .0045; q = n.copy(); q[k] = lid_way(p[k], ZL[1]); return q/np.linalg.norm(q, axis=1)[:, None]
    add('Body/uniside', M.panel(turn=fl), 'paint', True)
    bk = merge(backs); bk = bk.split(np.minimum(REG['aperture'](*bk.v.T), ht(*bk.v.T))-.012)[1]; f_ = field(*bk.v.T); bk.f = bk.f[(f_[bk.f] < -.0065).all(1) & (np.abs(bk.v[bk.f] - bk.v[bk.f][:, :1]).max((1, 2)) < .06)]; add('Body/shutline_backing', tidy(bk.compact(), .02), 'black_plastic')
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
    camera()
    X_ = np.array([float(SH.nose_x(0, .44))-.014, 0, .440]); N_ = np.array([-1, 0, .06]); N_ /= np.linalg.norm(N_); raw('BumperFront/plate', place(slab(.156, .079, .010, .015), X_-N_*.006, N_), 'plate'); raw('BumperFront/plate_script', script('side', CV.SCRIPT, frame=(X_+N_*.0045, np.array([0., -1, 0]), np.cross(N_, [0., -1, 0]), .235), w=.0022), 'plate_text')
    X_ = np.array([float(SH.tail_x(0, .33))+.002, 0, .335]); raw('BumperRear/plate', place(rbox([0, 0, 0], [.156, .079, .008], .006, 4), X_, [1, 0, 0]), 'plate'); raw('BumperRear/plate_script', script('side', CV.SCRIPT, frame=(X_+[.0085, 0, 0], np.array([0., 1, 0]), np.array([0., 0, 1]), .235), w=.0022), 'plate_text')
    sc = script('side', CV.SCRIPT); P['Door/script_R'] = (sc, 'decal'); k = sc.v.copy(); xm = (k[:, 0].min()+k[:, 0].max()); m = sc.mirror(); m.v[:, 0] = xm-m.v[:, 0]; m.n[:, 0] *= -1; m.f = m.f[:, ::-1]
    f = SH.field(*np.stack([m.v[:, 0], -m.v[:, 1], m.v[:, 2]])); h = nrm(np.abs(m.v)*[np.sign(m.v[0, 0]) if 0 else 1, 1, 1]); f0 = SH.field(*sc.v.T); m.v -= (h*[1, -1, 1])*(f-f0)[:, None]; P['Door/script_L'] = (m, 'decal')
    ts = []
    for st in CV.SCRIPT:
        q = resample(np.array(st, float), 24); yv = (q[:, 0]-1178)*.52/250; xv = 3.18+(q[:, 1]-1108)*.52/250; zv = SH.top(xv, yv); pp = np.stack([xv, yv, zv], 1); nn = nrm(np.abs(pp))*np.stack([0*yv+1, np.where(yv < 0, -1., 1), 0*yv+1], 1); f = field(*pp.T); ts.append(tube(pp-nn*(f-.0012)[:, None], 0.0078, 6, squash=(1, .10), up=nn))
    raw('Hatch/script', merge(ts), 'decal')
    # two wipers as on an ordinary car: parked low on the glass, the driver's longer one in front, both sweeping the same way (motion: wipers.py)
    on = wipers.on
    for w_, (p, y0, y1, d0) in wipers.SET.items():
        A = f'Wiper_{w_}'; yb = np.linspace(y0, y1, 44); ym = y0+.50*(y1-y0); rub = on(yb, d0, .0055); spine = on(yb, d0+.001, .0135); w = np.clip(np.minimum(yb-y0, y1-yb)/.05, .25, 1)
        ya = np.linspace(p, ym, 30); u = (ya-p)/(ym-p); da = .012+(d0-.010)*sstep(u, .05, 1.); arm = on(ya, da, .016+.011*np.sin(np.pi*np.clip(u*1.05, 0, 1))**.8+.004*u); c_ = arm[-1]
        raw(f'{A}/{w_}_blade', merge([tube(rub, .0022, 6, squash=(.8, 2.2)), tube(spine, .0060*w, 8, squash=(1.5, .75)), rbox(c_-[0, 0, .003], [.0075, .022, .0065], .003, 4)]), 'black_plastic')          # with its clip: rocks on the arm
        raw(f'{A}/{w_}_arm', merge([tube(arm, .0085-.0032*u, 8, squash=(1.35, .60)), rbox(wipers.centre(w_), [.015, .015, .012], .007, 5)]), 'black_plastic')
    # ---- wheel-house liners
    for k, (cx, cz, r_) in enumerate(ARCH):
        th = np.linspace(-.42, np.pi+.42, 90); R_ = arch_r(th) if k == 0 else np.full(90, r_); cx, cz = (-.02, .36) if k == 0 else (cx, cz); e_ = (-.003, .004)[k]; X_, Z_ = cx+(R_+e_)*np.cos(th), cz+(R_+e_)*np.sin(th); lo, hi = np.full(90, .45), np.full(90, 1.0)
        for _ in range(26): m_ = (lo+hi)/2; i_ = field(X_, m_, Z_) < 0; lo, hi = np.where(i_, m_, lo), np.where(i_, hi, m_)
        yo = np.clip(lo-.013, .56, .84); m = grid(np.stack([np.stack([X_, .52+(yo-.52)*u_, Z_], 1) for u_ in (0, .3, .65, 1)], 1)); m = m if (m.n*(m.v-[cx, 0, cz])).sum() < 0 else m.flip()
        d = grid(np.stack([np.stack([cx+(X_-cx)*u_, np.full(90, .52), cz+(Z_-cz)*u_], 1) for u_ in (.001, .5, 1)], 1)); d = d if d.n[:, 1].mean() > 0 else d.flip(); add(('Fender/liner', 'Body/rear_liner')[k], merge([m, d]), 'liner', True)
    return P, SKIN
if __name__ == '__main__':
    p, _ = build(.02); print(len(p), sum(len(m.f) for m, _ in p.values())); [print(n, len(m.f), m.v.min(0).round(2), m.v.max(0).round(2)) for n, (m, _) in p.items() if not n.endswith('_L')]
