"""Mesh type with exact cuts and flanged shut lines, plus small geometry helpers."""
import numpy as np
from scipy.ndimage import gaussian_filter1d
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
        _, w = np.unique(np.round(s.v, 6), axis=0, return_inverse=True); w = w.ravel()                    # two halves joined along a sharp line count as one skin
        k = np.sort(w[e], 1); _, i, c = np.unique(k, axis=0, return_index=True, return_counts=True)
        b = e[i[c == 1]]
        return b[~((s.v[b[:, 0], 1] < 1e-6) & (s.v[b[:, 1], 1] < 1e-6))]
    def panel(s, depth=.012, r=.0016, up=0., turn=None):
        """rounded, returned edge around every cut -> real shut-line depth"""
        m = s.moved(up) if up else s
        b = m.boundary()
        if not len(b): return m
        t = m.v[b[:, 1]]-m.v[b[:, 0]]
        o = np.cross(t, m.n[b[:, 0]]); acc = np.zeros_like(m.v)
        np.add.at(acc, b[:, 0], o); np.add.at(acc, b[:, 1], o)
        u = np.unique(b); o = acc[u]; o /= np.maximum(np.linalg.norm(o, axis=1), 1e-9)[:, None]
        n, p = m.n[u], m.v[u]
        if turn is not None:                                                             # lets the return flange leave the surface in another direction
            n = turn(p, n); w = np.zeros_like(m.v); w[u] = n; o = np.cross(t, w[b[:, 0]]); acc[:] = 0; np.add.at(acc, b[:, 0], o); np.add.at(acc, b[:, 1], o); o = acc[u]; o /= np.maximum(np.linalg.norm(o, axis=1), 1e-9)[:, None]
        _, w = np.unique(np.round(p, 6), axis=0, return_inverse=True); w = w.ravel(); unit = lambda a: a/np.maximum(np.linalg.norm(a, axis=1), 1e-9)[:, None]          # where a sharp line runs over the edge, both halves share one return
        def share(a): t_ = np.zeros((w.max()+1, 3)); np.add.at(t_, w, a); return unit(t_)[w]
        n1 = share(n); k = ((n*n1).sum(1) > .80)[:, None]; n = np.where(k, n1, n); o = np.where(k, share(o), o)
        idx = -np.ones(len(m.v), int); idx[u] = np.arange(len(u)); i, j = idx[b[:, 0]], idx[b[:, 1]]; near = np.linalg.norm(p[i]-p[j], axis=1) < .0035
        for _ in range(4):                                                               # tiny steps along an edge must not swing its return about
            k = near & ((o[i]*o[j]).sum(1) > .3); q = o*1.; np.add.at(q, i[k], o[j[k]]); np.add.at(q, j[k], o[i[k]]); o = share(unit(q)) if turn is None else unit(q)
        rings = [(p, n)]
        for a in (45, 90): 
            a = np.radians(a); rings.append((p+o*r*np.sin(a)-n*r*(1-np.cos(a)), n*np.cos(a)+o*np.sin(a)))
        rings.append((rings[-1][0]-n*(depth(p) if callable(depth) else depth), o))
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
def resample(P_, n):
    P_ = np.asarray(P_, float); d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P_, axis=0), axis=1))]; t = np.linspace(0, d[-1], n)
    return np.stack([np.interp(t, d, P_[:, i]) for i in range(P_.shape[1])], 1)
def wall(m, depth):
    b = m.boundary(); u = np.unique(b); idx = np.zeros(len(m.v), int); idx[u] = np.arange(len(u)); i, j = idx[b[:, 0]], idx[b[:, 1]]; L = len(u)
    t = m.v[b[:, 1]]-m.v[b[:, 0]]; o = np.cross(t, m.n[b[:, 0]]); a = np.zeros_like(m.v); np.add.at(a, b[:, 0], -o); np.add.at(a, b[:, 1], -o); a = a[u]; a /= np.maximum(np.linalg.norm(a, axis=1), 1e-12)[:, None]
    for _ in range(6):
        k = (np.linalg.norm(m.v[u[i]]-m.v[u[j]], axis=1) < .006) & ((a[i]*a[j]).sum(1) > .2); q = a*1.; np.add.at(q, i[k], a[j[k]]); np.add.at(q, j[k], a[i[k]]); a = q/np.maximum(np.linalg.norm(q, axis=1), 1e-12)[:, None]
    return Mesh(np.vstack([m.v[u], m.v[u]-m.n[u]*depth]), np.vstack([a, a]), np.vstack([np.stack([i, j, L+i], 1), np.stack([j, L+j, L+i], 1)]))

