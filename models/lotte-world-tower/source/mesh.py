import numpy as np
class Mesh:
    """triangles with their own corner normals and texture positions"""
    def __init__(s, v, n, uv=None): s.v, s.n = np.asarray(v, float).reshape(-1, 3, 3), np.asarray(n, float).reshape(-1, 3, 3); s.uv = np.zeros(s.v.shape[:2]+(2,)) if uv is None else np.asarray(uv, float).reshape(-1, 3, 2)
    def turn(s): return Mesh(s.v*[-1, -1, 1], s.n*[-1, -1, 1], s.uv)          # the other half of the building
def merge(L): L = [m for m in L if len(m.v)]; return Mesh(np.concatenate([m.v for m in L]), np.concatenate([m.n for m in L]), np.concatenate([m.uv for m in L]))
def clean(m, a=1e-7): return (lambda k: Mesh(m.v[k], m.n[k], m.uv[k]))(np.linalg.norm(np.cross(m.v[:, 1]-m.v[:, 0], m.v[:, 2]-m.v[:, 0]), axis=1) > a)
def quads(a, b, c, d, n=None, uv=None):
    """a b c d run anticlockwise seen from outside; flat unless corner normals are given"""
    a, b, c, d = (np.asarray(x, float).reshape(-1, 3) for x in (a, b, c, d))
    if n is None: f = np.cross(c-a, d-b); f /= np.maximum(np.linalg.norm(f, axis=1), 1e-12)[:, None]; n = (f, f, f, f)
    n = [np.asarray(x, float).reshape(-1, 3) for x in n]; t = lambda q: np.stack([np.stack([q[0], q[1], q[2]], 1), np.stack([q[0], q[2], q[3]], 1)], 1).reshape(-1, 3, q[0].shape[-1]); return clean(Mesh(t((a, b, c, d)), t(n), None if uv is None else t([np.asarray(x, float).reshape(-1, 2) for x in uv])))
def grid(P, N=None, UV=None):
    """P[row, column]: rows go up, columns run to the right as seen from outside"""
    c = lambda X: (X[:-1, :-1], X[:-1, 1:], X[1:, 1:], X[1:, :-1]); return quads(*c(P), None if N is None else c(N), None if UV is None else c(UV))
def box(c, h, ax=None):
    """box: centre, half sizes, optional three axes (rows)"""
    R = np.eye(3) if ax is None else np.asarray(ax, float); c = np.atleast_2d(c).astype(float); h = np.broadcast_to(np.asarray(h, float), c.shape); L = []
    R = np.broadcast_to(R, (len(c), 3, 3))
    for i in range(3):
        j, k = (i+1) % 3, (i+2) % 3
        for s in (1, -1): o = c+R[:, i]*(s*h[:, i])[:, None]; u, v = R[:, j]*h[:, j][:, None]*s, R[:, k]*h[:, k][:, None]; L.append(quads(o-u-v, o+u-v, o+u+v, o-u+v))
    return merge(L)
def beam(a, b, w, d=None, up=(0, 0, 1.), sides=0):
    """straight bar from a to b: box w x d, or round with `sides`"""
    a, b = np.atleast_2d(a).astype(float), np.atleast_2d(b).astype(float); t = b-a; L = np.linalg.norm(t, axis=1); t = t/L[:, None]; u = np.broadcast_to(np.asarray(up, float), t.shape); u = np.where((np.abs((u*t).sum(1)) > .95)[:, None], np.array([1., 0, 0]), u); r = np.cross(t, u); r /= np.linalg.norm(r, axis=1)[:, None]; q = np.cross(r, t)
    if not sides: return box((a+b)/2, np.stack([L*0+w/2, L*0+(d or w)/2, L/2], 1), np.stack([r, q, -t], 1))
    th = np.linspace(0, 2*np.pi, sides+1); n = [r*np.cos(x)+q*np.sin(x) for x in th]; return merge([quads(a+n[i]*w/2, a+n[i+1]*w/2, b+n[i+1]*w/2, b+n[i]*w/2, (n[i], n[i+1], n[i+1], n[i])) for i in range(sides)][::1]).__class__(*(lambda m: (m.v[:, ::-1], m.n[:, ::-1], m.uv[:, ::-1]))(merge([quads(a+n[i]*w/2, a+n[i+1]*w/2, b+n[i+1]*w/2, b+n[i]*w/2, (n[i], n[i+1], n[i+1], n[i])) for i in range(sides)])))
def plate(P, z, t):
    """flat slab under z with the convex outline P (anticlockwise from above)"""
    P = np.asarray(P, float); n = len(P); c = P.mean(0); up = np.c_[P, np.full(n, z)]; lo = np.c_[P, np.full(n, z-t)]; C = np.array([*c, z]); D = np.array([*c, z-t]); j = np.roll(np.arange(n), -1); tri = lambda a, b, d: Mesh(np.stack([a, b, d], 1), np.repeat((lambda f: f/np.maximum(np.linalg.norm(f, axis=1), 1e-12)[:, None])(np.cross(b-a, d-a))[:, None], 3, 1)); return merge([tri(up, up[j], np.broadcast_to(C, up.shape)), tri(lo[j], lo, np.broadcast_to(D, lo.shape)), quads(lo, lo[j], up[j], up)])
