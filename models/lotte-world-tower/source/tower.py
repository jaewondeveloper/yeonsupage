"""All visible parts of the tower, in real metres. parts() -> {name: (Mesh, material)}; names ending in _A and _B are the two halves of the building."""
import numpy as np
from form import *
from mesh import *
W = Skin(); FL = FLOORS; ZONES = [(0, 180.5), (180.5, 309.2), (309.2, 418), (418, GLASS_TOP)]
step = lambda x, a, b: (lambda t: t*t*(3-2*t))(np.clip((np.asarray(x, float)-a)/(b-a), 0, 1))
face_k = lambda z: np.interp(z, LZ, [W.k[np.argmax(W.N[i][:, 0] > .9995)] if (W.N[i][:, 0] > .9995).any() else 12 for i in range(len(LZ))])          # bay number in the middle of a face
def both(f): a = f(); return {'A': a, 'B': a.turn()}
def rows(z0, z1): return np.unique(np.r_[z0, LZ[(LZ > z0) & (LZ < z1)], z1])
def wall(z0, z1, off=0., k0=None, k1=None, sub=3):
    """strip of the curved wall, by default from slot to slot; texture: one unit per bay and per storey"""
    Z = rows(z0, z1); m = 21*sub; base = np.r_[np.arange(21*sub, -21*sub-1, -1)/sub] if k0 is None else np.linspace(k1, k0, int(abs(k1-k0)*sub)+1); t = W.tip(Z)[:, None]; kk = np.clip(np.broadcast_to(base, (len(Z), len(base))), -t, t); p, n = W.at(kk, Z[:, None], off); f = np.interp(Z, FL, np.arange(len(FL)))[:, None]; return grid(p, n, np.stack(np.broadcast_arrays(-kk, f), -1))
def line(zc, h, d, sub=1, k0=None, k1=None, off=0.):
    """horizontal moulding right round one half: height h, standing d proud of the glass"""
    L = []
    for z in np.atleast_1d(zc):
        t = float(W.tip(z)); k = np.unique(np.r_[np.arange(-21*sub, 21*sub+1)/sub, -t, t]) if k0 is None else np.linspace(k0, k1, int(abs(k1-k0)*sub)+1); k = k[np.abs(k) <= t+1e-9][::-1]; z0, z1 = z-h/2, z+h/2; a, n = W.at(k, z0, off); b, _ = W.at(k, z0, off+d); c, _ = W.at(k, z1, off+d); e, _ = W.at(k, z1, off); i, j = slice(None, -1), slice(1, None)
        up = np.broadcast_to([0, 0, 1.], a[i].shape); L += [quads(b[i], b[j], c[j], c[i], (n[i], n[j], n[j], n[i])), quads(c[i], c[j], e[j], e[i], (up,)*4), quads(a[i], a[j], b[j], b[i], (-up,)*4)]
    return merge(L)
FINK = [k for k in range(-20, 21)]
def depth(k, z): k = abs(k); s = step(k, 2, 5); return .10+.50*s, .24*s          # the fins fade into thin bars round the smooth corner: depth, gap behind them
def fin(k, z0, z1, d, gap, w=.16, nose=.045):
    """upright blade with a bevelled nose, standing off the glass"""
    t = W.tip(LZ); Z = rows(z0, z1); ok = W.tip(Z) >= abs(k)-1e-6
    if not ok.any(): return None
    if not ok.all():          # ends where the slot cuts it off
        i = np.argmin(ok) if ok[0] else None
        if i is None: return None
        zc = np.interp(-abs(k), -W.tip(Z)[i-1:i+1], Z[i-1:i+1]); Z = np.r_[Z[:i], zc] if zc-Z[i-1] > .05 else Z[:i]
        if len(Z) < 2: return None
    p, n = W.at(float(k), Z); t = np.stack([-n[:, 1], n[:, 0], 0*Z], 1); o = lambda a, b: p+n*a+t*b; h = w/2; q = [o(gap, -h), o(gap+d-nose, -h), o(gap+d, -h*.35), o(gap+d, h*.35), o(gap+d-nose, h), o(gap, h)]; L = []
    for a, b in zip(q, q[1:]+([q[0]] if gap > .02 else [])): L.append(quads(a[:-1], b[:-1], b[1:], a[1:]))
    for i, s in ((0, -1), (-1, 1)): c = np.array([x[i] for x in q]); m = c.mean(0); nn = np.array([0, 0, s], float); L.append(Mesh(np.stack([np.stack([m, c[j], c[(j+1) % 6]][::1 if s > 0 else -1]) for j in range(6)]), np.broadcast_to(nn, (6, 3, 3))))
    return merge(L)
def fins(z0, z1): return merge([m for k in FINK for m in [fin(k, z0, z1, *depth(k, z0))] if m])
def brackets(z0, z1):
    """short arms that hold the fins, one at every floor"""
    c, h, X = [], [], []
    for k in FINK:
        d, g = depth(k, 0)
        if g < .1: continue
        z = FL[(FL > z0+1) & (FL <= z1)]; z = z[W.tip(z) > abs(k)]; p, n = W.at(float(k), z, g/2); c.append(p); h.append(np.tile([g/2+.02, .05, .14], (len(z), 1))); X.append(np.stack([n, np.stack([-n[:, 1], n[:, 0], 0*z], 1), np.tile([0, 0, 1.], (len(z), 1))], 1))
    c, h, X = map(np.concatenate, (c, h, X)); L = []
    for i, s in ((1, 1), (1, -1), (2, 1), (2, -1)):
        j, k = (i+1) % 3, (i+2) % 3; o = c+X[:, i]*(s*h[:, i])[:, None]; u, v = X[:, j]*h[:, j][:, None]*s, X[:, k]*h[:, k][:, None]; L.append(quads(o-u-v, o+u-v, o+u+v, o-u+v))
    return merge(L)
def louvres(z0, n):
    """plant storeys: dark slatted bands in the middle of every face, eight bays wide"""
    L, D = [], []; i = int(np.argmin(np.abs(FL-z0)))
    for f in range(i, i+n):
        a, b = FL[f], FL[f+1]; h = b-a; kf = float(np.round(face_k((a+b)/2))); lo, hi = a+h*.24, a+h*.66; D += [wall(lo, hi, .12, kf-4, kf+4), wall(lo, hi, .12, -kf-4, -kf+4)]; L += [line(np.linspace(lo+.15, hi-.15, 6), .14, .16, 1, kf-4, kf+4, .12), line(np.linspace(lo+.15, hi-.15, 6), .14, .16, 1, -kf-4, -kf+4, .12)]
    return merge(D), merge(L)
def slot(z, p): return diag(p, float(T(z)), z)
DEEP = 2.3          # how far the glass in the slot lies behind the edges of the wings
EDGE = .86          # the edges stand out as far as the fins: as the tower narrows the fins end there one by one, and without this each end leaves a small dip in the outline
def slot_edge(z0, z1):
    """white metal edges of the two wings on both sides of a slot: a raised strip on the outside and the return wall into the slot. Half A carries both slots' edges on its side"""
    L = []; Z = rows(z0, z1); t = W.tip(Z); w = .95/(BAY*A(Z)/36.5)
    for s in (1, -1):
        a, n = W.at(s*(t-w), Z); b, nb = W.at(s*t, Z); a1, b1 = a+n*EDGE, b+nb*EDGE; q = np.stack([np.sqrt(.5)*(1 if s > 0 else -1)*np.ones(len(Z)), np.sqrt(.5)*(-1 if s > 0 else 1)*np.ones(len(Z)), 0*Z], 1); c = b-q*(DEEP+.6)
        S_ = [(a, a1), (a1, b1), (b1, c)]
        if z0 >= GLASS_TOP: S_.append((c, a))          # above the glass the edge is a closed column
        for u, v in S_: u, v = (v, u) if s > 0 else (u, v); m = quads(u[:-1], v[:-1], v[1:], u[1:]); L.append(m)
    return merge(L)
def joints(z0, z1):
    """fine dark joints between the metal panels, one per storey"""
    c, h, X = [], [], []
    for s in (1, -1):
        z = FL[(FL > z0) & (FL < z1)] if z0 < GLASS_TOP-1 else np.arange(z0+2, z1, 3.25); t = W.tip(z); w = .95/(BAY*A(z)/36.5); p, n = W.at(s*(t-w/2), z, EDGE-.005); c.append(p); h.append(np.tile([.012, .45, .025], (len(z), 1))); X.append(np.stack([n, np.stack([-n[:, 1], n[:, 0], 0*z], 1), np.tile([0, 0, 1.], (len(z), 1))], 1))
    return box(np.concatenate(c), np.concatenate(h), np.concatenate(X))
TERR = [(54.5, 59.0), (63.5, 68.0), (72.5, 77.0), (81.5, 86.0)]          # open terraces in the slot
def slot_wall(z0, z1, back=0., e=.05):
    """glass at the back of one slot (the one towards +x, -y); four terraces are left open"""
    L = []; cut = sorted([c for c in TERR if c[0] >= z0 and c[1] <= z1]); Z = [z0]+[x for c in cut for x in c]+[z1]
    for a, b in zip(Z[::2], Z[1::2]):
        r = rows(a, b); s = S(r)+e; q = T(r)-DEEP-back; n = np.tile([.5**.5, -.5**.5, 0], (len(r), 1)); u = np.linspace(-1, 1, 5); P = np.stack([diag(s*x, q, r) for x in u], 1); f = np.interp(r, FL, np.arange(len(FL))); L.append(grid(P, np.broadcast_to(n[:, None], P.shape), np.stack([np.broadcast_to(u*1.0, P.shape[:2]), np.broadcast_to(f[:, None], P.shape[:2])], -1)))
    return merge(L)
Q = np.array([.5**.5, -.5**.5, 0]); R_ = np.array([.5**.5, .5**.5, 0]); AX = np.stack([R_, Q, [0, 0, -1.]])          # across, outward, (down)
def slot_trim(z0, z1):
    z = FL[(FL > z0) & (FL <= z1)]; skip = [any(a+.1 < x < b-.1 for a, b in TERR) for x in z]; z = z[~np.array(skip)]; c = diag(0*z, T(z)-DEEP+.05, z); L = [box(c, np.stack([S(z), 0*z+.07, 0*z+.16], 1), AX)]
    r = rows(z0, z1)
    for u in (-.5, 0, .5):
        for a, b in zip(r[:-1], r[1:]): 
            if not any(a < t[1] and b > t[0] for t in TERR): L.append(beam(diag(S(a)*u, T(a)-DEEP+.05, a), diag(S(b)*u, T(b)-DEEP+.05, b), .09, .12, Q))
    return merge(L)
def terraces():
    W_, D_, P_ = [], [], []          # light fronts, dark recess, plants
    for a, b in TERR:
        s, q = float(S(a)), float(T(a)); W_ += [box(diag(0, q-DEEP+.12, a+.25), [s, .14, .95], AX), box(diag(0, q-DEEP-2.2, a-.12), [s+.1, 2.3, .16], AX), box(diag(0, q-DEEP-2.2, b-.12), [s+.1, 2.3, .16], AX)]; c = lambda y, z: diag(np.array([-s-.1, s+.1]), q-DEEP-y, z); i, o = 4.4, .1
        D_.append(quads(*[x[None] for x in (c(i, a)[0], c(i, a)[1], c(i, b)[1], c(i, b)[0])])); l = [diag(x*(s+.1), q-DEEP-y, z) for x in (-1, 1) for y, z in ((o, a), (i, a), (i, b), (o, b))]; D_.append(quads(*[x[None] for x in (l[0], l[1], l[2], l[3])])); D_.append(quads(*[x[None] for x in (l[5], l[4], l[7], l[6])]))
        for x in np.linspace(-s*.8, s*.8, 7): P_.append(box(diag(x, q-DEEP-.45, a+1.15+.08*np.sin(9*x)), [.28, .24, .32], AX))
    return merge(W_), merge(D_), merge(P_)
def deck(z0, z1, flip=False):
    """glazed observation bay that swells out of a slot, with its glass floor"""
    zm = (z0+z1)/2; s, q = float(S(zm))-.15, float(T(zm))-DEEP; dq = (float(T(z0))-float(T(z1)))/(z1-z0); th = np.linspace(0, np.pi, 9); O = lambda z, e=0.: diag((s+e)*-np.cos(th), q+(DEEP+1.45+e)*np.sin(th)**.8-(z-zm)*dq, z); H = np.linspace(z0+.5, z1-.7, 4); g, f = [], []
    for a, b in zip(H[:-1], H[1:]): A_, B_ = O(a), O(b); g.append(quads(A_[:-1], A_[1:], B_[1:], B_[:-1]))
    for h in H:
        c = O(h, .05); f.append(beam(c[:-1], c[1:], .22, .22))
    for i in range(9): f.append(beam(O(H[0], .05)[i], O(H[-1], .05)[i], .18, .30, Q))
    top, bot = O(z1, .25)[:, :2], O(z0+.5, .25)[:, :2]; f.append(plate(top, z1, .75)); low = plate(O(z0+.25, -.1)[:, :2], z0+.5, .30); c = O(z1+1.15, .1); f += [beam(c[:-1], c[1:], .07, .07), beam(O(z1, .1), c, .06, .06), beam(O(z1+.6, .1)[:-1], O(z1+.6, .1)[1:], .05, .05)]
    under = O(z0+.2, .1); mid = diag(0., q-.2, z0-1.6); f.append(Mesh(np.stack([np.broadcast_to(mid, under[1:].shape), under[1:], under[:-1]], 1), np.repeat((lambda n: n/np.linalg.norm(n, axis=1)[:, None])(np.cross(under[1:]-mid, under[:-1]-mid))[:, None], 3, 1)))
    r = [merge(g), merge(f), low]; return [m.turn() for m in r] if flip else r
def diagrid(z0, z1, off, w, sides=8, n=4, h=9.):
    """crossing tubes: lozenges two storeys of tubes high, n across each half"""
    L = []; N = int(round((z1-z0)/h)); Z = np.linspace(z0, z1, N+1)
    for i, (a, b) in enumerate(zip(Z[:-1], Z[1:])):
        for j in range(2*n):
            for s in (1, -1):
                u0, u1 = (j, j+1) if (i+j) % 2 == 0 else (j+1, j)
                if s < 0: continue
                m = np.linspace(0, 1, 7); k = ((u0+(u1-u0)*m)/n-1)*(W.tip(a+(b-a)*m)-2.3/(BAY*A(a+(b-a)*m)/36.5)-.1); p, _ = W.at(k, a+(b-a)*m, off); L.append(beam(p[:-1], p[1:], w, sides=sides))
    return merge(L)
RINGS = np.array([516., 522.5, 529., 535.5, 542., 548.5])
def crown():
    """open steelwork above the glass: ring beams, walkways, inner frames with stairs, caps"""
    st, wk = [], []
    for z, h in [(508.0, 1.0), (510.4, .8), (512.8, .8)]+[(z, .75) for z in np.r_[RINGS, 553.6]]: st.append(line([z], h, .30, 2, off=-.55))
    def band(z, a, b, t):
        k = np.linspace(-1, 1, 41)*float(W.tip(z))*.97; p, _ = W.at(k[::-1], z, a); q, _ = W.at(k[::-1], z, b); dz = np.array([0, 0, t]); return merge([quads(p[:-1], p[1:], q[1:], q[:-1]), quads(q[:-1]-dz, q[1:]-dz, p[1:]-dz, p[:-1]-dz), quads(q[1:]-dz, q[:-1]-dz, q[:-1], q[1:])])
    for z in RINGS[1:]:
        wk.append(band(z, -.8, -2.5, .14)); k = np.linspace(-1, 1, 25)*float(W.tip(z))*.95
        for o in (-2.45,): p, _ = W.at(k, z, o); u = np.array([0, 0, 1.1]); st += [beam(p[:-1]+u, p[1:]+u, .07, .07), beam(p[:-1]+u*.55, p[1:]+u*.55, .05, .05), beam(p, p+u, .06, .06)]
    for s in (1, -1):          # one braced tower with stairs beside each slot edge
        hz = np.arange(516.3, 553.5, 3.25); I = lambda z, x, y: diag(S(z)+.7+x, s*(T(z)-1.5-y), z)
        for x, y in ((0, 0), (2.1, 0), (0, 2.9), (2.1, 2.9)): a = np.array([I(z, x, y) for z in hz]); st.append(beam(a[:-1], a[1:], .20, .20))
        for i, z in enumerate(hz):
            c = np.array([I(z, *q) for q in ((0, 0), (2.1, 0), (2.1, 2.9), (0, 2.9), (0, 0))]); st.append(beam(c[:-1], c[1:], .14, .18))
            o = c[:4, :2] if s < 0 else c[:4, :2][::-1]; o = o if np.cross(np.r_[o[1]-o[0], 0], np.r_[o[2]-o[1], 0])[2] > 0 else o[::-1]; wk.append(plate(o[::1], z+.06, .10)) if i % 2 == 0 else None; u = np.array([0, 0, 1.1]); st += [beam(c[3:]+u, np.roll(c[3:], -1, 0)+u, .06, .06)[0:0] if 0 else beam(c[3:4]+u, c[4:5]+u, .06, .06), beam(c[:1]+u, c[1:2]+u, .06, .06)]
            if i+1 < len(hz): e = (I(z, .35, .3), I(hz[i+1], .35, 2.6)) if i % 2 else (I(z, .35, 2.6), I(hz[i+1], .35, .3)); wk.append(beam(*e, .7, .12)); st.append(beam(I(z, 2.1, 0), I(hz[i+1], 2.1, 2.9), .12, .12))
        for z in RINGS[1:]: st.append(beam(diag(S(z)+.75, s*(T(z)-.9), z+.3), diag(S(z)+3.6, s*(T(z)-.9), z+.3), .22, .30))
        zt = 555.; wk.append(box(diag(float(S(zt))+1.55, s*(float(T(zt))-1.9), zt+.15), [1.9, 1.9, .28], AX)); st.append(box(diag(float(S(zt))+.15, s*(float(T(zt))-2.0), zt+.75), [.05, 1.9, .55], AX))
    for x, y, h in ((6.3, 1.2, 4.2), (7.0, -2.2, 3.2), (6.1, -4.1, 2.4), (7.4, 3.4, 2.8)): st += [beam(diag(x, y, 553.6), diag(x, y, 555+h), .10, sides=6), beam(diag(x, y, 555+h*.55), diag(x+.0, y+.8, 555+h*.55), .05, sides=6)]
    return merge(st), merge(wk)
def bridge():
    """the walkway between the two halves, 541 m above the ground"""
    x = np.linspace(-5.9, 5.9, 23); z = 541.3-.28*(1-(x/5.9)**2); L, D = [], []
    for s in (-1, 1): a = diag(x, .55*s, z); u = np.array([0, 0, 1.15]); L += [beam(a[:-1], a[1:], .09, .16), beam(a[:-1]+u, a[1:]+u, .05, .05), beam(a[:-1]+u*.5, a[1:]+u*.5, .03, .03), beam(a, a+u, .04, .04)]; b = diag(x, .55*s, z-1.5+1.25*(x/5.9)**2); L += [beam(b[:-1], b[1:], .05, .05), beam(a[2:-2:3], b[2:-2:3], .035, .035)]
    D.append(beam(diag(x[:-1], 0, z[:-1]+.03), diag(x[1:], 0, z[1:]+.03), 1.06, .06)); 
    for s in (-1, 1): D += [box(diag(s*7.5, 0, 541.2), [1.7, 1.5, .1], AX)]; L += [beam(diag(s*(5.9+d), y, 541.2), diag(s*(5.9+d), y, 542.35), .06, .06) for d in (.05, 3.2) for y in (-1.45, 1.45)]+[beam(diag(s*5.95, y, 542.3), diag(s*9.1, y, 542.3), .06, .06) for y in (-1.45, 1.45)]
    return merge(L), merge(D)
def outline(z, e=0.):
    """closed outline of the whole plan, anticlockwise"""
    t = float(W.tip(z)); k = np.linspace(-t, t, 61)[::-1]; p, _ = W.at(k, z, e); p = p[:, :2]; return np.vstack([p, -p])
def roof():
    z = ROOF; o = outline(GLASS_TOP, -.5); r = plate(o, GLASS_TOP+.15, .5); c = []; s, t = float(S(511)), float(T(511))
    for sg in (1, -1): p = np.linspace(-s-.3, s+.3, 14); c += [beam(diag(p, sg*(t-DEEP-1.), 507.), diag(p, sg*(t-DEEP-1.4), ROOF+.9), .46, .46, Q)]
    core = plate(np.array([diag(x, y, 0)[:2] for x, y in ((9.6, -7.2), (9.6, 7.2), (-9.6, 7.2), (-9.6, -7.2))]), ROOF-.4, 8.4); return merge(c), merge([r, core])
def canopy():
    """curved entrance canopy on the +y side: white fascia, glowing coffered ceiling, arched ribs"""
    f0 = lambda x: 36.3; xs = np.linspace(-29, 14, 44); u = (xs+7.5)/21.5; dep = 13.5*np.sqrt(np.clip(1-u*u, 0, 1))**.9+.3; yo = 36.5+dep; zt = 7.9+1.0*(dep/13.8); F_, L_, B_, R = [], [], [], []
    i, j = slice(None, -1), slice(1, None); v = lambda x, y, z: np.stack(np.broadcast_arrays(x, y, z), 1).astype(float); hi, lo = v(xs, yo, zt), v(xs, yo, zt-.95); wi, wl = v(xs, 36.2, 8.2), v(xs, 36.2, 6.6); F_ += [quads(hi[j], hi[i], wi[i], wi[j]), quads(lo[j], lo[i], hi[i], hi[j])]; li = lo+[0, 0, .02]; rim = v(xs, yo-np.minimum(.45, dep*.3), zt-.95); F_.append(quads(rim[j], rim[i], lo[i], lo[j])); L_.append(quads(wl[j], wl[i], rim[i], rim[j]))
    for x, d, z in list(zip(xs, dep, zt))[3:-3:2]: B_.append(beam([x, 36.3, 6.6], [x, 36.5+d-.4, z-.97], .12, .16))
    for g in (.2, .4, .6, .8): P = v(xs, 36.2+(dep-.2)*g, 6.6+(zt-.95-6.6)*g); P = P[3:-3]; B_.append(beam(P[:-1], P[1:], .12, .14))
    h = v(xs, yo+.02, zt-.16); R.append(beam(h[:-1], h[1:], .10, .14))
    for x in np.arange(-25, 11, 3.0):          # ribs: a wall at the facade that bends over into the ceiling
        d = float(np.interp(x, xs, dep))*.42; t = np.linspace(0, np.pi/2, 9); y = 36.4+.9+d*(1-np.cos(t)); z = np.minimum(1.4+5.25*np.sin(t)**.8, 6.75); z[0] = 0; a, b = v(x-.17, y, z), v(x-.17, 36.3, z); off = np.array([.34, 0, 0]); F_ += [quads(b[i], a[i], a[j], b[j]), quads(a[i]+off, b[i]+off, b[j]+off, a[j]+off), quads(a[i], a[i]+off, a[j]+off, a[j])]
    return [Mesh(m.v-[0, .5, 0], m.n, m.uv) for m in (merge(F_), merge(L_), merge(B_), merge(R))]
def link():
    """glass block on the -y side, where the shopping mall joins on"""
    x0, x1, y0, y1, h = -24., 24., -42.6, -35.4, 39.3; P = np.array([[x0, y1], [x0, y0], [x1, y0], [x1, y1]]); Z = np.r_[0, np.linspace(5.6, h, 7)]; L, M_ = [], []
    for a, b in zip(P[:-1], P[1:]): n = max(1, int(round(np.linalg.norm(b-a)/3))); q = np.linspace(a, b, n+1); pt = lambda q, z: np.c_[q, np.full(len(q), z)]; L += [quads(pt(q[:-1], u), pt(q[1:], u), pt(q[1:], w), pt(q[:-1], w), uv=[np.c_[np.arange(n)+d, np.full(n, k+e)] for d, e in ((0, 0), (1, 0), (1, 1), (0, 1))]) for k, (u, w) in enumerate(zip(Z[:-1], Z[1:]))]; M_ += [beam(pt(q, .0), pt(q, h), .14, .24, np.r_[b-a, 0])]+[beam(pt(a[None], z), pt(b[None], z), .16, .16) for z in Z[1:]]
    return merge(L), merge(M_), merge([plate(P, h+.35, .5), plate(P+np.array([[-.25, 0], [-.25, -.25], [.25, -.25], [.25, 0]]), .25, .25)])
def doors():
    D, F_ = [], []
    for x in (-18.5, -12.5, -6.5, -.5, 5.5): y = 36.25; D.append(box([[x-.75, y, 1.35], [x+.75, y, 1.35]], [.70, .05, 1.30])); F_.append(box([[x, y, 2.78], [x-1.55, y, 1.4], [x+1.55, y, 1.4], [x, y, 1.4]], [[1.62, .11, .12], [.08, .11, 1.4], [.08, .11, 1.4], [.05, .09, 1.4]]))
    return merge(D), merge(F_)
def ground():
    o = outline(1., 9.); e = outline(1., 1.2); return plate(o, -.30, .30), plate(e, 0., .30)
def cross_lights(z0, z1, off, w, h, n=4):
    """light lines along the crossing steel, laid on the outside of the wall"""
    L = []; N = int(round((z1-z0)/h)); Z = np.linspace(z0, z1, N+1)
    for i, (a, b) in enumerate(zip(Z[:-1], Z[1:])):
        for j in range(2*n):
            u0, u1 = (j, j+1) if (i+j) % 2 == 0 else (j+1, j); m = np.linspace(0, 1, 13); z = a+(b-a)*m; k = ((u0+(u1-u0)*m)/n-1)*(W.tip(z)-2.3/(BAY*A(z)/36.5)-.1); p, q = W.at(k, z, off); t = np.gradient(p, axis=0); s = np.cross(t, q); s /= np.linalg.norm(s, axis=1)[:, None]; o = p-s*w/2, p+s*w/2; L.append(quads(o[0][:-1], o[1][:-1], o[1][1:], o[0][1:], (q[:-1], q[:-1], q[1:], q[1:]), [np.zeros((12, 2))+[.3, .12]]*4))
    return merge(L)
def lit_windows(seed=11, groups=3):
    """panes that light up at night, in three groups for every height zone; whole runs of a floor or single rooms, as on night photographs"""
    r = np.random.default_rng(seed); O = [[] for _ in range(4*groups)]; plant = [i for z, n in PLANT for i in range(int(np.argmin(np.abs(FL-z))), int(np.argmin(np.abs(FL-z)))+n)]
    for side in range(2):
        for i in range(1, len(FL)-1):
            if i in plant: continue
            a, h = FL[i], FL[i+1]-FL[i]; zone = sum(a >= z[1]-.1 for z in ZONES[:3]); full, some = ((.34 if a < 105 else .07, .06), (.04, .05), (.10, .20), (.16, .10))[zone]; t = float(W.tip(a+h)); j = np.arange(int(-2*t)+1, int(2*t)-1); on = np.zeros(len(j), bool); p = r.random()
            if p < full: s = r.integers(0, len(j)); on[s:s+r.integers(10, 60)] = True
            elif p < full*1.35: on[:] = True
            on |= r.random(len(j)) < some; j = j[on]
            if not len(j): continue
            k0, k1 = j/2+.035, j/2+.465; z0, z1 = a+h*.28, a+h*.94; P_ = [W.at(k, z, .10) for k, z in ((k1, z0), (k0, z0), (k0, z1), (k1, z1))]; u = [np.c_[-k, np.full(len(k), i+f)] for k, f in ((k1, .28), (k0, .28), (k0, .94), (k1, .94))]; q = quads(*[x[0] for x in P_], n=tuple(x[1] for x in P_), uv=u); O[3*zone+r.integers(0, groups)].append(q.turn() if side else q)
    return [merge(x) for x in O]
def lobby():
    """the tall glass hall at the foot, lit from inside"""
    L = []
    for i in range(4): a, h = FL[i], FL[i+1]-FL[i]; t = float(W.tip(a+h)); j = np.arange(int(-2*t)+1, int(2*t)-1); k0, k1 = j/2+.03, j/2+.47; P_ = [W.at(k, z, .10) for k, z in ((k1, a+h*.06), (k0, a+h*.06), (k0, a+h*.94), (k1, a+h*.94))]; u = [np.c_[-k, np.full(len(k), i+f)] for k, f in ((k1, .3), (k0, .3), (k0, .9), (k1, .9))]; L.append(quads(*[x[0] for x in P_], n=tuple(x[1] for x in P_), uv=u))
    m = merge(L); return merge([m, m.turn()])
def beacons():
    """red aviation lights: groups of three lamps, all round the building about every 88 m, as on night photographs"""
    c, O = [], []
    for z in (55., 143, 225, 313, 405, 492, 554): t = float(W.tip(z)); c += [W.at(k+d, z, .55)[0] for k in (-t+.75, -t*.5, 0., t*.5, t-.75) for d in (-.4, 0., .4)]
    c = np.array(c); c = np.r_[c, c*[-1, -1, 1]]; L = []          # and their glow on the glass, which cannot be seen by day
    for z in (55., 143, 225, 313, 405, 492):
        i = int(np.searchsorted(FL, z, 'right'))-1; h = FL[i+1]-FL[i]; t = float(W.tip(z)); k = np.array([-t+1., -t*.5, 0., t*.5, t-1.]); P_ = [W.at(k+a, FL[i]+h*f, .14)+(np.c_[-k-a, np.full(5, i+f)],) for a, f in ((.7, .04), (-.7, .04), (-.7, .34), (.7, .34))]; L.append(quads(*[x[0] for x in P_], n=tuple(x[1] for x in P_), uv=tuple(x[2] for x in P_)))
    return [(lambda m: merge([m, m.turn()]))(merge(l)) for l in (L[:3], L[3:])], [box(c[(c[:, 2] >= a) & (c[:, 2] < b)], [.16, .16, .20]) for a, b in ((0, 180), (180, 309), (309, 418), (418, 560))]
def parts():
    O = {}
    def add(n, m, mat): m = clean(m); k = (np.cross(m.v[:, 1]-m.v[:, 0], m.v[:, 2]-m.v[:, 0])*m.n.mean(1)).sum(1) > 0; O[n] = (Mesh(m.v[k], m.n[k], m.uv[k]), mat)          # slivers folded over in the tight corner go
    def two(n, m, mat): add(n+'_A', m, mat); add(n+'_B', m.turn(), mat)
    for i, (a, b) in enumerate(ZONES, 1):
        t = 435. if i == 4 else b; two(f'Glass_{i}', wall(a, t), 'glass'); two(f'Fins_{i}', fins(a, b), 'white'); two(f'Fin_Brackets_{i}', brackets(a, b), 'white'); z = FL[(FL > a+.1) & (FL <= b+.1)]; two(f'Floor_Lines_{i}', line(z, .13, .08), 'frame'); h = np.diff(FL)[[int(np.argmin(np.abs(FL-x))) for x in z if x < FL[-1]-.1]]; two(f'Window_Bars_{i}', line(z[:len(h)]+h*.24, .055, .05), 'frame')
        k = np.arange(-20, 20)+.5; two(f'Window_Posts_{i}', merge([m for x in k for m in [fin(x, a, b, .06, 0., .07, .015)] if m]), 'frame'); two(f'Slot_Edges_{i}', slot_edge(a, b), 'panel'); two(f'Slot_Joints_{i}', joints(a, b), 'dark'); two(f'Slot_Glass_{i}', slot_wall(a, b), 'slot_glass'); two(f'Slot_Frames_{i}', slot_trim(a, b), 'frame')
    two('Glass_Top', wall(435., GLASS_TOP), 'glass_top'); two('Glass_Top_Lining', wall(435., GLASS_TOP, -3.2, sub=1), 'lining'); two('Diagrid_Lower', diagrid(435., 507., -1.1, .55), 'white'); two('Diagrid_Crown', diagrid(507., 555., -1.5, .42, sides=6, h=8.), 'white')
    for z, n in PLANT: a, b = louvres(z, n); two(f'Louvres_{int(z)}', a, 'louvre'); two(f'Louvre_Slats_{int(z)}', b, 'slat')
    a, b, c = terraces(); two('Terrace_Fronts', a, 'panel'); two('Terrace_Recess', b, 'slat'); two('Terrace_Plants', c, 'plant')
    for n, z0, z1, f in (('A', 476., 489., True), ('B', 476., 489., False)): a, b, c = deck(z0, z1, f); add(f'Sky_Deck_{n}_Glass', a, 'glass_clear'); add(f'Sky_Deck_{n}_Frame', b, 'panel'); add(f'Sky_Deck_{n}_Floor', c, 'glass_clear')
    two('Crown_Fins', merge([m for k in FINK for m in [fin(k, GLASS_TOP, TOP-.6, .46, sum(depth(k, 0))-.46, .33, .09)] if m]), 'white'); two('Crown_Edges', slot_edge(GLASS_TOP, TOP+1.2), 'panel'); two('Crown_Joints', joints(GLASS_TOP, TOP+1), 'dark'); a, b = crown(); two('Crown_Steel', a, 'white'); two('Crown_Walkways', b, 'steel'); a, b = bridge(); add('Sky_Bridge_Rails', a, 'white'); add('Sky_Bridge_Deck', b, 'steel'); a, b = roof(); add('Roof_Screen', a, 'white'); add('Roof', b, 'steel')
    two('Crown_Light', line([507.9], .55, .10, 2, off=.10), 'light')
    zl = np.linspace(ZONES[0][0], 553., 41)          # the white lines, in forty pieces from the foot up so that light can run along them; each piece holds all four lines, so both sides always move together
    for i, (z0, z1) in enumerate(zip(zl[:-1], zl[1:]), 1):
        r = rows(z0, z1); e = []
        for s in (1, -1): t = W.tip(r); w = 1/(BAY*A(r)/36.5); a, n = W.at(s*(t-.72*w), r, EDGE+.03); b, _ = W.at(s*(t-.22*w), r, EDGE+.03); a, b = (b, a) if s > 0 else (a, b); e.append(quads(a[:-1], b[:-1], b[1:], a[1:]))
        m = merge(e); add(f'Slot_Light_{i:02d}', merge([m, m.turn()]), 'panel')
    import media
    for n, m in media.frames().items(): add(n, m, 'glass')
    add('Night_Lobby', lobby(), 'glass')
    for nm, m in (('Lower', cross_lights(435., 507., .115, .45, 9.)), ('Crown', cross_lights(507., 555., .50, .30, 8.))): two(f'Diagrid_Light_{nm}', m, 'glass_top' if nm == 'Lower' else 'white')
    for i, m in enumerate(lit_windows()): add(f'Night_Windows_{i//3+1}_{i%3+1}', m, 'glass')
    glow, lamps = beacons(); [add(f'Beacons_Glow_{i}', m, 'glass') for i, m in enumerate(glow, 1)]
    for i, m in enumerate(lamps, 1): add(f'Beacons_{i}', m, 'beacon')
    a, b, c, d = canopy(); add('Canopy', a, 'panel'); add('Canopy_Ceiling_Light', b, 'warm'); add('Canopy_Grid', c, 'frame'); add('Canopy_Edge_Light', d, 'warm'); a, b, c = link(); add('Mall_Link_Glass', a, 'glass'); add('Mall_Link_Frame', b, 'frame'); add('Mall_Link_Roof', c, 'panel'); a, b = doors(); add('Doors', a, 'glass_clear'); add('Door_Frames', b, 'dark'); a, b = ground(); add('Plaza', a, 'paving'); add('Plinth', b, 'paving')
    return O
if __name__ == '__main__':
    P = parts(); n = sum(len(m.v) for m, _ in P.values()); print(len(P), 'parts', n, 'triangles')
    for k, (m, t) in sorted(P.items(), key=lambda q: -len(q[1][0].v))[:14]: print(' ', k, t, len(m.v))
    for k, (m, t) in P.items():
        f = np.cross(m.v[:, 1]-m.v[:, 0], m.v[:, 2]-m.v[:, 0]); b = ((f*m.n.mean(1)).sum(1) < 0).mean()
        if b > .001: print('  turned round', k, round(float(b), 3))
        if not np.isfinite(m.v).all() or not np.isfinite(m.n).all(): print('  bad numbers', k)
