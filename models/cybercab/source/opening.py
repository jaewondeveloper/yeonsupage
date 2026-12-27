"""What shows when doors and hatch are open: frames with seals, inner shells, hinges, struts, and a closed cabin and boot lining.
Hinge lines and angles are solved from press pictures of the open car (two for the doors, one for the hatch)."""
import numpy as np, shape as SH
from kit import *
from scipy.spatial import cKDTree
from shape import sstep, smax, smin, nrm
REG = {}                                                                                  # regions and skins handed over by body.build
DOOR_O, DOOR_U, DOOR_DEG = np.array([.4248, .7668, .8484]), np.array([.5823, -.4144, .6994]), 74.5
HATCH_O, HATCH_DEG = np.array([2.165, 0, 1.274]), 58
STRUT_A, STRUT_B = np.array([2.415, .550, 1.124]), np.array([2.885, .548, 1.021])          # gas strut: ball on the car, ball on the hatch (closed)
def weld(m, nd=6):
    _, i, w = np.unique(np.round(m.v, nd), axis=0, return_index=True, return_inverse=True); f = w.ravel()[m.f]; f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])]; return Mesh(m.v[i], m.n[i], f)
def renorm(m):
    a, b, c = (m.v[m.f[:, i]] for i in range(3)); k = np.cross(b-a, c-a); n = np.zeros_like(m.v); [np.add.at(n, m.f[:, i], k) for i in range(3)]; m.n = n/np.maximum(np.linalg.norm(n, axis=1), 1e-12)[:, None]; return m
def loop(m):
    """longest edge loop of a skin: points, normals, closed?"""
    m = weld(m); nx = dict(m.boundary().tolist()); best = []; seen = set(); heads = [a for a in nx if a not in set(nx.values())]
    for s in heads+list(nx):
        if s in seen: continue
        q = [s]; seen.add(s)
        while nx.get(q[-1]) is not None and nx[q[-1]] not in seen: q.append(nx[q[-1]]); seen.add(q[-1])
        if len(q) > len(best): best, end = q, nx.get(q[-1]) == q[0]
    return m.v[best], m.n[best], end
class Rim:
    """evenly spaced edge loop with an in-surface direction A (into the opening) and a depth direction D (into the car)"""
    def __init__(s, m, depth, ds=.006, sm=1.):
        p, n, s.closed = loop(m); q = np.vstack([p, p[:1]]) if s.closed else p; d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]; k = np.r_[True, np.diff(d) > 1e-9]; t = np.linspace(0, d[-1], int(d[-1]/ds), endpoint=not s.closed)
        w = 'wrap' if s.closed else 'nearest'; f = lambda a, g: gaussian_filter1d(np.stack([np.interp(t, d[k], a[k, i]) for i in range(3)], 1), g, axis=0, mode=w); s.p = f(q, sm); n = f(np.vstack([n, n[:1]]) if s.closed else n, 3); n /= np.linalg.norm(n, axis=1)[:, None]
        g = (np.roll(s.p, -1, 0)-np.roll(s.p, 1, 0)) if s.closed else np.gradient(s.p, axis=0); a = np.cross(n, g); a /= np.linalg.norm(a, axis=1)[:, None]; T = cKDTree(m.v[m.f].mean(1)); a *= np.sign(np.median(T.query(s.p-a*.02)[0]-T.query(s.p+a*.02)[0])); s.a, s.n = a, n; s.d = depth(s.p, n)
        if not s.closed: s.p[[0, -1], 1] = s.a[[0, -1], 1] = s.d[[0, -1], 1] = 0; s.a /= np.linalg.norm(s.a, axis=1)[:, None]                 # half a loop: both ends lie on the centreline
        s.d /= np.linalg.norm(s.d, axis=1)[:, None]
    def at(s, i, d): return s.p+s.a*np.broadcast_to(i, len(s.p))[:, None]+s.d*np.broadcast_to(d, len(s.p))[:, None]
    def band(s, prof, face, keep=None):
        """sweep an (inset, depth) profile round the loop; face = +1 looks into the opening, -1 away from it"""
        v = np.stack([s.at(i, d) for i, d in prof]); k = np.ones(len(s.p), bool) if keep is None else keep
        if keep is not None: j = np.nonzero(k)[0]; j = np.roll(j, -(np.argmax(np.diff(np.r_[j, j[0]+len(k)]))+1)) if s.closed else j; m = grid(v[:, j]); A, D = np.tile(s.a[j], (len(prof), 1)), np.tile(s.d[j], (len(prof), 1))
        else: m = grid(v, False, s.closed); A, D = np.tile(s.a, (len(prof), 1)), np.tile(s.d, (len(prof), 1))
        if (m.n*(A*face-D*.35)).sum() < 0: m = m.flip()
        from mech import crease; m = crease(m, 38); c = np.abs(m.v[:, 1]) < 1e-7
        if not s.closed: m.n[c, 1] = 0; m.n /= np.maximum(np.linalg.norm(m.n, axis=1), 1e-9)[:, None]
        return m
    def bead(s, i, d, r, sq=(1, 1), keep=None):
        q = gaussian_filter1d(s.at(i, d), 2.5, axis=0, mode='wrap' if s.closed else 'nearest'); q = q if keep is None else q[keep]; k = np.r_[True, np.linalg.norm(np.diff(q, axis=0), axis=1) > 1e-3]; q = q[k]; return tube(q, r, 8, s.closed and keep is None, squash=sq)
def inner(skin, rim, s0, move):
    """inner shell of a panel: the skin pushed inwards by move(v, distance to the edge), edge s0 inside the rim"""
    m = weld(skin); T = cKDTree(np.vstack([rim.p, (rim.p+np.roll(rim.p, 1, 0))/2]) if rim.closed else rim.p); m = m.split(s0-T.query(m.v)[0])[0]; s = T.query(m.v)[0]; return renorm(Mesh(m.v+move(m.v, s), m.n, m.f[:, ::-1])), s
def sdpoly_(P): return lambda v: sdpoly(v[:, 0], v[:, 2], P)
def subdiv(m):
    """split every triangle in four"""
    m = weld(m); e = np.sort(np.concatenate([m.f[:, [0, 1]], m.f[:, [1, 2]], m.f[:, [2, 0]]]), 1); u, i = np.unique(e, axis=0, return_inverse=True); i = i.ravel()+len(m.v); k = len(m.f); a, b, c = i[:k], i[k:2*k], i[2*k:]; x, y, z = m.f.T
    n = m.n[u].sum(1); n /= np.maximum(np.linalg.norm(n, axis=1), 1e-9)[:, None]; return Mesh(np.vstack([m.v, m.v[u].mean(1)]), np.vstack([m.n, n]), np.vstack([np.stack(t, 1) for t in ((x, a, c), (a, y, b), (c, b, z), (a, b, c))]))
def cyl(a, b, r, k=20, e=.0015): t = (b-a)/np.linalg.norm(b-a); return tube(np.stack([a, a+t*e, b-t*e, b]), np.array([r-e, r, r, r-e]), k)
def iso(fn, box, res):
    from skimage.measure import marching_cubes
    ax = [np.arange(a, b+res, res) for a, b in box]; V = fn(*np.meshgrid(*ax, indexing='ij')); v, f, _, _ = marching_cubes(V, 0., spacing=(res,)*3); v += [a[0] for a in ax]; h = 5e-4
    for _ in range(3): g = np.stack([fn(*(v+d).T)-fn(*(v-d).T) for d in np.eye(3)*h], 1)/(2*h); v = v-np.clip(g*(fn(*v.T)/np.maximum((g**2).sum(1), .2))[:, None], -res/2, res/2)
    m = renorm(Mesh(v, v*0, f)); return m if (m.n*g).sum() > 0 else renorm(Mesh(v, v*0, f[:, ::-1]))
beltz = lambda x: np.interp(x, [.527, 1.931], [.895, 1.022])
def house(x, y, z, yr=.508):
    """negative inside a wheel house: structure must stay outside it, as the liner covers it on a real car"""
    import body; a = np.minimum(np.where(x < 1.2, np.hypot(x+.02, z-.36)-body.arch_r(np.arctan2(z-.36, x+.02)), 9), np.hypot(x-body.ARCH[1][0], z-body.ARCH[1][1])-body.ARCH[1][2]); return np.maximum(a-.012, np.where(x < 1.2, .508, yr)-np.abs(y))
DOORWAY = [(1.843, 1.177), (1.700, 1.255), (1.414, 1.268), (1.190, 1.240), (1.017, 1.190), (.880, 1.105), (.796, 1.001), (.742, .870), (.706, .726), (.691, .592), (.704, .465), (.765, .392), (.880, .372), (1.150, .376), (1.400, .388), (1.540, .404), (1.620, .475), (1.673, .603), (1.728, .780), (1.788, .990), (1.838, 1.110)]
FOLD = .868                                                                              # the lid folds over at this height: top above it, tail below
def fold(v, d):
    """depth direction round the folded lid: down under the top, forward behind the tail, both in the fold"""
    t = sstep(v[:, 2]-FOLD, -.012, .012); up, dn = 1-sstep(v[:, 2]-FOLD, .0, .075)*sstep(np.abs(3.50-v[:, 0]), .0, .16), 1-sstep(FOLD-v[:, 2], .0, .12); return np.stack([-d*np.maximum(up*t, 1-t), 0*d, -d*np.maximum(dn*(1-t), t)], 1)
def build(add, raw, res):
    from mech import B, crease
    import body
    lin = lambda f: (lambda p: f(*p.T)); ap, ht = REG['aperture'], REG['hatch']; M0 = REG['skin']
    # ================ door frame: rebate, seal land, wrap into the cabin
    side = lambda p, n: (lambda w: -n*w+np.array([0, -1., 0])*(1-w))(sstep(p[:, 2]-beltz(p[:, 0]), -.02, .05)[:, None])
    J = Rim(M0.split(ap(*M0.v.T))[0], side); g = gaussian_filter1d(sstep(J.p[:, 2]-beltz(J.p[:, 0]), .015, .060), 3, mode='wrap'); ar = gaussian_filter1d(((J.p[:, 0] < .47) & (J.p[:, 2] < .655)).astype(float), 3, mode='wrap')          # g: glass part, ar: wheel-arch part
    hole = lambda m, lo, hi: m.split(np.maximum(np.array(lo)-m.v, m.v-np.array(hi)).max(1))[1]; dp = .090-.062*g; ld = .044-.022*g; N_ = len(J.p); wr_ = 'wrap'
    # the hole you climb through is much smaller than the door: a rounded outline measured in the side picture, with its own seal
    c0 = np.array([1.26, .80]); q = resample(np.vstack([(lambda c_: np.vstack([c_, c_[:1]]))(chaikin(DOORWAY, 3))]), 500)[:-1]-c0; th = np.unwrap(np.arctan2(q[:, 1], q[:, 0])); o_ = np.argsort(th); rt_, rr_ = th[o_], np.hypot(*q.T)[o_]; rad = lambda t: np.interp(t, rt_, rr_, period=2*np.pi); tj = np.arctan2(J.p[:, 2]-c0[1], J.p[:, 0]-c0[0]); deep = lambda z: np.interp(z, [.30, .85, 1.00, 1.10, 1.20, 1.30], [.712, .704, .676, .646, .606, .566])
    def way_in(o, dy): r = gaussian_filter1d(rad(tj), 2, mode=wr_)+o; x, z = c0[0]+r*np.cos(tj), c0[1]+r*np.sin(tj); return np.stack([x, deep(z)-.55*SH.tuck(x, z)+dy, z], 1)
    P2, Q0 = J.at(.012, dp+.003), way_in(.026, .003); rows = [J.at(0, .009+.066*ar), J.at(0, dp), P2, P2+(Q0-P2)*.35-[0, .004, 0], P2+(Q0-P2)*.70-[0, .003, 0], Q0, way_in(.020, .010), way_in(.008, .010), way_in(.001, .003), way_in(0, -.030), way_in(.020, -.040), way_in(.060, -.042)]
    m = grid(np.stack(rows), False, True); m = m if (m.n[:, 1]).sum() > 0 else m.flip(); f_ = SH.field(*m.v.T); k = (f_ > -.0165) & (m.v[:, 2] > 1.20) & (m.v[:, 0] > 1.40)
    m.v[k] -= nrm(m.v[k])*(f_[k]+.0165)[:, None]          # under the roof rail the frame stays below the painted return of the window opening
    add('Body/door_frame', hole(crease(m, 38), [.40, 0, .785], [.545, .9, .880]), 'black_plastic', True)
    q = gaussian_filter1d(way_in(.013, .0125), 2, axis=0, mode=wr_); add('Body/doorway_seal', tube(q, .0085, 8, True), 'rubber', True); add('Body/door_seal', J.bead(.022, dp-.0045, .0070, (1, .8)), 'rubber', True)
    bt = (np.abs(J.a[:, 2]) > .9) & (J.p[:, 2] < .40) & (J.p[:, 0] > .56) & (J.p[:, 0] < 1.63); pr = [(.0035, .017)]+[(.0035+.0022*(i % 2), .020+.0055*i) for i in range(11)]+[(.0035, .080), (-.001, .081)]; add('Body/tread_plate', J.band(pr, 1, bt), 'trim_black', True)
    st = J.p[np.argmin(np.abs(J.p[:, 2]-.62)+9*(J.p[:, 0] < 1.2))]; add('Body/door_striker', merge([B(st+[-.004, -.048, 0], [.003, .022, .034], .002, 3), tube(CV_smooth([st+[-.005, -.060, .020], st+[-.030, -.060, .020], st+[-.034, -.060, 0], st+[-.030, -.060, -.020], st+[-.005, -.060, -.020]], 24), .0045, 10)]), 'steel', True)
    # ================ door shell and trim
    S = body.tidy(REG['door']); K = Rim(S, lambda p, n: np.tile([0, -1., 0], (len(p), 1)), sm=.6); D0 = .062; roomy = lambda v: .0065+1.25*np.maximum(beltz(v[:, 0])-v[:, 2], 0)+.2*(1-sstep(v[:, 0], 1.70, 1.80)); early = lambda v: .012+1.2*np.maximum(v[:, 0]-np.interp(v[:, 2], [.62, .65, .68, .71, .74, .77, .80, .83, .86, .89], [.322, .322, .349, .371, .394, .417, .448, .469, .496, .525])-.022, 0)+.2*(1-sstep(v[:, 2], .73, .76))          # front edge: shallow where it swings past the wing          # the rear top corner lies under the quarter glass: chamfered, so it swings out from below
    lim = lambda d: np.minimum(np.minimum(d, roomy(K.p)), early(K.p))
    ft = .0045*gaussian_filter1d(((K.p[:, 2] > .75) & (K.p[:, 0] < .56)).astype(float), 3, mode='wrap'); add('Door/shell', K.band([(.0022+ft, .0040), (.0026+ft, lim(.030)), (.0070, lim(.034)), (.0080, lim(.050)), (.0125, lim(D0-.003)), (.0160, lim(D0))], -1), 'black_plastic', True)
    hollow = np.array([(2.300, .905), (1.720, .858), (1.400, .836), (1.150, .800), (.985, .755), (.885, .700), (.822, .640), (.805, .585), (.840, .540), (.940, .502), (1.100, .468), (1.400, .420), (1.720, .378), (2.300, .320)]); wedge = np.array([(1.650, .640), (1.300, .636), (1.085, .622), (1.005, .600), (.950, .550), (.955, .512), (1.020, .482), (1.300, .448), (1.585, .418)])          # pocket and armrest outlines, side view
    pk, wd = sdpoly_(chaikin(hollow, 3)), sdpoly_(chaikin(chaikin(wedge, 1, .14), 2))
    de = lambda v, s: D0+.018*sstep(s, .022, .075)+.012*sstep(v[:, 2]-beltz(v[:, 0]), -.085, -.045)*sstep(s, .010, .030)-.026*sstep(-pk(v), 0, .015)*sstep(s, .02, .05)+.007*sstep(pk(v), 0, .02)*sstep(.62-v[:, 2], 0, .10)*sstep(s, .03, .07); dd = lambda v, s: np.minimum(np.minimum(de(v, s), roomy(v)), early(v))
    c, s = inner(subdiv(S), K, .0150, lambda v, s: np.stack([0*s, -dd(v, s), 0*s], 1)); add('Door/card', c, 'interior_dark', True); T = cKDTree(c.v[:, [0, 2]]); ys = lambda x, z: c.v[T.query([x, z])[1], 1]
    # armrest: outline swept outwards with a rounded shoulder, flat face
    w0 = chaikin(chaikin(wedge, 1, .14), 3); w0 = resample(np.vstack([w0, w0[:1]]), 161)[:-1]; g_ = np.roll(w0, -1, 0)-np.roll(w0, 1, 0); nn = np.stack([g_[:, 1], -g_[:, 0]], 1); nn /= np.linalg.norm(nn, axis=1)[:, None]; nn *= np.sign((nn*(w0.mean(0)-w0)).sum()); mid = np.stack([np.clip(w0[:, 0], 1.02, 1.55), np.interp(np.clip(w0[:, 0], 1.02, 1.55), [1.02, 1.55], [.545, .530])], 1)
    base = gaussian_filter1d(np.array([ys(x, z) for x, z in w0]), 4, mode='wrap'); r = .013; face = lambda q: np.interp(q[:, 0], [.95, 1.65], [base.mean()-.064, base.mean()-.066])-.008*sstep(q[:, 1], .47, .61); R0 = []
    for t in np.linspace(0, np.pi/2, 8): q = w0+nn*r*(1-np.cos(t)); R0.append(np.stack([q[:, 0], face(q)+r*(1-np.sin(t)), q[:, 1]], 1))
    q0 = w0+nn*r
    for k in (.35, .7, 1.): q = q0+(mid-q0)*k; R0.append(np.stack([q[:, 0], face(q), q[:, 1]], 1))
    R0 = [np.stack([w0[:, 0], base+.010, w0[:, 1]], 1)]+R0; a_ = grid(np.stack(R0), False, True); a_ = a_ if a_.n[:, 1].mean() < 0 else a_.flip(); add('Door/armrest', a_, 'dash_top', True)
    q = w0+nn*.0065; add('Door/armrest_stitch', tube(np.stack([q[:, 0], face(q)+.0022, q[:, 1]], 1), .0011, 5, True), 'stitch', True)
    x_ = np.linspace(.60, 1.824, 62); z_ = beltz(x_); yo = np.interp(x_, *(lambda b_: (b_[:, 0], b_[:, 1]))(K.p[(np.abs(K.p[:, 2]-beltz(K.p[:, 0])) < .012)][np.argsort(K.p[(np.abs(K.p[:, 2]-beltz(K.p[:, 0])) < .012)][:, 0])])); add('Door/belt_seal', tube(np.stack([x_, yo-.0125, z_+.0015], 1), .0075, 8, squash=(1.1, .9)), 'rubber', True)
    y = ys(1.03, .600)-.052; add('Door/open_button', place(rbox([0, 0, 0], [.018, .010, .003], .003, 3), [1.045, y, .6035], [-.10, -.45, .90], up=(1, 0, 0)), 'black_plastic', True); tr = np.array([[-.004, -.0035, 0], [.004, -.0035, 0], [0, .0040, 0]]); add('Door/open_mark', place(merge([tube(tr[[i, (i+1) % 3]], .0005, 5) for i in range(3)]), [1.045, y-.0014, .6064], [-.10, -.45, .90], up=(1, 0, 0)), 'lamp_white', True)
    k = np.linalg.norm(K.p-st, axis=1).argmin(); add('Door/latch', merge([place(rbox([0, 0, 0], [.012, .036, .0025], .0012, 3), K.at(.0075, .046)[k], -K.a[k]), place(rbox([0, 0, 0], [.0055, .016, .0032], .001, 2), K.at(.0075, .046)[k], -K.a[k])]), 'steel', True)
    # ================ hinge: pin on the solved axis, knuckles on the car, arm on the door
    u = DOOR_U/np.linalg.norm(DOOR_U); P_ = lambda t: DOOR_O+u*t
    add('Body/hinge_base', merge([cyl(P_(-.044), P_(-.026), .0068), cyl(P_(.006), P_(.024), .0068), tube(np.array([P_(-.035), P_(-.035)+[-.020, -.040, .0], P_(-.035)+[-.022, -.070, .0]]), .0060, 10), tube(np.array([P_(.015), P_(.015)+[-.030, -.030, -.012], P_(.015)+[-.044, -.052, -.020]]), .0060, 10)]), 'steel', True)
    add('Door/hinge_arm', merge([cyl(P_(-.024), P_(.004), .0068), tube(CV_smooth([P_(-.010), P_(-.010)+[.004, -.013, -.006], [.437, .700, .836], [.455, .676, .829], [.600, .768, .790], [.660, .770, .775]], 40), .0066, 12, squash=(.85, 1.3))]), 'black_plastic', True); add('Door/hinge_pin', cyl(P_(-.048), P_(.028), .0036), 'steel', True)          # swan neck: reaches round the edge of the wing when the door is up
    # ================ hatch: gutter and seal on the car, shell and trim on the lid
    H = body.tidy(REG['hatch_skin'])
    G = Rim(M0.split(ht(*M0.v.T)+.0015)[0], lambda p, n: gaussian_filter1d(fold(p, np.ones(len(p))), 8, axis=0, mode='nearest'), sm=1.)
    unf = lambda v: np.minimum(v[:, 0], 3.34)+np.maximum(.830-v[:, 2], 0); u_mid = lambda v: unf(v)-3.022
    def tubf(x, y, z):
        q = np.abs(y); lid = smax(z-SH.top(x, y)+.060, x-SH.tail_x(y, z)+.052, .14); w = .388+.060*sstep(z, .50, .86)-.034*(1-sstep(x, 2.12, 2.70)); f = smax(q-w, 2.120-x, .05); f = smax(f, .4885-z, .04); return smax(f, lid, 1e-6)
    def mouth(v):
        """rounded outline of the boot opening on the unfolded lid surface"""
        u, q = unf(v), np.abs(v[:, 1]); uc, hu, hw, r = 3.022, .650, .430, np.where(u_mid(v) < 0, .190, .165); a, b = np.abs(u-uc)-hu+r, q-hw+r; return np.hypot(np.maximum(a, 0), np.maximum(b, 0))+np.minimum(np.maximum(a, b), 0)-r
    m = iso(tubf, ((2.06, 3.56), (-.004, .56), (.43, 1.30)), max(res*1.1, .010)); m = m.split(-m.v[:, 1])[0]; m = Mesh(m.v, -m.n, m.f[:, ::-1]); lid = smax(m.v[:, 2]-SH.top(m.v[:, 0], m.v[:, 1])+.060, m.v[:, 0]-SH.tail_x(m.v[:, 1], m.v[:, 2])+.052, .14); m = m.split(np.maximum(mouth(m.v)-.013, -.007-lid))[1]; e_ = np.abs(m.v[:, 1]) < .002; m.v[e_, 1] = 0; add('Interior/boot_tub', m, 'boot'); import cabin; cabin.boot(add, raw)
    tp, tn, _ = loop(m); tp = tp if tp[0, 0] < tp[-1, 0] else tp[::-1]; tp = gaussian_filter1d(tp, 1.5, axis=0, mode='nearest'); un = lambda p, zc: np.arctan2(np.abs(p[:, 1])/.55, (np.minimum(p[:, 0], 3.36)+np.maximum(zc-p[:, 2], 0)-3.0)/.80); at_, ag = un(tp, .80), un(G.p, .86); o_ = np.argsort(at_); E = np.stack([np.interp(ag, at_[o_], tp[o_, i]) for i in range(3)], 1); E = gaussian_filter1d(E, 9, axis=0, mode='nearest'); tg = np.gradient(E, axis=0); iw = np.cross(tg, G.d); iw /= np.maximum(np.linalg.norm(iw, axis=1), 1e-9)[:, None]; iw *= np.sign((iw*(np.array([2.95, 0, .85])-E)).sum(1))[:, None]; E = E+gaussian_filter1d(iw, 6, axis=0, mode='nearest')*.017; E[[0, -1], 1] = 0
    B0 = G.at(.010, .076); go = lambda s, h: B0+(E-B0)*s+G.d*h; rows = np.stack([G.at(-.0055, .009), G.at(-.0050, .060), B0, go(.22, .026), go(.45, .034), go(.66, .024), go(.80, .004), go(.88, -.006), go(.97, -.006), go(1., .002), go(1.02, .030)]); rows[:, [0, -1], 1] = 0
    m = grid(rows); m = m if (m.n*np.tile(G.d, (len(rows), 1))).sum() < 0 else m.flip(); m = crease(m, 34); c_ = np.abs(m.v[:, 1]) < 1e-7; m.n[c_, 1] = 0; m.n /= np.maximum(np.linalg.norm(m.n, axis=1), 1e-9)[:, None]; P_frame = hole(m, [2.0, .226, 1.10], [2.345, .274, 1.40]); add('Body/boot_frame', P_frame, 'black_plastic'); q = gaussian_filter1d(go(.925, -.011), 5, axis=0, mode='nearest'); q[[0, -1], 1] = 0; add('Body/hatch_seal', tube(q, .0080, 8), 'rubber')
    V = Rim(H, lambda p, n: fold(p, np.ones(len(p))), sm=.6); tl = gaussian_filter1d((V.p[:, 2] < FOLD).astype(float), 2, mode='nearest'); add('Hatch/shell', V.band([(.0022+.004*tl, .0095-.004*tl), (.0030+.0045*tl, .022), (.0085, .0235), (.0110, .0275)], -1), 'black_plastic')
    rec = lambda v: sum(sstep(np.minimum(np.minimum(v[:, 0]-a, b-v[:, 0]), np.minimum(np.abs(v[:, 1])-.205, .440-np.abs(v[:, 1]))), 0, .014) for a, b in ((2.500, 2.615), (2.665, 2.925), (2.975, 3.225))); hd = lambda v, s: .0275+.018*sstep(s, .040, .085)-.015*rec(v)*sstep(s, .08, .11)+.005*sstep(np.minimum(np.minimum(.178-np.abs(v[:, 1]), v[:, 0]-2.42), 3.30-v[:, 0]), 0, .007)          # raised middle panel, three pockets each side
    m, s = inner(subdiv(H), V, .0105, lambda v, s: fold(v, hd(v, s))); add('Hatch/inner_trim', m, 'interior_dark')
    # goosenecks: pivot under the roof, arm bowed below the gutter, bolted to the lid
    for yy in (.25,):
        o = HATCH_O+[0, yy, 0]; tz = lambda x: float(SH.top(x, yy)); a = CV_smooth([o, o+[.006, 0, -.064], o+[.050, 0, -.104], o+[.098, 0, -.100], o+[.132, 0, -.066], [2.365, yy, tz(2.365)-.047], [2.44, yy, tz(2.44)-.045], [2.52, yy, tz(2.52)-.047]], 48)          # runs round the rear edge of the roof when the lid is up
        add('Hatch/hinge_arm', merge([tube(a, .010, 10, squash=(1.8, .8)), cyl(o-[0, .020, 0], o+[0, .020, 0], .012), B([2.48, yy, float(SH.top(2.48, yy))-.049], [.050, .024, .003], .002, 2, 20)]), 'black_plastic', True); add('Body/hatch_hinge', merge([cyl(o+[0, k, 0], o+[0, k+.012, 0], .013) for k in (-.036, .024)]+[B(o+[-.032, 0, -.012], [.030, .036, .009], .004, 3)]), 'steel', True)
    zb = .494; raw('Body/hatch_striker', tube(CV_smooth([[3.350, -.018, zb], [3.350, -.018, zb+.030], [3.350, 0, zb+.036], [3.350, .018, zb+.030], [3.350, .018, zb]], 24), .0045, 10), 'steel'); raw('Body/striker_plate', B([3.350, 0, zb+.003], [.018, .040, .004], .003, 3), 'black_plastic')
    k = np.argmin(np.abs(m.v[:, 2]-.628)+np.abs(m.v[:, 1])); raw('Hatch/latch', B(m.v[k]+[-.004, 0, 0], [.012, .045, .028], .004, 3), 'steel')
    # gas strut joints. On the lid: a round foot flat on the trim and a ball stud straight out of it, into the socket on the rod
    def rest(v, nn, p):          # the spot of a surface nearest to p, and its direction averaged over a thumb's width
        d = np.linalg.norm(v-p, axis=1); k = d.argmin(); n = nn[np.linalg.norm(v-v[k], axis=1) < .016].mean(0); n /= np.linalg.norm(n); n = n*np.sign((p-v[k])@n); return p-n*((p-v[k])@n), n
    q, n = rest(m.v, m.n, STRUT_B); L_ = np.linalg.norm(STRUT_B-q)
    add('Hatch/strut_ball', spun([(-.0040, 0), (-.0040, .0190), (.0020, .0190), (.0034, .0176), (.0040, .0150), (.0046, .0090), (.0060, .0068), (.0080, .0062), (L_-.0060, .0062), (L_-.0040, .0074), (L_, .0084), (L_+.0050, .0068), (L_+.0082, .0025), (L_+.0084, 0)], q, n), 'black_plastic', True)
    # on the car: the same round foot on the frame, shaped into a cup that holds the socket of the cylinder
    v_ = P_frame.v[:, 1] > .40; q, n = rest(P_frame.v[v_], P_frame.n[v_], STRUT_A); add('Body/strut_ball', spun([(-.0080, 0), (-.0080, .0195), (.0050, .0195), (.0064, .0182), (.0074, .0160), (.0088, .0146), (.0104, .0138), (.0112, .0128), (.0104, .0110), (.0060, 0)], q, n), 'black_plastic', True)
    # ================ lining: one closed cavity, then opened where glass, doors and lid are
    def cav(x, y, z):
        f = SH.field(x, y, z)+.092-.050*sstep(z, 1.02, 1.20); f = smax(f, np.abs(y)-.648-.14*sstep(z, .30, .43), .02); f = smax(f, x-(1.850+.200*(z-.50)), .090); f = smax(f, .505-.215*sstep(z, .66, .80)-x, .075); f = smax(f, .246-z, .030); return smax(f, -house(x, y, z)+.020, .035)
    m = iso(cav, ((.20, 2.12), (-.004, .90), (.20, 1.40)), max(res*1.3, .012)); m = m.split(-m.v[:, 1])[0]; m = Mesh(m.v, -m.n, m.f[:, ::-1])
    way = lambda v: np.hypot(v[:, 0]-c0[0], v[:, 2]-c0[1])-rad(np.arctan2(v[:, 2]-c0[1], v[:, 0]-c0[0])); m = m.split(np.maximum.reduce([way(m.v)-.030, .45-np.abs(m.v[:, 1])]))[1]          # opened where doors and windscreen are
    d = SH.field(*m.v.T); m = m.split(np.maximum.reduce([REG['screen'](*(m.v-nrm(m.v)*d[:, None]).T)+.004, -.20-d, .50-m.v[:, 2]]))[1]; head, cab = m.split(beltz(m.v[:, 0])+.012-m.v[:, 2]); flo, cab = cab.split(np.minimum(cab.v[:, 2]-.270, np.maximum.reduce([cab.v[:, 0]-.80, cab.v[:, 2]-.770, np.abs(cab.v[:, 1])-.628])))          # the carpet runs on up the toe board
    cab = cab.split(np.minimum(.80-cab.v[:, 0], cab.v[:, 2]-.860))[0]
    # light trim: a band round the doorway and the windscreen pillar growing out of it
    def rim_(t, o, dy): r = rad(t)+o; x, z = c0[0]+r*np.cos(t), c0[1]+r*np.sin(t); return np.stack([x, deep(z)-.55*SH.tuck(x, z)+dy, z], 1)
    edge = ((.045, -.054), (.024, -.052), (.008, -.046), (-.0015, -.034), (-.0045, -.018), (-.0035, -.004)); tb = np.linspace(-.02, np.pi-1.44, 150); tb = tb[rim_(tb, 0, 0)[:, 2] > np.where(tb < 1.4, 1.135, .865)]
    wide = .040*sstep(tb, 1.20, 1.66)          # broader where it takes over the pillar trim
    def under_(p): p[:, 2] = np.minimum(p[:, 2], SH.top(p[:, 0], np.minimum(p[:, 1], .60))-.030); return p          # and ends at the ceiling
    bd = grid(np.stack([under_(rim_(tb, o, d)) for o, d in ((.084+wide, -.020), (.080+wide, -.044), (.066+.6*wide, -.052))]+[rim_(tb, o, d) for o, d in edge])); bd = bd if bd.n[:, 1].mean() < 0 else bd.flip(); add('Interior/door_surround', bd, 'pillar', True)
    x_ = np.linspace(.405, 1.120, 110); w_ = np.stack([x_, REG['ye'](x_)-.012, x_*0], 1); w_[:, 2] = SH.top(w_[:, 0], w_[:, 1])-.0080; t_ = np.pi-np.interp(x_, [.405, .52, .66, .80, .95, 1.120], [.085, .22, .42, .68, 1.02, 1.44]); l_ = rim_(t_, .062, -.0525); k_ = sstep(x_, 1.055, 1.118)[:, None]; e_ = rim_(t_, .110, -.030); e_[:, 2] = np.minimum(e_[:, 2], SH.top(e_[:, 0], e_[:, 1])-.030); w_ = w_*(1-k_)+e_*k_; in_ = np.stack([.25+0*x_, -.75+0*x_, -.35+0*x_], 1); q = l_-w_
    rows = [w_+q*s_+in_*h for s_, h in ((0, .0), (0, .005), (.015, .0085), (.06, .013), (.18, .020), (.38, .024), (.60, .020), (.80, .011), (1, 0))]+[rim_(t_, o, d) for o, d in edge]; pt = grid(np.stack(rows)); pt = pt if pt.n[:, 1].mean() < 0 else pt.flip(); add('Interior/pillar_trim', pt, 'pillar', True)          # one surface from the glass round to the door seal
    fo = np.stack([r[0] for r in rows]); fo = np.stack([fo+(np.c_[fo[:, :2], np.minimum(fo[:, 2], .846)]-fo)*k for k in np.linspace(0, 1, 5)]); fo = grid(fo); fo = fo if fo.n[:, 1].mean() < 0 else fo.flip(); add('Interior/pillar_foot', fo, 'pillar', True)          # and its foot goes on down beside the dashboard
    sl = w_+in_*.004; add('Interior/pillar_seal', tube(sl, .0030, 6), 'rubber', True)
    qb = body.tidy(M0.split(REG['quarter'](*M0.v.T)+.004)[0]); qb = qb.split(REG['hollow'](*qb.v.T)+1.2)[1]; add('Body/quarter_backing', qb.moved(-.008), 'liner', True); add('Body/hinge_cover', B([.470, .655, .820], [.095, .004, .050], .003, 3), 'black_plastic', True)          # nothing shows through the fixed rear glass or behind the hinge
    head = head.split(1.045-head.v[:, 0])[0]                                                 # in front of the header the pillar trim covers everything
    yc_ = np.linspace(-.725, .725, 61); xg = REG['xc'](yc_); cv = []
    for u in np.linspace(0, 1, 9): x = xg+.010+(np.maximum(.520, xg+.05)-xg-.010)*u; zt = SH.top(xg+.012, yc_)-.013; cv.append(np.stack([x, yc_, zt+(.848-zt)*sstep(u, 0, 1)-.030*np.sin(np.pi*u)], 1))
    cv = grid(np.stack(cv)); cv = cv if cv.n[:, 2].mean() > 0 else cv.flip(); raw('Interior/cowl_cover', cv, 'fabric')          # closes the gap between glass and dashboard
    # front of the ceiling: runs from the black border of the windscreen into the headliner as one skin, over the folded edge of the roof
    yh_ = np.linspace(-.574, .574, 83); a_, b_ = ceiling_ends(yh_); ht_ = grid(np.stack([(lambda x: np.stack([x, yh_, ceiling(x, yh_)], 1))(a_+(b_-a_)*u) for u in np.linspace(0, 1, 26)**1.3])); ht_ = ht_ if ht_.n[:, 2].mean() < 0 else ht_.flip(); raw('Interior/header_trim', ht_, 'headliner')
    head = head.split(np.where(np.abs(head.v[:, 1]) < .572, ceiling_ends(head.v[:, 1])[1]-.0025-head.v[:, 0], -1.))[0]
    add('Interior/headliner', head, 'headliner'); add('Interior/floor', flo, 'carpet'); add('Interior/side_trim', cab, 'interior_dark')
def ceiling_ends(y):
    """front edge of the ceiling, under the border of the windscreen, and the seam to the headliner"""
    a = REG['xh'](np.clip(np.abs(y), 0, .574))-.036; return a, a+.157
def ceiling(x, y):
    """height of the visible ceiling: everything fixed overhead grows out of it"""
    def head(x):
        a, b = np.full(np.shape(x), 1.15), np.full(np.shape(x), 1.40)
        for _ in range(26): m = (a+b)/2; f = SH.field(x, y, m) < -.0425; a = np.where(f, m, a); b = np.where(f, b, m)
        return a
    x, y = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float)); a, b = ceiling_ends(y); L = b-a; u = np.clip((x-a)/L, 0, 1); p, q = SH.top(a, y)-.0056, head(b); s = (head(b+.01)-q)/.01*L
    z = p*(1+2*u)*(1-u)**2+q*u*u*(3-2*u)+s*u*u*(u-1); return np.where(x < b, np.minimum(z, SH.top(x, y)-.0056-.0270*sstep(u, .03, .26)), head(np.maximum(x, b)))
def CV_smooth(p, n): import curves; return curves.smooth(np.array(p, float), n)
def mech_crease(m, a): from mech import crease; return crease(m, a)
def spun(p, o, u, k=36):
    """body of revolution: profile (distance along u from o, radius)"""
    u = np.asarray(u, float)/np.linalg.norm(u); e = np.cross(u, [0, 0, 1.] if abs(u[2]) < .8 else [1., 0, 0]); e /= np.linalg.norm(e); f = np.cross(u, e); t = np.linspace(0, 2*np.pi, k, endpoint=False); c = np.outer(np.cos(t), e)+np.outer(np.sin(t), f)
    m = grid(np.stack([np.asarray(o)+u*a+c*max(r, 1e-6) for a, r in p]), False, True); d = m.v-np.asarray(o); d = d-np.outer(d@u, u); m = m if (m.n*d).sum() > 0 else m.flip(); return mech_crease(m, 38)
# the strut itself, along +x from its ball: cylinder with a socket at the car's end, rod with a socket at the lid's end
CYLINDER = [(-.0118, 0), (-.0112, .0040), (-.0085, .0085), (-.0040, .0112), (.0010, .0118), (.0070, .0112), (.0120, .0088), (.0165, .0080), (.0200, .0080), (.0215, .0110), (.0230, .0125), (.3960, .0125), (.4000, .0120), (.4030, .0104), (.4050, .0100), (.4050, .0060)]
ROD = [(-.3650, 0), (-.3650, .0068), (-.0260, .0068), (-.0235, .0082), (-.0170, .0086), (-.0120, .0100), (-.0070, .0114), (-.0010, .0118), (.0040, .0112), (.0085, .0085), (.0112, .0040), (.0118, 0)]
def aim(deg):
    """strut at a given hatch angle: (ball on the lid, pitch about y) in car coordinates"""
    a = np.radians(deg); d = STRUT_B-HATCH_O; b = np.array([HATCH_O[0]+d[0]*np.cos(a)-d[2]*np.sin(a), STRUT_B[1], HATCH_O[2]+d[0]*np.sin(a)+d[2]*np.cos(a)]); v = b-STRUT_A; return b, np.arctan2(v[2], v[0])
