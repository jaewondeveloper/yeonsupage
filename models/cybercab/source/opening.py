"""What shows when doors and hatch are open: frames with seals, inner shells, hinges, struts, and a closed cabin and boot lining.
Hinge lines and angles are solved from press pictures of the open car (two for the doors, one for the hatch)."""
import numpy as np, shape as SH
from kit import *
from scipy.spatial import cKDTree
from shape import sstep, smax, smin, nrm
REG = {}                                                                                  # regions and skins handed over by body.build
DOOR_O, DOOR_U, DOOR_DEG = np.array([.393, .772, .862]), np.array([.592, -.386, .708]), 74.5
HATCH_O, HATCH_DEG = np.array([2.165, 0, 1.274]), 58
STRUT_A, STRUT_B = np.array([2.415, .550, 1.116]), np.array([2.885, .548, 1.021])          # gas strut: ball on the car, ball on the hatch (closed)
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
    hole = lambda m, lo, hi: m.split(np.maximum(np.array(lo)-m.v, m.v-np.array(hi)).max(1))[1]; dp, ld = .090-.062*g, .044-.022*g; fw = gaussian_filter1d(((J.a[:, 0] > .5) & (J.p[:, 2] < .82)).astype(float), 4, mode='wrap'); add('Body/door_frame', hole(J.band([(0, .009+.066*ar), (0, dp), (ld, dp+.003), (ld+.004, dp+.010), (ld+.004, .150-.040*g), (ld-.012, .158-.040*g), (-.030-.055*fw, .160-.040*g)], 1), [.40, 0, .785], [.545, .9, .880]), 'black_plastic', True)
    add('Body/door_seal', J.bead(ld*.52, dp-.0045, .0075, (1, .8)), 'rubber', True)
    bt = (np.abs(J.a[:, 2]) > .9) & (J.p[:, 2] < .40) & (J.p[:, 0] > .56) & (J.p[:, 0] < 1.63); pr = [(.0035, .017)]+[(.0035+.0022*(i % 2), .020+.0055*i) for i in range(11)]+[(.0035, .080), (-.001, .081)]; add('Body/tread_plate', J.band(pr, 1, bt), 'trim_black', True)
    st = J.p[np.argmin(np.abs(J.p[:, 2]-.62)+9*(J.p[:, 0] < 1.2))]; add('Body/door_striker', merge([B(st+[-.004, -.048, 0], [.003, .022, .034], .002, 3), tube(CV_smooth([st+[-.005, -.060, .020], st+[-.030, -.060, .020], st+[-.034, -.060, 0], st+[-.030, -.060, -.020], st+[-.005, -.060, -.020]], 24), .0045, 10)]), 'steel', True)
    # ================ door shell and trim
    S = REG['door']; K = Rim(S, lambda p, n: np.tile([0, -1., 0], (len(p), 1)), sm=.6); D0 = .062; roomy = lambda v: .0065+1.25*np.maximum(beltz(v[:, 0])-v[:, 2], 0)+.2*(1-sstep(v[:, 0], 1.70, 1.80)); early = lambda v: .012+1.2*np.maximum(v[:, 0]-np.interp(v[:, 2], [.62, .65, .68, .71, .74, .77, .80, .83, .86, .89], [.322, .322, .349, .371, .394, .417, .448, .469, .496, .525])-.022, 0)+.2*(1-sstep(v[:, 2], .73, .76))          # front edge: shallow where it swings past the wing          # the rear top corner lies under the quarter glass: chamfered, so it swings out from below
    lim = lambda d: np.minimum(np.minimum(d, roomy(K.p)), early(K.p))
    ft = .0045*gaussian_filter1d(((K.p[:, 2] > .75) & (K.p[:, 0] < .56)).astype(float), 3, mode='wrap'); add('Door/shell', K.band([(.0022+ft, .0040), (.0026+ft, lim(.030)), (.0070, lim(.034)), (.0080, lim(.050)), (.0125, lim(D0-.003)), (.0160, lim(D0))], -1), 'black_plastic', True)
    arm = lambda v: sstep(v[:, 2]-.06*(v[:, 0]-1.2), .505, .600)*(1-sstep(v[:, 2]-.06*(v[:, 0]-1.2), .632, .662))*sstep(v[:, 0], .84, 1.02)*(1-sstep(v[:, 0], 1.56, 1.70)); poc = lambda v: sstep(v[:, 2], .355, .385)*(1-sstep(v[:, 2], .455, .475))*sstep(v[:, 0], .92, .98)*(1-sstep(v[:, 0], 1.50, 1.56))
    dd = lambda v, s: D0+.020*sstep(s, .022, .075)+.052*arm(v)*sstep(s, .06, .14)-.034*poc(v)*sstep(s, .03, .06); de = dd; dd = lambda v, s: np.minimum(np.minimum(de(v, s), roomy(v)), early(v))
    c, s = inner(S, K, .0150, lambda v, s: np.stack([0*s, -dd(v, s), 0*s], 1)); a_, c_ = c.split(.30-arm(c.v)*sstep(s, .06, .14)); add('Door/armrest', a_, 'seat_dark', True); add('Door/card', c_, 'interior_dark', True); T = cKDTree(c.v[:, [0, 2]]); ys = lambda x, z: c.v[T.query([x, z])[1], 1]
    b = [np.array([x, ys(x, z)-.0015, z]) for x, z in ((.92, .775), (1.10, .785), (1.40, .805), (1.70, .825))]; add('Door/trim_strip', tube(CV_smooth(b, 40), .0045, 8, squash=(1, .5)), 'dash_trim', True)
    q = np.array([[1.12, ys(1.12, .725), .725], [1.135, ys(1.14, .73)-.030, .728], [1.18, ys(1.18, .73)-.038, .731], [1.36, ys(1.36, .74)-.038, .741], [1.405, ys(1.40, .745)-.030, .745], [1.42, ys(1.42, .745), .746]]); add('Door/pull_handle', tube(CV_smooth(q, 48), .0095, 12, squash=(.8, 1.3)), 'seat_dark', True)
    y = ys(1.00, .70); add('Door/open_button', B([1.00, y, .70], [.026, .004, .011], .004, 3), 'dash_trim', True); y = ys(.70, .47); sp = lathe([(.001, -.004), (.066, -.004), (.074, -.0065), (.080, -.004), (.082, .010)], 48); sp = sp if sp.n[:, 1].mean() < 0 else sp.flip(); add('Door/speaker', Mesh(sp.v+[.70, y, .47], sp.n, sp.f), 'black_plastic', True)
    ho = np.array([[r*np.cos(t), r*np.sin(t)] for r, k in ((.012, 6), (.026, 12), (.040, 18), (.054, 24)) for t in np.linspace(0, 2*np.pi, k, endpoint=False)]); add('Door/speaker_holes', merge([B([.70+u, y-.0040, .47+w], [.0028, .0006, .0028], .0005, 2) for u, w in ho]), 'grille_black', True)
    k = np.linalg.norm(K.p-st, axis=1).argmin(); add('Door/latch', merge([place(rbox([0, 0, 0], [.012, .036, .0025], .0012, 3), K.at(.0075, .046)[k], -K.a[k]), place(rbox([0, 0, 0], [.0055, .016, .0032], .001, 2), K.at(.0075, .046)[k], -K.a[k])]), 'steel', True)
    # ================ hinge: pin on the solved axis, knuckles on the car, arm on the door
    u = DOOR_U/np.linalg.norm(DOOR_U); P_ = lambda t: DOOR_O+u*t
    add('Body/hinge_base', merge([cyl(P_(-.044), P_(-.026), .0125), cyl(P_(.006), P_(.024), .0125), tube(np.array([P_(-.035), P_(-.035)+[-.020, -.040, .0], P_(-.035)+[-.022, -.070, .0]]), .010, 10), tube(np.array([P_(.015), P_(.015)+[-.030, -.030, -.012], P_(.015)+[-.044, -.052, -.020]]), .010, 10)]), 'steel', True)
    add('Door/hinge_arm', merge([cyl(P_(-.024), P_(.004), .0125), tube(CV_smooth([P_(-.010), [.391, .763, .849], [.416, .704, .839], [.438, .678, .831], [.600, .768, .790], [.660, .770, .775]], 40), .0100, 12, squash=(.85, 1.3))]), 'black_plastic', True); add('Door/hinge_pin', cyl(P_(-.048), P_(.028), .0055), 'steel', True)          # swan neck: reaches round the edge of the wing when the door is up
    # ================ hatch: gutter and seal on the car, shell and trim on the lid
    H = REG['hatch_skin']
    G = Rim(M0.split(ht(*M0.v.T)+.0015)[0], lambda p, n: fold(p, np.ones(len(p))), sm=1.); width = lambda v: .030+np.maximum(.052*(1-sstep(v[:, 2], .72, .92))*sstep(np.abs(v[:, 1]), .60, .74), .036*(1-sstep(v[:, 2], .53, .58))*(1-sstep(np.abs(v[:, 1]), .66, .74))); bt = 1-sstep(G.p[:, 2], .52, .56); L = np.where((G.p[:, 2] < .56) & (np.abs(G.a[:, 2]) > .7), .066, .030+.052*(1-sstep(G.p[:, 2], .56, .86))); hp = .014*np.exp(-((G.p[:, 2]-FOLD)/.085)**2)
    far = G.at
    def clip(i, d):
        """mitred inner corner: neither edge of the frame runs into the other"""
        q = far(i, d); e = L-np.broadcast_to(i, len(L)); k = (G.p[:, 0] > 3.2) & (G.p[:, 2] < .575); z = np.maximum(q[:, 2], .4995+.066-e); y = np.minimum(np.abs(q[:, 1]), SH.corner(z)-.0015-.082+e); q[k, 1], q[k, 2] = (np.sign(q[:, 1])*y)[k], z[k]; return q
    G.at = clip
    P_frame = hole(G.band([(-.0055, .009), (-.0050, .050), (L-.012, .053), (L-.009, .050), (L-.006, .041+hp), (L, .041+hp), (L+.003, .047+hp), (L+.003, .085+.030*bt), (L-.010, .098+.020*bt), (-.024, .100+.018*bt)], 1), [2.0, .226, 1.10], [2.345, .274, 1.40]); add('Body/hatch_frame', P_frame, 'black_plastic'); add('Body/hatch_seal', G.bead(L-.003, .0350+hp, .0070), 'rubber')
    V = Rim(H, lambda p, n: fold(p, np.ones(len(p))), sm=.6); tl = gaussian_filter1d((V.p[:, 2] < FOLD).astype(float), 2, mode='nearest'); add('Hatch/shell', V.band([(.0022+.004*tl, .0095-.004*tl), (.0030+.0045*tl, .022), (.0085, .0235), (.0110, .0275)], -1), 'black_plastic')
    rec = lambda v: sstep(np.abs(v[:, 1]), .10, .17)*(1-sstep(np.abs(v[:, 1]), .40, .47))*sstep(v[:, 0], 2.50, 2.60)*(1-sstep(v[:, 0], 3.18, 3.28)); hd = lambda v, s: .0275+.020*sstep(s-width(v), .022, .070)-.012*rec(v)*sstep(s, .1, .14)
    m, s = inner(H, V, .0105, lambda v, s: fold(v, hd(v, s))); add('Hatch/inner_trim', m, 'interior_dark')
    # goosenecks: pivot under the roof, arm bowed below the gutter, bolted to the lid
    for yy in (.25,):
        o = HATCH_O+[0, yy, 0]; tz = lambda x: float(SH.top(x, yy)); a = CV_smooth([o, o+[.006, 0, -.064], o+[.050, 0, -.104], o+[.098, 0, -.100], o+[.132, 0, -.066], [2.365, yy, tz(2.365)-.047], [2.44, yy, tz(2.44)-.045], [2.52, yy, tz(2.52)-.047]], 48)          # runs round the rear edge of the roof when the lid is up
        add('Hatch/hinge_arm', merge([tube(a, .010, 10, squash=(1.8, .8)), cyl(o-[0, .020, 0], o+[0, .020, 0], .012), B([2.48, yy, float(SH.top(2.48, yy))-.049], [.050, .024, .003], .002, 2, 20)]), 'black_plastic', True); add('Body/hatch_hinge', merge([cyl(o+[0, k, 0], o+[0, k+.012, 0], .013) for k in (-.036, .024)]+[B(o+[-.032, 0, -.012], [.030, .036, .009], .004, 3)]), 'steel', True)
    zb = .566; raw('Body/hatch_striker', merge([B([3.415, 0, zb+.004], [.020, .050, .003], .002, 3), tube(CV_smooth([[3.415, -.020, zb], [3.415, -.020, zb+.024], [3.415, 0, zb+.029], [3.415, .020, zb+.024], [3.415, .020, zb]], 24), .0045, 10)]), 'steel')
    k = np.argmin(np.abs(m.v[:, 2]-.628)+np.abs(m.v[:, 1])); raw('Hatch/latch', B(m.v[k]+[-.004, 0, 0], [.012, .045, .028], .004, 3), 'steel')
    k = np.linalg.norm((m.v-STRUT_B)*[1, 1, .2], axis=1).argmin(); q, n = m.v[k], m.n[k]          # both ends sit on a plate: one on the lid trim, one on the wall of the frame
    add('Hatch/strut_ball', merge([place(rbox([0, 0, 0], [.024, .016, .0035], .003, 3), q+n*.0015, n, up=(0, 1, 0)), tube(np.array([q-n*.004, (q+STRUT_B)/2+[0, .008, 0], STRUT_B+[0, .017, 0]]), .0065, 10), cyl(STRUT_B+[0, -.011, 0], STRUT_B+[0, .020, 0], .0075)]), 'black_plastic', True)
    F_ = P_frame.v[P_frame.v[:, 1] > 0]; q = F_[np.linalg.norm(F_-STRUT_A, axis=1).argmin()]
    add('Body/strut_ball', merge([rbox([STRUT_A[0], q[1]+.001, q[2]+.004], [.022, .0035, .017], .003, 3), cyl(STRUT_A+[0, -.011, 0], [STRUT_A[0], q[1]+.004, STRUT_A[2]], .0075)]), 'black_plastic', True)
    # ================ lining: one closed cavity, then opened where glass, doors and lid are
    k = .035
    def cav(x, y, z):
        q = np.abs(y); f = SH.field(x, y, z)+.092-.050*sstep(z, 1.02, 1.20); f = smax(f, .246+.320*sstep(x, 1.965, 2.045)-z, k); f = smax(f, .505-.215*sstep(z, .66, .80)-x, k); f = smax(f, -house(x, y, z, .440)+.020, k); f = smax(f, .030-np.abs(x-(1.962+.185*(z-.25))+0*q)-9*sstep(z, .885, .925), .02); return smax(f, .017-np.abs(z-.935)-9*(1-sstep(x, 2.03, 2.05))-9*sstep(x, 2.24, 2.25), .015)
    m = iso(cav, ((.20, 3.62), (-.004, .90), (.20, 1.40)), max(res*1.3, .012)); m = m.split(-m.v[:, 1])[0]; m = Mesh(m.v, -m.n, m.f[:, ::-1]);
    # only the skin side of the lining is opened; floor and far walls stay whole
    seam, x_ = REG['seam'], np.linspace(1.9, 3.45, 160); rg = SH.ridge(x_); lid = lambda x, y, z: np.minimum(np.maximum.reduce([SH.top(x, y)-.135-z, y-np.interp(x, x_, rg)+.020, seam(y)+.016-x]), np.maximum(SH.tail_x(y, z)-.104-x, .600-z))
    def way(x, y, z): b = beltz(x); return np.where(np.abs(z-b) < .05, np.minimum(ap(x, y, b-.05), ap(x, y, b+.05)), ap(x, y, z))          # door and window together, without the waist line between them
    for f, zl, dp_ in ((way, .290, .112), (REG['screen'], .50, .20), (REG['quarter'], .80, .135)): m = m.split(np.maximum.reduce([f(*m.v.T)+.016, -dp_-SH.field(*m.v.T), zl-m.v[:, 2]]))[1]
    m = m.split(lid(*m.v.T))[1]
    wall_ = lambda v: 1.990+.185*(v[:, 2]-.25); m = hole(m, [2.12, .218, 1.12], [2.40, .282, 1.40]); boot, cab = m.split(np.where(m.v[:, 2] < .935, wall_(m.v), 2.245)-m.v[:, 0]); head, cab = cab.split(1.06+.10*sstep(cab.v[:, 0], 1.2, 2.1)-cab.v[:, 2]); flo, cab = cab.split(cab.v[:, 2]-.262)
    add('Interior/headliner', head, 'headliner'); add('Interior/floor', flo, 'carpet'); add('Interior/side_trim', cab, 'interior_dark'); add('Interior/boot_lining', boot, 'carpet')
def CV_smooth(p, n): import curves; return curves.smooth(np.array(p, float), n)
def aim(deg):
    """strut at a given hatch angle: (ball on the lid, pitch about y) in car coordinates"""
    a = np.radians(deg); d = STRUT_B-HATCH_O; b = np.array([HATCH_O[0]+d[0]*np.cos(a)-d[2]*np.sin(a), STRUT_B[1], HATCH_O[2]+d[0]*np.sin(a)+d[2]*np.cos(a)]); v = b-STRUT_A; return b, np.arctan2(v[2], v[0])
