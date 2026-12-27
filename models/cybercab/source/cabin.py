"""Cabin of the production car. Sizes are lifted from press and owner's-guide pictures through solved cameras:
one side view through the open door, two views of the dashboard, one straight view into the boot."""
import numpy as np, curves as CV, shape as SH
from kit import *
from shape import sstep
sm = lambda p, n=40: CV.smooth(np.array(p, float), n)
def pad(path, a, b, e=.035, n=4.5, m=56, seams=(), crown=.06, y0=0., N=72, lines=None):
    """upholstered cushion: a rounded cross-section (half width a, half thickness b) carried along a side-view path. Seams are sewn lines, each a list of
    (distance along the path, sideways -1..1), drawn for one half and mirrored. lines: [(angle round the section, from, to)] -> also returns those lines on the surface"""
    c = sm(path, N); d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))]; L = d[-1]
    s = np.unique(np.r_[L*np.linspace(0, 1, N), e*(1-np.cos(np.linspace(0, np.pi/2, 9))), L-e*(1-np.cos(np.linspace(0, np.pi/2, 9)))]); c = np.stack([np.interp(s, d, c[:, i]) for i in (0, 1)], 1); t = np.gradient(c, axis=0); t /= np.linalg.norm(t, axis=1)[:, None]; k = np.linspace(0, L, len(np.atleast_1d(a))); A = np.interp(s, k, np.atleast_1d(a)); k = np.linspace(0, L, len(np.atleast_1d(b))); Bt = np.interp(s, k, np.atleast_1d(b))
    q = np.clip(np.minimum(s, L-s)/e, 0, 1); q = np.maximum(np.sqrt(1-(1-q)**2), .02); nx, nz = -t[:, 1], t[:, 0]
    def at(th, dep=0.):
        u, w = np.sign(np.cos(th))*np.abs(np.cos(th))**(2/n), np.sign(np.sin(th))*np.abs(np.sin(th))**(2/n); w = w*(1+crown*(1-u*u)); y = (A-e*(1-q)*.8)[:, None]*u; h = Bt[:, None]*q[:, None]*w; return u, y, h
    def lift(y, h): return np.stack([c[:, :1]+nx[:, None]*h, y0+y, c[:, 1:]+nz[:, None]*h], 2)
    u, y, h = at(np.linspace(0, 2*np.pi, m, endpoint=False)); D = np.full(h.shape, 1.); S_ = np.repeat(s[:, None], m, 1)
    for sw in seams:
        p = np.array(sw, float); p = np.stack([p[:, 0], p[:, 1]*np.interp(p[:, 0], s, A)], 1); Y = np.abs(y)
        for p0, p1 in zip(p[:-1], p[1:]): g = p1-p0; k = np.clip(((S_-p0[0])*g[0]+(Y-p0[1])*g[1])/(g@g), 0, 1); D = np.minimum(D, np.hypot(S_-p0[0]-k*g[0], Y-p0[1]-k*g[1]))
    g = .0036*np.exp(-(D/.0034)**2)+.0030*np.exp(-(D/.015)**2); g[np.abs(D) > .5] = 0          # a narrow stitch line, the leather drawn in on both sides of it
    h = h-np.sign(h)*np.minimum(g, .6*np.abs(h)); v = lift(y, h); g_ = grid(v, False, True); r = np.repeat(np.stack([c[:, 0], 0*s+y0, c[:, 1]], 1), m, 0); g_ = g_ if (g_.n*(g_.v-r)).sum() > 0 else g_.flip()
    if lines is None: return g_
    out = []
    for th, s0, s1 in lines: _, y, h = at(np.array([th])); p = lift(y, h)[:, 0]; k = np.linspace(s0, s1, 160); out.append(np.stack([np.interp(k, s, p[:, i]) for i in range(3)], 1))
    return g_, out
def stitches(p, long=.0052, gap=.0030, r=.0008):
    """a sewn line: short threads along a polyline"""
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]; at = lambda s: np.stack([np.interp(s, d, p[:, i]) for i in range(3)], -1); return merge([tube(at(np.array([s, s+long/2, s+long])), r, 4) for s in np.arange(.002, d[-1]-long, long+gap)])
low = lambda z: np.where(z > .7755, .8880+(z-.9205)*.70, .7865+(z-.7755)*.60)          # the dashboard is drawn as measured, then set lower and flatter by this
def moulding(P, y, end=.006, corner=.026, bow=.030):
    """long moulding across the car. P: side profile (x, z) at every station y. Its ends are cut square with a small radius, its rear corners rounded as seen from above"""
    from mech import crease
    P = np.array(P, float); P = np.repeat(P[None], len(y), 0) if P.ndim == 2 else P.copy(); P[..., 1] = low(P[..., 1]); Y = np.abs(y).max(); a = np.arcsin(np.linspace(0, 1, 7)); k = np.clip((np.abs(y)-Y+end)/end, 0, 1); k = end*(1-np.sqrt(1-k*k)); c = P.mean(1, keepdims=True); g = c-P; g /= np.maximum(np.linalg.norm(g, axis=2, keepdims=True), 1e-6); P = P+g*k[:, None, None]
    e = np.clip((np.abs(y)-Y+corner)/corner, 0, .999); back = corner*(1-np.sqrt(1-e*e))[:, None]*sstep(P[..., 0], .74, .80)+bow*(np.abs(y/.655)**3)[:, None]; v = np.stack([P[..., 0]-back, np.repeat(y[:, None], P.shape[1], 1), P[..., 1]], 2); m = grid(v, False, True); m = m if (m.n*(m.v-np.repeat(v.mean(1), P.shape[1], 0))).sum() > 0 else m.flip(); caps = []
    for k, s in ((0, -1), (-1, 1)): q = np.vstack([v[k], v[k].mean(0)]); n = len(q)-1; f = flat(q, [[i, (i+1) % n, n] for i in range(n)]); caps.append(f if (f.n[:, 1]*s).sum() > 0 else f.flip())
    return crease(merge([m]+caps), 40)
def stations(Y, *near):
    """places across the car, close together at the ends and around the given distances"""
    f = Y-.026*(1-np.sin(np.linspace(0, np.pi/2, 14))); g = Y-.006*(1-np.sin(np.linspace(0, np.pi/2, 7))); y = np.r_[np.linspace(0, Y-.026, 24), f, g, [q for c, w in near for q in np.linspace(c-w, c+w, 12)]]; y = np.unique(np.round(y[y <= Y], 6)); return np.unique(np.r_[-y, y])
def holder(z0, z1, x0, x1, half, cups, R, r, depth):
    """block with an oval tray and two real cup wells sunk into its top"""
    def ray(poly, c, th):
        a, b = poly-c, np.roll(poly, -1, 0)-c; e = b-a; o = []
        for t in th: d = np.array([np.cos(t), np.sin(t)]); den = d[0]*e[:, 1]-d[1]*e[:, 0]; den = np.where(np.abs(den) < 1e-12, 1e-12, den); s = (a[:, 0]*e[:, 1]-a[:, 1]*e[:, 0])/den; k = (a[:, 0]*d[1]-a[:, 1]*d[0])/den; o.append(s[(s > 0) & (k > -1e-6) & (k < 1+1e-6)].max())
        return c+np.stack([np.cos(th), np.sin(th)], 1)*np.array(o)[:, None]
    from mech import crease
    q = np.linspace(-np.pi/2, np.pi/2, 40); c0, c1 = cups; arc = lambda c, s, r_: np.stack([c+s*r_*np.cos(q), s*r_*np.sin(q)], 1); oval = lambda r_: np.vstack([arc(c1, 1, r_), arc(c0, -1, r_)]); mid = np.array([(c0+c1)/2, 0.]); th = np.arctan2(*(oval(R)-mid).T[::-1]); th = np.unique(np.r_[th, np.linspace(-np.pi, np.pi, 80, endpoint=False)])
    def box(g): k = np.linspace(0, np.pi/2, 9); a = .012-g if g < .010 else .002; X0, X1, H = x0+g, x1-g, half-g; return np.vstack([np.stack([X1-a+a*np.cos(k), H-a+a*np.sin(k)], 1), np.stack([X0+a-a*np.sin(k), H-a+a*np.cos(k)], 1), np.stack([X0+a-a*np.cos(k), -H+a-a*np.sin(k)], 1), np.stack([X1-a+a*np.sin(k), -H+a-a*np.cos(k)], 1)])
    lay = lambda p, z: np.c_[p, np.full(len(p), z)]; f = np.linspace(0, np.pi/2, 6); rows = [lay(ray(box(0.), mid, th), z0)]+[lay(ray(box(.005*(1-np.cos(t))), mid, th), z1-.005*(1-np.sin(t))) for t in f]+[lay(ray(oval(R+.0035), mid, th), z1), lay(ray(oval(R+.0020), mid, th), z1+.0014), lay(ray(oval(R), mid, th), z1+.0010), lay(ray(oval(R-.0010), mid, th), z1-.006)]; out = [grid(np.stack(rows), False, True)]; tr = np.linspace(-np.pi, np.pi, 72, endpoint=False); wells = []
    for c, s in ((c0, -1), (c1, 1)):
        hf = np.vstack([arc(c, s, R-.0010), [[mid[0], s*(R-.0010)], [mid[0], -s*(R-.0010)]]]); C = np.array([c, 0.]); ring = lambda r_, z: lay(C+r_*np.stack([np.cos(tr), np.sin(tr)], 1), z)
        wells.append(grid(np.stack([lay(ray(hf, C, tr), z1-.006), ring(r+.0015, z1-.006), ring(r, z1-.0075), ring(r-.002, z1-depth+.004), ring(r-.006, z1-depth), ring(.0005, z1-depth)]), False, True))
    up = lambda m: m if m.n[:, 2].sum() > 0 else m.flip(); return crease(merge([up(m) for m in out]), 35), crease(merge([up(m) for m in wells]), 35)
def beam(pr, n=73, bow=0., end=.018, y=None):
    """long moulding across the car: closed side profile of (x, z, half width) with softly rounded ends"""
    from mech import crease
    p = np.array(pr, float); t = np.sin(np.linspace(-1, 1, n)*np.pi/2); r = end*np.abs(t)**24; c = p[:, :2].mean(0); Y = (lambda w: w*t) if y is None else (lambda w: (y[0]+y[1]+(y[1]-y[0])*t)/2)
    v = np.stack([np.stack([x-bow*t*t-(x-c[0])*r/.05*(abs(x-c[0]) > .02), Y(w), z-(z-c[1])*r/.05], 1) for x, z, w in p], 1); m = grid(v, False, True); m = m if (m.n*(m.v-np.repeat(v.mean(1), len(p), 0))).sum() > 0 else m.flip(); caps = []
    for k, s in ((0, -1), (-1, 1)):
        q = np.vstack([v[k], v[k].mean(0)]); f = flat(q, [[i, (i+1) % len(p), len(p)] for i in range(len(p))]); caps.append(f if (f.n[:, 1]*s).sum() > 0 else f.flip())
    return crease(merge([m]+caps), 40)
def build(add, raw):
    from mech import B, crease
    # ================ seats: two smooth black leather buckets forming one bench, armrest between them
    LUMBAR = chaikin(np.array([(.278, 0), (.274, .30), (.262, .55), (.243, .72), (.205, .83), (.160, .868), (.122, .878), (.106, .92), (.100, 1.)]), 3, closed=False)
    ARCH = [(.446-.030*u*u-.008*u**6, u) for u in np.linspace(0, 1, 12)]; AW = lambda d: [(d+.010*u*u, u) for u in np.linspace(0, 1, 9)]
    for sd, h in (('R', 1), ('L', -1)):
        y = .335*h
        cu, ln = pad([(1.612, .447), (1.45, .449), (1.30, .455), (1.20, .452), (1.148, .441)], .255, [.050, .050, .052, .053, .050], e=.034, seams=(AW(.172), AW(.312)), y0=y, N=190, m=110, lines=[(t, .03, .452) for t in (-.42, -np.pi+.42)]); raw(f'Seat_{sd}/cushion', cu, 'leather')
        ba, lb = pad([(1.612, .470), (1.645, .585), (1.690, .700), (1.768, .850), (1.822, .975), (1.846, 1.038)], [.252, .252, .250, .244, .222, .178], [.046, .050, .050, .049, .044, .036], e=.030, seams=(LUMBAR, ARCH), y0=y, N=290, m=190, lines=[(t, .03, .575) for t in (.30, np.pi-.30, .40, np.pi-.40)]); raw(f'Seatback_{sd}/back', ba, 'leather')
        raw(f'Seatback_{sd}/stitching', merge([stitches(p) for p in lb]), 'stitch')
        raw(f'Seatback_{sd}/headrest', pad([(1.880, 1.050), (1.887, 1.110), (1.889, 1.180), (1.882, 1.262)], [.118, .132, .134, .128], [.044, .053, .054, .046], e=.030, seams=([(.022, 0), (.022, 1.)],), y0=y, N=110, m=90), 'leather')
        raw(f'Seatback_{sd}/shell', pad([(1.665, .440), (1.735, .640), (1.815, .830), (1.880, 1.000), (1.905, 1.120)], [.225, .235, .225, .190, .105], [.024, .024, .022, .020, .018], e=.02, y0=y), 'black_plastic')
        raw(f'Seat_{sd}/base', B([1.420, y, .327], [.185, .215, .078], .02, 4), 'black_plastic')
        raw(f'Seat_{sd}/piping', merge([tube(p, .0019, 6) for p in ln]), 'stitch')
        raw(f'Interior/belt_{sd}', tube(sm([[1.945, h*.572, 1.165], [1.850, h*.606, .960], [1.748, h*.612, .735], [1.655, h*.612, .535], [1.625, h*.618, .385]], 40), .023, 8, squash=(.06, 1), up=(1, 0, 0)), 'belt')
        raw(f'Interior/belt_hardware_{sd}', merge([B([1.945, h*.574, 1.170], [.020, .008, .026], .005, 3), B([1.625, h*.618, .385], [.026, .010, .018], .005, 3), B([1.520, h*.0665, .482], [.0180, .0118, .040], .004, 3, 16), B([1.722, h*.6165, .682], [.014, .0060, .027], .004, 3, 24)]), 'black_plastic')
        tg = lambda q: (np.array([1.7085, h*.6185, .646])+np.array([[np.cos(np.radians(24)), 0, -np.sin(np.radians(24))]])*q[:, :1]+np.array([[np.sin(np.radians(24)), 0, np.cos(np.radians(24))]])*q[:, 1:]); raw(f'Interior/belt_tongue_{sd}', tube(tg(np.array([(-.010, .016), (-.010, -.017), (.010, -.017), (.010, .016)])), .0024, 8, True), 'steel')
        raw(f'Interior/buckle_{sd}', B([1.531, h*.0665, .5225], [.0155, .0100, .0038], .002, 3, 16), 'red')
    raw('Interior/seat_centre_back', pad([(1.690, .560), (1.745, .690), (1.815, .840), (1.862, .945)], .066, .032, e=.022), 'leather')
    ar, la = pad([(1.588, .583), (1.470, .578), (1.342, .569)], [.058, .060, .060], .0355, e=.030, n=6, m=90, N=80, lines=[(t, .012, .236) for t in (.60, np.pi-.60)]); raw('Interior/armrest', merge([ar, pad([(1.725, .600), (1.650, .584), (1.560, .580)], .049, .027, e=.012, n=6)]), 'leather'); raw('Interior/armrest_piping', merge([tube(p, .0016, 6) for p in la]), 'stitch')          # floats above the cushions, the cup holders lie open in front of it
    raw('Interior/seat_centre_pad', pad([(1.640, .4535), (1.500, .4530), (1.378, .4520)], .0680, .0190, e=.010, n=6), 'leather')
    blk, wel = holder(.300, .4830, 1.158, 1.374, .0715, (1.2150, 1.3010), .0445, .0375, .062); raw('Interior/console', blk, 'trim_black'); raw('Interior/cupholders', wel, 'black_plastic')
    # ================ dashboard: padded top, black slot with a satin strip, dark band wrapping round its ends, second band, knee panel
    y = stations(.655, (.610, .014)); k = sstep(np.abs(y), .600, .620)[:, None, None]; far = lambda P0, P1: np.array(P0)[None]*(1-k)+np.array(P1)[None]*k
    raw('Interior/dash_shell', moulding([(.36, .862), (.42, .893), (.50, .9065), (.60, .9155), (.68, .9195), (.74, .9205), (.780, .9195), (.7985, .9165), (.8090, .9115), (.8142, .9050), (.8140, .8980), (.8085, .8925), (.7980, .8900), (.735, .8860), (.36, .840)], y, corner=.014), 'dash_light')
    raw('Interior/dash_band', moulding(far([(.700, .8640), (.752, .8650), (.797, .8675), (.838, .8632), (.8560, .8590), (.8665, .8525), (.8720, .8440), (.8722, .8350), (.8670, .8265), (.8560, .8210), (.36, .790), (.36, .830)], [(.700, .8870), (.752, .8880), (.8040, .8898), (.8300, .8850), (.8530, .8725), (.8665, .8560), (.8720, .8440), (.8722, .8350), (.8670, .8265), (.8560, .8210), (.36, .790), (.36, .830)]), y), 'dash_band')
    ys = stations(.6060); raw('Interior/dash_strip', moulding([(.752, .8705), (.790, .8716), (.815, .8698), (.838, .8662), (.8535, .8622), (.8555, .8606), (.8535, .8590), (.752, .8655)], ys, .003, .012), 'dash_trim')
    raw('Interior/dash_vent', moulding([(.68, .8878), (.7520, .8878), (.7520, .8640), (.68, .8640)], stations(.608), .002, .004), 'grille_black')
    yl = np.linspace(-.596, .596, 60); raw('Interior/ambient_light', tube(np.stack([.7560-.030*np.abs(yl/.655)**3, yl, low(.8722)+0*yl], 1), .0017, 8), 'ui_blue')
    raw('Interior/dash_gap', moulding([(.58, .824), (.838, .824), (.838, .806), (.58, .800)], stations(.636), .003), 'grille_black')
    raw('Interior/dash_lower', moulding([(.52, .806), (.800, .8130), (.846, .8135), (.8590, .8105), (.8655, .8045), (.8668, .7950), (.8630, .7855), (.850, .7785), (.52, .760)], stations(.650)), 'dash_top')
    raw('Interior/dash_knee', moulding([(.52, .776), (.836, .7755), (.8335, .7690), (.800, .728), (.735, .682), (.58, .640)], stations(.632)), 'interior_dark')
    raw('Interior/dash_speaker', moulding([(.440, .880), (.4430, .9180), (.4490, .9280), (.4600, .9330), (.500, .9365), (.5150, .9355), (.5250, .9300), (.5300, .9200), (.5310, .880)], stations(.556), .010, .020, .062), 'fabric')
    raw('Interior/screen_bracket', beam([(.64, .750, .125), (.838, .750, .138), (.810, .668, .104), (.66, .660, .100)], end=.004), 'interior_dark')
    # window switches and the two USB-C sockets, in a small bar right under the screen
    P_ = lambda y_, z_, d=0.: np.array([.8400+d*np.cos(.5)-(z_-.7300)*np.sin(.5), y_, .6790+(z_-.7300)*np.cos(.5)+d*np.sin(.5)]); T_ = -np.degrees(.5); raw('Interior/switch_bar', B(P_(0, .7300, -.010), [.010, .0690, .0115], .003, 3, T_), 'trim_black')
    raw('Interior/window_switches', merge([B(P_(s*.0215, .7300, .0008), [.0016, .0205, .0088], .0010, 3, T_) for s in (-1, 1)]), 'black_plastic'); win = np.array([(-.0060, -.0028), (.0060, -.0028), (.0060, .0024), (.0015, .0030), (-.0025, .0014)]); raw('Interior/window_switch_marks', merge([tube(np.array([P_(s*(.0215+u), .7300+w, .0026) for u, w in win]), .00055, 5, True) for s in (-1, 1)]), 'lamp_white')
    raw('Interior/usb_sockets', merge([B(P_(s*.0555, .7300, .0002), [.0008, .0052, .0020], .0007, 3, T_) for s in (-1, 1)]), 'steel')
    # ================ 21 inch screen
    X0, Z0, TL = .888, .857, .140; at = lambda u, w, d=.0: np.array([X0+.0075+d-TL*w, u, Z0+w])
    raw('Interior/screen_body', B([X0, 0, Z0], [.0070, .2288, .147], .0045, 4, -8), 'gloss_black'); raw('Interior/screen', flat(np.array([at(u, w, .0004) for u, w in ((-.2225, -.1400), (.2225, -.1400), (.2225, .1412), (-.2225, .1412))]), [[0, 1, 2], [0, 2, 3]]), 'screen')
    raw('Interior/screen_stem', B([.835, 0, .790], [.045, .055, .030], .008, 3), 'interior_dark')
    # ================ overhead: console with camera and lamp, two visors
    from opening import ceiling
    def blister(x0, x1, half, depth, y0=0., n=5., ends=(.030, .030), N=60, m=49, sweep=lambda y: 0*y):
        """a body that grows out of the ceiling: underside `depth(x)` below it, rounded towards all sides, its rim sunk into the ceiling"""
        t = (1-np.cos(np.linspace(0, np.pi, N)))/2; x = x0+(x1-x0)*t; q = np.sqrt(np.clip(1-(1-np.clip((x-x0)/ends[0], 0, 1))**2, 0, 1))*np.sqrt(np.clip(1-(1-np.clip((x1-x)/ends[1], 0, 1))**2, 0, 1)); th = np.linspace(0, np.pi, m); c = np.cos(th); u = np.sign(c)*np.abs(c)**(2/n); w = np.sin(th)**(2/n)
        Y = y0+(half(x)*(.90+.10*q))[:, None]*u; X = np.repeat(x[:, None], m, 1)+sweep(Y); g = grid(np.stack([X, Y, ceiling(X, Y)+.003-(q*depth(x)+.003)[:, None]*w], 2)); return g if g.n[:, 2].mean() < 0 else g.flip()
    # two steps: a wide housing with the lamp, and in front of it a deeper, narrower pod with the camera
    rear = lambda x: np.interp(x, [1.150, 1.200, 1.300, 1.430], [.0470, .0445, .0340, .0120]); deep = lambda x: np.interp(x, [.990, 1.050, 1.110, 1.170], [.0480, .0590, .0600, .0560])
    raw('Interior/overhead_console', blister(1.152, 1.430, lambda x: np.interp(x, [1.15, 1.22, 1.43], [.0960, .1030, .1080]), rear, n=7., ends=(.010, .090)), 'headliner'); raw('Interior/camera_pod', blister(.992, 1.1535, lambda x: np.interp(x, [.990, 1.050, 1.155], [.0620, .0760, .0860]), deep, n=6., ends=(.026, .008)), 'headliner')
    def under(x, dx, dy, h, r, mat, name, lift=0., dp=rear):          # fittings lie flush on the slanting underside
        z = lambda x: float(ceiling(np.array([x]), np.array([0.]))[0]-dp(x)); a = np.degrees(np.arctan2(z(x+.01)-z(x-.01), .02)); raw(name, B([x, 0, z(x)-lift], [dx, dy, h], r, 3, -a), mat)
    under(1.236, .0165, .0700, .0032, .0030, 'lamp_white', 'Interior/overhead_lamp'); under(1.236, .0088, .0210, .0024, .0020, 'dash_trim', 'Interior/stop_button', .0022); under(1.236, .0030, .0060, .0008, .0004, 'reflector_red', 'Interior/stop_mark', .0045)
    under(1.078, .0200, .0360, .0030, .0028, 'gloss_black', 'Interior/camera_panel', dp=deep); under(1.076, .0058, .0058, .0030, .0024, 'lens', 'Interior/cabin_camera', .0018, deep)
    arc = lambda y: .115*(np.abs(y)/.555)**2; add('Interior/visor', blister(.993, 1.166, lambda x: np.full(np.shape(x), .1745), lambda x: np.full(np.shape(x), .0165), .2905, 11., (.009, .009), 44, 61, arc), 'headliner', True)          # folded up, directly behind the top edge of the glass and following it
def boot(add, raw):
    """ribbed front wall, floor ribs and the split sill of the closed luggage tub"""
    from mech import B
    raw('Interior/boot_wall', merge([B([2.127, s*.338, .770], [.007, .009, .262], .004, 3) for s in (-1, 1)]+[B([2.127, 0, z], [.007, .346, .009], .004, 3) for z in (.512, 1.030)]+[B([2.129, y, .770], [.010, .017, .238], .007, 3) for y in np.linspace(-.285, .285, 8)]), 'boot')
    ys = np.linspace(-.285, .285, 8); mid = (ys[1:]+ys[:-1])/2; raw('Interior/boot_vents', merge([B([2.1225, y, z], [.0025, .013, .0042], .001, 2) for y in mid[[0, 1, 2, 4, 5, 6]] for z in np.linspace(.800, .985, 11)]), 'grille_black')
    raw('Interior/boot_floor_ribs', merge([B([2.720, y, .4925], [.545, .024, .0045], .004, 3) for y in np.linspace(-.300, .300, 9)]), 'boot')
    add('Body/corner_block', B([3.300, .668, .655], [.040, .046, .112], .010, 4), 'black_plastic', True)
    add('Interior/boot_sill', B([3.352, .203, .526], [.034, .140, .040], .014, 4), 'boot', True)
