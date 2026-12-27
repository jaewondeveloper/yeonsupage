"""Cabin of the production car. Sizes are lifted from press and owner's-guide pictures through solved cameras:
one side view through the open door, two views of the dashboard, one straight view into the boot."""
import numpy as np, curves as CV, shape as SH
from kit import *
from shape import sstep
sm = lambda p, n=40: CV.smooth(np.array(p, float), n)
def pad(path, a, b, e=.035, n=4.5, m=56, seams=(), crown=.06, y0=0., N=72):
    """upholstered cushion: a rounded cross-section (half width a, half thickness b) carried along a side-view path, with sewn grooves (distance, depth, bow)"""
    c = sm(path, N); d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))]; L = d[-1]
    s = np.unique(np.r_[L*np.linspace(0, 1, N), e*(1-np.cos(np.linspace(0, np.pi/2, 9))), L-e*(1-np.cos(np.linspace(0, np.pi/2, 9)))]); c = np.stack([np.interp(s, d, c[:, i]) for i in (0, 1)], 1); t = np.gradient(c, axis=0); t /= np.linalg.norm(t, axis=1)[:, None]; k = np.linspace(0, L, len(np.atleast_1d(a))); A = np.interp(s, k, np.atleast_1d(a)); k = np.linspace(0, L, len(np.atleast_1d(b))); Bt = np.interp(s, k, np.atleast_1d(b))
    q = np.clip(np.minimum(s, L-s)/e, 0, 1); q = np.maximum(np.sqrt(1-(1-q)**2), .02); th = np.linspace(0, 2*np.pi, m, endpoint=False); u, w = np.sign(np.cos(th))*np.abs(np.cos(th))**(2/n), np.sign(np.sin(th))*np.abs(np.sin(th))**(2/n)
    w = w*(1+crown*(1-u*u)); g = np.zeros((len(s), m))
    for d0, dep, bow in seams: g += dep*np.exp(-((s[:, None]-d0-bow*u*u)/.0045)**2)
    y = (A-e*(1-q)*.8)[:, None]*u; h = Bt[:, None]*q[:, None]*w; h -= np.sign(h)*np.minimum(g, .6*np.abs(h)); nx, nz = -t[:, 1], t[:, 0]
    v = np.stack([c[:, :1]+nx[:, None]*h, y0+y, c[:, 1:]+nz[:, None]*h], 2); g_ = grid(v, False, True); r = np.repeat(np.stack([c[:, 0], 0*s+y0, c[:, 1]], 1), m, 0); return g_ if (g_.n*(g_.v-r)).sum() > 0 else g_.flip()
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
    # ================ seats: two black leather buckets forming one bench, armrest between them
    for sd, h in (('R', 1), ('L', -1)):
        y = .335*h
        raw(f'Seat_{sd}/cushion', pad([(1.612, .447), (1.45, .449), (1.30, .455), (1.20, .452), (1.148, .441)], .255, [.050, .050, .052, .053, .050], e=.034, seams=((.175, .0045, .012), (.310, .0045, .012)), y0=y), 'leather')
        raw(f'Seatback_{sd}/back', pad([(1.612, .470), (1.645, .585), (1.690, .700), (1.768, .850), (1.822, .975), (1.846, 1.038)], [.252, .252, .250, .244, .222, .178], [.046, .050, .050, .049, .044, .036], e=.030, seams=((.262, .0045, -.004), (.432, .0045, -.004)), y0=y), 'leather')
        raw(f'Seatback_{sd}/headrest', pad([(1.880, 1.050), (1.887, 1.110), (1.889, 1.180), (1.882, 1.262)], [.118, .132, .134, .128], [.044, .053, .054, .046], e=.030, seams=((.022, .004, 0),), y0=y), 'leather')
        raw(f'Seatback_{sd}/shell', pad([(1.665, .440), (1.735, .640), (1.815, .830), (1.880, 1.000), (1.905, 1.120)], [.225, .235, .225, .190, .105], [.024, .024, .022, .020, .018], e=.02, y0=y), 'black_plastic')
        raw(f'Seat_{sd}/base', B([1.420, y, .327], [.185, .215, .078], .02, 4), 'black_plastic')
        k = np.linspace(1.575, 1.185, 40); raw(f'Seat_{sd}/piping', merge([tube(np.stack([k, 0*k+y+s*.2475, .4935+.006*sstep(k, 1.45, 1.25)-.013*(1-sstep(k, 1.180, 1.215))], 1), .0020, 6) for s in (-1, 1)]), 'stitch')
        raw(f'Interior/belt_{sd}', tube(sm([[1.945, h*.572, 1.165], [1.850, h*.606, .960], [1.748, h*.612, .735], [1.655, h*.612, .535], [1.625, h*.618, .385]], 40), .023, 8, squash=(.06, 1), up=(1, 0, 0)), 'belt')
        raw(f'Interior/belt_hardware_{sd}', merge([B([1.945, h*.574, 1.170], [.020, .008, .026], .005, 3), B([1.625, h*.618, .385], [.026, .010, .018], .005, 3), B([1.560, h*.074, .492], [.018, .008, .034], .005, 3, 14)]), 'black_plastic')
        raw(f'Interior/belt_tongue_{sd}', B([1.712, h*.619, .655], [.021, .004, .017], .002, 2, 24), 'steel'); raw(f'Interior/buckle_{sd}', B([1.552, h*.074, .527], [.012, .0065, .003], .002, 2, 14), 'red')
    raw('Interior/seat_centre_back', pad([(1.690, .560), (1.745, .690), (1.815, .840), (1.862, .945)], .066, .032, e=.022), 'leather')
    raw('Interior/armrest', pad([(1.690, .548), (1.560, .530), (1.380, .503), (1.176, .482)], .070, .027, e=.024, n=5, seams=()), 'leather')
    raw('Interior/console', B([1.395, 0, .383], [.215, .074, .066], .014, 4), 'black_plastic')
    cup = lathe([(.034, -.050), (.034, 0), (.0375, .002), (.0385, 0), (.0385, -.050)], 40); cup = Mesh(cup.v[:, [0, 2, 1]], cup.n[:, [0, 2, 1]], cup.f[:, ::-1]); raw('Interior/cupholders', merge([Mesh(cup.v+[x, 0, .4505], cup.n, cup.f) for x in (1.235, 1.325)]), 'dash_trim')
    # ================ dashboard: thin layers with a slot vent and a bright strip
    A = [(.36, .862, .585), (.42, .893, .590), (.60, .9155, .600), (.74, .9205, .606), (.780, .9185, .609), (.8005, .9130, .612), (.8125, .9040, .614), (.8120, .8945, .614), (.8040, .8890, .613), (.735, .8850, .610), (.735, .8660, .612), (.797, .8690, .622), (.838, .8640, .632), (.858, .8585, .643), (.8695, .8500, .653), (.8730, .8405, .656), (.8690, .8300, .656), (.853, .8205, .651), (.36, .790, .600)]
    Bf = [None]*7+[(.8215, .8955), (.8290, .8890), (.8365, .8820), (.8430, .8755), (.8490, .8695), (.8545, .8635), (.8620, .8565)]+[None]*5; Bf = [(a[0], a[1]) if b is None else b for a, b in zip(A, Bf)]          # beyond the ends of the slot the shell closes over it
    t = np.unique(np.r_[np.linspace(-1, 1, 61), s_ := np.linspace(.80, .92, 14), -s_, (z_ := .935+.065*np.sin(np.linspace(0, 1, 16)*np.pi/2)), -z_]); k = sstep(np.abs(t)*.625, .512, .552); e = np.clip((np.abs(t)-.935)/.065, 0, 1); e = 1-np.sqrt(1-np.minimum(e, .999)**2)
    P0 = np.array([a[:2] for a in A]); P1 = np.array(Bf); pr = P0[:, None]*(1-k)[None, :, None]+P1[:, None]*k[None, :, None]; ctr = np.array([.66, .862]); pr = pr+(ctr-pr)*(e*np.array([.62, .80])[:, None]).T[None]; v = np.stack([pr[..., 0]-.030*(np.abs(t)**3)[None], np.array([a[2] for a in A])[:, None]*t[None], pr[..., 1]], 2).transpose(1, 0, 2)
    m = grid(v, False, True); m = m if (m.n*(m.v-np.repeat(v.mean(1), len(A), 0))).sum() > 0 else m.flip(); caps = []
    for a, sg in ((0, -1), (-1, 1)): q = np.vstack([v[a], v[a].mean(0)]); f = flat(q, [[i, (i+1) % len(A), len(A)] for i in range(len(A))]); caps.append(f if (f.n[:, 1]*sg).sum() > 0 else f.flip())
    raw('Interior/dash_shell', crease(merge([m]+caps), 70), 'dash_light')
    raw('Interior/dash_vent', beam([(.70, .8880, .53), (.752, .8880, .53), (.752, .8640, .53), (.70, .8620, .53)]), 'grille_black'); raw('Interior/dash_vanes', merge([B([.757, y, .8755], [.010, .0011, .0085], .0005, 2) for y in np.linspace(-.505, .505, 45)]), 'black_plastic')
    raw('Interior/dash_strip', beam([(.766, .8715, .510), (.800, .8712, .512), (.838, .8662, .516), (.8545, .8612, .518), (.8535, .8590, .518), (.766, .8680, .510)], end=.004, bow=.020), 'dash_trim')
    raw('Interior/dash_gap', beam([(.58, .824, .615), (.836, .824, .632), (.836, .806, .632), (.58, .800, .615)], bow=.030), 'grille_black')
    raw('Interior/dash_lower', beam([(.52, .806, .600), (.800, .8130, .632), (.846, .8135, .638), (.8600, .8100, .644), (.8660, .8030, .647), (.8665, .7935, .647), (.8620, .7850, .645), (.848, .7785, .640), (.52, .760, .600)], bow=.030, end=.030), 'dash_top')
    raw('Interior/dash_knee', beam([(.52, .780, .595), (.830, .7805, .622), (.800, .735, .612), (.735, .682, .600), (.58, .640, .585)], bow=.030), 'fabric')
    q = np.linspace(-.55, .55, 40); raw('Interior/dash_speaker', tube(np.stack([.535-.05*(q/.55)**2, q, .908-.010*(q/.55)**2], 1), .022, 12, squash=(1.5, .75)), 'fabric')
    raw('Interior/screen_bracket', beam([(.64, .750, .125), (.846, .750, .138), (.812, .676, .100), (.66, .664, .096)], end=.004), 'interior_dark')
    # ================ 21 inch screen
    X0, Z0, TL = .888, .880, .140; at = lambda u, w, d=.0: np.array([X0+.0075+d-TL*w, u, Z0+w])
    raw('Interior/screen_body', B([X0, 0, Z0], [.0070, .2288, .147], .0045, 4, -8), 'gloss_black'); raw('Interior/screen', flat(np.array([at(u, w, .0004) for u, w in ((-.2225, -.1400), (.2225, -.1400), (.2225, .1412), (-.2225, .1412))]), [[0, 1, 2], [0, 2, 3]]), 'screen')
    raw('Interior/screen_stem', B([.835, 0, .805], [.045, .055, .030], .008, 3), 'interior_dark')
    # ================ overhead: console with camera and lamp, two visors
    from opening import ceiling
    def blister(x0, x1, half, depth, y0=0., n=5., ends=(.030, .030), N=60, m=49):
        """a body that grows out of the ceiling: underside `depth(x)` below it, rounded towards all sides, its rim sunk into the ceiling"""
        t = (1-np.cos(np.linspace(0, np.pi, N)))/2; x = x0+(x1-x0)*t; q = np.sqrt(np.clip(1-(1-np.clip((x-x0)/ends[0], 0, 1))**2, 0, 1))*np.sqrt(np.clip(1-(1-np.clip((x1-x)/ends[1], 0, 1))**2, 0, 1)); th = np.linspace(0, np.pi, m); c = np.cos(th); u = np.sign(c)*np.abs(c)**(2/n); w = np.sin(th)**(2/n)
        Y = y0+(half(x)*(.90+.10*q))[:, None]*u; X = np.repeat(x[:, None], m, 1); g = grid(np.stack([X, Y, ceiling(X, Y)+.003-(q*depth(x)+.003)[:, None]*w], 2)); return g if g.n[:, 2].mean() < 0 else g.flip()
    deep = lambda x: np.interp(x, [.985, 1.06, 1.20, 1.30, 1.42], [.052, .056, .047, .034, .012]); raw('Interior/overhead_console', blister(.992, 1.415, lambda x: np.interp(x, [.99, 1.10, 1.42], [.084, .102, .096]), deep, ends=(.034, .090)), 'headliner')
    def under(x, dx, dy, h, r, mat, name, lift=0.):          # fittings lie flush on the slanting underside of the console
        z = lambda x: float(ceiling(np.array([x]), np.array([0.]))[0]-deep(x)); a = np.degrees(np.arctan2(z(x+.01)-z(x-.01), .02)); raw(name, B([x, 0, z(x)-lift], [dx, dy, h], r, 3, -a), mat)
    under(1.205, .014, .062, .0030, .0025, 'lamp_white', 'Interior/overhead_lamp'); under(1.2035, .007, .018, .0022, .0018, 'dash_trim', 'Interior/stop_button', .0022); under(1.2030, .0028, .0050, .0008, .0004, 'reflector_red', 'Interior/stop_mark', .0043)
    under(1.055, .022, .040, .0030, .0025, 'gloss_black', 'Interior/camera_panel'); under(1.052, .0055, .0055, .0030, .0022, 'lens', 'Interior/cabin_camera', .0018)
    add('Interior/visor', blister(1.098, 1.268, lambda x: np.full(np.shape(x), .168), lambda x: np.full(np.shape(x), .0150), .288, 9., (.012, .012), 40, 61), 'headliner', True)          # folded up against the ceiling
    ph = np.array([[1.2585, y, float(ceiling(np.array([1.258]), np.array([y]))[0])-.0085] for y in (.436, .452, .468)]); add('Interior/visor_pin', tube(ph, .0050, 10), 'pillar', True)
def boot(add, raw):
    """ribbed front wall, floor ribs and the split sill of the closed luggage tub"""
    from mech import B
    raw('Interior/boot_wall', merge([B([2.127, s*.338, .770], [.007, .009, .262], .004, 3) for s in (-1, 1)]+[B([2.127, 0, z], [.007, .346, .009], .004, 3) for z in (.512, 1.030)]+[B([2.129, y, .770], [.010, .017, .238], .007, 3) for y in np.linspace(-.285, .285, 8)]), 'boot')
    ys = np.linspace(-.285, .285, 8); mid = (ys[1:]+ys[:-1])/2; raw('Interior/boot_vents', merge([B([2.1225, y, z], [.0025, .013, .0042], .001, 2) for y in mid[[0, 1, 2, 4, 5, 6]] for z in np.linspace(.800, .985, 11)]), 'grille_black')
    raw('Interior/boot_floor_ribs', merge([B([2.720, y, .4925], [.545, .024, .0045], .004, 3) for y in np.linspace(-.300, .300, 9)]), 'boot')
    add('Body/corner_block', B([3.300, .668, .655], [.040, .046, .112], .010, 4), 'black_plastic', True)
    add('Interior/boot_sill', B([3.352, .203, .526], [.034, .140, .040], .014, 4), 'boot', True)
