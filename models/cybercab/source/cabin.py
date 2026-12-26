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
def beam(pr, n=49, bow=0., end=.018, y=None):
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
        raw(f'Interior/seat_{sd}_cushion', pad([(1.612, .447), (1.45, .449), (1.30, .455), (1.20, .452), (1.148, .441)], .255, [.050, .050, .052, .053, .050], e=.034, seams=((.175, .0045, .012), (.310, .0045, .012)), y0=y), 'leather')
        raw(f'Interior/seat_{sd}_back', pad([(1.612, .470), (1.645, .585), (1.690, .700), (1.768, .850), (1.822, .975), (1.846, 1.038)], [.252, .252, .250, .244, .222, .178], [.046, .050, .050, .049, .044, .036], e=.030, seams=((.262, .0045, -.004), (.432, .0045, -.004)), y0=y), 'leather')
        raw(f'Interior/seat_{sd}_headrest', pad([(1.880, 1.050), (1.887, 1.110), (1.889, 1.180), (1.882, 1.262)], [.118, .132, .134, .128], [.044, .053, .054, .046], e=.030, seams=((.022, .004, 0),), y0=y), 'leather')
        raw(f'Interior/seat_{sd}_shell', pad([(1.665, .440), (1.735, .640), (1.815, .830), (1.880, 1.000), (1.905, 1.120)], [.225, .235, .225, .190, .105], [.024, .024, .022, .020, .018], e=.02, y0=y), 'black_plastic')
        raw(f'Interior/seat_{sd}_base', B([1.420, y, .327], [.185, .215, .078], .02, 4), 'black_plastic')
        k = np.linspace(1.575, 1.185, 40); raw(f'Interior/seat_{sd}_piping', merge([tube(np.stack([k, 0*k+y+s*.2475, .4935+.006*sstep(k, 1.45, 1.25)-.013*(1-sstep(k, 1.180, 1.215))], 1), .0020, 6) for s in (-1, 1)]), 'stitch')
        raw(f'Interior/belt_{sd}', tube(sm([[1.945, h*.572, 1.165], [1.850, h*.606, .960], [1.748, h*.612, .735], [1.655, h*.612, .535], [1.625, h*.618, .385]], 40), .023, 8, squash=(.06, 1), up=(1, 0, 0)), 'belt')
        raw(f'Interior/belt_hardware_{sd}', merge([B([1.945, h*.574, 1.170], [.020, .008, .026], .005, 3), B([1.625, h*.618, .385], [.026, .010, .018], .005, 3), B([1.560, h*.088, .492], [.018, .008, .034], .005, 3, 14)]), 'black_plastic')
        raw(f'Interior/belt_tongue_{sd}', B([1.712, h*.619, .655], [.021, .004, .017], .002, 2, 24), 'steel'); raw(f'Interior/buckle_{sd}', B([1.552, h*.088, .527], [.012, .0065, .003], .002, 2, 14), 'red')
    raw('Interior/seat_centre_back', pad([(1.690, .560), (1.745, .690), (1.815, .840), (1.862, .945)], .066, .032, e=.022), 'leather')
    raw('Interior/armrest', pad([(1.690, .548), (1.560, .530), (1.380, .503), (1.176, .482)], .070, .027, e=.024, n=5, seams=()), 'leather')
    raw('Interior/console', B([1.395, 0, .383], [.215, .074, .066], .014, 4), 'black_plastic')
    cup = lathe([(.034, -.050), (.034, 0), (.0375, .002), (.0385, 0), (.0385, -.050)], 40); cup = Mesh(cup.v[:, [0, 2, 1]], cup.n[:, [0, 2, 1]], cup.f[:, ::-1]); raw('Interior/cupholders', merge([Mesh(cup.v+[x, 0, .4505], cup.n, cup.f) for x in (1.235, 1.325)]), 'dash_trim')
    # ================ dashboard: thin layers with a slot vent and a bright strip
    raw('Interior/dash_top', beam([(.36, .872, .585), (.42, .892, .590), (.60, .915, .600), (.74, .9205, .606), (.790, .9165, .610), (.8125, .904, .614), (.806, .8895, .612), (.72, .884, .600), (.42, .848, .585)]), 'dash_top')
    raw('Interior/dash_vent', beam([(.68, .8885, .55), (.788, .8875, .55), (.788, .866, .55), (.68, .862, .55)]), 'grille_black')
    raw('Interior/dash_body', beam([(.36, .858, .600), (.72, .864, .615), (.797, .8685, .622), (.853, .8605, .640), (.8725, .8485, .655), (.8715, .830, .655), (.852, .8195, .650), (.36, .790, .600)]), 'dash_top')
    raw('Interior/dash_strip', beam([(.795, .8712, .528), (.850, .8637, .528), (.8535, .8605, .528), (.795, .8675, .528)], end=.004), 'dash_trim')
    raw('Interior/dash_gap', beam([(.58, .824, .625), (.838, .824, .640), (.838, .806, .640), (.58, .800, .625)]), 'grille_black')
    raw('Interior/dash_lower', beam([(.52, .806, .610), (.848, .8135, .640), (.8665, .8065, .648), (.8675, .787, .648), (.848, .7765, .642), (.52, .760, .610)]), 'dash_top')
    raw('Interior/dash_knee', beam([(.52, .780, .600), (.836, .7805, .628), (.806, .735, .618), (.735, .682, .606), (.58, .640, .590)]), 'fabric')
    add('Interior/dash_end', beam([(.66, .905, 1), (.790, .9080, 1), (.8120, .9035, 1), (.8420, .8800, 1), (.8560, .8610, 1), (.840, .850, 1), (.66, .850, 1)], n=13, end=.006, y=(.532, .618)), 'dash_top', True)
    q = np.linspace(-.55, .55, 40); raw('Interior/dash_speaker', tube(np.stack([.535-.05*(q/.55)**2, q, .908-.010*(q/.55)**2], 1), .022, 12, squash=(1.5, .75)), 'fabric')
    raw('Interior/screen_bracket', beam([(.64, .750, .125), (.846, .750, .138), (.812, .676, .100), (.66, .664, .096)], end=.004), 'interior_dark')
    # ================ 21 inch screen
    X0, Z0, TL = .888, .880, .140; at = lambda u, w, d=.0: np.array([X0+.0075+d-TL*w, u, Z0+w])
    raw('Interior/screen_body', B([X0, 0, Z0], [.0070, .2288, .147], .0045, 4, -8), 'gloss_black'); raw('Interior/screen', B([X0+.0072, 0, Z0+.001], [.0006, .2225, .1405], .0005, 2, -8), 'screen')
    raw('Interior/screen_stem', B([.835, 0, .805], [.045, .055, .030], .008, 3), 'interior_dark')
    raw('Interior/switch_bar', B([X0+.012, 0, .7265], [.012, .128, .0085], .004, 3), 'black_plastic'); raw('Interior/switch_icons', merge([B([X0+.0243, s*.022, .7275], [.0004, .0075, .0022], .0003, 2) for s in (-1, 1)]), 'light_white'); raw('Interior/usb_ports', merge([B([X0+.0240, s*.092, .7265], [.0006, .0060, .0016], .0004, 2) for s in (-1, 1)]), 'steel')
    V = (.010, .078); lane = lambda x0, a, b, r=.0009: tube(np.array([at(V[0]+(x0-V[0])*(1-t), -.098+(V[1]+.098)*t, .0006) for t in (a, b)]), np.array([r*(1.25-a), r*(1.25-b)]), 6)          # driving picture in perspective: t runs from the lower edge to the horizon
    dash = [(0, .10), (.18, .27), (.34, .42), (.48, .55), (.60, .65), (.70, .74), (.78, .81), (.84, .865), (.89, .91)]
    raw('Interior/screen_road', merge([lane(x, 0, .95) for x in (-.040, -.046)]), 'screen_line'); raw('Interior/screen_lanes', merge([lane(x, a, b) for x in (-.170, .062) for a, b in dash]+[lane(-.300, .36, .95, .0007), lane(.165, 0, .95, .0007)]), 'light_white')
    raw('Interior/screen_route', merge([lane(.008, .30, .93, .0042)]), 'ui_blue'); raw('Interior/screen_car', merge([B(at(.012, -.050, .001), [.0008, .0115, .0150], .0007, 2, -8), B(at(.011, -.034, .001), [.0008, .0085, .0080], .0007, 2, -8)]), 'paint')
    raw('Interior/screen_map', merge([tube(np.array([at(.150+u, .060+w, .0006) for u, w in ((0, .046), (0, 0), (.022, .012), (.034, .050), (.052, .055))]), .0010, 6)]), 'ui_blue'); raw('Interior/screen_text', merge([B(at(-.176+w/2, z, .0002), [.0004, w/2, .0026 if i < 2 else .0014], .0003, 2, -8) for i, (w, z) in enumerate(((.052, .098), (.074, .088), (.030, .110)))]+[B(at(u, -.124, .0002), [.0004, w, .0017], .0003, 2, -8) for u, w in ((-.200, .011), (.012, .008), (.196, .010))]+[B(at(u, -.124, .0002), [.0004, .0022, .0022], .0003, 2, -8) for u in (-.150, .055, .080, .105, .130, .155)]), 'light_white')
    for n, u, mt in (('green', -.110, 'ui_green'), ('red', -.085, 'ui_red'), ('pink', -.060, 'ui_red'), ('grey', -.035, 'dash_trim')): raw(f'Interior/screen_app_{n}', B(at(u, -.124, .0002), [.0005, .0050, .0050], .0004, 2, -8), mt)
    # ================ overhead: console with camera and lamp, two visors
    raw('Interior/overhead_console', pad([(1.370, 1.292), (1.200, 1.268), (1.075, 1.236), (.990, 1.206)], [.098, .106, .100, .078], [.018, .028, .030, .024], e=.026, n=4), 'headliner')
    raw('Interior/overhead_lamp', B([1.205, 0, 1.2385], [.014, .062, .003], .0028, 3, -12), 'lamp_white'); raw('Interior/stop_button', B([1.2035, 0, 1.2360], [.007, .018, .0022], .002, 2, -12), 'dash_trim'); raw('Interior/stop_mark', B([1.2030, 0, 1.2340], [.0028, .0050, .0006], .0004, 2, -12), 'reflector_red')
    raw('Interior/camera_panel', B([1.055, 0, 1.2045], [.022, .040, .0035], .003, 3, -20), 'gloss_black'); raw('Interior/cabin_camera', B([1.052, 0, 1.2015], [.0055, .0055, .0035], .0025, 3, -20), 'lens')
    add('Interior/visor', pad([(1.268, 1.2660), (1.180, 1.2515), (1.092, 1.2230)], .188, .0068, e=.010, n=6, crown=0, y0=.302, N=30), 'headliner', True)
def boot(add, raw):
    """ribbed front wall, floor ribs and the split sill of the closed luggage tub"""
    from mech import B
    raw('Interior/boot_wall', merge([B([2.127, s*.338, .770], [.007, .009, .262], .004, 3) for s in (-1, 1)]+[B([2.127, 0, z], [.007, .346, .009], .004, 3) for z in (.512, 1.030)]+[B([2.129, y, .770], [.010, .017, .238], .007, 3) for y in np.linspace(-.285, .285, 8)]), 'boot')
    ys = np.linspace(-.285, .285, 8); mid = (ys[1:]+ys[:-1])/2; raw('Interior/boot_vents', merge([B([2.1225, y, z], [.0025, .013, .0042], .001, 2) for y in mid[[0, 1, 2, 4, 5, 6]] for z in np.linspace(.800, .985, 11)]), 'grille_black')
    raw('Interior/boot_floor_ribs', merge([B([2.720, y, .4925], [.545, .024, .0045], .004, 3) for y in np.linspace(-.300, .300, 9)]), 'boot')
    add('Body/corner_block', B([3.300, .668, .655], [.040, .046, .112], .010, 4), 'black_plastic', True)
    add('Interior/boot_sill', B([3.352, .203, .526], [.034, .140, .040], .014, 4), 'boot', True)
