"""Exterior: the body surface cut into separate panels along the photographed shut lines. {name: (Mesh, material)}"""
import numpy as np, cams, curves as CV
from kit import *
from scipy.interpolate import CubicSpline
import shape as SH
from shape import WB, RF, RR, sstep, nrm, field
Q = cams.load(); P = {}
def add(n, m, mt, sides=False):
    if m is None or not len(m.f): print('EMPTY', n); return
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
def reg(v, poly):
    """metric distance function of a region outlined in photograph v"""
    R = np.array(poly, float)
    def f(x, y, z): a, s = uv(v, x, y, z); return sdpoly(a[..., 0], a[..., 1], R)*s+MASK[v](x, y, z)
    return f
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
    return f
def path(v, pts, n=60, off=0.):
    p = hit(v, resample(pts, n)); p = p[np.isfinite(p).all(1)]; return p+nrm(p)*off
ARCH = ((.025, .350, .405), (WB, .393, .421))
def arch(x, z): return np.minimum(np.hypot(x-ARCH[0][0], z-ARCH[0][1])-ARCH[0][2], np.hypot(x-ARCH[1][0], z-ARCH[1][1])-ARCH[1][2])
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
def build(res=.012):
    P.clear(); M = SH.body_mesh(res); g = .0027; backs = []
    M = M.split(np.where(M.v[:, 1] > .44, arch(M.v[:, 0], M.v[:, 2]), 1.))[1]
    def cut(fn, gap=g, back=True):
        nonlocal M
        a, M, w = M.cut(fn, gap)
        if back and w is not None and len(w.f): backs.append(w.moved(-.012))
        return a
    # ---- side glass: one flush sheet, split at the B-pillar and the front sail
    glass = cut(reg('side', CV.WINDOW), .0012); gb = line('side', CV.GLASS_B, (1000, 880)); sl = line('side', CV.SAIL, (1280, 950))
    df, qg, _ = glass.cut(gb, .0016); sail, df, _ = df.cut(sl, .0008); rim = lambda m, t: (lambda a, b: (a, b))(*m.split(-(reg('side', CV.WINDOW)(*m.v.T)+t)))
    fr, df = rim(df, .013); pil, df = df.split(-(gb(*df.v.T)+.030)); add('Door/window_glass', df.panel(.004, .0005), 'glass', True); add('Door/window_frit', merge([fr, pil]).panel(.004, .0005), 'gloss_black', True); add('Door/window_sail', sail.panel(.005, .0008), 'gloss_black', True)
    add('Body/quarter_glass', qg.panel(.004, .0008), 'glass_dark', True)
    # ---- windscreen
    # edges on near-horizontal surfaces are defined in plan (surveyed points), where the side and front pictures only graze them
    xc = lambda y: .200+.181*(np.abs(y)/.728)**2.2; b_ = line('side', CV.SCREEN_SIDE, (1250, 800)); ye = lambda x, y, z: np.where(y > .30, b_(x, y, z), -9.); hd = line('front', CV.HEADER, (600, 300))
    wf = lambda x, y, z: np.where((x < 1.45) & (z > .8), np.maximum(np.maximum(xc(y)+.014-x, ye(x, y, z)), hd(x, y, z)), 9)
    ws = cut(wf, .0016); fr, ws = ws.split(-(wf(*ws.v.T)+.020)); add('Windscreen/glass', ws.panel(.005, .0008), 'glass'); add('Windscreen/frit', fr.panel(.005, .0008), 'gloss_black')
    pod = cut(reg('side', CV.POD), .0006); add('Fender/camera_window', pod.panel(.003, .0004), 'gloss_black', True)
    # ---- hatch, roof
    s = hit('top', CV.HATCH_SEAM); s = s[np.isfinite(s).all(1) & (s[:, 1] > .02)]; c = np.polyfit(s[:, 1]**2, s[:, 0], 1); seam = lambda y: np.polyval(c, y*y)
    r = hit('top', CV.ROOF_SIDE); r = r[np.isfinite(r).all(1)]; cr = np.polyfit(r[:, 0], r[:, 1], 2); print('hatch seam', c.round(3), 'roof side', r[[0, -1]].round(3).tolist())
    yh = CubicSpline([2.0, 2.243, 2.494, 3.41, 3.7], [.596, .600, .606, .694, .720]); hs = lambda x, y, z: y-yh(np.clip(x, 2.0, 3.7))-np.where(x > 3.1, np.maximum(.885-z, 0)*.12, 0); zb = lambda x: np.interp(x, [3.0, 3.08, 3.37, 3.5], [.482, .485, .500, .504])
    ht = lambda x, y, z: np.where(x > 2.0, np.maximum(np.maximum(hs(x, y, z), seam(y)-x), zb(x)-z), 9); hatch = cut(ht)
    roof = cut(lambda x, y, z: np.maximum(np.maximum(np.where((x > .9) & (z > 1.1), x-seam(y), 9), y-np.polyval(cr, np.clip(x, 1.0, 2.3))), -9)); add('Roof/panel', roof.panel(), 'paint')
    zl = lambda y: .862-.02*(y/.7)**2; ze = lambda y: zl(y)-.060+.030*sstep(y, .50, .72)
    up, dn = hatch.split(zl(hatch.v[:, 1])-hatch.v[:, 2]); up2, dn = np.array([up, None], object), dn; up = up2[0]
    band, tail, _ = dn.cut(lambda x, y, z: ze(y)-z, .001); add('Hatch/skin', up.panel(.014, .002), 'paint'); add('Hatch/tail_panel', tail.panel(.014, .0016), 'paint'); add('Hatch/band', band.moved(-.010).panel(.010, .001), 'gloss_black')
    y = np.linspace(0, .668, 70); zz = ze(y)+.007; x = SH.tail_x(y, zz); lb = np.stack([x-.002, y, zz], 1); add('Hatch/light_bar', tube(lb, .0052, 8, squash=(1, .8)), 'light_red'); add('Hatch/light_channel', tube(lb-[.006, 0, 0], .0085, 8), 'tail_dark')
    # ---- nose
    fx = lambda f: (lambda x, y, z: np.where(x < .2, f(x, y, z), 9)); BAR = np.vstack([CV.BAR_T, [(760, 409.4), (760, 413.9)], CV.BAR_B[::-1]]); bar = cut(fx(reg('front', BAR)), .0010); add('Lightbar/cover', bar.panel(.004, .0006), 'lamp_glass')
    bed = merge([bar.moved(-.034), wall(bar.moved(-.004), .030)]); add('Lightbar/housing', bed, 'lamp_dark')
    half = lambda t: (lambda p: p-nrm(p)*.010)(path('front', (CV.BAR_T*(1-t)+CV.BAR_B[np.linspace(0, len(CV.BAR_B)-1, len(CV.BAR_T)).astype(int)]*t)[1:], 90)); add('Lightbar/light_guide', tube(half(.28), .0019, 8), 'light_white')
    for i, (u, w) in enumerate([(456, 394.6), (463, 397.4), (470, 400.2), (477, 402.9), (485, 405.4)]):
        p = hit('front', [(u, w)])[0]; n = nrm(p)[0]; add(f'Lightbar/projector_{i+1}', place(rbox([0, 0, 0], [.0135, .0085, .012], .003, 3), p-n*.024, n), 'lens', True); add(f'Lightbar/led_{i+1}', place(rbox([0, 0, 0], [.0085, .0045, .002], .001, 2), p-n*.0105, n), 'light_white', True)
    gr = [*CV.GRILLE[:2], (720, 456.6), (720, 474.5), *CV.GRILLE[2:]]; grille = cut(fx(reg('front', gr)), .0012); add('BumperFront/grille_back', merge([grille.moved(-.050), wall(grille.moved(-.001), .049)]), 'grille_black')
    low = [*CV.BUMP_LOW, (720, 456.6), (720, 540), (380, 540), (380, 457)]; lo = cut(lambda x, y, z: np.where(x < -.05, fx(reg('front', low))(x, y, z), 9), .0010); add('BumperFront/lower', lo.panel(.012, .0014), 'trim_black')
    for i, t in enumerate((.18, .40, .62, .84)):
        a = np.array([(484-6*t, 455+13*t), (520, 456+15.5*t), (600, 456.6+17.9*t)]); p = path('front', a, 50); p = p-nrm(p)*.014; add(f'BumperFront/grille_slat_{i+1}', tube(p, .0034, 6, squash=(2.4, .8)), 'trim_black')
    for i, u in enumerate((500, 518, 536, 554, 572, 590)): p = path('front', [(u, 456.8), (u, 473)], 10); add(f'BumperFront/grille_rib_{i+1}', tube(p-nrm(p)*.022, .0026, 6), 'grille_black')
    mk = cut(reg('side', CV.MARKER), .0008); add('BumperFront/side_marker', mk.panel(.006, .0006), 'amber', True)
    hp = np.vstack([CV.HOOD, [(456, 312), (760, 312), (760, 411.6)], CV.BAR_T[::-1][CV.BAR_T[::-1][:, 0] > 494]+[0, 2.2]]); hood = cut(lambda x, y, z: np.where(x < .45, np.maximum(reg('front', hp)(x, y, z), x-xc(y)+.006), 9)); add('Hood/skin', hood.panel(), 'paint')
    cw = cut(lambda x, y, z: np.where((x < .5) & (z > .8), np.maximum(np.maximum(xc(y)-.004-x, x-xc(y)-.013), ye(x, y, z)), 9), .0008, False); add('Body/cowl', cw.moved(-.004).panel(.012, .001), 'black_plastic')
    # ---- doors, sills, rear bumper, wings
    dr, df_, si = line('side', CV.DOOR_R, (1100, 1050)), line('side', CV.DOOR_F, (1100, 1050)), line('side', CV.SILL, (1000, 1300)); sd = lambda f: (lambda x, y, z: np.where(y > .35, f(x, y, z), 9))
    sill = cut(lambda x, y, z: np.where((x > .2) & (x < 2.5), np.where(y > .3, si(x, y, z), z-.25), 9), .0014); add('Body/sill', sill.panel(.010, .0014), 'trim_black', True)
    door = cut(sd(lambda x, y, z: np.maximum(np.maximum(dr(x, y, z), df_(x, y, z)), np.where((z > 1.03) | (x > 2.1), 9, -9)))); add('Door/skin', door.panel(), 'paint', True); SKIN = door
    rb = cut(lambda x, y, z: np.where(x > 2.7, z-zb(x), 9), .0014); add('BumperRear/skin', rb.panel(.012, .0016), 'trim_black')
    fs = line('side', CV.FENDER_SEAM, (1500, 1000)); wing = cut(lambda x, y, z: np.where((x < .55) & (y > .2), np.maximum(df_(x, y, z)*-1-.0001, np.where(x < -.1, fs(x, y, z), -9)), 9)); fd = wing
    add('Fender/skin', fd.panel(), 'paint', True); bp = cut(lambda x, y, z: x-.1, 0, False); add('BumperFront/skin', bp.panel(), 'paint'); add('Body/uniside', M.panel(), 'paint', True)
    bk = merge(backs); f_ = field(*bk.v.T); bk.f = bk.f[(f_[bk.f] < -.0065).all(1) & (np.abs(bk.v[bk.f] - bk.v[bk.f][:, :1]).max((1, 2)) < .06)]; add('Body/shutline_backing', bk.compact(), 'black_plastic')
    # ---- splitter lip and rear shelf
    def outline(z, rear, xe, n=90):
        """plan outline of the body at height z, from the centreline round the corner to station xe"""
        c, sg = (2.6, 1) if rear else (.30, -1); a = np.linspace(0, 1.45, 400); lo, hi = np.zeros(400), np.full(400, 1.5)
        for _ in range(28): m = (lo+hi)/2; k = field(c+sg*m*np.cos(a), m*np.sin(a), np.full(400, z)) < 0; lo, hi = np.where(k, m, lo), np.where(k, hi, m)
        p = np.stack([c+sg*lo*np.cos(a), lo*np.sin(a)], 1); return resample(p[(p[:, 0]-xe)*sg > 0], n)
    def lip(z, rear, xe, prof):
        X = outline(z, rear, xe); t = np.gradient(X, axis=0); t /= np.linalg.norm(t, axis=1)[:, None]; n = np.stack([-t[:, 1], t[:, 0]], 1); n *= np.sign((n*(X-[1.3, 0])).sum(1).mean()); k = 1-.75*sstep(np.linspace(0, 1, len(X)), .62, 1.); pr = np.array(prof)
        m = grid(np.stack([np.stack([X[:, 0]+n[:, 0]*a*(k if a > 0 else 1), X[:, 1]+n[:, 1]*a*(k if a > 0 else 1), np.full(len(X), b)], 1) for a, b in pr], 1), False, True); c = np.repeat(np.stack([X[:, 0], X[:, 1], np.full(len(X), pr[:, 1].mean())], 1), len(pr), 0); return m if (m.n*(m.v-c)).sum() > 0 else m.flip()
    add('BumperFront/splitter', lip(.262, 0, -.405, [(-.02, .278), (.010, .277), (.030, .270), (.036, .260), (.031, .250), (.006, .232), (-.02, .222)]), 'trim_black')
    add('BumperRear/shelf', lip(.480, 1, 3.10, [(-.02, .502), (.016, .502), (.030, .497), (.032, .489), (.022, .480), (.002, .470), (-.02, .468)]), 'trim_black')
    rf = CV.REFL; R34 = lambda q: [(380+a/1.9565, 380+b/1.9565) for a, b in q]
    for n, q, mt in (('reflector', CV.REFL, 'reflector_red'), ('reverse_light', CV.REV, 'lens')):
        a = path('r34', [R34(q)[1], R34(q)[2]], 40); a = a[np.argsort(a[:, 0]*0+a[:, 1])[::-1]]; a[:, 2] = .458; add('BumperRear/'+n, tube(a+nrm(a)*.001, .0105, 8, squash=(.3, 1)), mt, True)
    # ---- camera blades on the front wings, plates, lettering, wiper
    p = hit('side', CV.POD); n = nrm(p); a, b, c_ = p+n*.0006;
    e_ = hit('side', [(1402, 1016)])[0]; o = nrm(p.mean(0))[0]; q = np.array([b, c_, e_, b+o*.020, c_+o*.013, e_+o*.001]); fin = flat(q, [[0, 1, 4], [0, 4, 3], [0, 3, 5], [0, 5, 2], [1, 2, 5], [1, 5, 4], [3, 4, 5]]); ct = q.mean(0); k = (fin.n[fin.f[:, 0]]*(fin.v[fin.f].mean(1)-ct)).sum(1) < 0; fin.f[k] = fin.f[k][:, ::-1]; fin.n[fin.f[k].ravel()] *= -1
    add('Fender/camera_blade', fin, 'paint', True); add('Fender/camera_lens', place(rbox([0, 0, 0], [.0045, .0045, .003], .002, 3), (b+c_)/2+o*.009, (a-(b+c_)/2)), 'lens', True)
    X_ = np.array([-.866, 0, .440]); N_ = np.array([-1, 0, .06]); N_ /= np.linalg.norm(N_); raw('BumperFront/plate', place(rbox([0, 0, 0], [.156, .079, .010], .006, 4), X_-N_*.006, N_), 'plate'); raw('BumperFront/plate_script', script('side', CV.SCRIPT, frame=(X_+N_*.0045, np.array([0., -1, 0]), np.cross(N_, [0., -1, 0]), .235), w=.0022), 'plate_text')
    X_ = np.array([float(SH.tail_x(0, .33))+.002, 0, .335]); raw('BumperRear/plate', place(rbox([0, 0, 0], [.156, .079, .008], .006, 4), X_, [1, 0, 0]), 'plate'); raw('BumperRear/plate_script', script('side', CV.SCRIPT, frame=(X_+[.0085, 0, 0], np.array([0., 1, 0]), np.array([0., 0, 1]), .235), w=.0022), 'plate_text')
    sc = script('side', CV.SCRIPT); P['Door/script_R'] = (sc, 'decal'); k = sc.v.copy(); xm = (k[:, 0].min()+k[:, 0].max()); m = sc.mirror(); m.v[:, 0] = xm-m.v[:, 0]; m.n[:, 0] *= -1; m.f = m.f[:, ::-1]
    f = SH.field(*np.stack([m.v[:, 0], -m.v[:, 1], m.v[:, 2]])); h = nrm(np.abs(m.v)*[np.sign(m.v[0, 0]) if 0 else 1, 1, 1]); f0 = SH.field(*sc.v.T); m.v -= (h*[1, -1, 1])*(f-f0)[:, None]; P['Door/script_L'] = (m, 'decal')
    ts = []
    for st in CV.SCRIPT:
        q = resample(np.array(st, float), 24); yv = (q[:, 0]-1178)*.52/250; xv = 3.18+(q[:, 1]-1108)*.52/250; zv = SH.top(xv, yv); pp = np.stack([xv, yv, zv], 1); nn = nrm(np.abs(pp))*np.stack([0*yv+1, np.where(yv < 0, -1., 1), 0*yv+1], 1); f = field(*pp.T); ts.append(tube(pp-nn*(f-.0012)[:, None], 0.0078, 6, squash=(1, .10), up=nn))
    raw('Hatch/script', merge(ts), 'decal')
    w0 = hit('front', [(500, 338.5), (585, 336.0), (640, 331)]); w0[:, 1] *= [1, 1, -1]; w0 = w0*[1, 1, 1]; bl = CV.smooth(w0, 30); bl = bl[np.isfinite(bl).all(1)]; raw('Windscreen/wiper_blade', tube(bl+[-.004, 0, .010], .006, 8, squash=(1, 1.4)), 'black_plastic'); raw('Windscreen/wiper_arm', tube(CV.smooth([bl[0]+[-.03, 0, .004], bl[8]+[-.012, 0, .018], bl[17]+[-.006, 0, .020]], 16), .0065, 8, squash=(1.5, .7)), 'black_plastic')
    # ---- wheel-house liners
    for k, (cx, cz, r_) in enumerate(ARCH):
        th = np.linspace(-.50, np.pi+.50, 60); yo = .765; m = grid(np.stack([np.stack([cx+(r_+.004)*np.cos(th), np.full(60, yy_), cz+(r_+.004)*np.sin(th)], 1) for yy_ in (.52, .60, .70, yo)], 1)); m = m if (m.n*(m.v-[cx, 0, cz])).sum() < 0 else m.flip(); d = lathe([(.0001, .52), (r_+.004, .52)], 60); d.v += [cx, 0, cz]; d = d if d.n[:, 1].mean() > 0 else d.flip(); d = d.split(.17-d.v[:, 2])[0]; add(('Fender/liner', 'Body/rear_liner')[k], merge([m, d]), 'liner', True)
    return P, SKIN
if __name__ == '__main__':
    p, _ = build(.02); print(len(p), sum(len(m.f) for m, _ in p.values())); [print(n, len(m.f), m.v.min(0).round(2), m.v.max(0).round(2)) for n, (m, _) in p.items() if not n.endswith('_L')]
