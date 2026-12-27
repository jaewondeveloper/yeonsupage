"""Wheels, cabin, structure, battery, front drive unit and suspension."""
import numpy as np, curves as CV, shape as SH
from kit import *
from body import add, raw, P, hit, path, reg
from shape import WB, RF, RR, nrm
from opening import REG
B = lambda c, h, r=.012, n=4, ry=0, rx=0, rz=0: rbox(c, h, r, n, rot(2, rz)@rot(1, ry)@rot(0, rx))
def rev(prof, seg=96):
    """closed profile (r, y) spun about the axle, facing outwards"""
    p = np.array(prof, float); p = np.vstack([p, p[:1]]); m = lathe(p, seg); th = np.linspace(0, 1, len(p)-1, endpoint=False); a = p[:-1]; q = np.roll(a, -1, 0); area = (a[:, 0]*q[:, 1]-q[:, 0]*a[:, 1]).sum()
    c = a.mean(0); v = m.v.reshape(len(p), seg, 3); n = m.n.reshape(len(p), seg, 3); test = v+n*1e-3; r = np.hypot(test[:, 0, 0], test[:, 0, 2]); r0 = np.hypot(v[:, 0, 0], v[:, 0, 2]); e = q-a; e = np.vstack([e, e[:1]]); nn = np.stack([e[:, 1], -e[:, 0]], 1)*np.sign(area); s = ((r-r0)*nn[:, 0]+(test[:, 0, 1]-v[:, 0, 1])*nn[:, 1]).sum(); return m if s > 0 else m.flip()
def crease(m, ang=40):
    """hard edges for machined profiles"""
    v = m.v[m.f]; f = np.cross(v[:, 1]-v[:, 0], v[:, 2]-v[:, 0]); f /= np.maximum(np.linalg.norm(f, axis=1), 1e-12)[:, None]; n = m.n[m.f].copy(); bad = (n*f[:, None]).sum(2) < np.cos(np.radians(ang)); n = np.where(bad[..., None], f[:, None], n); return Mesh(v.reshape(-1, 3), n.reshape(-1, 3), np.arange(len(v)*3).reshape(-1, 3))
def wheel(R, W, rc, rs):
    """tyre with grooves, flush disc cover (dish, step, outer ring, centre cap), rim, brake"""
    h = W/2; o = {}; t = [(rc-.012, h-.016), (rc-.004, h-.004)]+[(rc+(R-.022-rc)*u, h-.002+.004*np.sin(np.pi*u)) for u in np.linspace(.12, .85, 6)]+[(R-.014, h-.010), (R-.004, h-.022)]
    for y in (.062, .022, -.022, -.062): t += [(R-.0005, y*W/.215+.0045), (R-.0075, y*W/.215+.0035), (R-.0075, y*W/.215-.0035), (R-.0005, y*W/.215-.0045)]
    t += [(R-.004, -h+.022), (R-.014, -h+.010), (rc+.02, -h+.002), (rc-.03, -h+.012), (rc-.03, h-.03)]; o['tyre'] = (crease(rev(t, 120)), 'rubber')
    y0 = h+.002; c = [(.0005, y0+.010), (.012, y0+.0092), (.0195, y0+.006), (.0245, y0-.003), (.032, y0-.0095), (.047, y0-.0115)]+[(r, y0-.0115+.0015*np.sin(np.pi/2*(r-.045)/(rs-.045))) for r in np.linspace(.07, rs-.004, 9)]+[(rs, y0-.0095), (rs+.010, y0-.0005), (rs+.020, y0+.0045), ((rs+rc)/2, y0+.0072), (rc-.012, y0+.0035), (rc-.003, y0+.0005), (rc, y0-.004), (rc-.002, y0-.012), (rs, y0-.018), (.0005, y0-.018)]
    o['cover'] = (crease(rev(c, 144), 32), 'wheel_gold'); o['cap'] = (crease(rev([(.0005, y0+.0118), (.009, y0+.0112), (.0125, y0+.008), (.0125, y0+.004), (.0005, y0+.004)], 48)), 'cap_silver')
    ri = rc-.035; o['rim'] = (crease(rev([(ri, h-.03), (ri+.012, h-.024), (ri+.012, -h+.03), (ri-.002, -h+.03), (ri-.012, 0)], 96)), 'rim_dark')
    sp = [rbox([0, .045, 0], [.018, .010, ri/2-.02], .006, 3) for _ in range(10)]
    for i, s in enumerate(sp): s.v[:, 2] += ri/2+.02; Q_ = rot(1, 36*i); s.v = s.v@Q_.T; s.n = s.n@Q_.T
    o['spokes'] = (merge(sp+[crease(rev([(.0005, .058), (.062, .055), (.066, .045), (.066, .025), (.0005, .025)], 48))]), 'rim_dark')
    o['disc'] = (crease(rev([(.075, .022), (.165, .022), (.165, .013), (.165, .009), (.165, 0), (.075, 0)], 96)), 'steel'); cal = grid(np.stack([np.stack([r*np.cos(np.linspace(-.45, .45, 16)), np.full(16, y), r*np.sin(np.linspace(-.45, .45, 16))], 1) for r, y in ((.10, -.03), (.10, .05), (.178, .05), (.186, .04), (.186, -.02), (.178, -.03))], 1), False, True); cc = cal.v.mean(0); o['caliper'] = (cal if (cal.n*(cal.v-cc)).sum() > 0 else cal.flip(), 'caliper'); return o
WHEELS = {}
def build(skin):
    for k, a in (('F', (RF, .215, .311, .236)), ('R', (RR, .225, .328, .258))): WHEELS[k] = wheel(*a)
    # ---- cabin
    import cabin; cabin.build(add, raw)
    def inside(n, d):
        """inner skin of a panel; faces that fold back out at tight edges are dropped"""
        m = P[n][0].moved(-d); f = SH.field(*m.v.T); return Mesh(m.v, m.n, m.f[(f[m.f] < -.72*d).all(1)]).compact().flip()
    raw('Hood/inner_panel', inside('Hood/skin', .022), 'frame')
    
    # ---- structure
    F = lambda n, p, r=.026, sq=(1, 1), k=10, sm=True, **kw: add('Frame/'+n, tube(CV.smooth(p, 40) if sm and len(p) > 2 else np.array(p, float), r, k, squash=sq, **kw), 'frame', True)
    def ins(v, pts, d, n=40): p = path(v, pts, n); return p-nrm(p)*d
    rail = ins('side', CV.smooth([(1060, 812), (960, 812), (838, 824), (720, 842)]), .027, 20); rail = rail[np.argsort(rail[:, 0])]; ye_ = REG['ye']; AP = np.array([[.37, .72, .50], [.390, .718, .74]]+[[x, float(ye_(x))+.032, float(SH.top(x, float(ye_(x))+.032))-.034] for x in (.60, .80, .98)]+[rail[0]])
    for _ in range(12): f_ = SH.field(*AP[2:5].T); AP[2:5] -= nrm(AP[2:5])*np.maximum(f_+.027, 0)[:, None]          # stays under the skin
    F('a_pillar', AP, .016); F('roof_rail', rail[rail[:, 0] < 2.12], .017); yv = np.linspace(.4, .98, 600); skin_y = lambda x, z: float(yv[(SH.field(np.full(600, x), yv, np.full(600, z)) < 0).nonzero()[0].max()]); rail = rail[rail[:, 0] < 2.10]; cr = np.array([[x, skin_y(x, z)-.058, z] for x in (2.26, 2.42, 2.60, 2.80, 3.00, 3.18) for z in [float(SH.top(x, SH.ridge(np.array([x]))[0]))-.126]]); F('c_rail', np.vstack([rail[-1], cr, [3.215, .705, .700], [3.200, .660, .480]]), .021)                # rear rail, between skin and boot lining
    F('b_pillar', [[1.92, .515, 1.225], [1.93, .610, 1.03], [1.87, .690, .82], [1.80, .765, .50], [1.78, .765, .27]], .030, (1.2, .8)); F('rocker', [[.45, .715, .240], [2.26, .715, .240]], .042, (.9, 1.1), 12); add('Door/impact_beam', tube(np.array([[.50, .818, .42], [1.66, .818, .52]]), .014, 10), 'frame', True)
    
    raw('Frame/cross_front', tube(np.array([[.42, -.74, .25], [.42, .74, .25]]), .030, 10), 'frame'); raw('Frame/cowl_beam', tube(np.array([[.40, y, .76+.02*(1-(y/.72)**2)] for y in np.linspace(-.72, .72, 20)]), .028, 10), 'frame'); raw('Frame/roof_header', tube(np.array([[1.15-.10*(1-(y/.54)**2), y, float(SH.top(1.15-.10*(1-(y/.54)**2), y))-.0205] for y in np.linspace(-.54, .54, 20)]), .012, 10, squash=(1.4, .7)), 'frame'); raw('Frame/roof_bow', tube(np.array([[2.085, y, 1.262-.05*(y/.56)**2] for y in np.linspace(-.56, .56, 20)]), .020, 10, squash=(1.4, .8)), 'frame'); raw('Frame/seat_cross', merge([tube(np.array([[x, -.74, .222], [x, .74, .222]]), .020, 8, squash=(1.3, .7)) for x in (1.12, 1.62)]), 'frame'); raw('Frame/dash_panel', B([.43, 0, .50], [.012, .70, .25], .01, 3, -8), 'frame')
    F('front_rail', [[.42, .46, .30], [.10, .47, .40], [-.35, .46, .42], [-.62, .44, .40]], .036, (.8, 1.2)); F('upper_rail', [[.38, .70, .74], [.05, .68, .74], [-.35, .60, .62], [-.58, .50, .50]], .022); raw('Frame/front_beam', tube(np.array([[-.70+.10*(y/.56)**2, y, .40] for y in np.linspace(-.56, .56, 24)]), .038, 10, squash=(.6, 1.3)), 'alu'); add('Frame/crash_can', B([-.645, .44, .40], [.035, .032, .042], .008, 3), 'alu', True)
    t = [[r*np.cos(a), r*np.sin(a)] for a in np.linspace(0, 2*np.pi, 32, endpoint=False) for r in (1,)]; tw = lambda x, z, r0: Mesh((lambda m: m.v[:, [0, 2, 1]])(lathe([(r0+.02, -.14), (r0, .0), (r0-.012, .010), (.022, .012)], 40)), (lambda m: m.n[:, [0, 2, 1]])(lathe([(r0+.02, -.14), (r0, .0), (r0-.012, .010), (.022, .012)], 40)), lathe([(r0+.02, -.14), (r0, .0), (r0-.012, .010), (.022, .012)], 40).f[:, ::-1])
    for n, x, y, z in (('front_tower', .05, .535, .735), ('rear_tower', WB+.03, .535, .80)): m = tw(0, 0, .075); m = m if (m.n[:, 2]*(m.v[:, 2] > -.001)).sum() > 0 else m.flip(); m.v += [x, y, z]; add('Frame/'+n, m, 'cast', True)
    F('rear_rail', [[2.20, .60, .26], [2.40, .50, .44], [2.85, .48, .50], [3.38, .50, .46]], .036, (.8, 1.2)); raw('Frame/rear_beam', tube(np.array([[3.45-.10*(y/.56)**2, y, .42] for y in np.linspace(-.56, .56, 24)]), .036, 10, squash=(.6, 1.3)), 'alu'); raw('Frame/rear_casting', merge([B([2.42, 0, .42], [.035, .50, .05], .02, 3), B([2.95, 0, .435], [.035, .48, .04], .02, 3), B([2.68, 0, .445], [.27, .035, .02], .01, 3)]), 'cast'); raw('Frame/rear_bulkhead', B([2.02, 0, .55], [.010, .68, .30], .008, 3, 12), 'frame')
    # ---- battery and drive
    raw('Battery/case', B([1.35, 0, .179], [.83, .60, .034], .012, 3), 'alu'); raw('Battery/lid', B([1.35, 0, .214], [.82, .59, .004], .003, 2), 'frame')
    for i in range(4): raw(f'Battery/module_{i+1}', merge([B([.72+.42*i, y, .186], [.19, .135, .022], .004, 2) for y in (-.435, -.145, .145, .435)]), 'cell')
    cy = lambda c, r, h, k=48, e=.012: (lambda m: Mesh(m.v+np.array(c), m.n, m.f))(crease(rev([(.0005, h), (r-e, h), (r, h-e), (r, -h+e), (r-e, -h), (.0005, -h)], k)))
    raw('Drive/motor', cy([.04, .10, .345], .118, .145), 'cast'); raw('Drive/motor_fins', merge([cy([.04, y, .345], .124, .004, 48, .002) for y in np.linspace(-.01, .21, 9)]), 'cast'); raw('Drive/gearbox', merge([cy([.04, -.11, .345], .125, .055), cy([-.06, -.11, .315], .085, .050)]), 'alu'); raw('Drive/inverter', B([.05, .06, .500], [.13, .16, .042], .014, 3), 'alu'); raw('Drive/hv_cable', tube(CV.smooth([[.16, .10, .50], [.26, .10, .46], [.34, .08, .34], [.50, .06, .25]], 24), .013, 8), 'cable_orange')
    add('Drive/half_shaft', tube(np.array([[0, .20, .35], [0, .66, .352]]), .015, 12), 'steel', True); add('Drive/cv_boot', merge([cy([0, y, .351], r, .012, 24, .004) for y, r in ((.21, .052), (.235, .044), (.26, .036), (.62, .036), (.60, .032))]), 'hose', True)
    raw('Drive/subframe', merge([B([-.24, 0, .245], [.03, .42, .020], .01, 3), B([.28, 0, .245], [.03, .42, .020], .01, 3)]+[B([.02, s*.40, .245], [.27, .028, .022], .01, 3) for s in (-1, 1)]), 'cast')
    raw('Cooling/radiator', B([-.585, 0, .345], [.020, .40, .095], .006, 3, -6), 'black_plastic'); raw('Cooling/radiator_core', merge([B([-.606, 0, z], [.0012, .385, .0018], .0006, 1) for z in np.linspace(.262, .428, 26)]), 'alu'); raw('Cooling/fan_shroud', B([-.535, 0, .345], [.022, .30, .10], .015, 3, -6), 'black_plastic'); raw('Cooling/hub', cy([0, 0, 0], .045, .012, 32), 'black_plastic'); m = P['Cooling/hub'][0]; raw('Cooling/hub', Mesh(m.v[:, [1, 0, 2]]+[-.506, 0, .345], m.n[:, [1, 0, 2]], m.f[:, ::-1]), 'black_plastic')
    raw('Cooling/hoses', merge([tube(CV.smooth(p, 24), .014, 8) for p in ([[-.54, .30, .42], [-.40, .32, .50], [-.20, .24, .54], [-.08, .12, .52]], [[-.54, -.30, .28], [-.42, -.30, .36], [-.25, -.24, .50], [-.12, -.16, .56]])]), 'hose')
    raw('Bay/heat_pump', B([-.22, -.20, .570], [.115, .13, .055], .02, 4), 'black_plastic'); raw('Bay/coolant_bottle', B([-.22, .26, .595], [.085, .085, .060], .030, 4), 'bottle'); m = cy([0, 0, 0], .024, .012, 24, .004); up = lambda m, p: Mesh(m.v[:, [0, 2, 1]]+np.array(p), m.n[:, [0, 2, 1]], m.f[:, ::-1]); raw('Bay/coolant_cap', up(m, [-.22, .26, .665]), 'cap_blue'); raw('Bay/lv_battery', B([.20, -.34, .640], [.085, .11, .055], .010, 3), 'interior_dark'); raw('Bay/lv_cover', B([.20, -.34, .698], [.080, .105, .004], .003, 2), 'frame'); raw('Bay/washer_bottle', B([.18, .46, .64], [.055, .07, .07], .025, 4), 'bottle'); raw('Bay/washer_cap', up(m, [.18, .46, .722]), 'cap_blue'); raw('Bay/brake_unit', merge([B([.26, .18, .640], [.055, .055, .050], .012, 3), B([.17, .18, .635], [.045, .035, .030], .010, 3)]), 'alu'); raw('Bay/computer', B([.31, -.08, .690], [.030, .13, .075], .008, 3, -10), 'alu')
    # ---- suspension
    def coil(x, y, z0, z1, r=.052, n=6): t = np.linspace(0, 1, 150); return tube(np.stack([x+r*np.cos(2*np.pi*n*t), y+r*np.sin(2*np.pi*n*t), z0+(z1-z0)*t], 1), .0068, 7)
    for n, x, z, top in (('front', .0, RF, .735), ('rear', WB, RR, .800)):
        add(f'Suspension/{n}_spring', coil(x+.03, .555, top-.25, top-.03), 'spring', True); add(f'Suspension/{n}_damper', merge([tube(np.array([[x+.02, .575, z-.02], [x+.03, .556, top-.16]]), .024, 14), tube(np.array([[x+.03, .556, top-.16], [x+.03, .555, top]]), .010, 10)]), 'black_plastic', True)
        add(f'Suspension/{n}_lower_arm', merge([tube(np.array([[x-.17, .38, .25], [x-.01, .64, z-.105]]), .017, 8, squash=(1.5, .8)), tube(np.array([[x+.19, .38, .25], [x+.01, .64, z-.105]]), .017, 8, squash=(1.5, .8))]), 'alu', True); add(f'Suspension/{n}_upper_arm', tube(np.array([[x+.12, .40, z+.12], [x, .62, z+.12]]), .014, 8), 'alu', True); add(f'Suspension/{n}_knuckle', merge([B([x, .640, z], [.045, .018, .125], .014, 3), cy([x, .655, z], .055, .025, 32)]), 'cast', True); add(f'Suspension/{n}_link', tube(np.array([[x-.13, .36, z-.02], [x-.12, .63, z-.02]]), .009, 8), 'steel', True)
        raw(f'Suspension/{n}_antiroll', tube(CV.smooth([[x-.02, -.60, z-.06], [x+.20, -.52, .27], [x+.23, 0, .27], [x+.20, .52, .27], [x-.02, .60, z-.06]], 50), .010, 8), 'steel')
    raw('Underbody/front_tray', B([-.30, 0, .186], [.33, .52, .005], .004, 2), 'black_plastic'); raw('Underbody/rear_tray', B([2.75, 0, .205], [.52, .42, .005], .004, 2, -3), 'black_plastic'); raw('Underbody/diffuser', merge([B([3.28, y, .235], [.13, .006, .035], .003, 2, -8) for y in (-.30, -.10, .10, .30)]), 'black_plastic')
    return P
