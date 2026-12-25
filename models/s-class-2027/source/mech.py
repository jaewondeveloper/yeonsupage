"""Everything under the skin: body-in-white frame, V8, cooling, driveline, suspension, exhaust, trunk."""
import numpy as np
from shape import *
import parts as K
from parts import tube, lathe, rbox, merge, flat, grid, rot, resample, chaikin, place, star
A = lambda *p: np.array(p, float)
def add(n, m, mat, sides=False): K.add(n, m, mat, sides)
def mid(n, m, mat): K.raw(n, m, mat)
def beam(path, w, h, r=.18, up=(0, 0, 1)):
    """closed box-section member with chamfered corners, hard-surface shading"""
    p = np.asarray(path, float); t = np.gradient(p, axis=0); t /= np.linalg.norm(t, axis=1)[:, None]; up = np.broadcast_to(A(*up), p.shape)
    a = np.cross(up, t); a /= np.linalg.norm(a, axis=1)[:, None]; b = np.cross(t, a); c = r*min(np.min(w), np.min(h)); w = np.broadcast_to(w, len(p)); h = np.broadcast_to(h, len(p)); x, y = w/2, h/2
    rows = [(x-c, -y), (x, c-y), (x, y-c), (x-c, y), (c-x, y), (-x, y-c), (-x, c-y), (c-x, -y)]
    V = np.stack([p+a*x[:, None]+b*y[:, None] for x, y in rows], 1); n, k = V.shape[:2]; F = []
    for i in range(n-1):
        for j in range(k): u, v = i*k+j, i*k+(j+1) % k; F += [[u, v, u+k], [v, v+k, u+k]]
    F += [[0, j+1, j] for j in range(1, k-1)]+[[(n-1)*k, (n-1)*k+j, (n-1)*k+j+1] for j in range(1, k-1)]
    m = flat(V.reshape(-1, 3), F); vol = (m.v[::3]*np.cross(m.v[1::3], m.v[2::3])).sum(); return m if vol > 0 else m.flip()
def smooth(p, n=24, it=2): return resample(chaikin(p, it, closed=False), n)
def cyl(p0, p1, r, seg=28, r1=None, bev=.0):
    """solid cylinder / cone p0->p1"""
    p0, p1 = A(*p0), A(*p1); L = np.linalg.norm(p1-p0); r1 = r if r1 is None else r1; b = min(bev or .08*r, L*.3)
    return turned(p0, p1, [(1e-5, 0), (r-b, 0), (r, b), (r1, L-b), (r1-b, L), (1e-5, L)], seg)
def turned(p0, p1, prof, seg=32):
    """revolved profile (r, distance along axis), split-shaded per ring"""
    p0, p1 = A(*p0), A(*p1); d = (p1-p0)/np.linalg.norm(p1-p0); ref = A(0, 0, 1) if abs(d[2]) < .9 else A(1, 0, 0); u = np.cross(ref, d); u /= np.linalg.norm(u); v = np.cross(d, u); th = np.linspace(0, 2*np.pi, seg, endpoint=False); ms = []
    c = np.cos(th)[:, None]*u+np.sin(th)[:, None]*v
    for (r0, h0), (r1, h1) in zip(prof[:-1], prof[1:]):
        P_ = np.stack([p0+d*h0+c*r0, p0+d*h1+c*r1]); n = c*(h1-h0)-d*(r1-r0); n /= np.maximum(np.linalg.norm(n, axis=1), 1e-9)[:, None]; i = np.arange(seg); j = (i+1) % seg
        ms.append(Mesh(P_.reshape(-1, 3), np.vstack([n, n]), np.vstack([np.stack([i, j, seg+i], 1), np.stack([j, seg+j, seg+i], 1)])))
    return merge(ms)
box = lambda c, h, r=.012, R=None, n=3: rbox(c, h, r, n, R)
def cloned(m, d): return Mesh(m.v+A(*d), m.n, m.f)
def hexbolt(p, d, r=.006): return turned(p, A(*p)+A(*d)*.006, [(1e-5, .006), (r, .006), (r, 0), (1.7*r, 0), (1.7*r, -.0015)][::-1], 6)

def inset(x, z, d):
    """points on the body side at (x,z), pushed d inwards along the surface normal"""
    p = np.stack([x, side_y(x, z), z], 1); return p-K.nrm(p)*d
def frame():
    f = 'frame'
    add('Frame/front_rail', beam(smooth([(-.66,.47,.50),(.20,.47,.50),(.52,.45,.40),(.74,.42,.255),(1.10,.42,.235)], 30, 3), .07, .11), f, True)
    add('Frame/front_crash_box', merge([beam([(-.755,.47,.50),(-.72,.47,.50),(-.69,.47,.50),(-.665,.47,.50)], [.085,.075,.085,.075], [.125,.115,.125,.115]), box([-.662,.47,.50], [.005,.06,.08], .004)]), 'alu', True)
    y = np.linspace(-.60, .60, 30); add_x = nose_x(np.abs(y), 0*y+.50)
    mid('Frame/front_bumper_beam', beam(np.stack([np.maximum(add_x+.105, -.775), y, 0*y+.50], 1), .045, .10), 'alu')
    add('Frame/upper_apron', beam(smooth([(-.62,.60,.62),(-.35,.65,.745),(.10,.69,.825),(.60,.74,.875)], 24), .05, .06), f, True)
    add('Frame/strut_tower', merge([turned([.02,.60,.60], [.02,.60,.90], [(.115,0),(.105,.18),(.098,.245),(.085,.262),(.030,.266),(.028,.255)], 40)]+[hexbolt([.02+.060*np.cos(a),.60+.060*np.sin(a),.865], [0,0,1]) for a in np.arange(3)*2.094+.5]), 'alu', True)
    mid('Frame/radiator_support', merge([beam([(-.56,-.56,.715),(-.61,-.3,.745),(-.61,.3,.745),(-.56,.56,.715)], .045, .035), beam([(-.60,-.50,.225),(-.60,0,.225),(-.60,.50,.225)], .05, .04)]+[beam([(-.60,s*.42,.24),(-.61,s*.42,.50),(-.61,s*.42,.76)], .035, .03, up=(1,0,0)) for s in (-1,1)]), f)
    x = np.linspace(.60, 2.70, 30); add('Frame/rocker_beam', merge([beam(np.stack([x, side_y(x, 0*x+.27)-.085, 0*x+.262], 1), .095, .11)]), f, True)
    # pillars follow the real outer surface
    ap = smooth([(.70,.31),(.70,.60),(.72,.92),(.80,1.035),(1.02,1.190),(1.30,1.350),(1.50,1.425)], 34); add('Frame/a_pillar', beam(inset(*ap.T, .056), np.linspace(.070,.042,34), np.linspace(.10,.042,34), up=(0, 1, 0)), f, True)
    rr = smooth([(1.50,1.425),(1.80,1.452),(2.10,1.462),(2.50,1.450),(2.80,1.424),(3.02,1.372)], 28); add('Frame/roof_rail', beam(inset(*rr.T, .050),   .046, .042, up=(0, 1, 0)), f, True)
    cp = smooth([(3.02,1.372),(3.20,1.300),(3.40,1.180),(3.50,1.070),(3.54,.90)], 24); add('Frame/c_pillar', beam(inset(*cp.T, .062), .06, np.linspace(.045,.085,24), up=(0, 1, 0)), f, True)
    add('Frame/rear_quarter_brace', beam(smooth([(3.55,.78,.90),(3.58,.70,.80),(3.60,.56,.62),(3.58,.48,.50)], 18), .07, .05, up=(1,0,0)), f, True)
    bz = np.linspace(.31, 1.425, 24); add('Frame/b_pillar', beam(np.stack([K.BX(bz), side_y(K.BX(bz), bz)-.100, bz], 1), .055, np.interp(bz, [.31,.45,1.0,1.42], [.15,.12,.10,.075]), up=(0, 1, 0)), f, True)
    bows = []
    for i, xx in enumerate((1.44, 2.09, 2.87)):
        y = np.linspace(-.56, .56, 20); mid(f'Frame/roof_bow_{i+1}', beam(np.stack([0*y+xx, y, top_z(0*y+xx, np.abs(y))-.030], 1), .055, .020), f)
    def pan(x0, x1, z, y1, y0=.13):
        X, Y = np.meshgrid(np.linspace(x0, x1, 46), np.linspace(y0, y1, 40), indexing='ij'); u = np.abs(((Y-y0)/(y1-y0)*3) % 1-.5)*2; e = np.minimum(1, np.minimum(X-x0, x1-X)/.09)
        m = grid(np.stack([X, Y, z+.010*sstep(u, .35, .6)*sstep(e, .3, 1)], 2)); m = m if m.n[:, 2].mean() > 0 else m.flip(); return merge([m, m.moved(-.002).flip()])
    add('Frame/floor_front', pan(.75, 1.86, .245, .79), f, True); add('Frame/floor_rear', pan(1.86, 2.74, .245, .80), f, True)
    a = np.linspace(0, np.pi, 18); X = np.linspace(.62, 2.95, 24); V = np.stack([np.repeat(X[:, None], 18, 1), np.repeat(.14*np.cos(a)[None], 24, 0), .245+np.repeat((.17*np.sin(a)**.7)[None], 24, 0)], 2); m = grid(V); m = m if m.n[:, 2].mean() > 0 else m.flip(); mid('Frame/tunnel', merge([m, m.moved(-.002).flip()]), f)
    for i, xx in enumerate((1.25, 1.88, 2.42)): add(f'Frame/seat_crossmember_{i+1}', beam([(xx,.15,.285),(xx,.45,.285),(xx,.78,.285)], .07, .055), f, True)
    mid('Frame/firewall', merge([box([.665, 0, .66], [.010, .70, .30], .008), beam([(.70,-.74,.93),(.70,0,.95),(.70,.74,.93)], .07, .06)]+[box([.650, y, .62], [.008, .02, .24], .006) for y in (-.5,-.25,.25,.5)]), f)
    mid('Frame/rear_bulkhead', merge([box([3.16, 0, .68], [.008, .60, .33], .007), beam([(3.15,-.62,1.0),(3.15,0,1.01),(3.15,.62,1.0)], .06, .05)]+[beam([(3.142,s*.52,.42),(3.142,0,.70),(3.142,-s*.52,.98)], .04, .012, up=(1,0,0)) for s in (-1,1)]), f)
    add('Frame/rear_rail', beam(smooth([(2.66,.52,.27),(2.86,.50,.33),(3.02,.47,.45),(3.30,.46,.485),(4.16,.46,.46)], 30, 3), .07, .10), f, True)
    add('Frame/rear_crash_box', beam([(4.16,.46,.46),(4.20,.46,.46),(4.24,.46,.46)], [.085,.075,.085], [.12,.11,.12]), 'alu', True)
    y = np.linspace(-.60, .60, 30); mid('Frame/rear_bumper_beam', beam(np.stack([tail_x(np.abs(y), 0*y+.50)-.115, y, 0*y+.50], 1), .045, .10), 'alu')
    for i, (xx, z) in enumerate(((3.42,.43),(4.10,.43))): mid(f'Frame/rear_crossmember_{i+1}', beam([(xx,-.44,z),(xx,0,z),(xx,.44,z)], .06, .05), f)
    # subframes
    mid('Frame/front_subframe', merge([beam(smooth([(-.26,-.44,.27),(-.24,-.2,.235),(-.24,.2,.235),(-.26,.44,.27)], 16), .08, .05), beam(smooth([(.30,-.44,.27),(.28,-.2,.235),(.28,.2,.235),(.30,.44,.27)], 16), .08, .05)]+[beam([(-.34,s*.42,.28),(0,s*.40,.255),(.38,s*.42,.28)], .06, .055) for s in (-1,1)]), 'alu')
    mid('Frame/rear_subframe', merge([beam([(2.98,-.42,.35),(2.98,0,.33),(2.98,.42,.35)], .07, .055), beam([(3.46,-.42,.35),(3.46,0,.33),(3.46,.42,.35)], .07, .055)]+[beam([(2.92,s*.38,.36),(3.2,s*.35,.33),(3.54,s*.38,.36)], .06, .055) for s in (-1,1)]), 'alu')
    # painted engine-bay side aprons
    X = np.linspace(-.52, .64, 20); yy = np.linspace(0, 1, 8); V = np.stack([np.repeat(X[:, None], 8, 1), .520+.13*np.repeat(yy[None], 20, 0)**3+.03*np.repeat((X[:, None]+.6)/1.24, 8, 1), np.repeat(yy[None], 20, 0)*(.36+.19*np.repeat((X[:, None]+.6)/1.24, 8, 1))+.40], 2); m = grid(V); m = m if m.n[:, 1].mean() < 0 else m.flip(); add('Frame/inner_apron', merge([m, m.moved(-.003).flip()]), 'paint', True)

def engine():
    cz = .36
    mid('Engine/block', merge([box([.02,0,.44], [.26,.135,.10], .02), box([.02,0,.355], [.25,.115,.05], .015)]+[box([-.18+.10*k, s*.142, .43], [.008,.012,.085], .005) for k in range(5) for s in (-1,1)]), 'cast')
    mid('Engine/oil_pan', merge([box([.03,0,.275], [.24,.12,.045], .03), box([.14,0,.245], [.11,.10,.03], .02), cyl([.25,.03,.235], [.27,.03,.235], .010, 6)]), 'alu')
    for s, n in ((1,'R'), (-1,'L')):
        R = rot(0, -s*45); o = A(.02, 0, cz)
        L = lambda x, h, w=0: o+A(x, 0, 0)+R@A(0, w, h)
        mid('Engine/cylinder_bank_'+n, box(L(0,.215), [.25,.075,.085], .012, R), 'cast')
        mid('Engine/cylinder_head_'+n, merge([box(L(0,.335), [.255,.085,.038], .010, R)]+[cyl(L(-.19+.125*k,.335,s*.085), L(-.19+.125*k,.335,s*.105), .026, 24) for k in range(4)]), 'alu')
        mid('Engine/valve_cover_'+n, merge([box(L(0,.398), [.250,.078,.030], .022, R, 5)]+[box(L(-.20+.05*k,.429), [.006,.060,.004], .003, R) for k in range(9)]), 'engine_cover')
        mid('Engine/ignition_coils_'+n, merge([m for k in range(4) for m in (cyl(L(-.17+.115*k,.425,-s*.02), L(-.17+.115*k,.452,-s*.02), .016, 16), box(L(-.17+.115*k,.452,s*.012), [.016,.026,.010], .005, R))]), 'hose')
        mid('Engine/fuel_rail_'+n, merge([tube(np.stack([L(x,.36,-s*.098) for x in np.linspace(-.22,.22,6)]), .009, 10)]+[cyl(L(-.17+.115*k,.36,-s*.098), L(-.17+.115*k,.31,-s*.075), .0065, 12) for k in range(4)]), 'steel')
        man = [tube(smooth([L(-.17+.115*k,.335,s*.095), L(-.17+.115*k,.29,s*.150), A(.06+.03*k,s*.315,.40), A(.24,s*.300,.33)], 18), .019, 12) for k in range(4)]; mid('Engine/exhaust_manifold_'+n, merge(man), 'exhaust')
        # turbo in the hot V, snail housing + compressor
        c = A(.20, s*.085, .705); th = np.linspace(0, 1.75*np.pi, 40); mid('Engine/turbo_'+n, merge([tube(np.stack([0*th+c[0], c[1]+.048*np.cos(th), c[2]+.048*np.sin(th)], 1), np.linspace(.012,.027,40), 14, up=(1,0,0)), cyl(c-A(.03,0,0), c+A(.03,0,0), .036, 28), cyl(c-A(.10,0,0), c-A(.03,0,0), .022, 20), turned(c-A(.155,0,0), c-A(.09,0,0), [(.030,0),(.034,.004),(.034,.018),(.056,.030),(.056,.055),(.02,.062)], 32)]), 'cast')
        mid('Engine/charge_pipe_'+n, tube(smooth([(.045,s*.085,.705),(-.10,s*.11,.735),(-.25,s*.20,.735),(-.36,s*.33,.66),(-.46,s*.40,.55)], 30), .030, 16), 'alu')
    mid('Engine/intake_manifold', merge([box([-.08,0,.665], [.16,.075,.035], .025, None, 5)]+[tube(smooth([(-.18+.07*k,s*.05,.67),(-.18+.07*k,s*.13,.665),(-.18+.07*k,s*.17,.615)], 12), .020, 12) for k in range(4) for s in (-1,1)]), 'alu')
    mid('Engine/throttle_body', merge([cyl([-.30,0,.665], [-.235,0,.665], .036, 32), box([-.27,.045,.665], [.022,.022,.026], .006)]), 'cast')
    # front accessory drive: pulleys + belt
    pl = [(0,.355,.072),(0,.560,.045),(.155,.430,.034),(-.155,.435,.050),(-.085,.580,.026),(.095,.560,.028)]; gs = []
    for y, z, r in pl: gs.append(turned([-.300,y,z], [-.262,y,z], [(1e-5,.004),(.35*r,.004),(.4*r,.010),(.8*r,.010),(r*.9,.002),(r,0),(r-.003,.006),(r,.010),(r-.003,.014),(r,.018),(r-.003,.022),(r,.028),(.2*r,.034)], 40))
    mid('Engine/pulleys', merge(gs), 'steel')
    from scipy.spatial import ConvexHull
    a = np.linspace(0, 2*np.pi, 40); q = np.vstack([np.stack([y+(r+.003)*np.cos(a), z+(r+.003)*np.sin(a)], 1) for y, z, r in pl]); h = q[ConvexHull(q).vertices]; h = resample(np.vstack([h, h[:1]]), 121)[:-1]; mid('Engine/drive_belt', tube(np.stack([0*h[:, 0]-.287, h[:, 0], h[:, 1]], 1), .012, 8, True, squash=(.2, 1), up=(1,0,0)), 'rubber')
    mid('Engine/alternator_isg', merge([cyl([-.262,.155,.43], [-.14,.155,.43], .058, 32)]+[box([-.20+.014*k,.155,.43], [.003,.061,.061], .003) for k in range(4)]), 'alu'); mid('Engine/ac_compressor', merge([cyl([-.262,-.155,.435], [-.10,-.155,.435], .052, 32), box([-.18,-.155,.49], [.04,.02,.015], .006)]), 'cast')
    # dress cover
    X, Y = np.meshgrid(np.linspace(-.29, .25, 40), np.linspace(-.235, .235, 40), indexing='ij'); u, v = (X+.02)/.27, Y/.235; Z = .838-.045*np.abs(v)**3-.030*np.abs(u)**4-.004*(1-sstep(np.abs(np.abs(v)-.55), .02, .06)); m = grid(np.stack([X, Y, Z], 2)); m = m if m.n[:, 2].mean() > 0 else m.flip(); m = m.split(sdpoly(m.v[:, 0], m.v[:, 1], chaikin([(-.28,-.17),(-.24,-.23),(.20,-.23),(.24,-.17),(.24,.17),(.20,.23),(-.24,.23),(-.28,.17)], 3)))[0]
    mid('Engine/top_cover', m.panel(.045, .005), 'engine_cover'); mid('Engine/cover_star', merge([place(star(.040,.12,.13,.0), [-.155,0,.838], [0,0,1], (1,0,0)), tube(np.array([[-.155+.044*np.cos(t), .044*np.sin(t), .839] for t in np.linspace(0,2*np.pi,48,endpoint=False)]), .0028, 8, True)]), 'chrome')
    mid('Engine/cover_ribs', merge([tube(np.stack([np.linspace(-.24,.20,14), 0*np.linspace(0,1,14)+s*(.150+.018*k), .838-.045*np.abs(0*np.linspace(0,1,14)+(.150+.018*k)/.235)**3-.030*np.abs((np.linspace(-.24,.20,14)+.02)/.27)**4+.001], 1), .0028, 6) for k in range(3) for s in (-1,1)]), 'chrome')
    mid('Engine/oil_filler_cap', merge([cyl([.20,.17,.80], [.20,.17,.835], .026, 12)]), 'hose'); mid('Engine/dipstick', merge([tube(smooth([(.10,-.27,.42),(.10,-.28,.62),(.08,-.262,.795)], 14), .005, 8), tube(np.array([[.08+.014*np.cos(t),-.262,.812+.014*np.sin(t)] for t in np.linspace(0,2*np.pi,20,endpoint=False)]), .004, 8, True, up=(0,1,0))]), 'cap_yellow')

def bay():
    # airboxes, reservoirs, electrics around the engine
    for s, n in ((1,'R'),(-1,'L')):
        mid('EngineBay/airbox_'+n, merge([box([-.36,s*.44,.745], [.115,.090,.055], .022, None, 5), box([-.36,s*.44,.796], [.105,.080,.010], .008)]+[box([-.44+.04*k,s*.44,.808], [.006,.066,.004], .003) for k in range(5)]+[box([-.36+dx,s*.44+dy,.790], [.010,.010,.014], .003) for dx in (-.10,.10) for dy in (-.088,.088)]), 'black_plastic')
        mid('EngineBay/intake_snorkel_'+n, tube(smooth([(-.47,s*.44,.745),(-.55,s*.42,.76),(-.62,s*.34,.785)], 14), .034, 14, squash=(1.5,.6)), 'black_plastic')
        q = smooth([(-.25,s*.44,.755),(-.10,s*.40,.775),(.05,s*.305,.745),(.09,s*.20,.715),(.05,s*.09,.705)], 60); mid('EngineBay/intake_duct_'+n, tube(q, .034+.0025*np.sin(np.linspace(0,60,60)), 16), 'hose')
        mid('EngineBay/air_mass_sensor_'+n, merge([cyl([-.245,s*.44,.755], [-.215,s*.432,.758], .041, 28), box([-.23,s*.436,.80], [.014,.014,.010], .004)]), 'alu')
    mid('EngineBay/coolant_reservoir', merge([box([.32,.52,.80], [.095,.085,.070], .035, None, 6), box([.32,.52,.80], [.097,.087,.003], .002)]), 'fluid'); mid('EngineBay/coolant_cap', cyl([.32,.52,.868], [.32,.52,.892], .029, 14), 'cap_blue')
    mid('EngineBay/washer_filler', merge([tube(smooth([(-.52,.55,.50),(-.52,.56,.70),(-.50,.53,.800)], 12), .017, 12)]), 'fluid'); mid('EngineBay/washer_cap', cyl([-.50,.53,.80], [-.499,.527,.820], .025, 14), 'cap_blue')
    mid('EngineBay/battery', merge([box([.40,-.33,.775], [.125,.085,.080], .010), box([.40,-.33,.858], [.127,.087,.008], .005)]), 'hose'); mid('EngineBay/battery_terminals', merge([cyl([.32,-.33+s*.05,.866], [.32,-.33+s*.05,.884], .010, 16) for s in (-1,1)]+[box([.33,-.33+s*.05,.880], [.024,.010,.006], .003) for s in (-1,1)]), 'steel')
    mid('EngineBay/fuse_box', merge([box([.30,-.56,.80], [.12,.060,.050], .012), box([.30,-.56,.854], [.124,.064,.008], .006)]+[box([.22+.04*k,-.56,.863], [.012,.045,.002], .002) for k in range(5)]), 'black_plastic')
    mid('EngineBay/brake_booster', merge([turned([.60,-.43,.74], [.44,-.43,.74], [(1e-5,0),(.10,0),(.115,.02),(.115,.05),(.10,.075),(.045,.085),(.030,.09),(.030,.17),(1e-5,.17)], 40)]), 'black_plastic'); mid('EngineBay/brake_fluid_reservoir', merge([box([.47,-.43,.815], [.060,.032,.030], .012, None, 4)]), 'fluid'); mid('EngineBay/brake_fluid_cap', cyl([.47,-.43,.843], [.47,-.43,.862], .022, 14), 'cap_yellow')
    mid('EngineBay/abs_unit', merge([box([.10,-.45,.56], [.05,.045,.05], .006), cyl([.10,-.45,.61], [.10,-.45,.67], .032, 24)]), 'alu')
    mid('EngineBay/strut_brace', merge([beam(smooth([(.02,-.56,.872),(.26,-.30,.880),(.34,0,.883),(.26,.30,.880),(.02,.56,.872)], 30), .035, .016), beam([(.60,-.40,.90),(.42,-.17,.885),(.33,-.03,.883)], .028, .014), beam([(.60,.40,.90),(.42,.17,.885),(.33,.03,.883)], .028, .014)]), 'alu')
    h = lambda p, r, n=26: tube(smooth(p, n), r, 12)
    mid('EngineBay/coolant_hoses', merge([h([(-.55,.30,.70),(-.42,.24,.70),(-.33,.10,.655),(-.28,.03,.60)], .019), h([(-.55,-.30,.33),(-.42,-.26,.36),(-.33,-.12,.44),(-.28,-.02,.52)], .021), h([(.23,.50,.76),(.10,.40,.69),(-.15,.33,.66),(-.40,.28,.70)], .010), h([(.40,.50,.74),(.52,.30,.70),(.64,.20,.62)], .013)]), 'hose')
    mid('EngineBay/hose_clamps', merge([cyl(p, A(*p)+A(*d)*.010, r, 24) for p, d, r in (((-.535,.297,.70),(1,-.3,0),.0215),((-.535,-.297,.333),(1,.2,.1),.0235),((-.30,.055,.63),(.4,-.5,-.6),.0215))]), 'steel')
    mid('EngineBay/ac_lines', merge([h([(-.12,-.17,.50),(-.05,-.36,.60),(.10,-.48,.72),(.45,-.62,.80),(.64,-.60,.78)], .007), h([(-.16,-.17,.50),(-.30,-.38,.60),(-.48,-.42,.66),(-.56,-.38,.68)], .006)]), 'alu')
    mid('EngineBay/brake_lines', merge([h([(.10+.012*k,-.45,.61),(.12+.012*k,-.52,.68),(.25,-.50+.01*k,.72),(.44,-.45+.01*k,.735)], .0028, 20) for k in range(4)]), 'copper')
    mid('EngineBay/wiring_loom', merge([h([(.30,-.50,.79),(.16,-.36,.80),(.02,-.29,.76),(-.20,-.29,.72),(-.32,-.20,.68)], .011), h([(.02,-.29,.76),(.24,-.20,.79),(.40,.05,.80),(.28,.26,.76),(.0,.29,.73),(-.2,.28,.71)], .009), h([(.40,-.25,.865),(.44,-.10,.86),(.50,.05,.84),(.62,.12,.80)], .008), h([(-.45,-.53,.76),(-.55,-.50,.74),(-.60,-.2,.79),(-.60,.25,.79),(-.55,.5,.74)], .008, 30)]), 'hose')
    mid('EngineBay/hood_latches', merge([m for s in (-1,1) for m in (box([-.60,s*.36,.795], [.022,.030,.012], .004), tube(np.array([[-.60,s*.36-.014,.80],[-.60,s*.36-.014,.822],[-.60,s*.36,.826],[-.60,s*.36+.014,.822],[-.60,s*.36+.014,.80]]), .004, 8, up=(1,0,0)))]), 'steel')
    add('EngineBay/hood_strut', merge([cyl([.50,.735,.915], [.18,.715,.880], .010, 16), cyl([.18,.715,.880], [.02,.705,.868], .005, 12)]), 'hose', True)
    # cooling pack
    def core(x, z0, z1, yw, pitch, t): return merge([box([x,0,(z0+z1)/2], [t*.6,yw,(z1-z0)/2], .002)]+[box([x,0,z], [t,yw,.0016], .001, None, 2) for z in np.arange(z0, z1, pitch)])
    mid('Cooling/condenser', core(-.700, .27, .72, .36, .011, .007), 'alu'); mid('Cooling/radiator', core(-.665, .25, .735, .385, .009, .014), 'alu')
    mid('Cooling/radiator_tanks', merge([box([-.665,s*.40,.49], [.022,.020,.25], .010) for s in (-1,1)]), 'black_plastic')
    sh = merge([tube(np.array([[-.625, c+.170*np.cos(a), .49+.170*np.sin(a)] for a in np.linspace(0,2*np.pi,64,endpoint=False)]), .012, 8, True, squash=(.6,1.8), up=(1,0,0)) for c in (-.185,.185)]+[box([-.628,0,z], [.010,.375,.018], .006) for z in (.275,.705)]+[box([-.612,c,.49], [.004,.160,.007], .003, rot(0, a)) for c in (-.185,.185) for a in (30,90,150)]); mid('Cooling/fan_shroud', sh, 'black_plastic')
    for c, n in ((-.185,'L'),(.185,'R')):
        bl = []
        for k in range(9):
            r = np.linspace(.035,.158,10)[:, None]; w = np.linspace(-1,1,6)[None]*np.interp(r, [.035,.158], [.016,.030]); a = 2*np.pi*k/9+1.8*(r-.035)+w/r; V = np.stack([-.628+.35*w*(1-2.5*r), c+r*np.cos(a), .49+r*np.sin(a)], 2); m = grid(V); bl += [m, m.flip()]
        mid('Cooling/fan_'+n, merge(bl+[cyl([-.640,c,.49], [-.602,c,.49], .040, 32)]), 'hose')
    add('Cooling/intercooler', core(-.52, .28, .44, .001, .012, .02) if False else merge([box([-.50,.575,.37], [.030,.050,.09], .006)]+[box([-.50,.575,.29+.011*k], [.033,.053,.0015], .001, None, 2) for k in range(15)]), 'alu', True)

def driveline():
    mid('Driveline/transmission', turned([.28,0,cz_], [1.10,0,.335], [(1e-5,0),(.175,0),(.178,.02),(.165,.06),(.135,.16),(.128,.17),(.128,.20),(.120,.205),(.118,.42),(.124,.425),(.124,.45),(.100,.46),(.085,.62),(.060,.64),(.052,.78),(.045,.80),(1e-5,.80)], 40), 'alu')
    mid('Driveline/transmission_ribs', merge([box([.62+.045*k,0,.35], [.004,.125,.110], .003) for k in range(5)]+[box([.62,0,.235], [.15,.10,.018], .012)]), 'cast')
    mid('Driveline/propshaft', merge([cyl([1.08,0,.335], [1.95,0,.325], .030, 28), cyl([1.98,0,.325], [2.98,0,.330], .030, 28), cyl([1.94,0,.325], [1.99,0,.325], .043, 28), cyl([1.06,0,.335], [1.10,0,.335], .052, 6), cyl([2.95,0,.33], [2.99,0,.33], .052, 6), box([1.965,0,.285], [.025,.09,.018], .008)]), 'steel')
    mid('Driveline/rear_differential', merge([turned([2.99,0,.335], [3.38,0,.345], [(1e-5,0),(.05,0),(.055,.06),(.095,.13),(.105,.20),(.10,.30),(.07,.36),(1e-5,.37)], 32), turned([3.216,-.17,.345], [3.216,.17,.345], [(1e-5,0),(.05,0),(.055,.03),(.085,.09),(.085,.25),(.055,.31),(.05,.34),(1e-5,.34)], 32)]+[box([3.365+.0*k,-.05+.025*k,.345], [.010,.003,.07], .003) for k in range(5)]), 'cast')
    mid('Driveline/front_differential', merge([turned([0.02,-.27,.30], [0.02,-.13,.30], [(1e-5,0),(.045,0),(.05,.03),(.07,.05),(.07,.11),(.045,.14),(1e-5,.14)], 28), cyl([.08,-.17,.30], [.60,-.12,.315], .017, 20)]), 'cast')
    def shaft(x, y0, z0, s): 
        b = lambda y, d: turned([x,y,z0], [x,y+d*.075,z0], [(.040,0),(.040,.015),(.034,.020),(.037,.027),(.029,.033),(.032,.040),(.023,.046),(.026,.053),(.016,.060),(.016,.075)], 24)
        return merge([cyl([x,y0,z0], [x,.70,ZW], .014, 18), b(y0, 1), (lambda m: Mesh(m.v*A(1,-1,1)+A(0,1.40,ZW-z0), m.n*A(1,-1,1), m.f[:, ::-1]))(b(.70, 1))])
    add('Driveline/half_shaft_front', shaft(.02, .28, .315, 1), 'steel', True); add('Driveline/half_shaft_rear', shaft(3.216, .18, .345, 1), 'steel', True)
    mid('Driveline/fuel_tank', merge([box([2.88,s*.30,.345], [.17,.17,.075], .035, None, 5) for s in (-1,1)]+[box([2.88,0,.385], [.15,.30,.030], .02)]), 'hose'); mid('Driveline/battery_48v', merge([box([3.80,-.30,.40], [.14,.10,.07], .012), box([3.80,-.30,.473], [.12,.08,.006], .004)]), 'alu')
cz_ = .355
def suspension():
    for n, x, d in (('Front', 0., 1), ('Rear', WB, -1)):
        a = 'Suspension/'+n.lower()+'_'
        add(a+'knuckle', merge([box([x+.01,.725,ZW], [.040,.022,.085], .014), beam(smooth([(x+.01,.725,ZW+.07),(x+.025,.70,ZW+.17),(x+.03,.665,ZW+.245)], 12), .035, .030, up=(1,0,0)), cyl([x,.70,ZW], [x,.775,ZW], .055, 32), beam([(x-.10,.71,ZW-.03),(x-.05,.72,ZW-.02),(x,.725,ZW)], .025, .03)]), 'alu', True)
        def arm(p, q, w=.032, h=.024, bush=.022): return [beam(smooth([p, (A(*p)+A(*q))/2+A(0,0,.010), q], 12), [w]*12, h), cyl(A(*p)-A(.024,0,0), A(*p)+A(.024,0,0), bush, 20), cyl(A(*q)-A(0,0,.016), A(*q)+A(0,0,.020), .019, 20)]
        z0 = .285
        add(a+'lower_arm', merge(arm((x-.16,.40,z0), (x-.01,.70,.262))+arm((x+.17,.40,z0), (x+.03,.70,.262))), 'alu', True)
        add(a+'upper_arm', merge(arm((x-.07,.46,.60), (x+.02,.665,.612), .024, .018, .017)+arm((x+.13,.46,.60), (x+.04,.665,.612), .024, .018, .017)), 'alu', True)
        add(a+'tie_rod', merge([cyl([x+d*-.12,.34,.33], [x+d*-.11,.70,ZW-.03], .0085, 14), turned([x+d*-.12,.30,.33], [x+d*-.12,.42,.33], [(.024,0),(.027,.008),(.021,.016),(.025,.024),(.019,.032),(.023,.040),(.016,.048),(.019,.056),(.012,.065)], 20)]), 'steel', True)
        zt = .86 if n == 'Front' else .74; yt = .60
        P0, P1 = A(x+.02,.655,.285), A(x+.02,yt,zt); ax = (P1-P0); T = lambda t: P0+ax*t; L = np.linalg.norm(ax)
        add(a+'damper', merge([cyl(T(0), T(.50), .025, 24), cyl(T(.48), T(1), .010, 16), cyl(T(.0)-A(.02,0,0), T(0)+A(.02,0,0), .020, 20), cyl(T(.36), T(.39), .036, 24)]), 'steel', True)
        pr = [(.030,0),(.050,.006),(.064,.02),(.067,.04),(.060,.055),(.050,.06),(.056,.068)]; bl = np.array(pr); hh = L*.45; k = np.linspace(.07, hh, 14); pr += [(.062 if i % 2 else .058, v) for i, v in enumerate(k)]+[(.050,hh+.01),(.02,hh+.012)]
        add(a+'air_spring', turned(T(.50), T(1), pr, 32), 'rubber', True)
        yb = .52; xb = x-d*.22; add(a+'stabilizer', merge([tube(smooth([(xb,0,.31),(xb,.38,.31),(xb+d*.02,.46,.31),(x-d*.05,.575,.335)], 24), .012, 12), cyl([x-d*.05,.575,.335], [x-d*.05,.60,.50], .006, 12), box([xb,.33,.31], [.020,.018,.022], .006)]), 'iron', True)
    mid('Suspension/steering_rack', merge([cyl([-.12,-.31,.33], [-.12,.31,.33], .024, 24), cyl([-.12,.10,.33], [-.12,.25,.33], .042, 28), box([-.12,-.16,.36], [.030,.035,.035], .010), tube(smooth([(-.11,-.17,.38),(.08,-.33,.48),(.42,-.385,.66),(.66,-.39,.72)], 20), .010, 10)]), 'alu')
    mid('Suspension/rear_steer_actuator', merge([cyl([WB+.12,-.31,.33], [WB+.12,.31,.33], .020, 24), cyl([WB+.12,-.08,.33], [WB+.12,.10,.33], .040, 28)]), 'alu')
    mid('Suspension/air_compressor', merge([cyl([3.72,.22,.40], [3.90,.22,.40], .042, 28), box([3.80,.22,.45], [.06,.04,.015], .008), cyl([3.66,.36,.40], [3.94,.36,.40], .055, 32)]), 'black_plastic')

def exhaust():
    e = 'exhaust'
    add('Exhaust/downpipe', tube(smooth([(.24,.300,.33),(.34,.275,.31),(.44,.235,.275)], 16), .031, 18), e, True)
    add('Exhaust/catalyst', turned([.43,.235,.275], [.80,.205,.262], [(.031,0),(.055,.05),(.060,.055),(.060,.26),(.055,.265),(.031,.32),(.031,.37)], 32), e, True)
    add('Exhaust/heat_shield', turned([.49,.231,.273], [.70,.214,.266], [(.064,0),(.067,.005),(.064,.03),(.067,.06),(.064,.09),(.067,.12),(.064,.15),(.067,.18),(.064,.19)], 32), 'alu', True)
    add('Exhaust/front_pipe', tube(smooth([(.80,.205,.262),(1.1,.10,.240),(1.7,.075,.232)], 26), .028, 16), e, True)
    mid('Exhaust/centre_resonator', merge([box([1.95,0,.232], [.24,.135,.042], .040, None, 6)]+[box([1.80+.10*k,0,.232], [.004,.137,.044], .004) for k in range(4)]), e)
    add('Exhaust/rear_pipe', tube(smooth([(2.18,.075,.232),(2.60,.10,.240),(2.90,.20,.270),(3.15,.30,.250),(3.50,.33,.290),(3.72,.42,.315)], 40), .028, 16), e, True)
    add('Exhaust/muffler', merge([box([3.92,.46,.322], [.20,.15,.062], .055, None, 6), box([3.92,.46,.322], [.203,.153,.003], .002), tube(smooth([(4.10,.50,.32),(4.18,.54,.322),(4.27,.55,.322)], 10), .034, 18, squash=(1.6,.8))]), e, True)
    add('Exhaust/hanger', merge([tube(np.array([[x,.62,.33],[x,.64,.37],[x,.62,.41]]), .005, 8, up=(1,0,0)) for x in (3.80,4.02)]), 'rubber', True)

def trunk():
    x0, x1, z0, z1, yw = 3.19, 4.14, .515, .96, .535
    q = [box([(x0+x1)/2,0,z0], [(x1-x0)/2,yw,.010], .008), box([x1,0,(z0+.655)/2], [.010,yw,(.655-z0)/2], .008)]
    mid('Trunk_Compartment/floor', q[0], 'carpet'); mid('Trunk_Compartment/rear_wall', q[1], 'carpet')
    add('Trunk_Compartment/side_trim', box([(x0+x1)/2,yw+.02,(z0+z1)/2-.03], [(x1-x0)/2,.012,(z1-z0)/2-.03], .010), 'carpet', True)
    mid('Trunk_Compartment/sill_plate', merge([box([x1+.005,0,.662], [.030,.50,.006], .005)]), 'steel'); mid('Trunk_Compartment/tie_downs', merge([tube(np.array([[x+.018*np.cos(t), s*.48+.018*np.sin(t), z0+.014] for t in np.linspace(0,2*np.pi,24,endpoint=False)]), .003, 8, True) for x in (3.4,4.1) for s in (-1,1)]), 'chrome')
    add('Trunk_Compartment/lamp', box([3.6,yw+.007,.86], [.035,.004,.012], .003), 'light_white', True)
    add('Trunk_Compartment/hinge_arm', tube(smooth([(3.62,.52,.84),(3.68,.52,.96),(3.76,.52,1.035)], 14), .009, 10), 'steel', True)

def build():
    frame(); engine(); bay(); driveline(); suspension(); exhaust(); trunk()
    for n, (m, _) in K.P.items():
        if n.startswith('Cooling/') and 'intercooler' not in n: m.v = m.v+A(.050, 0, 0)          # clear of the grille insert
