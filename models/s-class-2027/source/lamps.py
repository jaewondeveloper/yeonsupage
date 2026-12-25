"""Lamp interiors traced from the registered close-ups (closeup.py)."""
import numpy as np, closeup
from shape import *
import parts as K
from parts import tube, merge, flat, lathe, rbox, place, resample, chaikin, nrm, corner
def subdiv(m, n=1):
    for _ in range(n):
        e = np.concatenate([m.f[:, [0, 1]], m.f[:, [1, 2]], m.f[:, [2, 0]]]); u, i = np.unique(np.sort(e, 1), axis=0, return_inverse=True); i = i.ravel().reshape(3, -1)+len(m.v)
        N = m.n[u[:, 0]]+m.n[u[:, 1]]; N /= np.linalg.norm(N, axis=1)[:, None]; a, b, c = m.f.T; x, y, z = i
        m = Mesh(np.vstack([m.v, (m.v[u[:, 0]]+m.v[u[:, 1]])/2]), np.vstack([m.n, N]), np.concatenate([np.stack(q, 1) for q in ((a, x, z), (x, b, y), (z, y, c), (x, y, z))]))
    return m
class Layer:
    """a lamp's outer sheet with close-up pixel coordinates; pieces are cut from it and sunk to their depth"""
    def __init__(s, mesh, warp): s.w = warp; s.m = subdiv(mesh, 2); s.px = warp.to_px(s.m.v)
    def d(s, m, poly, n=1, k=.18): return K.sdpoly(*s.w.to_px(m.v).T, fair(poly, tol=5) if n else np.array(poly, float))/s.w.scale
    def piece(s, poly, depth, thick=.006, r=.0008, n=1, k=.15, shrink=0.): m = s.m.split(s.d(s.m, poly, n, k)+shrink)[0]; return m.moved(-depth).panel(thick, r) if len(m.f) else m
    def ring(s, poly, w, depth, thick=.006, n=1, k=.15): m = s.m.split(s.d(s.m, poly, n, k)-w)[0]; m = m.split(-s.d(m, poly, n, k))[0]; return m.moved(-depth).panel(thick, .0008)
    def path(s, px, n, depth, it=1):
        q = resample(fair(px, False, tol=6) if it else px, n); z = s.w.to_sz(q); z = segfit(z*1000, n, 1.5)/1000 if it else z; p = corner(z[:, 0], z[:, 1], s.w.rear); return p-nrm(p)*depth
def loft(w, top, bot, n=80, depth=0., crown=.002, k=9, it=2):
    """smooth strip between two traced edges, following the body at `depth` (negative = proud of it)"""
    f = lambda e: (lambda z: (lambda q: corner(q[:, 0], q[:, 1], w.rear))(segfit(z*1000, n, 2.2)/1000))(w.to_sz(resample(segfit(e, 80, 5) if it else e, n)))
    a, b = f(top), f(bot); na, nb = nrm(a), nrm(b); V = np.stack([a*(1-t)+b*t+(na*(1-t)+nb*t)*(crown*np.sin(np.pi*t)**.6-depth) for t in np.linspace(0, 1, k)], 1); m = K.grid(V)
    return m if (m.n*np.repeat(na, k, 0)).sum(1).mean() > 0 else m.flip()
def split(add, trk, base, m, mt):
    if not len(m.f): return
    a, b = m.split(trk(*m.v.T))
    if len(a.f): add('Trunk/taillight_'+base, a, mt, True)
    if len(b.f): add('Taillight/'+base, b, mt, True)

def head(add, lamp, hl, w):
    L = Layer(lamp, w); A = []
    # light blade with its hatch of slanted ribs above
    up = [(279,352),(300,342),(400,333),(500,323),(600,313),(800,292),(1000,267),(1100,259),(1250,232),(1350,216),(1455,202)]; dn = [(277,357),(300,352),(400,344),(500,335),(600,327),(800,309),(1000,282),(1100,270),(1200,257),(1300,238),(1400,219),(1457,204)]
    add('Headlight/drl_blade', loft(w, up, dn, 120, .013, .0015, 7, 1), 'light_white', True)
    x = np.linspace(303, 1335, 122); lo = np.stack([x, np.interp(x, *np.array(up).T)-1], 1); xh = np.minimum(x+16, 1352); hi = np.stack([xh, np.interp(xh, [320,500,620,800,1000,1200,1352], [324,304,284,261,233,215,204])], 1)
    a, b = [(lambda z: corner(z[:, 0], z[:, 1]))(w.to_sz(q)) for q in (lo, hi)]; a -= nrm(a)*.0128; b -= nrm(b)*.0128; add('Headlight/drl_ribs', merge([tube(np.array([p, q]), .00092, 6) for p, q in zip(a, b)]), 'light_white', True)
    add('Headlight/drl_bed', loft(w, [(300,320),(500,300),(620,280),(800,257),(1000,229),(1200,211),(1360,202)], [(290,350),(500,330),(620,318),(800,298),(1000,273),(1200,247),(1360,220)], 80, .0155, 0., 4), 'gloss_black', True)
    add('Headlight/top_shade', loft(w, [(262,302),(640,249),(800,227),(1000,198),(1240,164),(1330,157),(1470,172),(1590,196)], [(285,330),(500,304),(620,284),(800,261),(1000,233),(1200,214),(1380,190),(1580,206)], 90, .009, 0., 5), 'gloss_black', True)
    # twin stars: three crystal arms each, in a satin bracket, with the double blue line
    arms = dict(a=[[(700,364),(722,366),(714,412),(692,442),(668,488),(642,490),(629,480),(660,420)], [(545,529),(618,498),(638,503),(632,522),(562,550),(541,545)], [(650,503),(664,491),(702,496),(790,527),(796,545),(702,541),(647,531)]],
                b=[[(1120,309),(1151,312),(1132,370),(1102,440),(1064,446),(1086,390)], [(956,490),(1038,457),(1058,462),(1053,482),(970,512),(954,505)], [(1076,482),(1086,457),(1132,458),(1250,490),(1256,510),(1152,510),(1080,500)]])
    core, shell = [], []
    for k in arms:
        for p in arms[k]: core.append(L.piece(p, .024, .010, .0015, 0)); shell.append(L.ring(p, .0024, .026, .010, 0))
    add('Headlight/star_crystals', merge(core), 'light_white', True); add('Headlight/star_rims', merge(shell), 'chrome', True)
    bl = []
    for p in ([(822,364),(776,381),(750,448),(764,466),(822,486),(886,463)], [(1271,303),(1216,321),(1190,399),(1204,418),(1264,443),(1333,421)]):
        c = np.mean(p, 0); 
        for s_, r in ((1., .0017), (.84, .0012)): bl.append(tube(L.path([tuple(c+(np.array(q)-c)*s_) for q in p], 40, .027, 0), r, 8))
    add('Headlight/blue_accent', merge(bl), 'light_blue', True)
    br = []
    for p in ([(842,308),(738,346),(692,470),(712,506),(826,530),(918,506),(916,488),(828,506),(740,480),(728,462),(762,366),(844,330)], [(1306,242),(1184,290),(1120,422),(1150,466),(1262,486),(1370,456),(1364,438),(1262,464),(1180,440),(1162,418),(1204,312),(1308,264)]): br.append(L.piece(p, .021, .022, .002, 1, .12))
    add('Headlight/star_brackets', merge(br), 'lamp_silver', True)
    # main modules: rectangular DIGITAL LIGHT projector, two round lenses, lower reflectors
    def at(px, depth): p = L.path([px, (px[0]+1, px[1])], 2, depth, 0)[0]; n = nrm(p)[0]; n = n*[1, .75, 0]+[-.75, 0, 0]; return p, n/np.linalg.norm(n)
    ln, hs = [], []
    p, n = at((456,366), .036); b = rbox([0, 0, 0], [.020, .0095, .010], .004, 4); ln.append(place(b, p, n)); hs.append(place(rbox([0, 0, -.004], [.0245, .0135, .010], .005, 4), p, n))
    for px, r in (((602,376), .0125), ((940,352), .0150)):
        p, n = at(px, .036); t = np.linspace(0, np.pi/2, 10); l = lathe(np.stack([r*np.sin(t)+1e-5, .7*r*np.cos(t)], 1), 36); l = Mesh(l.v[:, [0, 2, 1]], l.n[:, [0, 2, 1]], l.f[:, ::-1])
        if l.n[:, 2].mean() < 0: l.n = -l.n; l.f = l.f[:, ::-1]
        ln.append(place(l, p, n)); th = np.linspace(0, 2*np.pi, 44, endpoint=False); c = place(Mesh(np.stack([np.cos(th), np.sin(th), 0*th], 1)*(r+.002), np.zeros((44, 3)), np.zeros((0, 3), int)), p, n).v; hs.append(tube(c, .0022, 8, True, up=n))
    add('Headlight/lens', merge(ln), 'lens', True); add('Headlight/lens_housing', merge(hs), 'lamp_grey', True)
    add('Headlight/lower_reflectors', merge([L.piece([(560,588),(660,578),(768,594),(760,604),(640,612),(565,602)], .030, .003, n=0), L.piece([(966,566),(1000,556),(1110,570),(1100,582),(1010,582)], .030, .003, n=0)]), 'chrome', True)
    # stepped inner housing: shelf below the stars and the cheek next to the grille
    add('Headlight/inner_shelf', L.piece([(330,560),(640,560),(900,540),(1300,520),(1400,470),(1330,540),(1180,600),(950,632),(640,650),(400,660),(340,655)], .036, .020, .003), 'lamp_grey', True)
    add('Headlight/inner_cheek', L.piece([(225,420),(262,330),(300,370),(330,470),(395,640),(330,652),(262,575)], .020, .010, .003), 'lamp_grey', True)
    add('Headlight/module_plate', L.piece([(400,480),(500,462),(500,482),(402,502)], .030, .002, .0006, 0), 'lamp_silver', True)

def tail(add, lamp, trk, w):
    L = Layer(lamp, w); put = lambda n, m, mt: split(add, trk, n, m, mt)
    left = [[(652,166),(660,169),(653,216),(683,260),(671,282),(566,230),(563,216),(624,196)], [(866,233),(879,236),(868,286),(906,349),(890,363),(750,315),(743,301),(762,290),(832,262)], [(1196,286),(1209,290),(1201,346),(1262,396),(1240,418),(1022,386),(1013,369),(1042,350),(1150,320)]]
    right = [[(664,166),(685,171),(700,230),(716,262),(690,286),(681,281),(689,258),(660,214)], [(884,236),(915,243),(926,291),(956,335),(955,360),(906,371),(901,366),(913,346),(874,288)], [(1218,284),(1270,286),(1291,336),(1361,376),(1350,401),(1276,420),(1271,396),(1212,346)]]
    put('star_blades', merge([L.piece(p, .013, .010, .0014, 0) for p in left]+[L.piece(p, .009, .012, .0014, 0) for p in right]), 'light_red')
    put('star_frames', merge([L.ring(p, .0021, .012, .012, 0) for p in left+right]), 'tail_chrome')
    fac = [[(645,192),(652,212),(676,250),(652,240),(612,222),(638,212)], [(861,254),(866,288),(896,336),(858,318),(806,298),(846,284)], [(1186,308),(1196,346),(1240,398),(1172,372),(1088,352),(1160,340)]]; put('star_facets', merge([L.piece(p, .0122, .001, .0003, 0) for p in fac]), 'light_red_soft')
    put('led_line', merge([tube(L.path([(566,268),(610,286),(652,306)], 16, .010), .0024, 8), tube(L.path([(668,334),(800,386),(950,424),(1100,436),(1230,424),(1345,402)], 60, .010), .0026, 8), tube(L.path([(366,52),(440,84),(496,110)], 14, .010), .0016, 6)]), 'light_red')
    # turn signal strip with its row of prisms
    put('indicator_bed', L.piece([(668,360),(760,380),(900,418),(1070,462),(1112,482),(960,482),(820,446),(720,402)], .014, .006), 'tail_dark')
    pr = []
    for t in np.linspace(0, 1, 8):
        x, y = np.interp(t, [0, .5, 1], [742, 890, 1040]), np.interp(t, [0, .5, 1], [394, 440, 474]); pr.append(L.piece([(x-14, y-15), (x+10, y-9), (x+15, y+9), (x-8, y+5)], .009, .007, .001, 0))
    put('indicator_prisms', merge([p for p in pr if len(p.f)]), 'tail_prism')
    # side reflector, dark brow under the chrome and the stepped edge lines
    put('side_reflector', L.piece([(1350,325),(1440,300),(1470,272),(1570,245),(1600,250),(1655,292),(1480,372),(1430,378),(1385,340)], .008, .006, .001, 1, .1), 'tail_reflector')
    put('fins', merge([tube(L.path(q, 70, d), .0009, 6) for q, d in (([(664,382),(760,432),(880,482),(980,502),(1100,490),(1260,446),(1500,364),(1672,302)], .004), ([(650,376),(740,432),(860,490),(975,511),(1090,500),(1255,454),(1500,370),(1686,302)], .004), ([(470,214),(560,308),(624,360)], .004))]), 'tail_prism')
    put('grid_panels', merge([L.piece([(960,262),(1050,268),(1130,290),(1080,320),(1000,350),(975,330),(945,285)], .016, .003, n=0), L.piece([(505,152),(545,148),(560,160),(520,170)], .016, .003, n=0)]), 'tail_reflector')
