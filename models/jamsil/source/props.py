"""Things that repeat: trees, lamps, signals, shelters, benches. One prototype each, placed many times."""
import math, random
from lib import *
from ground import SIDE, MAJOR, BIG

def _blob(bag, mat, c, rx, rz, seed):
    """a rounded, slightly ragged leaf mass (80 triangles)"""
    t = (1+5**.5)/2
    V = [np.array(v, float)/math.sqrt(1+t*t) for v in ((-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0), (0, -1, t), (0, 1, t), (0, -1, -t), (0, 1, -t), (t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1))]
    F = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6), (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9), (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1)]
    r = random.Random(seed)
    cache = {}
    def warp(v):
        k = tuple(np.round(v, 4))
        if k not in cache:
            cache[k] = v*r.uniform(0.82, 1.18)*(rx, rx, rz)+c
        return cache[k]
    tris, uv = [], []
    for a, b, d in F:
        A, B, D = V[a], V[b], V[d]
        ab, bd, da = [x/np.linalg.norm(x) for x in (A+B, B+D, D+A)]
        for tri in ((A, ab, da), (ab, B, bd), (da, bd, D), (ab, bd, da)):
            p = [warp(v) for v in tri]
            tris.append(p)
            uv.append([((q[0]+q[1])/3.0, q[2]/3.0) for q in p])
    bag.add(mat, tris, uv, 'M')

def tree(leaf, kind, seed):
    b = Bag(False)
    if kind == 'ginkgo':
        b.tube('bark', (0, 0, 0), (0, 0, 3.2), 0.17, 6, 0.12)
        for z, rx, rz in ((3.9, 1.7, 1.3), (5.2, 1.4, 1.3), (6.5, 0.95, 1.2)):
            _blob(b, leaf, np.array((0, 0, z)), rx, rz, seed+int(z*10))
    elif kind == 'pine':
        b.tube('bark', (0, 0, 0), (0, 0, 2.0), 0.18, 6)
        for z, rr, h in ((1.6, 2.1, 2.2), (3.0, 1.65, 2.1), (4.4, 1.15, 2.0)):
            b.tube(leaf, (0, 0, z), (0, 0, z+h), rr, 9, 0.0)
    elif kind == 'bush':
        _blob(b, leaf, np.array((0, 0, 0.45)), 0.85, 0.6, seed)
    else:
        b.tube('bark', (0, 0, 0), (0, 0, 2.6), 0.22, 6, 0.16)
        for a in (0.4, 2.5, 4.6):
            b.tube('bark', (0, 0, 2.4), (1.4*math.cos(a), 1.4*math.sin(a), 3.9), 0.09, 4, 0.05)
        wide = 1.15 if kind == 'cherry' else 1.0
        for k, (x, y, z, rx) in enumerate(((0, 0, 4.9, 2.0), (1.5, 0.6, 4.1, 1.35), (-1.3, 0.9, 4.2, 1.3), (-0.2, -1.5, 4.0, 1.35))):
            _blob(b, leaf, np.array((x*wide, y*wide, z)), rx*wide, rx*0.78, seed+k)
    return b

def lamp():
    b = Bag(False)
    b.tube('metal_grey', (0, 0, 0), (0, 0, 8.6), 0.13, 8, 0.09)
    b.tube('metal_grey', (0, 0, 8.4), (1.6, 0, 9.0), 0.07, 6)
    b.box('metal_dark', (1.95, 0, 8.93), (0.9, 0.36, 0.18))
    b.box('lamp_glass', (1.95, 0, 8.87), (0.7, 0.28, 0.06), bottom=True)
    b.box('metal_dark', (0, 0, 0), (0.42, 0.42, 0.5))
    return b

def _disc(b, mat, c, r, n=10):
    """flat disc facing +y"""
    P = [(c[0]+r*math.cos(t), c[1], c[2]+r*math.sin(t)) for t in np.linspace(0, 2*math.pi, n+1)]
    for p, q in zip(P[:-1], P[1:]):
        b.add(mat, [[c, q, p]], None, 'M')

def signal(arm):
    """Korean roadside signal: pole, long arm over the lanes, four lamps in a row: red, yellow, arrow, green"""
    b = Bag(False)
    b.tube('metal_grey', (0, 0, 0), (0, 0, 6.4), 0.16, 8, 0.12)
    b.tube('metal_grey', (0, 0, 6.0), (arm, 0, 6.2), 0.09, 6)
    b.tube('metal_grey', (0, 0, 4.9), (arm*0.45, 0, 6.05), 0.05, 5)
    for x0 in (arm-2.3,):
        b.box('black', (x0+0.9, 0, 5.72), (1.9, 0.28, 0.56), bottom=True)
        for k, m in enumerate(('sig_red', 'sig_yellow', 'sig_arrow', 'sig_green')):
            # facing +y, red is on the viewer's left, which is +x here
            x = x0+0.9+0.68-k*0.45
            _disc(b, m, (x, 0.145, 6.0), 0.17)
            if m == 'sig_arrow':
                # left-turn arrow: a head pointing to the viewer's left (+x) and a short tail
                b.add('paint_mint', [[(x+0.12, 0.15, 6.0), (x+0.0, 0.15, 6.09), (x+0.0, 0.15, 5.91)]], None, 'M')
                b.add('paint_mint', [[(x+0.0, 0.15, 6.035), (x-0.11, 0.15, 5.965), (x+0.0, 0.15, 5.965)], [(x+0.0, 0.15, 6.035), (x-0.11, 0.15, 6.035), (x-0.11, 0.15, 5.965)]], None, 'M')
            b.tube('black', (x-0.19, 0.22, 6.2), (x+0.19, 0.22, 6.2), 0.05, 4)
    b.box('metal_dark', (0, 0, 0), (0.5, 0.5, 0.4))
    return b

def ped_signal():
    b = Bag(False)
    b.tube('metal_grey', (0, 0, 0), (0, 0, 3.0), 0.09, 8)
    b.box('black', (0, 0.1, 2.35), (0.42, 0.24, 0.82), bottom=True)
    b.box('sig_red', (0, 0.225, 2.8), (0.28, 0.02, 0.3), bottom=True)
    b.box('sig_green', (0, 0.225, 2.43), (0.28, 0.02, 0.3), bottom=True)
    return b

def bus_stop():
    b = Bag(False)
    for x in (-1.9, 1.9):
        b.tube('metal_dark', (x, -0.7, 0), (x, -0.7, 2.6), 0.06, 6)
    b.box('metal_white', (0, -0.1, 2.6), (4.4, 1.7, 0.12), bottom=True)
    b.box('glass_clear', (0, -0.72, 0.35), (3.7, 0.04, 2.0), bottom=True)
    b.box('wood', (0, -0.45, 0.42), (2.6, 0.4, 0.08), bottom=True)
    for x in (-1.1, 1.1):
        b.box('metal_dark', (x, -0.45, 0), (0.08, 0.3, 0.42))
    b.quad('sign_bus', (2.15, 0.76, 2.72), (0.95, 0.76, 2.72), (0.95, 0.76, 3.32), (2.15, 0.76, 3.32), group='M')
    b.quad('metal_white', (0.95, 0.75, 2.72), (2.15, 0.75, 2.72), (2.15, 0.75, 3.32), (0.95, 0.75, 3.32), group='M')
    b.tube('metal_dark', (2.5, 0.4, 0), (2.5, 0.4, 2.2), 0.05, 6)
    b.box('metal_dark', (2.5, 0.4, 1.4), (0.6, 0.08, 0.8), bottom=True)
    return b

def bench():
    b = Bag(False)
    for k in range(3):
        b.box('wood', (0, -0.15+k*0.17, 0.42), (1.8, 0.14, 0.05), bottom=True)
    for z in (0.62, 0.8):
        b.box('wood', (0, -0.27, z), (1.8, 0.05, 0.13), bottom=True)
    for x in (-0.75, 0.75):
        b.box('metal_dark', (x, -0.02, 0), (0.08, 0.48, 0.42))
        b.box('metal_dark', (x, -0.28, 0.42), (0.07, 0.06, 0.52))
    return b

def prototypes():
    return dict(
        tree_ginkgo=tree('leaf_ginkgo', 'ginkgo', 1), tree_green=tree('leaf_green', 'round', 2), tree_dark=tree('leaf_dark', 'round', 3),
        tree_cherry=tree('leaf_cherry', 'cherry', 4), tree_pine=tree('leaf_pine', 'pine', 5), bush=tree('bush', 'bush', 6),
        lamp=lamp(), signal_short=signal(6.0), signal_long=signal(11.0), signal_walk=ped_signal(), bus_stop=bus_stop(), bench=bench())

class Spots:
    """keeps things from standing inside each other"""
    def __init__(s):
        s.cells = {}

    def free(s, x, y, r):
        i, j = int(x//8), int(y//8)
        return all((x-a)**2+(y-b)**2 > (r+q)**2 for di in (-1, 0, 1) for dj in (-1, 0, 1) for a, b, q in s.cells.get((i+di, j+dj), ()))

    def take(s, x, y, r):
        s.cells.setdefault((int(x//8), int(y//8)), []).append((x, y, r))

def _yaw(dx, dy):
    return math.atan2(dy, dx)

def _along(line, step, offset, start=0.0):
    """points beside a line: (x, y, direction of travel)"""
    s = start
    while s < line.length:
        p = line.interpolate(s)
        q = line.interpolate(min(line.length, s+1.0))
        o = line.interpolate(max(0.0, s-1.0))
        d = np.array((q.x-o.x, q.y-o.y))
        n = np.linalg.norm(d)
        if n > 0:
            d /= n
            yield p.x+(-d[1])*offset, p.y+d[0]*offset, d
        s += step

def place(L, houses, keep_out):
    r = random.Random(7)
    out = []
    spots = Spots()
    R = L['R']
    solid = unary_union([houses.buffer(1.2), L['road'].buffer(0.9), L['water'].buffer(0.8), keep_out])
    shapely.prepare(solid)
    zebra = clean_union([Point(c).buffer(w/2+4) for c, d, w, _ in L['crossings']])
    shapely.prepare(zebra)
    room = AREA.buffer(-3)

    def put(kind, x, y, yaw, radius, ok=None, z=SIDE):
        p = Point(x, y)
        if not room.contains(p) or solid.contains(p) or (ok is not None and not ok.contains(p)) or not spots.free(x, y, radius):
            return False
        spots.take(x, y, radius)
        out.append((kind, x, y, z, yaw))
        return True

    # signals and walk lamps at crossings of the larger roads
    for (cx, cy), (dx, dy), w, road in L['crossings']:
        d, c = np.array((dx, dy)), np.array((cx, cy))
        left = np.array((-dy, dx))
        for side in (1, -1):
            q = c+left*side*(w/2+1.4)+d*(1.5*side)
            put('signal_walk', q[0], q[1], _yaw(*(left*-side))-math.pi/2, 0.5)
        if road.kind in BIG and road.lanes >= 3:
            for fwd in ((1,) if road.oneway else (1, -1)):
                dd = d*fwd
                right = np.array((dd[1], -dd[0]))
                q = c+dd*4.5+right*(w/2+1.0)
                arm_dir = -right
                put('signal_long' if w > 14 else 'signal_short', q[0], q[1], _yaw(*arm_dir), 0.7)
    # lamps: the mapped ones first, then along the larger roads
    for i in has('highway', 'street_lamp'):
        if i.type == 'node':
            near = min(R, key=lambda o: o.line.distance(i.g))
            p = near.line.interpolate(near.line.project(i.g))
            put('lamp', i.g.x, i.g.y, _yaw(p.x-i.g.x, p.y-i.g.y), 3.0)
    for road in R:
        if road.kind not in MAJOR or road.kind.endswith('_link'):
            continue
        for side in ((-1,) if road.oneway else (1, -1)):
            for x, y, d in _along(road.line, 30.0, side*(road.width/2+1.0), 12.0):
                if not zebra.contains(Point(x, y)):
                    put('lamp', x, y, _yaw(d[1]*side, -d[0]*side), 9.0)
    for i in has('highway', 'bus_stop'):
        if i.type != 'node':
            continue
        cand = [o for o in R if o.kind in MAJOR]
        near = min(cand, key=lambda o: o.line.distance(i.g))
        s = near.line.project(i.g)
        p, q = near.line.interpolate(max(0, s-2)), near.line.interpolate(min(near.line.length, s+2))
        d = np.array((q.x-p.x, q.y-p.y))
        d /= max(1e-6, np.linalg.norm(d))
        right = np.array((d[1], -d[0]))
        c = near.line.interpolate(s)
        for extra in (2.4, 3.4, 4.6):
            x, y = np.array((c.x, c.y))+right*(near.width/2+extra)
            if put('bus_stop', x, y, _yaw(*(-right))-math.pi/2, 2.6):
                break
    # street trees
    walk = L['walk']
    shapely.prepare(walk)
    for road in R:
        if road.kind not in MAJOR or road.kind.endswith('_link'):
            continue
        species = 'tree_ginkgo' if road.kind in ('primary', 'secondary') else 'tree_green'
        for side in ((-1,) if road.oneway else (1, -1)):
            for x, y, d in _along(road.line, 8.5, side*(road.width/2+2.4), 4.0):
                if not zebra.contains(Point(x, y)):
                    put(species, x, y, r.uniform(0, 6.28), 2.6)
    # the lake: cherry trees round the water, benches beside the path
    paths = unary_union([L['path'], L['bike'], L['promenade']])
    shapely.prepare(paths)
    lake = L['lake']
    grass = L['grass']
    shapely.prepare(grass)
    for ring in [q for p in polys(lake.buffer(7.5)) for q in [p.exterior]+list(p.interiors)]:
        line = LineString(ring.coords)
        for x, y, d in _along(line, 7.5, 0.0):
            put('tree_cherry', x+r.uniform(-.6, .6), y+r.uniform(-.6, .6), r.uniform(0, 6.28), 2.6, grass)
    for ring in [q for p in polys(lake.buffer(3.0)) for q in [p.exterior]+list(p.interiors)]:
        line = LineString(ring.coords)
        for x, y, d in _along(line, 22.0, 0.0, 5.0):
            p = lake.exterior if hasattr(lake, 'exterior') else lake.boundary
            q = p.interpolate(p.project(Point(x, y)))
            put('bench', x, y, _yaw(q.x-x, q.y-y)-math.pi/2, 1.4)
    # planting on the lawns
    park_paths = paths.buffer(2.0)
    shapely.prepare(park_paths)
    x0, y0, x1, y1 = AREA.bounds
    gy = y0
    while gy < y1:
        gx = x0
        while gx < x1:
            x, y = gx+r.uniform(-3, 3), gy+r.uniform(-3, 3)
            if not park_paths.contains(Point(x, y)):
                k = r.random()
                put('tree_green' if k < .45 else 'tree_dark' if k < .68 else 'tree_pine' if k < .82 else 'bush', x, y, r.uniform(0, 6.28), 2.4 if k < .82 else 0.9, grass)
            gx += 8.5
        gy += 8.5
    return out
