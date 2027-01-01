"""Every footprint on the map as a building: walls with windows, shop fronts on the streets, roofs with their clutter."""
import math, random, re
from collections import defaultdict
from lib import *
import landmarks

SIDE = 0.15
TOWER = (10.0, -8.0)
MALL = (357630220, 357630219)
SKIP = (8824257, 914963586)                    # the tower itself is its own model
TW = dict(glass_blue=(7.2, 15.6), glass_teal=(7.2, 15.6), glass_grey=(7.2, 15.6), glass_bronze=(7.2, 15.6), lobby=(9.0, 4.5),
          office_beige=(12, 14.4), office_white=(8, 14.4), office_red=(12, 14.4), villa_brick=(10, 9), villa_stone=(10, 9), villa_brown=(10, 9),
          apt_white=(16, 11.6), apt_cream=(16, 11.6), apt_end=(12, 11.6), resi_tower=(9, 12.4), mall=(16, 22), dept=(16, 16), castle_wall=(6, 6),
          shops_a=(24, 4.5), shops_b=(24, 4.5), shops_c=(24, 4.5), signs_a=(12, 10.8), signs_b=(12, 10.8), signs_c=(12, 10.8))

class House:
    def __init__(s, g, tags, ident, h=None, floors=None):
        s.g, s.t, s.id = g, tags, ident
        s.h, s.floors = h, floors
        s.name = tags.get('name', '')

def _num(v):
    m = re.match(r'\s*([0-9.]+)', str(v or ''))
    return float(m.group(1)) if m else None

def collect(water, road):
    """OSM buildings first, then footprints that only Overture knows"""
    H = heights()
    osm = [i for i in items() if 'building' in i.t and i.g.geom_type != 'Point' and i.id not in SKIP]
    out = []
    for i in osm:
        h, f = _num(i.t.get('height')), _num(i.t.get('building:levels'))
        for p in polys(i.g):
            if not p.intersects(AREA.buffer(-6)):
                continue
            c = p.representative_point()
            if h is None or f is None:
                for q, hh, ff in H:
                    if q.contains(c):
                        h, f = h or hh, f or ff
                        break
            out.append(House(p, i.t, i.id, h, f))
    have = clean_union([i.g for i in items() if 'building' in i.t and i.g.geom_type != 'Point'])
    inner = AREA.buffer(-2)
    malls = clean_union([i.g for i in has('landuse', 'retail') if i.g.geom_type != 'Point'])
    for n, (q, h, f) in enumerate(H):
        for p in polys(q):
            if not inner.contains(p.representative_point()) or p.area < 30 or p.intersection(have).area > 0.25*p.area:
                continue
            if p.intersection(road).area > 0.3*p.area or p.intersects(water) or p.distance(Point(TOWER)) < 45 or p.intersects(malls):
                continue
            out.append(House(p, {}, 10**10+n, h, f))
    return out

def zones():
    z = {}
    for i in has('landuse', 'residential'):
        if i.g.geom_type != 'Point':
            z[i.id] = (i.t.get('name', ''), i.g)
    return z

def classify(b, Z, r):
    t, a = b.t, b.g.area
    kind = t.get('building', '')
    zone = next((n for n, g in Z.values() if g.contains(b.g.representative_point())), '')
    h = b.h or (b.floors*3.2 if b.floors else None)
    if b.id in MALL:
        return 'mall', h or 55.0, zone
    if b.name == '롯데백화점':
        return 'dept', h or 52.0, zone
    if b.name == '롯데월드':
        return 'world', h or 28.0, zone
    if kind == 'apartments' or (zone and a > 250 and (h is None or h > 20)):
        if h is None:
            h = r.choice((15, 15, 14))*2.9 if '5단지' in zone or '장미' in zone else (r.choice((25, 28, 30))*3.0 if '레이크' in zone else r.choice((5, 12, 15))*3.0)
        if b.name in ('근형빌라', '한양빌리지A') or (a < 230 and h < 20):
            return 'villa', h, zone
        old = '5단지' in zone or '장미' in zone or re.match(r'^5\d\d동$', b.name)
        return ('slab' if old or h <= 60 else 'highrise'), h, zone
    if b.name in ('잠실롯데캐슬골드', '잠실푸르지오월드마크', '잠실더샵스타파크', '잠실시그마타워', '월드타워', '웰리스타워', '현대타워아파트'):
        return 'highrise', h or 90.0, zone
    if b.name == '송파구청' or kind == 'public':
        return 'public', h or 22.0, zone
    if b.name == 'Homeplus':
        return 'store', h or 20.0, zone
    if h and h >= 55:
        return 'tower', h, zone
    if h is None:
        if a < 420:
            h = r.choice((3, 3, 4, 4, 5))*3.0+0.6
        elif a < 1200:
            h = r.choice((4, 5, 6, 7))*3.6
        else:
            h = r.choice((3, 4, 5, 6))*4.0
    if a < 420 and h < 20 and kind not in ('commercial', 'retail', 'office', 'hotel'):
        return 'villa', h, zone
    return 'office', h, zone

def _edges(p):
    p = orient(p.simplify(0.35), sign=1.0)
    for ring in [p.exterior]+list(p.interiors):
        c = np.array(ring.coords)
        for a, b in zip(c[:-1], c[1:]):
            L = float(np.linalg.norm(b-a))
            if L > 0.25:
                d = (b-a)/L
                yield a, b, L, d, np.array((d[1], -d[0]))

def _street(a, b, n, roads_):
    """does this wall look onto a road?"""
    m = (a+b)/2
    for k in (4, 9, 15, 21):
        if roads_.contains(Point(m+n*k)):
            return True
    return False

def _wall(bag, mat, pts, z0, z1, g, bay=None):
    tw, th = TW[mat]
    bag.wall(mat, pts, z0, z1, tw, th, bay if bay is not None else 0, g, vbase=z0)

def _floorwise(bag, mat, a, b, z0, z1, g, floor):
    """wall split so the texture keeps whole bays on each edge"""
    tw = TW[mat][0]
    L = float(np.linalg.norm(b-a))
    unit = tw/(2 if mat.startswith('apt_w') or mat.startswith('apt_c') else 4 if mat.startswith(('glass', 'office_beige', 'office_red', 'mall')) else 3 if mat.startswith(('villa', 'resi', 'lobby')) else 2)
    _wall(bag, mat, [a, b], z0, z1, g, bay=unit if L > unit*0.6 else 0)

def _parapet(bag, p, z, g, mat='curb', h=1.0, t=0.25):
    for a, b, L, d, n in _edges(p):
        ai, bi = a-n*t, b-n*t
        bag.wall(mat, [a, b], z, z+h, 2.0, 2.0, 0, g)
        bag.wall(mat, [bi, ai], z, z+h, 2.0, 2.0, 0, g)
        bag.quad(mat, (a[0], a[1], z+h), (b[0], b[1], z+h), (bi[0], bi[1], z+h), (ai[0], ai[1], z+h), group=g)

def _clutter(bag, p, z, g, r, kind):
    inner = p.buffer(-2.5)
    if inner.is_empty:
        return
    x0, y0, x1, y1 = inner.bounds
    e = p.minimum_rotated_rectangle.exterior.coords
    yaw = math.atan2(e[1][1]-e[0][1], e[1][0]-e[0][0])
    placed = []
    def spot(size):
        for _ in range(30):
            q = Point(r.uniform(x0, x1), r.uniform(y0, y1))
            f = q.buffer(size)
            if inner.contains(q.buffer(size*0.7)) and not any(f.intersects(o) for o in placed):
                placed.append(f)
                return q.x, q.y
        return None
    stair = spot(3.5)
    if stair:
        bag.box('curb' if kind == 'villa' else 'metal_white', (*stair, z), (4.2, 3.2, 2.8), yaw, group=g)
        bag.box('metal_dark', (*stair, z+2.8), (4.5, 3.5, 0.15), yaw, group=g)
    if kind == 'villa':
        q = spot(1.5)
        if q:
            col = r.choice(('paint_blue', 'paint_yellow', 'paint_cream'))
            bag.tube(col, (q[0], q[1], z+0.4), (q[0], q[1], z+1.9), 0.8, 10, group=g, cap=True)
            bag.box('metal_dark', (q[0], q[1], z), (1.2, 1.2, 0.4), yaw, group=g)
        for _ in range(r.randint(1, 3)):
            q = spot(0.8)
            if q:
                bag.box('unit', (*q, z), (0.9, 0.5, 0.7), yaw, group=g)
    else:
        for _ in range(min(14, int(p.area/160)+2)):
            q = spot(2.0)
            if q:
                w = r.uniform(1.4, 3.6)
                bag.box('unit', (*q, z), (w, w*0.6, r.uniform(0.8, 1.8)), yaw, group=g)
                bag.tube('metal_dark', (q[0], q[1], z+1.0), (q[0], q[1], z+2.0), 0.35, 8, group=g, cap=True)

def _numbers(bag, b, h, g, r):
    """the block number painted high on both end walls"""
    m = re.match(r'^(\d{2,4})동$', b.name)
    label = (m.group(1)+'동') if m else f'{101+r.randrange(30)}동'
    E = sorted(_edges(b.g), key=lambda e: e[2])
    ends = [e for e in E if e[2] > 6]
    if not ends:
        return
    # the two short sides that face opposite ways
    rect = np.array(b.g.minimum_rotated_rectangle.exterior.coords)
    s0, s1 = rect[1]-rect[0], rect[2]-rect[1]
    axis = s0 if np.linalg.norm(s0) > np.linalg.norm(s1) else s1
    axis = axis/np.linalg.norm(axis)
    for sign in (1, -1):
        c = [e for e in ends if float(e[4]@axis)*sign > 0.8]
        if not c:
            continue
        a, bb, L, d, n = max(c, key=lambda e: float((e[0]+e[1])@axis)*sign/2+e[2]*0.3)
        cw = min(1.6, (L-1.5)/len(label))
        ch = cw*1.5
        start = (a+bb)/2-d*cw*len(label)/2+n*0.06
        z = h-ch-3.0
        for k, ch_ in enumerate(label):
            p0, p1 = start+d*cw*k, start+d*cw*(k+1)
            bag.quad('numdong' if ch_ == '동' else 'num'+ch_, (p0[0], p0[1], z), (p1[0], p1[1], z), (p1[0], p1[1], z+ch), (p0[0], p0[1], z+ch), group=g)

def _sign(bag, mat, a, b, n, z, h, g, frac=0.8, maxw=30.0):
    d = (b-a)/np.linalg.norm(b-a)
    L = float(np.linalg.norm(b-a))
    w = min(maxw, L*frac)
    m = (a+b)/2+n*0.25
    p0, p1 = m-d*w/2, m+d*w/2
    bag.quad(mat, (p0[0], p0[1], z), (p1[0], p1[1], z), (p1[0], p1[1], z+h), (p0[0], p0[1], z+h), group=g)

def _longest_street(b, roads_):
    L = [e for e in _edges(b.g) if _street(e[0], e[1], e[4], roads_)] or list(_edges(b.g))
    return max(L, key=lambda e: e[2])

def one(bag, b, kind, h, g, r, roads_):
    p = b.g.simplify(0.35)
    if p.is_empty or p.geom_type != 'Polygon':
        return
    z = SIDE
    top = z+h
    E = list(_edges(p))
    roof = 'roof_grey'
    if kind == 'villa':
        wall = r.choice(('villa_brick', 'villa_brick', 'villa_stone', 'villa_brown'))
        shops = r.choice(('shops_a', 'shops_b', 'shops_c'))
        for a, bb, L, d, n in E:
            if _street(a, bb, n, roads_) and L > 4:
                _wall(bag, shops, [a, bb], z, z+3.6, g, bay=4.0)
            else:
                _wall(bag, 'villa_stone', [a, bb], z, z+3.6, g, bay=3.33)
            _floorwise(bag, wall, a, bb, z+3.6, top, g, 3.0)
        roof = 'roof_green'
        _parapet(bag, p, top, g, 'curb', 0.9)
    elif kind == 'slab':
        wall = r.choice(('apt_white', 'apt_cream')) if not re.match(r'^5\d\d동$', b.name) else 'apt_cream'
        rect = np.array(p.minimum_rotated_rectangle.exterior.coords)
        s0, s1 = rect[1]-rect[0], rect[2]-rect[1]
        axis = s0 if np.linalg.norm(s0) > np.linalg.norm(s1) else s1
        axis = axis/np.linalg.norm(axis)
        for a, bb, L, d, n in E:
            end = abs(float(n@axis)) > 0.7
            _wall(bag, 'apt_end' if end else wall, [a, bb], z, top, g, bay=(3.0 if end else 8.0) if L > 3 else 0)
        roof = 'roof_green'
        _parapet(bag, p, top, g, 'curb', 1.2)
        _numbers(bag, b, top, g, r)
    elif kind == 'highrise':
        for a, bb, L, d, n in E:
            _wall(bag, 'lobby', [a, bb], z, z+5.0, g, bay=3.0)
            _floorwise(bag, 'resi_tower', a, bb, z+5.0, top, g, 3.1)
        _parapet(bag, p, top, g, 'metal_grey', 1.6, 0.4)
        inner = p.buffer(-p.length/60-1.5, join_style='mitre')
        for q in polys(inner):
            for a, bb, L, d, n in _edges(q):
                bag.wall('metal_dark', [a, bb], top, top+4.5, 2.0, 2.0, 0, g)
            bag.flat('roof_grey', q, top+4.5, 6.0, g)
        _numbers(bag, b, top, g, r)
    elif kind == 'tower':
        wall = r.choice(('glass_blue', 'glass_blue', 'glass_teal', 'glass_grey', 'glass_bronze'))
        if b.name == '롯데호텔월드':
            wall = 'office_beige'
        for a, bb, L, d, n in E:
            _wall(bag, 'lobby', [a, bb], z, z+6.0, g, bay=3.0)
            _floorwise(bag, wall, a, bb, z+6.0, top, g, 3.9)
        _parapet(bag, p, top, g, 'metal_grey', 2.5, 0.35)
    elif kind in ('mall', 'dept'):
        wall = 'mall' if kind == 'mall' else 'dept'
        for a, bb, L, d, n in E:
            _wall(bag, 'lobby', [a, bb], z, z+6.5, g, bay=3.0)
            _floorwise(bag, wall, a, bb, z+6.5, top, g, 5.5)
        _parapet(bag, p, top, g, 'metal_white', 1.4, 0.5)
        # canopy over the ground floor
        for a, bb, L, d, n in E:
            if L > 6 and _street(a, bb, n, roads_):
                ao, bo = a+n*2.2, bb+n*2.2
                for zz, down in ((z+6.5, False), (z+6.2, True)):
                    q = [(a[0], a[1], zz), (ao[0], ao[1], zz), (bo[0], bo[1], zz), (bb[0], bb[1], zz)]
                    bag.quad('metal_white', *(q[::-1] if down else q), group=g)
                bag.wall('metal_dark', [ao, bo], z+6.2, z+6.5, 2.0, 2.0, 0, g)
        sign = 'sign_mall' if kind == 'mall' else 'sign_dept'
        S = sorted([e for e in E if e[2] > 18], key=lambda e: -e[2])[:3]
        for a, bb, L, d, n in S:
            w = min(26.0, L*0.8)
            _sign(bag, sign, a, bb, n, top-w*160/1024-2.0, w*160/1024, g, 0.8, 26.0)
    elif kind == 'world':
        for a, bb, L, d, n in E:
            _wall(bag, 'lobby', [a, bb], z, z+5.0, g, bay=3.0)
            _floorwise(bag, 'castle_wall' if L < 60 else 'dept', a, bb, z+5.0, top, g, 6.0)
        _parapet(bag, p, top, g, 'paint_cream', 1.5, 0.4)
        a, bb, L, d, n = _longest_street(b, roads_)
        _sign(bag, 'sign_world', a, bb, n, z+12.0, min(30.0, L*.7)*192/1024, g, 0.7)
    elif kind == 'public':
        for a, bb, L, d, n in E:
            _wall(bag, 'lobby', [a, bb], z, z+4.5, g, bay=3.0)
            _floorwise(bag, 'office_beige', a, bb, z+4.5, top, g, 3.6)
        _parapet(bag, p, top, g, 'curb', 1.0)
        if b.name == '송파구청':
            a, bb, L, d, n = _longest_street(b, roads_)
            _sign(bag, 'sign_office', a, bb, n, z+4.8, 2.2, g, 0.5, 8.8)
    elif kind == 'store':
        for a, bb, L, d, n in E:
            _wall(bag, 'lobby', [a, bb], z, z+5.0, g, bay=3.0)
            _floorwise(bag, 'office_white', a, bb, z+5.0, top, g, 4.0)
        _parapet(bag, p, top, g, 'paint_red', 1.2)
    else:                                                   # offices and shop buildings
        style = r.choice(('signs_a', 'signs_b', 'signs_c')) if h <= 26 and b.g.area < 1500 else None
        wall = r.choice(('office_beige', 'office_white', 'office_red', 'glass_grey', 'glass_blue'))
        shops = r.choice(('shops_a', 'shops_b', 'shops_c'))
        for a, bb, L, d, n in E:
            street = _street(a, bb, n, roads_) and L > 4
            if street:
                _wall(bag, shops, [a, bb], z, z+4.5, g, bay=4.0)
            else:
                _wall(bag, 'lobby', [a, bb], z, z+4.5, g, bay=3.0)
            if style and street:
                _wall(bag, style, [a, bb], z+4.5, top, g, bay=3.0)
            else:
                _floorwise(bag, wall if not style else {'signs_a': 'office_beige', 'signs_b': 'office_red', 'signs_c': 'office_white'}[style], a, bb, z+4.5, top, g, 3.6)
        _parapet(bag, p, top, g)
        roof = r.choice(('roof_grey', 'roof_green'))
    if kind == 'world':
        _world_roof(bag, p, top, g)
        for q in polys(p.difference(p.buffer(-45))):
            if q.area > 400:
                _clutter(bag, q, top, g, r, kind)
    else:
        bag.flat(roof, p, top, 6.0, g)
        if kind != 'highrise':
            _clutter(bag, p, top, g, r, kind)

def _world_roof(bag, p, top, g):
    """the indoor park: a flat roof with a long glass vault in the middle"""
    rect = p.minimum_rotated_rectangle
    c = np.array(p.buffer(-20).centroid.coords[0]) if not p.buffer(-20).is_empty else np.array(p.centroid.coords[0])
    R = np.array(rect.exterior.coords)
    s0, s1 = R[1]-R[0], R[2]-R[1]
    L0, L1 = np.linalg.norm(s0), np.linalg.norm(s1)
    u, long_ = (s0/L0, L0) if L0 > L1 else (s1/L1, L1)
    v = np.array((-u[1], u[0]))
    half_l, half_w, rise = long_*0.28, min(L0, L1)*0.17, 14.0
    hole = Polygon([c+u*half_l+v*half_w, c-u*half_l+v*half_w, c-u*half_l-v*half_w, c+u*half_l-v*half_w])
    bag.flat('roof_grey', p.difference(hole), top, 6.0, g)
    n = 14
    ring = [(half_w*math.cos(t), rise*math.sin(t)) for t in np.linspace(0, math.pi, n+1)]
    P = lambda s, q: (*(c+u*s+v*q[0]), top+q[1])
    m = max(2, int(half_l*2/6))
    S = np.linspace(-half_l, half_l, m+1)
    for s0_, s1_ in zip(S[:-1], S[1:]):
        for q0, q1 in zip(ring[:-1], ring[1:]):
            bag.quad('glass_clear', P(s0_, q0), P(s1_, q0), P(s1_, q1), P(s0_, q1), group=g)
    for s in S:
        for q0, q1 in zip(ring[:-1], ring[1:]):
            bag.tube('metal_white', P(s, q0), P(s, q1), 0.28, 4, group=g)
    for q in ring[::2]:
        bag.tube('metal_white', P(-half_l, q), P(half_l, q), 0.2, 4, group=g)
    for s, order in ((half_l, 1), (-half_l, -1)):
        for q0, q1 in zip(ring[:-1], ring[1:]):
            tri = [P(s, (0, 0)), P(s, q0), P(s, q1)]
            bag.add('glass_clear', [tri if order > 0 else tri[::-1]], None, g)

def build(bag, L):
    houses = collect(L['water'], L['road'])
    Z = zones()
    roads_ = L['road']
    shapely.prepare(roads_)
    count = defaultdict(int)
    info, used = [], defaultdict(int)
    isle = landmarks.island()
    rides = ((-225, -413, 18), (-178, -431, 9), (-249, -480, 13), (-206, -368, 7), (-187, -396, 8), (-237, -452, 10), (-287, -428, 26))
    for b in sorted(houses, key=lambda b: (b.g.centroid.x, b.g.centroid.y)):
        if isle.contains(b.g.representative_point()):
            c = b.g.centroid
            if not any(math.dist((c.x, c.y), (x, y)) < rad for x, y, rad in rides):
                count['themepark'] += 1
                g = f'ThemePark_{count["themepark"]}'
                landmarks.fun_house(bag, b.g, b.id % (2**31), g)
                info.append((b, 'themepark', 7.0, g))
            continue
        r = random.Random(b.id % (2**31))
        kind, h, zone = classify(b, Z, r)
        count[kind] += 1
        c = b.g.centroid
        tile = f'{min(3, max(0, int((c.x+500)//TILE)))}{min(3, max(0, int((c.y+500)//TILE)))}'
        if b.name or kind not in ('villa', 'office'):
            g = f'{kind}_{b.name.replace(" ", "") if b.name else count[kind]}'
            used[g] += 1
            if used[g] > 1:
                g += f'_{used[g]}'
        else:
            g = f'{"Villas" if kind == "villa" else "Shops"}_T{tile}'
        one(bag, b, kind, h, g, r, roads_)
        info.append((b, kind, h, g))
    return info, dict(count)
