"""Ground layers, roads with their markings, crossings, the lake and its banks."""
import math
from collections import defaultdict
from lib import *

SIDE = 0.15                                   # pavement height above the road
WATER = -1.0
MAJOR = ('primary', 'secondary', 'tertiary', 'residential', 'primary_link', 'tertiary_link', 'trunk_link')
BIG = ('primary', 'secondary', 'tertiary')

def underground(t):
    return t.get('tunnel') == 'yes' or t.get('layer', '0').startswith('-') or t.get('indoor') == 'yes'

class Road:
    def __init__(s, i):
        t = i.t
        s.line, s.kind, s.t = i.g, t['highway'], t
        s.oneway = t.get('oneway') == 'yes'
        s.name = t.get('name', '')
        n = t.get('lanes', '')
        n = int(n) if n.isdigit() else None
        if s.kind == 'primary':
            n, lw = n or 4, 3.25
        elif s.kind == 'secondary':
            n, lw = n or 4, 3.1
        elif s.kind == 'tertiary':
            n, lw = n or (2 if s.oneway else 4), 3.1
        elif s.kind == 'residential':
            n, lw = n or 2, 3.0
        elif s.kind == 'busway':
            n, lw = n or 1, 3.5
        elif s.kind.endswith('_link'):
            n, lw = n or 1, 3.8
        else:
            n, lw = n or (1 if s.oneway else 2), 2.9
        s.lanes, s.width = n, n*lw+0.7

def roads():
    out = []
    for i in has('highway'):
        if i.g.geom_type == 'LineString' and not underground(i.t) and i.t['highway'] in MAJOR+('service', 'busway'):
            out.append(Road(i))
    return out

def foot_bridges(road):
    """mapped bridge outlines that are not under a road (road bridges already have the road on them)"""
    return [i for i in has('man_made', 'bridge') if i.g.geom_type in ('Polygon', 'MultiPolygon') and i.g.intersection(road).area < 0.3*i.g.area]

def building_union():
    return clean_union([i.g for i in has('building') if i.g.geom_type != 'Point'])

def layers():
    R = roads()
    road = clean_union([r.line.buffer(r.width/2, cap_style='round', quad_segs=4) for r in R])
    road = road.buffer(2.5, quad_segs=4).buffer(-2.5, quad_segs=4).simplify(0.15).intersection(AREA)
    lake = clean_union([i.g for i in has('natural', 'water') if i.g.geom_type != 'Point'])
    water = lake.difference(road.buffer(1.0)).intersection(AREA).simplify(0.25)
    curb = road.buffer(0.3, quad_segs=3).difference(road).difference(water).intersection(AREA)
    walk = clean_union([r.line.buffer(r.width/2+4.5, quad_segs=4) for r in R if r.kind in MAJOR])
    walk = walk.difference(road).difference(curb).difference(water).intersection(AREA)
    foot = [i for i in has('highway') if i.g.geom_type == 'LineString' and not underground(i.t)]
    bike = clean_union([i.g.buffer(1.3, quad_segs=3) for i in foot if i.t['highway'] == 'cycleway'])
    path = clean_union([i.g.buffer(1.4, quad_segs=3) for i in foot if i.t['highway'] in ('footway', 'steps', 'pedestrian', 'path') and i.t.get('footway') != 'crossing'])
    promenade = lake.buffer(5.5, quad_segs=4).difference(lake.buffer(1.2, quad_segs=4))
    taken = unary_union([road, curb, water])
    bike = bike.difference(taken).intersection(AREA)
    path = path.difference(unary_union([taken, bike])).intersection(AREA)
    promenade = promenade.difference(unary_union([taken, bike, path])).intersection(AREA)
    green = [i.g for i in has('leisure', 'park') if i.g.geom_type != 'Point'] + [i.g for i in has('landuse', 'grass', 'traffic_island') if i.g.geom_type != 'Point']
    park = clean_union(green)
    # lawns around the apartment blocks
    houses = building_union()
    for i in has('landuse', 'residential'):
        if i.g.geom_type != 'Point':
            near = houses.intersection(i.g.buffer(20))
            park = park.union(i.g.difference(near.buffer(7, quad_segs=2)).buffer(-5).buffer(2))
    foot_ = [i.g for i in has('building') if i.g.geom_type != 'Point']+[p for p, _, _ in heights()]
    sticking = clean_union([g for g in foot_ if AREA.contains(g.representative_point()) and not AREA.contains(g)])
    ground_ = AREA.union(sticking.buffer(4, join_style='mitre')).simplify(0.2)
    used = unary_union([taken, walk, bike, path, promenade])
    grass = park.difference(used).intersection(AREA).simplify(0.3)
    plaza = ground_.difference(unary_union([used, grass]))
    return dict(R=R, road=road, water=water, curb=curb, walk=walk, bike=bike, path=path, promenade=promenade, park=park, grass=grass, plaza=plaza, lake=lake, ground=ground_)

def junctions(R):
    """points where two major roads really cross or fork"""
    at = defaultdict(list)
    for k, r in enumerate(R):
        if r.kind not in MAJOR:
            continue
        p = list(r.line.coords)
        for n, q in enumerate(p):
            for m in (n-1, n+1):
                if 0 <= m < len(p):
                    a = math.atan2(p[m][1]-q[1], p[m][0]-q[0])
                    at[(round(q[0], 1), round(q[1], 1))].append((a, r.width, k))
    out = []
    for pt, L in at.items():
        turns = any(abs((a-b+math.pi) % (2*math.pi)-math.pi) > 0.6 and abs((a-b+math.pi) % (2*math.pi)-math.pi) < 2.6 for a, _, _ in L for b, _, _ in L)
        if len(L) >= 3 and turns:
            out.append((Point(pt), max(w for _, w, _ in L)))
    return out

def crossing_list(R):
    """(centre, travel direction, carriageway width, road)"""
    big = [r for r in R if r.kind in MAJOR]
    pts = [i.g for i in has('highway', 'crossing') if i.type == 'node']
    for i in has('footway', 'crossing'):
        for r in big:
            x = i.g.intersection(r.line)
            if not x.is_empty:
                pts.append(x.centroid)
    out = []
    for p in pts:
        if not AREA.buffer(-4).contains(p):
            continue
        d, r = min(((r.line.distance(p), r) for r in big), key=lambda q: q[0])
        if d > 3:
            continue
        s = r.line.project(p)
        a = r.line.interpolate(max(0, s-3))
        b = r.line.interpolate(min(r.line.length, s+3))
        v = np.array([b.x-a.x, b.y-a.y])
        if np.linalg.norm(v) < 0.5:
            continue
        v /= np.linalg.norm(v)
        c = r.line.interpolate(s)
        if all(math.dist((c.x, c.y), o[0]) > 9 for o in out):
            out.append(((c.x, c.y), (v[0], v[1]), r.width, r))
    return out

def _strip(bag, mat, line, width, z, metres=2.0):
    g = line.buffer(width/2, cap_style='flat', join_style='mitre', mitre_limit=2)
    bag.flat(mat, g, z, metres)

def markings(bag, L):
    R = L['R']
    J = junctions(R)
    blank = clean_union([p.buffer(w/2+2.5, quad_segs=4) for p, w in J])
    blank = blank.buffer(9, quad_segs=4).buffer(-9, quad_segs=4)
    C = crossing_list(R)
    zebra_area = []
    for (x, y), (dx, dy), w, r in C:
        a = np.array((x, y)); d = np.array((dx, dy)); n = np.array((-dy, dx))
        zebra_area.append(Polygon([a+d*3.2+n*(w/2+1), a-d*3.2+n*(w/2+1), a-d*3.2-n*(w/2+1), a+d*3.2-n*(w/2+1)]))
        k = -w/2+0.6
        while k+0.5 <= w/2-0.4:
            q = [a+n*k-d*2.5, a+n*(k+0.5)-d*2.5, a+n*(k+0.5)+d*2.5, a+n*k+d*2.5]
            bag.flat('mark_white', Polygon(q).intersection(L['road']), 0.022, 2.0)
            k += 1.05
        if r.oneway and r.kind in BIG:
            b = a-d*4.2
            bag.flat('mark_white', Polygon([b+n*(w/2-0.5), b-d*0.4+n*(w/2-0.5), b-d*0.4-n*(w/2-0.5), b-n*(w/2-0.5)]).intersection(L['road']), 0.022, 2.0)
    blank = unary_union([blank]+zebra_area)
    acc = defaultdict(list)                     # (material, dashed) -> lines
    through = clean_union([r.line.buffer(r.width/2-0.3, cap_style='flat') for r in R if r.kind in BIG or r.kind == 'residential'])
    for r in R:
        if r.kind not in MAJOR and r.kind != 'busway':
            continue
        h = r.width/2-0.4
        def off(d):
            return r.line.offset_curve(d, join_style='round') if abs(d) > 1e-6 else r.line
        if r.kind == 'busway':
            for d in (h, -h):
                acc[('mark_blue', False)].append(off(d))
            continue
        if r.kind.endswith('_link'):
            for d in (h, -h):
                acc[('mark_white', False)].append(off(d).difference(through))
            continue
        lw = (r.width-0.7)/r.lanes
        if r.oneway:
            acc[('mark_yellow', False)].append(off(h))
            acc[('mark_white', False)].append(off(-h))
            for k in range(1, r.lanes):
                acc[('mark_white', True)].append(off(r.width/2-0.35-k*lw))
        else:
            for d in (0.14, -0.14):
                acc[('mark_yellow', False)].append(off(d))
            if r.kind != 'residential':
                for d in (h, -h):
                    acc[('mark_white', False)].append(off(d))
                for k in range(1, r.lanes):
                    d = r.width/2-0.35-k*lw
                    if abs(d) > 0.8:
                        acc[('mark_white', True)].append(off(d))
    for (mat, dashed), group in acc.items():
        seg = []
        for g in group:
            for l in lines(g):
                if dashed:
                    s = 1.0
                    while s < l.length-3:
                        seg.append(shapely.ops.substring(l, s, s+3.0))
                        s += 8.0
                else:
                    seg.append(l)
        paint = clean_union([l.buffer(0.075, cap_style='flat', join_style='mitre', mitre_limit=2) for l in seg])
        paint = paint.difference(blank).intersection(L['road'])
        bag.flat(mat, paint, 0.012 if mat != 'mark_white' else 0.017, 2.0)
    return C, J, blank

def build(bag):
    L = layers()
    bag.flat('asphalt', L['road'], 0.0, 9.0)
    bag.flat('curb', L['curb'], SIDE+0.005, 2.0)
    bag.flat('paver', L['walk'], SIDE, 4.0)
    bag.flat('bikepath', L['bike'], SIDE+0.012, 4.0)
    bag.flat('path', L['path'], SIDE+0.008, 4.0)
    bag.flat('bikepath', L['promenade'], SIDE+0.004, 4.0)
    bag.flat('grass', L['grass'], SIDE, 11.0)
    bag.flat('plaza', L['plaza'], SIDE, 7.0)
    bag.flat('water', L['water'], WATER, 22.0)
    # kerb faces look into the road
    for p in polys(L['road']):
        p = orient(p, sign=-1.0)
        for ring in [p.exterior]+list(p.interiors):
            c = np.array(ring.coords)
            for a, b in zip(c[:-1], c[1:]):
                m = (a+b)/2
                if AREA.buffer(-0.3).contains(Point(m)):
                    bag.wall('curb', [a, b], 0.0, SIDE+0.005, 2.0, 0.5)
    # stone banks around the water, facing the water
    for p in polys(L['water']):
        p = orient(p, sign=-1.0)
        for ring in [p.exterior]+list(p.interiors):
            bag.wall('stone', np.array(ring.coords), WATER-1.2, SIDE, 4.0, 4.0)
    # railing along the bank
    decks = clean_union([i.g for i in foot_bridges(L['road'])]).buffer(1.5)
    shapely.prepare(decks)
    for p in polys(L['water']):
        for ring in [p.exterior]+list(p.interiors):
            line = LineString(ring.coords)
            inner = p.buffer(-0.01)
            n = int(line.length/2.4)
            P = [line.interpolate(k*line.length/max(1, n)) for k in range(n+1)]
            for a, b in zip(P[:-1], P[1:]):
                if not AREA.buffer(-1).contains(a) or decks.contains(a) or decks.contains(b):
                    continue
                bag.box('metal_dark', (a.x, a.y, SIDE), (0.09, 0.09, 1.05), metres=1.0)
                for z in (0.55, 1.08):
                    bag.tube('metal_dark', (a.x, a.y, SIDE+z), (b.x, b.y, SIDE+z), 0.035, 4)
    # edge of the map: a skirt so nothing is seen from underneath
    for p in polys(L['ground']):
        rim = shapely.segmentize(orient(p, sign=1.0).exterior, 60.0)
        bag.wall('stone', np.array(rim.coords), -3.0, SIDE, 4.0, 4.0)
    C, J, blank = markings(bag, L)
    L['crossings'], L['junctions'], L['blank'] = C, J, blank
    return L
