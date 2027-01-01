"""The theme park on the lake, subway entrances, road name signs."""
import math, random
from lib import *
from ground import SIDE, WATER, foot_bridges

def island():
    g = [i.g for i in items() if i.id == 9932996]
    return g[0].buffer(2.0) if g else Polygon()

def cone(bag, mat, x, y, z, r, h, g, sides=12):
    bag.tube(mat, (x, y, z), (x, y, z+h), r, sides, 0.0, g)

def turret(bag, x, y, z0, h, r, roof, g):
    bag.tube('castle_wall', (x, y, z0), (x, y, z0+h), r, 14, group=g)
    bag.tube('paint_cream', (x, y, z0+h-0.5), (x, y, z0+h+0.4), r*1.18, 14, group=g)
    cone(bag, roof, x, y, z0+h+0.4, r*1.3, r*3.2, g, 14)
    tip = z0+h+0.4+r*3.2
    bag.tube('paint_yellow', (x, y, tip-0.3), (x, y, tip+1.6), 0.09, 5, group=g)
    for s in (1, -1):
        tri = [(x, y, tip+1.55), (x+1.3, y, tip+1.25), (x, y, tip+0.95)]
        bag.add('paint_red', [tri if s > 0 else tri[::-1]], None, g)
    for k in range(3):
        a = k*2.1+0.5
        for z in (z0+h*0.45, z0+h*0.75):
            bag.box('metal_dark', (x+math.cos(a)*r, y+math.sin(a)*r, z), (0.16, 0.7, 1.4), a, group=g)

def castle(bag, cx, cy, yaw):
    """the fairy-tale castle at the end of the bridge; its gate looks along +x after turning by yaw"""
    g = 'Castle'
    ca, sa = math.cos(yaw), math.sin(yaw)
    P = lambda x, y: (cx+ca*x-sa*y, cy+sa*x+ca*y)
    ring = [P(-11, -10), P(9, -10), P(9, 10), P(-11, 10), P(-11, -10)]
    bag.wall('castle_wall', ring, SIDE, SIDE+12, 6, 6, 0, g)
    bag.flat('roof_grey', Polygon(ring), SIDE+12, 6.0, g)
    for a, b in zip(ring[:-1], ring[1:]):
        L = math.dist(a, b)
        d = np.array((b[0]-a[0], b[1]-a[1]))/L
        ang = math.atan2(d[1], d[0])
        for k in range(int(L/2.4)):
            q = np.array(a)+d*(k*2.4+1.0)
            bag.box('paint_cream', (q[0], q[1], SIDE+12), (1.2, 0.5, 1.2), ang, group=g)
    for x, y in ((-11, -10), (9, -10), (9, 10), (-11, 10)):
        turret(bag, *P(x, y), SIDE, 17, 2.4, 'roof_blue', g)
    bag.box('castle_wall', (*P(-3, 0), SIDE+12), (10, 10, 11), yaw, metres=6.0, group=g)
    turret(bag, *P(-3, 0), SIDE+23, 9, 3.4, 'roof_blue', g)
    for x, y, h, roof in ((-7, -5, 15, 'roof_red'), (1, 5, 17, 'roof_red'), (1, -5, 13, 'roof_blue'), (-7, 5, 12, 'roof_blue')):
        turret(bag, *P(x, y), SIDE+12, h, 1.4, roof, g)
    # gate house with two slim towers and an arch
    bag.box('castle_wall', (*P(10.5, 0), SIDE), (3, 8, 13), yaw, metres=6.0, group=g)
    for y in (-4.4, 4.4):
        turret(bag, *P(11.6, y), SIDE, 15, 1.5, 'roof_red', g)
    arch = [(2.6*math.cos(t), 4.2+2.6*math.sin(t)) for t in np.linspace(0, math.pi, 9)]
    front = 12.05
    shape = [(2.6, 0)]+arch+[(-2.6, 0)]
    for (y0, z0), (y1, z1) in zip(shape[:-1], shape[1:]):
        tri = [(*P(front, 0), SIDE+2.0), (*P(front, y0), SIDE+z0), (*P(front, y1), SIDE+z1)]
        bag.add('black', [tri], None, g)
    for (y0, z0), (y1, z1) in zip(arch[:-1], arch[1:]):
        bag.tube('paint_pink', (*P(front+0.1, y0), SIDE+z0), (*P(front+0.1, y1), SIDE+z1), 0.35, 6, group=g)
    cone(bag, 'roof_blue', *P(10.5, 0), SIDE+13, 3.2, 7.0, g, 8)

def gyro_drop(bag, x, y):
    g = 'Ride_GyroDrop'
    bag.tube('metal_white', (x, y, SIDE), (x, y, 70), 1.9, 16, 1.5, g)
    for k in range(4):
        a = math.pi/4+k*math.pi/2
        bag.tube('paint_red', (x+2.0*math.cos(a), y+2.0*math.sin(a), SIDE), (x+1.62*math.cos(a), y+1.62*math.sin(a), 68), 0.18, 5, group=g)
    bag.tube('paint_yellow', (x, y, 70), (x, y, 72.5), 3.0, 16, 2.4, g, cap=True)
    cone(bag, 'paint_red', x, y, 72.5, 2.4, 3.5, g)
    z = 24.0
    ring = [(x+4.6*math.cos(t), y+4.6*math.sin(t)) for t in np.linspace(0, 2*math.pi, 25)]
    for a, b in zip(ring[:-1], ring[1:]):
        bag.tube('paint_blue', (*a, z), (*b, z), 0.4, 6, group=g)
    for k, q in enumerate(ring[:-1]):
        a = math.atan2(q[1]-y, q[0]-x)
        bag.box('paint_yellow', (q[0]+0.5*math.cos(a), q[1]+0.5*math.sin(a), z-1.0), (0.5, 0.8, 1.4), a, group=g)
        if k % 3 == 0:
            bag.tube('metal_grey', (x+1.9*math.cos(a), y+1.9*math.sin(a), z), (*q, z), 0.15, 5, group=g)
    bag.tube('curb', (x, y, SIDE), (x, y, SIDE+0.8), 8.0, 20, group=g, cap=True)

def gyro_swing(bag, x, y):
    g = 'Ride_GyroSwing'
    for s in (-1, 1):
        for t in (-1, 1):
            bag.tube('paint_yellow', (x+s*11, y+t*7, SIDE), (x+s*2.0, y, 24), 0.6, 8, group=g)
    bag.tube('paint_red', (x-3.0, y, 24), (x+3.0, y, 24), 1.0, 10, group=g, cap=True)
    end = (x, y+6.0, 7.0)
    bag.tube('metal_white', (x, y, 24), end, 0.7, 10, group=g)
    bag.tube('paint_blue', (end[0], end[1], 5.6), (end[0], end[1], 7.0), 6.0, 24, group=g, cap=True)
    for k in range(20):
        a = k*math.pi/10
        bag.box('paint_pink', (end[0]+6.2*math.cos(a), end[1]+6.2*math.sin(a), 5.2), (0.7, 0.9, 1.4), a, group=g, bottom=True)
    bag.tube('curb', (x, y+3, SIDE), (x, y+3, SIDE+0.6), 12.0, 24, group=g, cap=True)

def bungee(bag, x, y):
    g = 'Ride_BungeeDrop'
    for k in (-1, 1):
        bag.tube('paint_mint', (x+k*3.5, y, SIDE), (x+k*3.5, y, 30), 0.8, 10, group=g)
        cone(bag, 'paint_pink', x+k*3.5, y, 30, 1.6, 2.6, g)
        bag.box('paint_yellow', (x+k*3.5, y, 12+k*3), (3.2, 3.2, 1.6), group=g, bottom=True)

def carousel(bag, x, y, g='Ride_Swing', R=8.0):
    bag.tube('curb', (x, y, SIDE), (x, y, SIDE+0.6), R, 24, group=g, cap=True)
    bag.tube('paint_cream', (x, y, SIDE), (x, y, 6.0), 1.1, 12, group=g)
    for k in range(16):
        a, b = k*math.pi/8, (k+1)*math.pi/8
        A, B = (x+R*math.cos(a), y+R*math.sin(a), 5.2), (x+R*math.cos(b), y+R*math.sin(b), 5.2)
        bag.add('paint_red' if k % 2 else 'paint_cream', [[A, B, (x, y, 9.4)]], None, g)
        bag.add('paint_red' if k % 2 else 'paint_cream', [[B, A, (x, y, 5.6)]], None, g)
        bag.quad('paint_yellow', (A[0], A[1], 4.6), (B[0], B[1], 4.6), B, A, group=g)
        if k % 2 == 0:
            q = (x+(R-1.4)*math.cos(a), y+(R-1.4)*math.sin(a))
            bag.tube('paint_yellow', (*q, SIDE+0.6), (*q, 5.4), 0.08, 5, group=g)
            bag.box(('paint_pink', 'paint_mint', 'paint_blue', 'metal_white')[(k//2) % 4], (*q, 1.7), (1.3, 0.45, 0.8), a+math.pi/2, group=g, bottom=True)
    bag.tube('paint_yellow', (x, y, 9.4), (x, y, 11.0), 0.15, 6, group=g)

def spin(bag, x, y):
    g = 'Ride_GyroSpin'
    prof = [(s*13.0, 10.0*(s*s)) for s in np.linspace(-1, 1, 17)]
    for dy in (-1.6, 1.6):
        for (a, za), (b, zb) in zip(prof[:-1], prof[1:]):
            bag.tube('paint_blue', (x+a, y+dy, za+1.2), (x+b, y+dy, zb+1.2), 0.3, 6, group=g)
    for a, z in prof[::2]:
        bag.tube('metal_grey', (x+a, y, SIDE), (x+a, y, z+1.2), 0.25, 6, group=g)
        bag.tube('paint_blue', (x+a, y-1.6, z+1.2), (x+a, y+1.6, z+1.2), 0.2, 5, group=g)
    bag.tube('paint_yellow', (x+6, y, 3.4), (x+6, y, 4.4), 2.6, 14, group=g, cap=True)

def coaster(bag, cx, cy, land):
    """a looping run of track on stilts"""
    g = 'Ride_Atlantis'
    n = 160
    P = []
    for k in range(n):
        t = 2*math.pi*k/n
        P.append((cx+30*math.cos(t)+9*math.cos(3*t), cy+42*math.sin(t)+6*math.sin(2*t), 9+7*math.sin(2*t)+6*max(0.0, math.sin(3*t))))
    for k in range(n):
        a, b = np.array(P[k]), np.array(P[(k+1) % n])
        d = b-a
        side = np.array((-d[1], d[0], 0))
        side /= max(1e-6, np.linalg.norm(side))
        for s in (-0.7, 0.7):
            bag.tube('paint_red', a+side*s, b+side*s, 0.16, 5, group=g)
        if k % 2 == 0:
            bag.tube('paint_cream', a+side*0.7, a-side*0.7, 0.09, 4, group=g)
        if k % 6 == 0:
            bag.tube('metal_white', (a[0], a[1], SIDE if land.contains(Point(a[0], a[1])) else WATER-0.5), (a[0], a[1], a[2]-0.2), 0.28, 6, group=g)

def monorail(bag):
    g = 'Monorail'
    for i in items():
        if i.t.get('name') == '월드모노레일' and i.g.geom_type in ('LineString', 'Polygon'):
            line = i.g if i.g.geom_type == 'LineString' else LineString(i.g.exterior.coords)
            m = max(2, int(line.length/4))
            P = [line.interpolate(k*line.length/m) for k in range(m+1)]
            for k, (a, b) in enumerate(zip(P[:-1], P[1:])):
                bag.tube('paint_blue', (a.x, a.y, 8.0), (b.x, b.y, 8.0), 0.45, 6, group=g)
                if k % 3 == 0:
                    bag.tube('metal_white', (a.x, a.y, WATER-0.5), (a.x, a.y, 7.7), 0.35, 8, group=g)

def bridges(bag, L):
    """foot bridges over the water"""
    for i in foot_bridges(L['road']):
        if not i.g.intersects(L['water']):
            continue
        g = f'Bridge_{i.id}'
        deck = i.g.simplify(0.3)
        bag.flat('plaza', deck, SIDE+0.35, 5.0, g)
        bag.flat('curb', deck, SIDE-0.5, 3.0, g, down=True)
        for p in polys(deck):
            p = orient(p, sign=1.0)
            c = np.array(p.exterior.coords)
            bag.wall('paint_cream', c, SIDE-0.5, SIDE+0.35, 3.0, 1.0, 0, g)
            for a, b in zip(c[:-1], c[1:]):
                m = (a+b)/2
                if not L['water'].buffer(-2.5).contains(Point(m)):
                    continue
                n = max(1, int(math.dist(a, b)/2.5))
                for k in range(n):
                    q0, q1 = a+(b-a)*k/n, a+(b-a)*(k+1)/n
                    bag.box('paint_cream', (q0[0], q0[1], SIDE+0.35), (0.3, 0.3, 1.2), group=g)
                    bag.tube('paint_cream', (q0[0], q0[1], SIDE+1.45), (q1[0], q1[1], SIDE+1.45), 0.1, 5, group=g)
                q = (a+b)/2
                if math.dist(a, b) > 6:
                    bag.tube('stone', (q[0], q[1], WATER-1.5), (q[0], q[1], SIDE-0.5), 0.9, 10, group=g)

def fun_house(bag, p, ident, g):
    """small theme-park building: bright walls under a steep coloured roof"""
    r = random.Random(ident)
    p = orient(p.simplify(0.8), sign=1.0)
    h = r.uniform(4.5, 7.5)
    wall = r.choice(('paint_cream', 'paint_pink', 'paint_mint', 'castle_wall'))
    roof = r.choice(('roof_red', 'roof_teal', 'roof_gold', 'roof_blue'))
    c = np.array(p.exterior.coords)
    bag.wall(wall, c, SIDE, SIDE+h, 6, 6, 0, g)
    if p.area > 250:
        glass = orient(p.buffer(0.08, join_style='mitre'), sign=1.0)
        bag.wall('lobby', np.array(glass.exterior.coords), SIDE+0.2, SIDE+3.0, 9.0, 2.8, 3.0, g)
    o = np.array(p.buffer(0.9, join_style='mitre').exterior.coords)
    o = np.array(orient(Polygon(o), sign=1.0).exterior.coords)
    m = np.array(p.representative_point().coords[0])
    top = (m[0], m[1], SIDE+h+min(9.0, 2.0+math.sqrt(p.area)*0.28))
    for a, b in zip(o[:-1], o[1:]):
        A, B = (a[0], a[1], SIDE+h), (b[0], b[1], SIDE+h)
        bag.add(roof, [[A, B, top]], [[(0, 1), (math.dist(a, b)/4, 1), (math.dist(a, b)/8, 0)]], g)
        bag.add('paint_cream', [[B, A, (m[0], m[1], SIDE+h)]], None, g)
    bag.tube('paint_yellow', top, (top[0], top[1], top[2]+1.5), 0.1, 5, group=g)

def subway(bag, L):
    roads_ = [i.g for i in has('highway', 'primary', 'secondary', 'tertiary') if i.g.geom_type == 'LineString']
    n = 0
    for i in has('railway', 'subway_entrance'):
        if i.type != 'node' or not AREA.buffer(-6).contains(i.g):
            continue
        n += 1
        ref = i.t.get('ref', '')
        g = f'Subway_Exit_{ref or n}' + ('' if ref else 'x')
        near = min(roads_, key=lambda l: l.distance(i.g))
        s = near.project(i.g)
        a, b = near.interpolate(max(0, s-2)), near.interpolate(min(near.length, s+2))
        yaw = math.atan2(b.y-a.y, b.x-a.x)
        x, y = i.g.x, i.g.y
        ca, sa = math.cos(yaw), math.sin(yaw)
        P = lambda u, v, z: (x+ca*u-sa*v, y+sa*u+ca*v, z)
        for v in (-1.7, 1.7):
            bag.box('stone', (*P(0, v, 0)[:2], SIDE), (6.4, 0.3, 0.9), yaw, group=g)
            bag.box('glass_clear', (*P(0, v, 0)[:2], SIDE+0.9), (6.4, 0.06, 1.6), yaw, group=g)
            for u in (-3.1, 0, 3.1):
                bag.tube('metal_grey', P(u, v, SIDE), P(u, v, SIDE+2.9), 0.07, 6, group=g)
        bag.box('stone', (*P(-3.2, 0, 0)[:2], SIDE), (0.3, 3.7, 0.9), yaw, group=g)
        # curved canopy
        prof = [(v, 2.9+0.55*math.cos(v/2.0*math.pi/2)) for v in np.linspace(-2.0, 2.0, 7)]
        for (v0, z0), (v1, z1) in zip(prof[:-1], prof[1:]):
            q = [P(-3.5, v0, SIDE+z0), P(3.5, v0, SIDE+z0), P(3.5, v1, SIDE+z1), P(-3.5, v1, SIDE+z1)]
            bag.quad('metal_white', *q, group=g)
            bag.quad('metal_white', *q[::-1], group=g)
        # stairs going down (drawn dark with lighter nosings)
        bag.flat('black', Polygon([P(u, v, 0)[:2] for u, v in ((-3.0, -1.5), (3.0, -1.5), (3.0, 1.5), (-3.0, 1.5))]), SIDE+0.02, 2.0, g)
        for k in range(9):
            u = 2.7-k*0.62
            bag.box('curb', (*P(u, 0, 0)[:2], SIDE+0.02), (0.14, 3.0, 0.02+0.004*k), yaw, group=g)
        # sign with the station name and the exit number
        for u, flip in ((3.55, 1),):
            bag.quad('sign_subway', P(u, -1.7, SIDE+2.35), P(u, 1.7, SIDE+2.35), P(u, 1.7, SIDE+2.95), P(u, -1.7, SIDE+2.95), group=g)
            bag.quad('metal_grey', P(u-0.01, 1.7, SIDE+2.35), P(u-0.01, -1.7, SIDE+2.35), P(u-0.01, -1.7, SIDE+2.95), P(u-0.01, 1.7, SIDE+2.95), group=g)
        bag.tube('metal_grey', P(4.4, 2.0, SIDE), P(4.4, 2.0, SIDE+3.6), 0.08, 6, group=g)
        digits_ = ref.split('-')[0] if ref else ''
        for k, ch in enumerate(digits_):
            v0 = 2.0-len(digits_)*0.28+k*0.56
            bag.quad('num'+ch, P(4.5, v0, SIDE+3.6), P(4.5, v0+0.56, SIDE+3.6), P(4.5, v0+0.56, SIDE+4.4), P(4.5, v0, SIDE+4.4), group=g)
            bag.quad('num'+ch, P(4.49, v0+0.56, SIDE+3.6), P(4.49, v0, SIDE+3.6), P(4.49, v0, SIDE+4.4), P(4.49, v0+0.56, SIDE+4.4), group=g)

def road_signs(bag, R, C):
    """green direction boards over the big roads"""
    done = []
    for r in R:
        if r.name not in ('올림픽로', '송파대로') or not r.oneway or r.line.length < 60:
            continue
        s = r.line.length*0.5
        p, a, b = r.line.interpolate(s), r.line.interpolate(s-3), r.line.interpolate(s+3)
        if not AREA.buffer(-25).contains(p) or any(math.dist((p.x, p.y), o) < 170 for o in done):
            continue
        done.append((p.x, p.y))
        d = np.array((b.x-a.x, b.y-a.y))
        d /= np.linalg.norm(d)
        right = np.array((d[1], -d[0]))
        g = f'RoadSign_{len(done)}'
        base = np.array((p.x, p.y))+right*(r.width/2+1.4)
        end = base-right*(r.width/2+1.4)
        bag.tube('metal_grey', (*base, SIDE), (*base, 8.2), 0.22, 8, group=g)
        for z in (6.4, 7.8):
            bag.tube('metal_grey', (*base, z), (*end, z), 0.1, 6, group=g)
        across = -right
        c = end+right*0.5
        q0, q1 = c+across*2.6-d*0.15, c-across*2.6-d*0.15
        mat = 'sign_road_olympic' if r.name == '올림픽로' else 'sign_road_songpa'
        bag.quad(mat, (*q0, 5.8), (*q1, 5.8), (*q1, 8.4), (*q0, 8.4), group=g)
        b0, b1 = q0+d*0.28, q1+d*0.28
        bag.quad('metal_grey', (*b1, 5.8), (*b0, 5.8), (*b0, 8.4), (*b1, 8.4), group=g)

def build(bag, L):
    land = AREA.difference(L['water'])
    shapely.prepare(land)
    castle(bag, -225.0, -413.0, math.atan2(-249+393, -309+237))
    gyro_drop(bag, -178.0, -431.0)
    gyro_swing(bag, -249.0, -480.0)
    bungee(bag, -206.0, -368.0)
    carousel(bag, -187.0, -396.0, 'Ride_Carousel', 7.0)
    spin(bag, -237.0, -452.0)
    coaster(bag, -287.0, -428.0, land)
    monorail(bag)
    bridges(bag, L)
    subway(bag, L)
    road_signs(bag, L['R'], L['crossings'])
