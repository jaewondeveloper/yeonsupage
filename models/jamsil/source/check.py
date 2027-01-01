"""python check.py: rebuilds the geometry and checks it (faces, sizes, gaps, placement)."""
import math
from lib import *
import ground, buildings, landmarks, props

bag = Bag()
L = ground.build(bag)
G = {k: v for k, v in bag.meshes().items()}
bad = 0
def ok(name, cond, note=''):
    global bad
    bad += not cond
    print('ok  ' if cond else 'FAIL', name, note)

def normals(V):
    f = np.cross(V[:, 1]-V[:, 0], V[:, 2]-V[:, 0])
    return f/np.maximum(np.linalg.norm(f, axis=1), 1e-12)[:, None]

flat = [(k, V) for k, (m, V, U) in G.items() if m in ('asphalt', 'paver', 'grass', 'plaza', 'water', 'path', 'bikepath', 'mark_white', 'mark_yellow', 'mark_blue')]
down = sum(int((normals(V)[:, 2] < 0.99).sum()) for k, V in flat)
ok('flat ground faces up', down == 0, f'{down} wrong')
layers = ['road', 'curb', 'walk', 'bike', 'path', 'promenade', 'grass', 'plaza', 'water']
total = sum(L[k].area for k in layers)
cover = unary_union([L[k] for k in layers])
hole = L['ground'].difference(cover.buffer(0.05)).area
ok('no holes in the ground', hole < 5, f'{hole:.1f} m2 uncovered of {L["ground"].area:.0f}')
ok('layers do not overlap', total-cover.area < 60, f'{total-cover.area:.1f} m2 doubled')

houses = buildings.collect(L['water'], L['road'])
Z = buildings.zones()
roads_ = L['road']
import random
inward = checked = 0
for b in houses:
    r = random.Random(b.id % (2**31))
    kind, h, zone = buildings.classify(b, Z, r)
    one = Bag(False)
    buildings.one(one, b, kind, h, 'x', r, roads_)
    p = b.g.simplify(0.35)
    if p.geom_type != 'Polygon':
        continue
    for (name, mat), chunks in one.d.items():
        if not mat.startswith(('villa_', 'apt_', 'office_', 'glass_', 'lobby', 'shops_', 'signs_', 'resi', 'mall', 'dept', 'castle_wall')) or mat == 'glass_clear':
            continue
        for V, U in chunks:
            n = normals(V)
            c = V.mean(1)+n*0.2
            side = np.abs(n[:, 2]) < 0.1
            checked += int(side.sum())
            inward += int(shapely.contains_xy(p.buffer(-0.05), c[side, 0], c[side, 1]).sum())
ok('building walls face outwards', inward < checked*0.002, f'{inward} of {checked} face inwards')
for name, b in props.prototypes().items():
    n = sum(len(V) for _, V, _ in b.meshes().values())
    ok(f'prop {name}', n < 2000, f'{n} triangles')
landmarks.build(bag, L)
buildings.build(bag, L)
M = bag.meshes()
big = max(len(V) for _, V, _ in M.values())
span = max(float(np.ptp(V.reshape(-1, 3), 0)[:2].max()) for _, V, _ in M.values())
ok('triangles per mesh', big <= 15000, f'largest {big}')
ok('part size under 2048 studs', span/0.28 < 2040, f'longest {span/0.28:.0f} studs')
print('failures', bad)
