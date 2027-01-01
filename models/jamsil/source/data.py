"""Read the map data into local metres. Origin: middle of Lotte World Tower. x east, y north."""
import json, math, collections as C
import numpy as np, pyarrow.parquet as pq
from shapely.geometry import Polygon, LineString, Point, box, MultiPolygon
from shapely.ops import unary_union, polygonize, linemerge
from shapely import wkb
E = json.load(open('osm.json'))['elements']
LAT0, LON0 = 37.51260, 127.10255
KX, KY = 111320*math.cos(math.radians(LAT0)), 110950
xy = lambda p: ((p['lon']-LON0)*KX, (p['lat']-LAT0)*KY)
AREA = box((127.0968-LON0)*KX, (37.5081-LAT0)*KY, (127.1082-LON0)*KX, (37.5171-LAT0)*KY)
def geom(e):
    t = e.get('tags', {})
    if e['type'] == 'node': return Point(xy(e))
    if e['type'] == 'way':
        p = [xy(q) for q in e.get('geometry', []) if q]
        if len(p) < 2: return None
        area = len(p) > 3 and p[0] == p[-1] and ('highway' not in t or t.get('area') == 'yes') and 'barrier' not in t
        return Polygon(p).buffer(0) if area else LineString(p)
    O, I = [], []
    for m in e.get('members', []):
        if m['type'] == 'way' and m.get('geometry'):
            (I if m.get('role') == 'inner' else O).append(LineString([xy(q) for q in m['geometry'] if q]))
    if not O: return None
    o = unary_union(list(polygonize(unary_union(O))))
    return o.difference(unary_union(list(polygonize(unary_union(I))))) if I else o
ALL = []
for e in E:
    g = geom(e)
    if g is not None and not g.is_empty and g.intersects(AREA): ALL.append((g, e.get('tags', {}), e))
def has(k, v=None): return [(g, t) for g, t, _ in ALL if k in t and (v is None or t[k] in v)]
def overture():
    t = pq.read_table('building.parquet').to_pylist(); out = []
    for r in t:
        g = wkb.loads(r['geometry'])
        polys = g.geoms if g.geom_type == 'MultiPolygon' else [g]
        for p in polys:
            q = Polygon([((a-LON0)*KX, (b-LAT0)*KY) for a, b in p.exterior.coords]).buffer(0)
            if q.intersects(AREA): out.append((q, r))
    return out
