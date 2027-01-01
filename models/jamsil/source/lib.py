"""Map data in local metres, a mesh collector and a small GLB writer.
Origin: Lotte World Tower area. x east, y north, z up (metres). glTF gets (x, z, -y)."""
import json, math, os, struct, zlib
import numpy as np
from shapely.geometry import Polygon, LineString, Point, box, MultiPolygon, GeometryCollection
from shapely.geometry.polygon import orient
from shapely.ops import unary_union, polygonize
import shapely
import shapely.ops

HERE = os.path.dirname(os.path.abspath(__file__))
LAT0, LON0 = 37.51260, 127.10255
KX, KY = 111320*math.cos(math.radians(LAT0)), 110950
AREA = box((127.0968-LON0)*KX, (37.5081-LAT0)*KY, (127.1082-LON0)*KX, (37.5171-LAT0)*KY)
TILE = 250.0

# ---------------------------------------------------------------- map data
def _xy(p): return ((p['lon']-LON0)*KX, (p['lat']-LAT0)*KY)

def _geom(e):
    t = e.get('tags', {})
    if e['type'] == 'node':
        return Point(_xy(e))
    if e['type'] == 'way':
        p = [_xy(q) for q in e.get('geometry', []) if q]
        if len(p) < 2:
            return None
        area = len(p) > 3 and p[0] == p[-1] and ('highway' not in t or t.get('area') == 'yes') and 'barrier' not in t and 'railway' not in t
        return Polygon(p).buffer(0) if area else LineString(p)
    outer, inner = [], []
    for m in e.get('members', []):
        if m['type'] == 'way' and m.get('geometry'):
            q = [_xy(q) for q in m['geometry'] if q]
            if len(q) > 1:
                (inner if m.get('role') == 'inner' else outer).append(LineString(q))
    if not outer:
        return None
    o = unary_union(list(polygonize(unary_union(outer))))
    return o.difference(unary_union(list(polygonize(unary_union(inner))))) if inner else o

class Item:
    def __init__(s, g, t, e): s.g, s.t, s.id, s.type = g, t, e['id'], e['type']

_all = None
def items():
    global _all
    if _all is None:
        _all = []
        for e in json.load(open(os.path.join(HERE, 'osm.json')))['elements']:
            g = _geom(e)
            if g is not None and not g.is_empty and g.intersects(AREA):
                _all.append(Item(g, e.get('tags', {}), e))
    return _all

def has(key, *values):
    return [i for i in items() if key in i.t and (not values or i.t[key] in values)]

def heights():
    """footprints with a known height or floor count, from Overture"""
    d = json.load(open(os.path.join(HERE, 'heights.json')))
    return [(Polygon(p).buffer(0), h, f) for p, h, f in d['buildings']]

# ---------------------------------------------------------------- geometry
def polys(g):
    """all polygons inside any geometry"""
    if g is None or g.is_empty:
        return []
    if g.geom_type == 'Polygon':
        return [g]
    return [p for q in getattr(g, 'geoms', []) for p in polys(q)]

def lines(g):
    if g is None or g.is_empty:
        return []
    if g.geom_type in ('LineString', 'LinearRing'):
        return [g]
    return [p for q in getattr(g, 'geoms', []) for p in lines(q)]

def clean_union(L):
    return unary_union([g for g in L if g is not None and not g.is_empty]) if L else Polygon()

def triangles(g):
    """(n, 3, 2) counter-clockwise triangles covering the polygons of g"""
    out = []
    for p in polys(g):
        if p.area < 0.05:
            continue
        p = p.simplify(0.02)
        if p.is_empty or p.geom_type != 'Polygon':
            continue
        try:
            c = shapely.constrained_delaunay_triangles(p)
        except Exception:
            c = shapely.constrained_delaunay_triangles(p.buffer(0.01).simplify(0.05))
        for t in c.geoms:
            a = np.array(t.exterior.coords)[:3]
            u, v = a[1]-a[0], a[2]-a[0]
            cr = u[0]*v[1]-u[1]*v[0]
            if abs(cr) < 1e-4:
                continue
            out.append(a if cr > 0 else a[::-1])
    return np.array(out).reshape(-1, 3, 2)

# ---------------------------------------------------------------- mesh collector
class Bag:
    """triangles grouped by (tile or name, material)"""
    def __init__(s, tiled=True):
        s.d, s.tiled = {}, tiled

    def add(s, mat, V, UV=None, group=None):
        V = np.asarray(V, float).reshape(-1, 3, 3)
        if not len(V):
            return
        UV = np.zeros((len(V), 3, 2)) if UV is None else np.asarray(UV, float).reshape(-1, 3, 2)
        if group is None and s.tiled:
            c = V.mean(1)
            i = np.clip(((c[:, 0]+500)//TILE).astype(int), 0, 3)
            j = np.clip(((c[:, 1]+500)//TILE).astype(int), 0, 3)
            for a, b in sorted(set(zip(i.tolist(), j.tolist()))):
                k = (i == a) & (j == b)
                s.d.setdefault((f'T{a}{b}', mat), []).append((V[k], UV[k]))
        else:
            s.d.setdefault((group or 'M', mat), []).append((V, UV))

    def quad(s, mat, a, b, c, d, uv=None, group=None):
        """a b c d anticlockwise seen from outside"""
        uv = uv if uv is not None else ((0, 1), (1, 1), (1, 0), (0, 0))
        V = [[a, b, c], [a, c, d]]
        U = [[uv[0], uv[1], uv[2]], [uv[0], uv[2], uv[3]]]
        s.add(mat, V, U, group)

    def flat(s, mat, g, z, metres, group=None, down=False):
        """horizontal face over the polygons of g, textured in world metres"""
        if s.tiled and group is None:
            parts = []
            for i in range(4):
                for j in range(4):
                    q = box(-500+i*TILE if i else -1e5, -500+j*TILE if j else -1e5, -500+(i+1)*TILE if i < 3 else 1e5, -500+(j+1)*TILE if j < 3 else 1e5)
                    if g.intersects(q):
                        parts.append((f'T{i}{j}', g.intersection(q)))
        else:
            parts = [(group or 'M', g)]
        for name, q in parts:
            T = triangles(q)
            if not len(T):
                continue
            if down:
                T = T[:, ::-1]
            V = np.concatenate([T, np.full(T.shape[:2]+(1,), float(z))], -1)
            UV = np.stack([T[..., 0]/metres, -T[..., 1]/metres], -1)
            s.d.setdefault((name, mat), []).append((V, UV))

    def wall(s, mat, pts, z0, z1, tw, th, bay=0.0, group=None, u0=0.0, vbase=None):
        """vertical faces along a path; the outside is on the right of the walking direction (a counter-clockwise ring faces out).
        tw, th: metres of one texture repeat. bay: if given, every edge holds a whole number of bays"""
        p = np.asarray(pts, float)
        u = u0
        vb = z0 if vbase is None else vbase
        for a, b in zip(p[:-1], p[1:]):
            L = float(np.linalg.norm(b-a))
            if L < 0.05:
                continue
            if bay:
                n = max(1, round(L/bay))
                ua, ub = 0.0, n*bay/tw
            else:
                ua, ub = u/tw, (u+L)/tw
                u += L
            va, vc = -(z0-vb)/th, -(z1-vb)/th
            s.quad(mat, (a[0], a[1], z0), (b[0], b[1], z0), (b[0], b[1], z1), (a[0], a[1], z1), ((ua, va), (ub, va), (ub, vc), (ua, vc)), group)

    def box(s, mat, c, size, yaw=0.0, metres=2.0, group=None, bottom=False):
        """c: centre of the base, size (along x, along y, height)"""
        x, y, z = c
        w, d, h = size
        ca, sa = math.cos(yaw), math.sin(yaw)
        P = [(x+ca*i*w/2-sa*j*d/2, y+sa*i*w/2+ca*j*d/2) for i, j in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        u = 0.0
        for a, b in zip(P, P[1:]+P[:1]):
            L = math.dist(a, b)
            s.quad(mat, (a[0], a[1], z), (b[0], b[1], z), (b[0], b[1], z+h), (a[0], a[1], z+h),
                   ((u/metres, -z/metres), ((u+L)/metres, -z/metres), ((u+L)/metres, -(z+h)/metres), (u/metres, -(z+h)/metres)), group)
            u += L
        uv = [(q[0]/metres, -q[1]/metres) for q in P]
        s.quad(mat, *[(q[0], q[1], z+h) for q in P], uv, group)
        if bottom:
            s.quad(mat, *[(q[0], q[1], z) for q in P[::-1]], uv[::-1], group)

    def tube(s, mat, a, b, r, sides=6, r1=None, group=None, cap=False):
        a, b = np.asarray(a, float), np.asarray(b, float)
        r1 = r if r1 is None else r1
        t = b-a
        L = np.linalg.norm(t)
        if L < 1e-6:
            return
        t = t/L
        u = np.cross(t, (0, 0, 1) if abs(t[2]) < 0.9 else (1, 0, 0))
        u /= np.linalg.norm(u)
        v = np.cross(t, u)
        th = np.linspace(0, 2*math.pi, sides+1)
        ring = lambda c, rr: [c+rr*(math.cos(x)*u+math.sin(x)*v) for x in th]
        A, B = ring(a, r), ring(b, r1)
        for i in range(sides):
            if r1 > 1e-4:
                s.quad(mat, A[i], A[i+1], B[i+1], B[i], ((i/sides, 1), ((i+1)/sides, 1), ((i+1)/sides, 0), (i/sides, 0)), group)
            else:
                s.add(mat, [[A[i], A[i+1], b]], [[(i/sides, 1), ((i+1)/sides, 1), ((i+.5)/sides, 0)]], group)
            if cap and r1 > 1e-4:
                s.add(mat, [[b, B[i], B[i+1]]], None, group)

    def meshes(s, cap=14000):
        """{name: (material, V, UV)}, no mesh over `cap` triangles"""
        out = {}
        for (name, mat), L in s.d.items():
            V = np.concatenate([a for a, _ in L])
            U = np.concatenate([b for _, b in L])
            def split(V, U):
                if len(V) <= cap:
                    return [(V, U)]
                c = V.mean(1)
                a = np.ptp(c, 0)[:2].argmax()
                o = np.argsort(c[:, a], kind='stable')
                h = len(o)//2
                return split(V[o[:h]], U[o[:h]])+split(V[o[h:]], U[o[h:]])
            S = split(V, U)
            for i, (v, u) in enumerate(S):
                out[f'{name}_{mat}'+(f'_{i+1}' if len(S) > 1 else '')] = (mat, v, u)
        return out

    def count(s):
        return sum(len(a) for L in s.d.values() for a, _ in L)

# ---------------------------------------------------------------- GLB
def write_glb(path, groups, materials, texdir, protos=None, instances=()):
    """groups: {group name: {mesh name: (material, V, UV)}}; one node per group holds its meshes.
    protos: {name: {mesh name: (material, V, UV)}} placed by instances [(name, x, y, z, yaw)] (shared mesh data)"""
    buf = bytearray()
    views, accessors, meshes, nodes, mats, textures, images = [], [], [], [], [], [], []
    mat_index, img_index = {}, {}

    def view(data, target=None):
        while len(buf) % 4:
            buf.append(0)
        v = dict(buffer=0, byteOffset=len(buf), byteLength=len(data))
        if target:
            v['target'] = target
        buf.extend(data)
        views.append(v)
        return len(views)-1

    def accessor(a, ctype, kind, target, minmax=False):
        d = dict(bufferView=view(a.tobytes(), target), componentType=ctype, count=len(a), type=kind)
        if minmax:
            d['min'], d['max'] = a.min(0).tolist(), a.max(0).tolist()
        accessors.append(d)
        return len(accessors)-1

    def texture(file):
        if file not in img_index:
            with open(os.path.join(texdir, file), 'rb') as f:
                data = f.read()
            images.append(dict(bufferView=view(data), mimeType='image/png', name=os.path.splitext(file)[0]))
            textures.append(dict(source=len(images)-1, sampler=0))
            img_index[file] = len(textures)-1
        return dict(index=img_index[file])

    def material(name):
        if name not in mat_index:
            m = materials[name]
            pbr = dict(baseColorTexture=texture(m['color']), metallicFactor=m.get('metal', 0.0), roughnessFactor=m.get('rough', 0.8))
            if m.get('mr'):
                pbr['metallicRoughnessTexture'] = texture(m['mr'])
                pbr['metallicFactor'] = pbr['roughnessFactor'] = 1.0
            d = dict(name=name, pbrMetallicRoughness=pbr)
            if m.get('alpha'):
                d['alphaMode'] = m['alpha']
            if m.get('double'):
                d['doubleSided'] = True
            mats.append(d)
            mat_index[name] = len(mats)-1
        return mat_index[name]

    def primitive(mat, V, U):
        P = V.reshape(-1, 3)[:, [0, 2, 1]]*[1, 1, -1]
        f = np.cross(V[:, 1]-V[:, 0], V[:, 2]-V[:, 0])[:, [0, 2, 1]]*[1, 1, -1]
        f = f/np.maximum(np.linalg.norm(f, axis=1), 1e-12)[:, None]
        N = np.repeat(f, 3, axis=0)
        T = U.reshape(-1, 3, 2)
        T = (T-np.floor(T.min(1))[:, None]).reshape(-1, 2)          # whole repeats removed per triangle
        key = np.round(np.c_[P*500, N*100, T*1000]).astype(np.int64)
        _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
        return dict(attributes=dict(
            POSITION=accessor(P[first].astype(np.float32), 5126, 'VEC3', 34962, True),
            NORMAL=accessor(N[first].astype(np.float32), 5126, 'VEC3', 34962),
            TEXCOORD_0=accessor(T[first].astype(np.float32), 5126, 'VEC2', 34962)),
            indices=accessor(inv.ravel().astype(np.uint32), 5125, 'SCALAR', 34963), material=material(mat))

    total = 0
    roots = []
    for group, content in groups.items():
        children = []
        for name, (mat, V, U) in content.items():
            meshes.append(dict(name=name, primitives=[primitive(mat, V, U)]))
            nodes.append(dict(name=name, mesh=len(meshes)-1))
            children.append(len(nodes)-1)
            total += len(V)
        if children:
            nodes.append(dict(name=group, children=children))
            roots.append(len(nodes)-1)
    shared, size = {}, {}
    for name, content in (protos or {}).items():
        meshes.append(dict(name=name, primitives=[primitive(mat, V, U) for mat, V, U in content.values()]))
        shared[name] = len(meshes)-1
        size[name] = sum(len(V) for _, V, _ in content.values())
    children = []
    for k, (name, x, y, z, yaw) in enumerate(instances):
        nodes.append(dict(name=f'{name}_{k}', mesh=shared[name], translation=[round(x, 3), round(z, 3), round(-y, 3)],
                          rotation=[0, round(math.sin(yaw/2), 6), 0, round(math.cos(yaw/2), 6)]))
        children.append(len(nodes)-1)
        total += size[name]
    if children:
        nodes.append(dict(name='Props', children=children))
        roots.append(len(nodes)-1)
    while len(buf) % 4:
        buf.append(0)
    doc = dict(asset=dict(version='2.0', generator='jamsil builder', copyright='Map data © OpenStreetMap contributors (ODbL), Overture Maps Foundation'),
               scene=0, scenes=[dict(nodes=roots)], nodes=nodes, meshes=meshes, materials=mats, textures=textures,
               images=images, samplers=[dict(wrapS=10497, wrapT=10497, magFilter=9729, minFilter=9987)],
               accessors=accessors, bufferViews=views, buffers=[dict(byteLength=len(buf))])
    j = json.dumps(doc, separators=(',', ':')).encode()
    j += b' '*((4-len(j) % 4) % 4)
    with open(path, 'wb') as f:
        f.write(struct.pack('<III', 0x46546C67, 2, 12+8+len(j)+8+len(buf)))
        f.write(struct.pack('<II', len(j), 0x4E4F534A)+j)
        f.write(struct.pack('<II', len(buf), 0x004E4942)+bytes(buf))
    return total, len(meshes)
