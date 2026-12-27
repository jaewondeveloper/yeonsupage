"""python check_seats.py car.blend -> does a seat touch anything on its way back? (its own belt and the floor rails may touch)"""
import bpy, sys, os, math; from mathutils import Matrix, Vector; from mathutils.bvhtree import BVHTree
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import seats
bpy.ops.wm.open_mainfile(filepath=sys.argv[1]); bpy.context.view_layer.update(); O = [o for o in bpy.data.objects if o.type == 'MESH']; H = Vector(seats.HIP)
def tree(o, M=Matrix()): m = o.data; W = M@o.matrix_world; return BVHTree.FromPolygons([W@v.co for v in m.vertices], [p.vertices[:] for p in m.polygons])
seat, back = [o for o in O if o.parent.name == 'Seat_R'], [o for o in O if o.parent.name == 'Seatback_R']
def near(o): b = [o.matrix_world@Vector(c) for c in o.bound_box]; return min(v.x for v in b) < 2.6 and max(v.x for v in b) > .6 and max(v.y for v in b) > 0 and max(v.z for v in b) > .35
rest = [(o.name, tree(o)) for o in O if o not in seat+back and near(o) and not any(w in o.name for w in ('floor', 'belt', 'buckle'))]; bad = 0
for k in (0, .1, .2, .35, .5, .65, .8, .9, 1):
    a, d = seats.pose(k); D = Matrix.Translation((-d, 0, 0)); M = D@Matrix.Translation(H)@Matrix.Rotation(math.radians(a), 4, 'Y')@Matrix.Translation(-H)
    for o, m in [(o, D) for o in seat]+[(o, M) for o in back]:
        t = tree(o, m)
        for n, b in rest:
            q = len(t.overlap(b))
            if q: bad += 1; print(f'at {k:+.2f}: {o.name} x {n}, {q} faces')
print('parts', len(seat), len(back), '| touches', bad)
