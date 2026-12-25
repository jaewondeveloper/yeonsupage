"""python build.py [mesh_res] [out.blend]  -> assembles the car in Blender (bpy 4.5)"""
import sys, os, math, bpy, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import parts
from shape import *
from mathutils import Matrix
res = float(sys.argv[1]) if len(sys.argv) > 1 else .012; out = sys.argv[2] if len(sys.argv) > 2 else 'car.blend'
bpy.ops.wm.read_factory_settings(use_empty=True)
#          base colour          metal rough  extras
MATS = dict(
 paint=((.56,.555,.585),.78,.34,dict(coat=1,coat_rough=.02)), chrome=((.86,.87,.88),1,.07,{}), gloss_black=((.006,.006,.007),0,.10,dict(coat=1)),
 black_plastic=((.012,.012,.013),0,.6,{}), grille_black=((.003,.003,.003),0,.85,{}), glass=((.42,.46,.47),0,.0,dict(trans=1)), roof_glass=((.004,.004,.005),0,.03,dict(coat=1)),
 lamp_glass=((1,1,1),0,0,dict(trans=1)), lamp_dark=((.15,.155,.17),.5,.36,{}), lens=((.55,.62,.72),.3,.04,dict(coat=1)), tail_glass=((.70,.05,.09),0,.02,dict(trans=1)), tail_dark=((.035,.002,.004),0,.55,{}),
 light_white=((1,1,1),0,.4,dict(emit=((.86,.93,1),6))), light_red=((1,.06,.07),0,.4,dict(emit=((1,.075,.085),.85))), light_amber=((.9,.35,.05),0,.3,dict(emit=((1,.3,.03),.3))),
 mirror=((.8,.82,.84),1,.01,{}), rubber=((.014,.014,.015),0,.72,{}), rim=((.80,.80,.81),1,.33,{}), rim_dark=((.012,.012,.013),.3,.28,{}), steel=((.42,.42,.43),1,.34,{}), caliper=((.05,.05,.055),.5,.35,{}),
 leather=((.36,.255,.175),0,.52,{}), leather_dark=((.030,.024,.021),0,.45,{}), interior_dark=((.028,.023,.021),0,.55,{}), headliner=((.42,.36,.30),0,.9,{}), wood=((.075,.032,.016),0,.18,dict(coat=1)),
 carpet=((.022,.021,.022),0,.95,{}), insulation=((.03,.03,.032),0,.95,{}), frame=((.23,.25,.27),.55,.42,{}), alu=((.60,.61,.63),1,.36,{}), cast=((.33,.33,.34),.9,.55,{}), iron=((.12,.115,.11),.8,.6,{}), hose=((.016,.016,.017),0,.5,{}), engine_cover=((.022,.023,.025),.2,.38,dict(coat=.4)), exhaust=((.47,.44,.41),1,.33,{}), fluid=((.62,.66,.62),0,.35,{}), copper=((.62,.30,.14),1,.35,{}), cap_yellow=((.75,.50,.02),0,.4,{}), cap_blue=((.03,.16,.5),0,.4,{}), light_ambient=((.2,.6,1),0,.4,dict(emit=((.10,.45,1),4))),
 screen=((.01,.012,.02),0,.08,dict(emit=((.05,.16,.38),.8))), plate=((.008,.009,.010),0,.62,{}), plate_text=((.80,.81,.82),0,.45,{}), tail_chrome=((.55,.12,.12),1,.18,{}), light_red_soft=((.8,.02,.04),0,.4,dict(emit=((1,.02,.05),.75))), tail_prism=((.42,.012,.02),.2,.12,dict(coat=1)), tail_reflector=((.30,.006,.012),.1,.22,dict(coat=1)), lamp_grey=((.26,.27,.29),.45,.36,{}), lamp_silver=((.66,.68,.72),.85,.28,{}), light_white_soft=((1,1,1),0,.4,dict(emit=((.80,.88,1),2.4))),
 chrome_satin=((.80,.78,.76),1,.26,{}), light_red_deep=((.55,.01,.03),0,.35,dict(emit=((.7,.006,.02),.28))), grille_star=((.72,.72,.73),.55,.42,{}), grille_line=((.16,.16,.165),.8,.35,{}), sensor_black=((.003,.003,.003),0,.75,{}), band_black=((.004,.004,.005),0,.35,{}),
 trim_dark=((.010,.010,.011),0,.16,dict(coat=1)), chrome_dark=((.42,.40,.385),1,.14,{}), chrome_grille=((.55,.53,.515),1,.20,{}), glass_dark=((.10,.105,.115),0,0,dict(trans=1)), light_blue=((.05,.35,1),0,.4,dict(emit=((.01,.30,1),6))), tail_glass_solid=((.20,.004,.008),0,.08,dict(coat=1)))
mat = {}
for k, (c, m, r, e) in MATS.items():
    t = bpy.data.materials.new(k); t.use_nodes = True; b = t.node_tree.nodes['Principled BSDF']; I = b.inputs; t.diffuse_color = (*c, 1)
    I['Base Color'].default_value = (*c, 1); I['Metallic'].default_value = m; I['Roughness'].default_value = r
    if 'coat' in e: I['Coat Weight'].default_value = e['coat']; I['Coat Roughness'].default_value = e.get('coat_rough', .02)
    if 'trans' in e: I['Transmission Weight'].default_value = 1; I['IOR'].default_value = 1.0 if k in('lamp_glass', 'tail_glass', 'glass', 'glass_dark') else 1.45; I['Coat Weight'].default_value = 1; I['Coat Roughness'].default_value = 0; I['Coat IOR'].default_value = 1.5
    if k in ('tail_glass', 'lamp_glass'): I['Coat Weight'].default_value = .30
    if 'emit' in e: I['Emission Color'].default_value = (*e['emit'][0], 1); I['Emission Strength'].default_value = e['emit'][1]
    mat[k] = t
C = bpy.context.scene.collection
def empty(n, p=None, loc=(0, 0, 0)): o = bpy.data.objects.new(n, None); o.empty_display_size = .2; o.parent = p; o.location = loc; C.objects.link(o); return o
root = empty('S_CLASS_2027')
def mesh(n, m, mt):
    a, b, c = (m.v[m.f[:, i]] for i in range(3)); ok = np.linalg.norm(np.cross(b-a, c-a), axis=1) > 1e-11
    m = Mesh(m.v, m.n, m.f[ok]).compact(); me = bpy.data.meshes.new(n)
    me.from_pydata(m.v.tolist(), [], m.f.tolist()); me.shade_smooth(); me.normals_split_custom_set_from_vertices(m.n.tolist()); me.materials.append(mat[mt]); return me
PIV = dict(DoorFront=(.770, .865, .60), DoorRear=(1.930, .885, .60), Hood=(.540, 0, .985), Trunk=(3.780, 0, 1.090))
ASM = {}
def asm(n, side=''):
    k = n+side
    if k not in ASM:
        p = PIV.get(n, (0, 0, 0)); p = (p[0], -p[1] if side == '_L' else p[1], p[2]); ASM[k] = empty(k, root, p)
    return ASM[k]
SIDED = ('DoorFront', 'DoorRear', 'Headlight', 'Taillight', 'Fender')
tot = 0; cnt = {}
def put(n, m, mt):
    global tot
    if not len(m.f): print('EMPTY', n); return
    a, part = n.split('/'); sd = n[-2:] if a in SIDED else ''; e = asm(a, sd); p = np.array(e.location)
    me = mesh(n.replace('/', '_'), Mesh(m.v-p, m.n, m.f), mt); o = bpy.data.objects.new(me.name, me); o.parent = e; C.objects.link(o); cnt[n] = len(m.f); tot += len(m.f); return o
for n, (m, mt) in parts.build(res).items(): put(n, m, mt)
GRP = {'Wheels': asm('Wheels')}
WM = {k: mesh('wheel_'+k, *v) for k, v in parts.WHEEL.items()}
for n, x, s, tk in (('FL', 0, -1, .820), ('FR', 0, 1, .820), ('RL', WB, -1, .826), ('RR', WB, 1, .826)):
    h = empty('wheel_'+n, GRP['Wheels'], (x, s*tk-s*.005, ZW)); sp = empty('wheel_'+n+'_spin', h)
    if s < 0: h.rotation_euler = (0, 0, math.pi)
    for k, me in WM.items():
        o = bpy.data.objects.new(f'{k}_{n}', me); o.parent = h if k == 'caliper' else sp; C.objects.link(o)
        if k == 'caliper' and (x == 0) == (s > 0): o.rotation_euler = (0, 0, 0)
        elif k == 'caliper': o.rotation_euler = (0, math.pi, 0); o.scale = (1, -1, 1)
        tot += len(me.polygons)
def text(s, size, loc, mt, name, ext=.0012, align='CENTER', asmn='Trunk', nn=None):
    c = bpy.data.curves.new(name, 'FONT'); c.body = s; c.size = size; c.extrude = ext; c.align_x = align; c.align_y = 'CENTER'; c.resolution_u = 3; c.space_character = 1.08
    o = bpy.data.objects.new(name+'_t', c); C.objects.link(o); bpy.context.view_layer.update()
    me = bpy.data.meshes.new_from_object(o.evaluated_get(bpy.context.evaluated_depsgraph_get())); bpy.data.objects.remove(o); me.materials.clear(); me.materials.append(mat[mt]); me.name = name
    x, y, z = loc; n = parts.nrm([x, abs(y), z])[0]; n[1] *= np.sign(y) if y else 0; n /= np.linalg.norm(n)
    if nn is not None: n = np.array(nn, float)
    u = np.array([0., -1, 0]) if abs(n[2]) > .99 else np.cross([0, 0, 1], n); u /= np.linalg.norm(u); v = np.cross(n, u); M = Matrix(np.vstack([np.column_stack([u, v, n, np.array(loc)+n*.0012]), [0, 0, 0, 1]]).tolist())
    e = asm(asmn); me.transform(Matrix.Translation(-e.location) @ M); q = bpy.data.objects.new(asmn+'_'+name, me); q.parent = e; C.objects.link(q)
text('S-Class', .070, tuple(parts.PLC+parts.PLN*.0045), 'plate_text', 'license_text', .0004, 'CENTER', 'Trunk', tuple(parts.PLN))
import fit_shape as FS; pz = float(FS.hit('front', [(748.5, 740)])[0][2]); text('S-Class', .070, tuple(parts.PFC+parts.PFN*.0045), 'plate_text', 'plate_text', .0004, 'CENTER', 'BumperFront', tuple(parts.PFN))
text('S-CLASS', .045, (-.02, 0, .842), 'chrome', 'cover_text', .0012, 'CENTER', 'Engine', (0, 0, 1))
print('TRIS', tot, 'OBJECTS', sum(o.type == 'MESH' for o in bpy.data.objects)); print(sorted(cnt.items(), key=lambda t: -t[1])[:22], {k: len(m.polygons) for k, m in WM.items()})
import rig; rig.make(root, ASM)
bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(out), compress=True)
