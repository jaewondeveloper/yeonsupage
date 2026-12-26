"""python build.py [mesh_res] [out.blend] -> assembles the car in Blender (bpy 4.5)"""
import sys, os, math, bpy, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import body, mech, rig
from kit import Mesh
from shape import WB, RF, RR
res = float(sys.argv[1]) if len(sys.argv) > 1 else .012; out = sys.argv[2] if len(sys.argv) > 2 else 'cybercab.blend'
bpy.ops.wm.read_factory_settings(use_empty=True); BLK = (.012, .012, .013)
MATS = dict(paint=((.58,.345,.095),.66,.40,dict(coat=.45)), wheel_gold=((.64,.42,.16),.66,.34,dict(coat=.3)), cap_silver=((.80,.76,.68),1,.18,{}), gloss_black=((.006,.006,.007),0,.08,dict(coat=1)), black_plastic=(BLK,0,.6,{}), trim_black=((.017,.017,.019),0,.48,{}), grille_bar=((.030,.030,.032),.2,.42,{}), grille_black=((.004,.004,.004),0,.8,{}), liner=((.006,.006,.006),0,.9,{}),
 glass=((.42,.46,.48),0,0,dict(trans=1)), glass_dark=((.05,.055,.065),0,0,dict(trans=1)), lamp_glass=((1,1,1),0,0,dict(trans=1)), lamp_dark=((.012,.013,.016),.3,.35,{}), lens=((.55,.60,.68),.3,.05,dict(coat=1)), light_white=((1,1,1),0,.4,dict(emit=((.88,.94,1),3))), light_red=((1,.04,.03),0,.4,dict(emit=((1,.02,.015),3))), tail_dark=((.05,.004,.004),0,.4,{}), amber=((.85,.26,.02),0,.18,dict(coat=1,emit=((1,.25,.01),.15))), reflector_red=((.55,.012,.012),.1,.2,dict(coat=1)),
 plate=((.010,.010,.011),0,.5,{}), plate_text=((.80,.80,.80),.3,.35,{}), decal=((.008,.008,.009),0,.35,{}), rubber=((.014,.014,.015),0,.72,{}), rim_dark=((.03,.03,.032),.6,.4,{}), steel=((.42,.42,.43),1,.34,{}), caliper=((.10,.10,.105),.6,.4,{}),
 seat=((.36,.35,.335),0,.62,{}), seat_dark=((.10,.098,.095),0,.6,{}), interior_dark=((.024,.024,.026),0,.6,{}), dash_trim=((.52,.51,.49),.4,.4,{}), headliner=((.30,.30,.29),0,.9,{}), carpet=((.020,.020,.021),0,.95,{}), belt=((.02,.02,.02),0,.8,{}), screen=((.008,.009,.012),0,.08,dict(emit=((.02,.03,.05),.6))), screen_line=((.9,.8,.4),0,.4,dict(emit=((1,.78,.25),1.6))),
 frame=((.23,.25,.27),.55,.42,{}), alu=((.60,.61,.63),1,.36,{}), cast=((.33,.33,.34),.9,.55,{}), cell=((.10,.17,.24),.3,.4,{}), hose=((.016,.016,.017),0,.5,{}), cable_orange=((.85,.22,.01),0,.45,{}), bottle=((.70,.72,.72),0,.35,{}), cap_blue=((.02,.10,.45),0,.4,{}), spring=((.05,.05,.055),.4,.4,{}))
mat = {}
for k, (c, m, r, e) in MATS.items():
    t = bpy.data.materials.new(k); t.use_nodes = True; I = t.node_tree.nodes['Principled BSDF'].inputs; t.diffuse_color = (*c, 1); I['Base Color'].default_value = (*c, 1); I['Metallic'].default_value = m; I['Roughness'].default_value = r
    if 'coat' in e: I['Coat Weight'].default_value = e['coat']; I['Coat Roughness'].default_value = .02
    if 'trans' in e: I['Transmission Weight'].default_value = 1; I['IOR'].default_value = 1.0; I['Coat Weight'].default_value = .2; I['Coat Roughness'].default_value = 0
    if 'emit' in e: I['Emission Color'].default_value = (*e['emit'][0], 1); I['Emission Strength'].default_value = e['emit'][1]
    mat[k] = t
C = bpy.context.scene.collection
def empty(n, p=None, loc=(0, 0, 0)): o = bpy.data.objects.new(n, None); o.empty_display_size = .2; o.parent = p; o.location = loc; C.objects.link(o); return o
root = empty('CYBERCAB'); ASM = {}; PIV = dict(Door=(.62, .745, .80), Hatch=(2.27, 0, 1.285), Hood=(.24, 0, .885)); SIDED = ('Door', 'Fender'); tot = 0
def mesh(n, m, mt):
    a, b, c = (m.v[m.f[:, i]] for i in range(3)); m = Mesh(m.v, m.n, m.f[np.linalg.norm(np.cross(b-a, c-a), axis=1) > 1e-11]).compact(); me = bpy.data.meshes.new(n); me.from_pydata(m.v.tolist(), [], m.f.tolist()); me.shade_smooth(); me.normals_split_custom_set_from_vertices(m.n.tolist()); me.materials.append(mat[mt]); return me
def asm(k):
    if k not in ASM: p = PIV.get(k[:-2] if k[-2:] in ('_L', '_R') else k, (0, 0, 0)); ASM[k] = empty(k, root, (p[0], -p[1] if k.endswith('_L') else p[1], p[2]))
    return ASM[k]
_, skin = body.build(res); mech.build(skin)
def house(v):
    """negative inside a wheel house: structure must stay outside it, as the liner covers it on a real car"""
    x, y, z = v.T; a = np.minimum(np.where(x < 1.2, np.hypot(x+.02, z-.36)-body.arch_r(np.arctan2(z-.36, x+.02)), 9), np.hypot(x-body.ARCH[1][0], z-body.ARCH[1][1])-body.ARCH[1][2]); return np.maximum(a-.012, .508-np.abs(y))
for n, (m, mt) in list(body.P.items()):
    if n.split('/')[0] in ('Frame', 'Bay', 'Interior', 'Underbody', 'Battery'):
        k = m.split(house(m.v))[1]
        if len(k.f): body.P[n] = (k, mt)
for n, (m, mt) in body.P.items():
    a, _ = n.split('/'); e = asm(a+(n[-2:] if a in SIDED else '')); o = bpy.data.objects.new(n.replace('/', '_'), mesh(n.replace('/', '_'), Mesh(m.v-np.array(e.location), m.n, m.f), mt)); o.parent = e; C.objects.link(o); tot += len(m.f)
G = asm('Wheels'); WM = {ax: {k: mesh(f'wheel{ax}_{k}', *v) for k, v in W.items()} for ax, W in mech.WHEELS.items()}
for n, x, s, y, z in (('FL', 0, -1, .728, RF), ('FR', 0, 1, .728, RF), ('RL', WB, -1, .728, RR), ('RR', WB, 1, .728, RR)):
    h = empty('wheel_'+n, G, (x, s*y, z)); sp = empty('wheel_'+n+'_spin', h)
    if s < 0: h.rotation_euler = (0, 0, math.pi)
    for k, me in WM[n[0]].items(): o = bpy.data.objects.new(f'{k}_{n}', me); o.parent = h if k == 'caliper' else sp; C.objects.link(o); tot += len(me.polygons)
print('TRIS', tot, 'OBJECTS', sum(o.type == 'MESH' for o in bpy.data.objects)); rig.make(root, ASM); bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(out), compress=True)
