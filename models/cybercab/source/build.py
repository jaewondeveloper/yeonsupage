"""python build.py [mesh_res] [out.blend] -> assembles the car in Blender (bpy 4.5)"""
import sys, os, math, bpy, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import body, mech, opening, rig, textures, wipers, shape, seats
from kit import Mesh
from shape import WB, RF, RR
res = float(sys.argv[1]) if len(sys.argv) > 1 else .012; out = sys.argv[2] if len(sys.argv) > 2 else 'cybercab.blend'
bpy.ops.wm.read_factory_settings(use_empty=True); BLK = (.012, .012, .013)
MATS = dict(paint=((.58,.345,.095),.66,.40,dict(coat=.45)), wheel_gold=((.64,.42,.16),.66,.34,dict(coat=.3)), cap_silver=((.80,.76,.68),1,.18,{}), gloss_black=((.006,.006,.007),0,.08,dict(coat=1)), black_plastic=(BLK,0,.6,{}), trim_black=((.017,.017,.019),0,.48,{}), grille_bar=((.030,.030,.032),.2,.42,{}), grille_black=((.004,.004,.004),0,.8,{}), liner=((.006,.006,.006),0,.9,{}),
 glass=((.42,.46,.48),0,0,dict(trans=1)), glass_dark=((.05,.055,.065),0,0,dict(trans=1)), lamp_glass=((1,1,1),0,0,dict(trans=1)), lamp_dark=((.012,.013,.016),.3,.35,{}), lens=((.55,.60,.68),.3,.05,dict(coat=1)), light_white=((1,1,1),0,.4,dict(emit=((.88,.94,1),3))), light_red=((1,.04,.03),0,.4,dict(emit=((1,.02,.015),3))), tail_dark=((.05,.004,.004),0,.4,{}), amber=((.85,.26,.02),0,.18,dict(coat=1,emit=((1,.25,.01),.15))), reflector_red=((.55,.012,.012),.1,.2,dict(coat=1)),
 plate=((.010,.010,.011),0,.5,{}), plate_text=((.80,.80,.80),.3,.35,{}), decal=((.008,.008,.009),0,.35,{}), rubber=((.014,.014,.015),0,.72,{}), rim_dark=((.03,.03,.032),.6,.4,{}), steel=((.42,.42,.43),1,.34,{}), caliper=((.10,.10,.105),.6,.4,{}),
 seat=((.36,.35,.335),0,.62,{}), seat_dark=((.10,.098,.095),0,.6,{}), interior_dark=((.036,.036,.038),0,.6,{}), dash_trim=((.46,.46,.47),.60,.40,{}), headliner=((.30,.30,.305),0,.92,{}), pillar=((.36,.358,.352),0,.85,{}), dash_light=((.165,.166,.175),0,.52,{}), dash_band=((.062,.062,.067),0,.48,{}), carpet=((.030,.030,.032),0,.96,{}), leather=((.026,.027,.030),0,.50,{}), stitch=((.085,.085,.088),0,.6,{}), fabric=((.050,.050,.053),0,.95,{}), dash_top=((.042,.042,.045),0,.55,{}), boot=((.024,.024,.025),0,.55,{}), red=((.55,.015,.012),0,.45,{}), lamp_white=((.85,.85,.86),0,.35,{}), ui_blue=((.05,.20,.85),0,.4,dict(emit=((.05,.22,1),1.6))), ui_green=((.05,.6,.2),0,.4,dict(emit=((.05,.8,.25),1.2))), ui_red=((.8,.05,.08),0,.4,dict(emit=((1,.06,.10),1.2))), belt=((.02,.02,.02),0,.8,{}), screen=((.008,.009,.012),0,.08,dict(emit=((.02,.03,.05),.6))), screen_line=((.9,.8,.4),0,.4,dict(emit=((1,.78,.25),1.6))),
 frame=((.23,.25,.27),.55,.42,{}), alu=((.60,.61,.63),1,.36,{}), cast=((.33,.33,.34),.9,.55,{}), cell=((.10,.17,.24),.3,.4,{}), hose=((.016,.016,.017),0,.5,{}), cable_orange=((.85,.22,.01),0,.45,{}), bottle=((.70,.72,.72),0,.35,{}), cap_blue=((.02,.10,.45),0,.4,{}), spring=((.05,.05,.055),.4,.4,{}))
mat = {}
for k, (c, m, r, e) in MATS.items():
    t = bpy.data.materials.new(k); t.use_nodes = True; I = t.node_tree.nodes['Principled BSDF'].inputs; t.diffuse_color = (*c, 1); I['Base Color'].default_value = (*c, 1); I['Metallic'].default_value = m; I['Roughness'].default_value = r
    if 'coat' in e: I['Coat Weight'].default_value = e['coat']; I['Coat Roughness'].default_value = .02
    if 'trans' in e: I['Transmission Weight'].default_value = 1; I['IOR'].default_value = 1.0; I['Coat Weight'].default_value = .2; I['Coat Roughness'].default_value = 0
    if 'emit' in e: I['Emission Color'].default_value = (*e['emit'][0], 1); I['Emission Strength'].default_value = e['emit'][1]
    mat[k] = t
TX = textures.make(os.path.join(os.path.dirname(os.path.abspath(out)), 'tex'), {k: v[0] for k, v in MATS.items()}); UV = {k: v[3] for k, v in TX.items()}
def picture(path, data=False):
    i = bpy.data.images.load(path, check_existing=True); i.pack() if not i.packed_file else None
    if data: i.colorspace_settings.name = 'Non-Color'
    return i
for k, (cf, nf, amt, _) in TX.items():
    nt = mat[k].node_tree; I = nt.nodes['Principled BSDF'].inputs
    if cf: a = nt.nodes.new('ShaderNodeTexImage'); a.image = picture(cf); a.location = (-500, 300); nt.links.new(a.outputs['Color'], I['Base Color'])
    if nf: a = nt.nodes.new('ShaderNodeTexImage'); a.image = picture(nf, True); a.location = (-800, -200); b = nt.nodes.new('ShaderNodeNormalMap'); b.inputs['Strength'].default_value = amt; b.location = (-450, -200); nt.links.new(a.outputs['Color'], b.inputs['Color']); nt.links.new(b.outputs['Normal'], I['Normal'])
nt = mat['screen'].node_tree; I = nt.nodes['Principled BSDF'].inputs; a = nt.nodes.new('ShaderNodeTexImage'); a.image = picture(os.path.join(os.path.dirname(os.path.abspath(out)), 'tex', 'screen.jpg')); nt.links.new(a.outputs['Color'], I['Emission Color']); I['Emission Strength'].default_value = 1.; I['Base Color'].default_value = (.004, .004, .005, 1)
C = bpy.context.scene.collection
def empty(n, p=None, loc=(0, 0, 0)): o = bpy.data.objects.new(n, None); o.empty_display_size = .2; o.parent = p; o.location = loc; C.objects.link(o); return o
root = empty('CYBERCAB'); ASM = {}; PIV = dict(Door=tuple(opening.DOOR_O), Hatch=tuple(opening.HATCH_O), Hood=(.24, 0, .885)); shape.load(); PIV['Seatback'] = tuple(seats.HIP); PIV.update({'Wiper_'+w: tuple(map(float, wipers.centre(w))) for w in wipers.SET}); SIDED = ('Door', 'Fender'); tot = 0
def mesh(n, m, mt):
    a, b, c = (m.v[m.f[:, i]] for i in range(3)); m = Mesh(m.v, m.n, m.f[np.linalg.norm(np.cross(b-a, c-a), axis=1) > 1e-11]).compact(); me = bpy.data.meshes.new(n); me.from_pydata(m.v.tolist(), [], m.f.tolist()); me.shade_smooth(); me.normals_split_custom_set_from_vertices(m.n.tolist()); me.materials.append(mat[mt])
    if mt in UV or mt == 'screen':                                                     # box-projected in metres, so every grain has its true size; the screen gets its picture once
        v = m.v[m.f]
        if mt == 'screen': y, z = v[..., 1], v[..., 2]; uv = np.stack([(y-y.min())/np.ptp(y), (z-z.min())/np.ptp(z)], -1)
        else: k = np.abs(np.cross(v[:, 1]-v[:, 0], v[:, 2]-v[:, 0])).argmax(1); r = np.arange(len(k)); uv = np.stack([v[r, :, (k+1) % 3], v[r, :, (k+2) % 3]], -1)/UV[mt]
        me.uv_layers.new(name='UVMap').data.foreach_set('uv', uv.reshape(-1).astype(np.float32))
    return me
def asm(k):
    if k not in ASM: p = PIV.get(k[:-2] if k[-2:] in ('_L', '_R') else k, (0, 0, 0)); ASM[k] = empty(k, root, (p[0], -p[1] if k.endswith('_L') else p[1], p[2]))
    return ASM[k]
_, skin = body.build(res); mech.build(skin); opening.build(body.add, body.raw, res); HA = opening.HATCH_O
for n, (m, mt) in list(body.P.items()):
    if n.split('/')[0] in ('Frame', 'Bay', 'Interior', 'Underbody', 'Battery') or n[:4] == 'Seat':
        k = m.split(opening.house(*m.v.T))[1]
        if len(k.f): body.P[n] = (k, mt)
for n, (m, mt) in body.P.items():
    a, _ = n.split('/'); e = asm(a+(n[-2:] if a in SIDED else '')); o = bpy.data.objects.new(n.replace('/', '_'), mesh(n.replace('/', '_'), Mesh(m.v-np.array(e.location), m.n, m.f), mt)); o.parent = e; C.objects.link(o); tot += len(m.f)
    if a[:6] == 'Wiper_':          # the blade turns about its clip, the arm about its shaft
        o.rotation_mode = 'QUATERNION'
        if n.endswith('_blade'): o.data.transform(__import__('mathutils').Matrix.Translation(e.location-__import__('mathutils').Vector(wipers.clip(a[6:])))); o.location = __import__('mathutils').Vector(wipers.clip(a[6:]))-e.location
for sg, s in ((1, 'R'), (-1, 'L')):                                                       # gas struts: cylinder on the car, rod on the lid, both kept aimed at each other
    k = np.array([1, sg, 1]); w = opening.aim(0)[1]
    for n, p, a, par in (('strut_cylinder', opening.STRUT_A, w, 'Struts'), ('strut_rod', opening.STRUT_B, w, 'Hatch')):
        e = asm(par); pr = [((0, .012), .008, 'black_plastic'), ((.012, .405), .0125, 'black_plastic')] if n == 'strut_cylinder' else [((-.365, -.010), .0070, 'steel'), ((-.012, .010), .010, 'steel')]
        m = opening.merge([opening.cyl(np.array([q[0], 0, 0.]), np.array([q[1], 0, 0.]), r) for q, r, _ in pr]); o = bpy.data.objects.new(f'{par}_{n}_{s}', mesh(f'{par}_{n}_{s}', m, 'black_plastic')); o.parent = e; o.location = p*k-np.array(e.location); o.rotation_mode = 'QUATERNION'; o.rotation_quaternion = (math.cos(-a/2), 0, math.sin(-a/2), 0); C.objects.link(o); tot += len(m.f)
G = asm('Wheels'); WM = {ax: {k: mesh(f'wheel{ax}_{k}', *v) for k, v in W.items()} for ax, W in mech.WHEELS.items()}
for n, x, s, y, z in (('FL', 0, -1, .728, RF), ('FR', 0, 1, .728, RF), ('RL', WB, -1, .728, RR), ('RR', WB, 1, .728, RR)):
    h = empty('wheel_'+n, G, (x, s*y, z)); sp = empty('wheel_'+n+'_spin', h)
    if s < 0: h.rotation_euler = (0, 0, math.pi)
    for k, me in WM[n[0]].items(): o = bpy.data.objects.new(f'{k}_{n}', me); o.parent = h if k == 'caliper' else sp; C.objects.link(o); tot += len(me.polygons)
print('TRIS', tot, 'OBJECTS', sum(o.type == 'MESH' for o in bpy.data.objects)); rig.make(root, ASM); bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(out), compress=True)
