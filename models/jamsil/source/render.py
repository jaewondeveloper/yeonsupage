"""Preview pictures. python render.py out_dir tower.glb view[,view] [--matte] [--quick]"""
import sys, os, math, bpy
from mathutils import Vector
out, tower = sys.argv[1], sys.argv[2]
views = sys.argv[3].split(';') if ':' in sys.argv[3] else sys.argv[3].split(',')
matte, quick = '--matte' in sys.argv, '--quick' in sys.argv
bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
bpy.ops.import_scene.gltf(filepath=os.path.join(out, 'jamsil.glb'))
for o in list(sc.objects):
    if o.name.startswith('Marker_'):
        bpy.data.objects.remove(o)
if os.path.exists(tower):
    before = set(sc.objects)
    bpy.ops.import_scene.gltf(filepath=tower)
    new = [o for o in sc.objects if o not in before]
    for o in new:
        if o.name.startswith('Show_'):
            o.hide_render = True
    e = bpy.data.objects.new('TowerPlace', None)
    sc.collection.objects.link(e)
    for o in new:
        if o.parent is None:
            o.parent = e
    e.location = (10.0, -8.0, 0.15)
    e.rotation_euler = (0, 0, math.radians(205))
if matte:
    for m in bpy.data.materials:
        if not m.use_nodes:
            continue
        b = m.node_tree.nodes.get('Principled BSDF')
        if b:
            for n, v in (('Roughness', 1.0), ('Metallic', 0.0), ('Specular IOR Level', 0.0)):
                for l in list(b.inputs[n].links):
                    m.node_tree.links.remove(l)
                b.inputs[n].default_value = v
w = bpy.data.worlds.new('sky')
sc.world = w
w.use_nodes = True
bg = w.node_tree.nodes['Background']
bg.inputs[0].default_value = (0.42, 0.60, 0.88, 1)
bg.inputs[1].default_value = 0.75
sun = bpy.data.lights.new('sun', 'SUN')
sun.energy, sun.color, sun.angle = 3.6, (1.0, 0.93, 0.82), 0.01
so = bpy.data.objects.new('sun', sun)
so.rotation_euler = (math.radians(50), 0, math.radians(35))
sc.collection.objects.link(so)
cam = bpy.data.cameras.new('cam')
cam.clip_end = 8000
co = bpy.data.objects.new('cam', cam)
sc.collection.objects.link(co)
sc.camera = co
sc.render.engine = 'CYCLES'
sc.cycles.samples = 12 if quick else 40
sc.cycles.use_denoising = True
sc.cycles.max_bounces = 4
sc.view_settings.view_transform = 'AgX'
sc.view_settings.look = 'AgX - Medium High Contrast'
V = dict(                                   # eye, target, lens, width, height
    top=((0, -1, 1900), (0, 0, 0), 62, 1600, 1600),
    aerial=((-620, -880, 520), (-20, -40, 60), 38, 1920, 1200),
    north=((520, 820, 430), (-40, -20, 40), 36, 1920, 1200),
    lake=((-40, -520, 38), (-40, -80, 70), 24, 1920, 1200),
    island=((-95, -250, 70), (-235, -425, 10), 35, 1920, 1200),
    street=((-232, 118, 7), (-60, -20, 22), 22, 1920, 1080),
    apt=((-330, 120, 45), (-470, 230, 15), 30, 1920, 1200),
    signal=((-75, 118, 5), (-128, 150, 5), 24, 1600, 1000),
    mid=((-40, 190, 120), (-170, 60, 0), 30, 1600, 1000),
    villas=((170, -260, 55), (380, -420, 5), 30, 1920, 1200),
)
for v in views:
    if ':' in v:                                # eye:target[:lens] as x,y,z
        part = v.split(':')
        V[v] = (tuple(map(float, part[1].split(','))), tuple(map(float, part[2].split(','))), float(part[3]), 1400, 900)
    eye, at, lens, wd, ht = V[v]
    co.location = eye
    co.rotation_euler = (Vector(at)-Vector(eye)).to_track_quat('-Z', 'Y').to_euler()
    cam.lens = lens
    k = 0.6 if quick else 1.0
    sc.render.resolution_x, sc.render.resolution_y = int(wd*k), int(ht*k)
    sc.render.filepath = os.path.join(out, f'{v.split(":")[0]}{"_matte" if matte else ""}.png')
    bpy.ops.render.render(write_still=True)
    print('rendered', v, flush=True)
