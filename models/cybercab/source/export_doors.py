"""python export_doors.py in.blend out.glb [out.blend] -> the car with three looping clips: Doors (open, wait, close), Wipers and Seats (lean back). Textures inside, no compression, so any viewer plays it."""
import bpy, sys, math
from mathutils import Quaternion, Vector
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import opening, wipers, seats, shape; shape.load()
bpy.ops.wm.open_mainfile(filepath=sys.argv[1]); S = bpy.context.scene; S.render.fps = 30; S.frame_start, S.frame_end = 1, 180
for o in bpy.data.objects:
    if o.animation_data: o.animation_data_clear()
for a in list(bpy.data.actions): bpy.data.actions.remove(a)
E_ = lambda t: t*t*t*(10-15*t+6*t*t); u = Vector(opening.DOOR_U).normalized()
for n, sg in (('Door_R', 1), ('Door_L', -1)):
    o = bpy.data.objects[n]; o.rotation_mode = 'QUATERNION'; ax = Vector((u.x, u.y*sg, u.z)); act = bpy.data.actions.new('Doors'); o.animation_data_create().action = act
    for f in range(1, 181, 3):
        k = E_(min(max((f-10)/60, 0), 1))*(1-E_(min(max((f-110)/60, 0), 1))); o.rotation_quaternion = Quaternion(ax, math.radians(opening.DOOR_DEG*sg*k)); o.keyframe_insert('rotation_quaternion', frame=f)
    for c in (act.fcurves if hasattr(act, 'fcurves') else []):
        for p in c.keyframe_points: p.interpolation = 'LINEAR'
    ad = o.animation_data; tr = ad.nla_tracks.new(); tr.name = 'Doors'; st = tr.strips.new('Doors', 1, act); st.name = 'Doors'; ad.action = None          # one shared track name, so both doors are one clip
for s in 'RL': seats.animate(bpy.data.objects['Seat_'+s], bpy.data.objects['Seatback_'+s], 180, 'Seats', wipers.store)
for w in wipers.SET: wipers.animate(bpy.data.objects['Wiper_'+w], bpy.data.objects[f'Wiper_{w}_{w}_blade'], w, 180, 'Wipers')          # the wipers: their own clip
S.frame_set(1)
if len(sys.argv) > 3:                                                                    # Blender file that shows colours and plays at once
    for s in bpy.data.screens:
        for a in s.areas:
            for sp in a.spaces:
                if sp.type == 'VIEW_3D': sp.shading.type = 'MATERIAL'; sp.overlay.show_extras = False
    w = bpy.data.worlds.new('sky'); w.use_nodes = True; w.node_tree.nodes['Background'].inputs[0].default_value = (.75, .80, .88, 1); w.node_tree.nodes['Background'].inputs[1].default_value = .8; S.world = w
    l = bpy.data.lights.new('sun', 'SUN'); l.energy = 3; l.angle = .2; lo = bpy.data.objects.new('sun', l); lo.rotation_euler = (.7, .3, 2.2); S.collection.objects.link(lo); c = bpy.data.cameras.new('view'); c.lens = 50; co = bpy.data.objects.new('view', c); co.location = (-4.6, 5.4, 1.9); co.rotation_euler = (Vector((1.35, 0, .8))-co.location).to_track_quat('-Z', 'Y').to_euler(); S.collection.objects.link(co); S.camera = co
    bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(sys.argv[3]), compress=True)
    for o in (lo, co): bpy.data.objects.remove(o)
for n, c, a in (('glass', (.03, .035, .04), .34), ('glass_dark', (.008, .009, .011), .80), ('lamp_glass', (.9, .95, 1), .10)):
    I = bpy.data.materials[n].node_tree.nodes['Principled BSDF'].inputs
    I['Base Color'].default_value = (*c, 1); I['Transmission Weight'].default_value = 0; I['IOR'].default_value = 1.5; I['Coat Weight'].default_value = 0; I['Roughness'].default_value = .02; I['Alpha'].default_value = a
bpy.ops.export_scene.gltf(filepath=sys.argv[2], export_format='GLB', export_animation_mode='NLA_TRACKS', export_yup=True, export_force_sampling=False, export_optimize_animation_size=False)
