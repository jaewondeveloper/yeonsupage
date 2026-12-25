"""python export_glb.py car.blend out.glb  -> web-ready glTF (alpha glass, named clips)"""
import bpy, sys
bpy.ops.wm.open_mainfile(filepath=sys.argv[1])
for n, c, a in (('glass', (.03, .035, .04), .34), ('glass_dark', (.01, .012, .016), .72), ('lamp_glass', (.9, .95, 1), .10), ('tail_glass', (.45, .004, .004), .48)):
    I = bpy.data.materials[n].node_tree.nodes['Principled BSDF'].inputs
    I['Base Color'].default_value = (*c, 1); I['Transmission Weight'].default_value = 0; I['IOR'].default_value = 1.5; I['Coat Weight'].default_value = 0; I['Roughness'].default_value = .02; I['Alpha'].default_value = a
bpy.ops.export_scene.gltf(filepath=sys.argv[2], export_format='GLB', export_animation_mode='NLA_TRACKS', export_extras=True, export_yup=True, export_optimize_animation_size=False, export_force_sampling=False, export_apply=False)
