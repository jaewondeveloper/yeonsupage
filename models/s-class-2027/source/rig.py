"""Named animation clips (exported to glTF): Doors_Open, Hood_Open, Trunk_Open, Wheels_Spin, Explode."""
import bpy, math
from mathutils import Vector
END = 60
def clip(o, name, path, vals):
    ad = o.animation_data_create(); act = bpy.data.actions.new(f'{name}__{o.name}'); ad.action = act; base = getattr(o, path).copy()
    for f, v in vals: setattr(o, path, v); o.keyframe_insert(path, frame=f)
    setattr(o, path, base); tr = ad.nla_tracks.new(); tr.name = name; s = tr.strips.new(name, 1, act); s.name = name; tr.mute = True; ad.action = None
def ease(a, b, n=8): return [(1+(END-1)*i/n, a.lerp(b, (lambda t: t*t*(3-2*t))(i/n))) for i in range(n+1)]
OPEN = dict(DoorFront_R=(0, 0, 58), DoorFront_L=(0, 0, -58), DoorRear_R=(0, 0, 62), DoorRear_L=(0, 0, -62), Hood=(0, 48, 0), Trunk=(0, -68, 0))
EXP = dict(DoorFront=(-.10, 1.15, .0), DoorRear=(.30, 1.15, .0), Fender=(-.55, .75, .10), Headlight=(-1.15, .35, .15), Grille=(-1.75, 0, .10), BumperFront=(-1.20, 0, -.12), Hood=(-.55, 0, 1.15), Windscreen=(-.10, 0, 1.15), Roof=(.15, 0, 1.25), RearScreen=(.45, 0, 1.05),
 Trunk=(1.15, 0, .70), Taillight=(1.15, .45, .15), BumperRear=(1.25, 0, -.10), Body=(0, 0, 0), Underbody=(0, 0, -.62), Exhaust=(.0, 0, -.40), Driveline=(0, 0, -.18), Engine=(-.10, 0, .62), EngineBay=(-.10, 0, .36), Cooling=(-.60, 0, .05), Interior=(0, 0, .52), Trunk_Compartment=(.35, 0, .32))
def make(root, ASM):
    bpy.context.scene.frame_end = END; bpy.context.scene.render.fps = 30
    for k, e in ASM.items():
        e.rotation_mode = 'XYZ'
        if k in OPEN: 
            clip(e, 'Hood_Open' if k == 'Hood' else 'Trunk_Open' if k == 'Trunk' else 'Doors_Open', 'rotation_euler', [(f, Vector(v)) for f, v in ease(Vector((0, 0, 0)), Vector([math.radians(a) for a in OPEN[k]]))])
        b = k[:-2] if k[-2:] in ('_R', '_L') else k; v = Vector(EXP.get(b, (0, 0, 0)))
        if k.endswith('_L'): v.y = -v.y
        e['explode'] = list(v)
        if v.length: clip(e, 'Explode', 'location', ease(e.location.copy(), e.location+v))
    # parts inside sided/spread assemblies move individually
    for o in list(bpy.data.objects):
        p = o.parent.name if o.parent else ''; sg = -1 if o.name.endswith('_L') else 1 if o.name.endswith('_R') else 0; v = None
        if p == 'Body' and sg: v = Vector((0, sg*.55, 0))
        elif p == 'Suspension' and sg: v = Vector((0, sg*.30, 0))
        elif p == 'Engine' and any(t in o.name for t in ('cover', 'filler')) and 'valve' not in o.name: v = Vector((0, 0, .22))
        elif p == 'Frame' and 'door_aperture' in o.name: v = Vector((0, sg*.28, 0))
        elif p == 'Wheels': v = Vector((0, 1.05 if o.location.y > 0 else -1.05, 0))
        if v: clip(o, 'Explode', 'location', ease(o.location.copy(), o.location+v))
        if o.name.endswith('_spin'):
            o.rotation_mode = 'XYZ'; d = -1 if o.name.split('_')[1][1] == 'L' else 1; clip(o, 'Wheels_Spin', 'rotation_euler', [(1+(END-1)*i/8, Vector((0, -d*2*math.pi*i/8, 0))) for i in range(9)])
    clip(root, 'Explode', 'location', ease(root.location.copy(), root.location+Vector((0, 0, .75))))
