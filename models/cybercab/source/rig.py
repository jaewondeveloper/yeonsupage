"""Animation clips: Doors_Open, Hatch_Open, Hood_Open, Wipers_Wipe, Seats_Move, Wheels_Spin, Explode."""
import bpy, math, opening, wipers, seats
from mathutils import Vector, Quaternion
END = 60; AX = Vector(opening.DOOR_U).normalized(); ANG = opening.DOOR_DEG
def clip(o, name, path, vals):
    ad = o.animation_data_create(); act = bpy.data.actions.new(f'{name}__{o.name}'); ad.action = act; base = getattr(o, path).copy()
    for f, v in vals: setattr(o, path, v); o.keyframe_insert(path, frame=f)
    setattr(o, path, base); tr = ad.nla_tracks.new(); tr.name = name; s = tr.strips.new(name, 1, act); s.name = name; tr.mute = True; ad.action = None
E_ = lambda t: t*t*(3-2*t)
def ease(a, b, n=8): return [(1+(END-1)*i/n, a.lerp(b, E_(i/n))) for i in range(n+1)]
def turn(ax, deg, n=30): return [(1+(END-1)*i/n, Quaternion(ax, math.radians(deg)*E_(i/n))) for i in range(n+1)]
EXP = dict(Door=(-.10, 1.05, .10), Hatch=(.75, 0, .75), Struts=(.75, 0, .75), Hood=(-.65, 0, .75), Windscreen=(-.25, 0, .95), Wiper_driver=(-.40, 0, .80), Wiper_passenger=(-.40, 0, .80), Roof=(.15, 0, 1.05), Lightbar=(-1.35, 0, .25), BumperFront=(-1.05, 0, 0), BumperRear=(1.05, 0, 0), Fender=(-.35, .70, .15), Interior=(0, 0, .55), Seat=(0, 0, .55), Seatback=(0, 0, .55), Battery=(0, 0, -.45), Underbody=(0, 0, -.65), Drive=(-.10, 0, .35), Bay=(-.15, 0, .62), Cooling=(-.55, 0, .1), Suspension=(0, 0, -.12))
def make(root, ASM):
    bpy.context.scene.frame_end = END; bpy.context.scene.render.fps = 30
    for k, e in ASM.items():
        e.rotation_mode = 'QUATERNION'; b = k[:-2] if k[-2:] in ('_R', '_L') else k; sg = -1 if k.endswith('_L') else 1
        if b == 'Door': clip(e, 'Doors_Open', 'rotation_quaternion', turn(Vector((AX.x, AX.y*sg, AX.z)), ANG*sg))
        if b == 'Hatch': clip(e, 'Hatch_Open', 'rotation_quaternion', turn(Vector((0, 1, 0)), -opening.HATCH_DEG))
        if b == 'Hood': clip(e, 'Hood_Open', 'rotation_quaternion', turn(Vector((0, 1, 0)), 46))
        v = Vector(EXP.get(b, (0, 0, 0))); v.y *= sg
        if v.length: clip(e, 'Explode', 'location', ease(e.location.copy(), e.location+v))
    for s in 'RL':
        for tr in seats.animate(ASM['Seat_'+s], ASM['Seatback_'+s], 180, 'Seats_Move', wipers.store): tr.mute = True
    for w in wipers.SET:
        for tr in wipers.animate(ASM['Wiper_'+w], bpy.data.objects[f'Wiper_{w}_{w}_blade'], w, END, 'Wipers_Wipe'): tr.mute = True
    for o in list(bpy.data.objects):
        if '_strut_cylinder' in o.name or '_strut_rod' in o.name:
            K = []
            for i in range(31): d = opening.HATCH_DEG*E_(i/30); w = -opening.aim(d)[1]+(math.radians(d) if 'rod' in o.name else 0); K.append((1+(END-1)*i/30, Quaternion((0, 1, 0), w)))
            clip(o, 'Hatch_Open', 'rotation_quaternion', K); continue
        p = o.parent.name if o.parent else ''; sg = -1 if o.name.endswith('_L') else 1 if o.name.endswith('_R') else 0; v = None
        if p == 'Body' and sg: v = Vector((.1, sg*.55, 0))
        elif p == 'Suspension' and sg: v = Vector((0, sg*.28, 0))
        elif p == 'Wheels': v = Vector((0, .95 if o.location.y > 0 else -.95, 0))
        if v: clip(o, 'Explode', 'location', ease(o.location.copy(), o.location+v))
        if o.name.endswith('_spin'): o.rotation_mode = 'XYZ'; d = -1 if '_FL' in o.name or '_RL' in o.name else 1; clip(o, 'Wheels_Spin', 'rotation_euler', [(1+(END-1)*i/8, Vector((0, -d*2*math.pi*i/8, 0))) for i in range(9)])
    clip(root, 'Explode', 'location', ease(root.location.copy(), root.location+Vector((0, 0, .65))))
