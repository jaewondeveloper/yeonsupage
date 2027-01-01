"""python build.py out_dir -> lotte_world_tower.glb (real metres), .blend, and lotte_world_tower_roblox.glb (1:5, every mesh under 15,000 triangles). Needs bpy 4.5, numpy, scipy, Pillow."""
import sys, os, numpy as np, bpy
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tower; from PIL import Image
from mesh import Mesh
OUT = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else 'out'); TEX = os.path.join(OUT, 'tex'); os.makedirs(TEX, exist_ok=True); SCALE, CAP = .2, 15000
srgb = lambda c: np.where(np.asarray(c) < .0031308, np.asarray(c)*12.92, 1.055*np.maximum(c, 1e-9)**(1/2.4)-.055)
# colour (linear), metal, roughness, opacity, glow
MAT = dict(white=((.80, .81, .82), .10, .38, 1, 0), panel=((.66, .67, .68), .25, .36, 1, 0), frame=((.42, .45, .48), .45, .36, 1, 0), slat=((.20, .245, .285), .6, .32, 1, 0), louvre=((.105, .135, .165), .55, .34, 1, 0), dark=((.022, .025, .029), .1, .6, 1, 0), lining=((.060, .075, .090), 0, .8, 1, 0), steel=((.30, .31, .32), .5, .5, 1, 0), plant=((.045, .10, .025), 0, .9, 1, 0), paving=((.30, .29, .28), 0, .85, 1, 0), light=((.80, .79, .76), 0, .4, 1, 0), beacon=((.22, .035, .03), 0, .4, 1, 0), warm=((1, .86, .60), 0, .5, 1, 1), glass=(None, .82, .13, 1, 0), slot_glass=(None, .65, .16, 1, 0), glass_top=(None, .80, .13, .74, 0), glass_clear=((.10, .17, .20), .3, .08, .45, 0))
def panes(base, spandrel, seed, n=1024, cells=4):
    """one repeat of the curtain wall: 4 bays x 4 storeys, two panes to a bay; every pane mirrors a little differently"""
    r = np.random.default_rng(seed); c = np.zeros((n, n, 3)); m = np.zeros((n, n, 2)); q = n//cells
    for i in range(cells):
        for j in range(cells*2):
            y0, x0 = n-(i+1)*q, j*q//2; cut = y0+int(q*.76); t = 1+.16*(r.random()-.5); k = np.linspace(1.07, .93, cut-y0)[:, None, None]; c[y0:cut, x0:x0+q//2] = np.array(base)*t*k; c[cut:y0+q, x0:x0+q//2] = np.array(spandrel)*(1+.08*(r.random()-.5)); m[y0:cut, x0:x0+q//2] = (1, 0); m[cut:y0+q, x0:x0+q//2] = (0, 1)
            if r.random() < .22: b = y0+int(q*(.10+.30*r.random())); c[y0:b, x0+6:x0+q//2-6] = c[y0:b, x0+6:x0+q//2-6]*.75+np.array((.42, .45, .46))*.25          # a blind behind the glass
    return c, m
def image(name, a): Image.fromarray(np.uint8(np.clip(a, 0, 1)*255+.5)).save(os.path.join(TEX, name)); return os.path.join(TEX, name)
def bumps(seed, n=1024, cells=4):
    """every pane is a little bowed and sits at its own slight angle, which breaks reflections up as on a real curtain wall"""
    r = np.random.default_rng(seed); q = n//cells; m = np.zeros((n, n, 3)); m[..., 2] = 1
    for i in range(cells):
        for j in range(cells*2):
            y0, x0 = n-(i+1)*q, j*q//2; cut = y0+int(q*.76)
            for a, b, s in ((y0, cut, 1), (cut, y0+q, .5)): y, x = np.mgrid[-1:1:(b-a)*1j, -1:1:(q//2)*1j]; t = r.normal(0, .009, 2); m[a:b, x0:x0+q//2, 0] = t[0]+.016*s*x+.006*s*np.sin(2.2*y+r.random()*6); m[a:b, x0:x0+q//2, 1] = t[1]-.016*s*y
    return m/np.linalg.norm(m, axis=-1, keepdims=True)*.5+.5
def noise(r, n, sx, sy): from scipy.ndimage import gaussian_filter; a = gaussian_filter(r.standard_normal((n, n)), (sy, sx), mode='wrap'); return a/a.std()
def metal(c, met, ro, seed, n=512):
    """painted metal, 3 m to a repeat: faint clouds, rain streaks, uneven gloss"""
    r = np.random.default_rng(seed); s = .028*noise(r, n, 40, 40)+.022*noise(r, n, 2.5, 90)+.010*noise(r, n, 1, 1); col = np.array(c)*(1+s[..., None]*[1, 1.02, 1.05]); return srgb(col), np.dstack([s*0, np.clip(ro*(1+.16*noise(r, n, 30, 50)+.07*noise(r, n, 2, 60)), .08, 1), s*0+met])
def granite(c, ro, n=512):
    """stone slabs of 60 cm, 2.4 m to a repeat"""
    r = np.random.default_rng(4); s = .06*noise(r, n, 1, 1)+.03*noise(r, n, 5, 5); q = n//4
    for i in range(4):
        for j in range(4): s[i*q:(i+1)*q, j*q:(j+1)*q] += .07*(r.random()-.5)
    g = np.ones((n, n)); g[::q] = g[1::q] = .55; g[:, ::q] = g[:, 1::q] = .55; return srgb(np.array(c)*((1+s)*g)[..., None]), np.dstack([s*0, np.clip(ro+.08*noise(r, n, 3, 3), .3, 1), s*0])
METRE = dict(white=3., panel=3., frame=3., steel=3., paving=2.4)
def textures():
    T = {}
    for k, base, sp, s in (('glass', (.185, .245, .30), (.235, .30, .355), 3), ('slot_glass', (.235, .29, .29), (.34, .385, .375), 5), ('glass_top', (.18, .24, .30), (.23, .295, .35), 7)):
        c, m = panes(base, sp, s); met, ro = MAT[k][1], MAT[k][2]; T[k] = image(k+'.png', np.dstack([srgb(c), np.full(c.shape[:2], MAT[k][3])] if MAT[k][3] < 1 else [srgb(c)])), image(k+'_surface.png', np.dstack([m[..., 0]*0, m[..., 0]*ro+m[..., 1]*(ro+.16), m[..., 0]*met+m[..., 1]*met*.7]))
    for k, s in (('glass', 21), ('slot_glass', 22), ('glass_top', 23)): T[k] = (*T[k], image(k+'_normal.png', bumps(s)))
    for k, (c, met, ro, al, gl) in MAT.items():
        if k in METRE: a, b = granite(c, ro) if k == 'paving' else metal(c, met, ro, len(k)*7); T[k] = image(k+'.png', a), image(k+'_surface.png', b)
        elif c: T[k] = image(k+'.png', np.ones((16, 16, 1))*np.r_[srgb(np.array(c)), [al]*(al < 1)]), image(k+'_surface.png', np.ones((16, 16, 1))*[0, ro, met])
    return T
bpy.ops.wm.read_factory_settings(use_empty=True); C = bpy.context.scene.collection; T = textures(); mat = {}
for k, (c, met, ro, al, gl) in MAT.items():
    t = mat[k] = bpy.data.materials.new(k); t.use_nodes = True; N, I = t.node_tree, t.node_tree.nodes['Principled BSDF'].inputs; t.use_backface_culling = True; t.metallic, t.roughness = met, ro; t.diffuse_color = (*(c or (.16, .22, .28)), al)
    a = N.nodes.new('ShaderNodeTexImage'); a.image = bpy.data.images.load(T[k][0]); a.image.pack(); N.links.new(a.outputs['Color'], I['Base Color']); b = N.nodes.new('ShaderNodeTexImage'); b.image = bpy.data.images.load(T[k][1]); b.image.colorspace_settings.name = 'Non-Color'; b.image.pack(); s = N.nodes.new('ShaderNodeSeparateColor'); N.links.new(b.outputs['Color'], s.inputs[0]); N.links.new(s.outputs['Green'], I['Roughness']); N.links.new(s.outputs['Blue'], I['Metallic'])
    if len(T[k]) > 2: d = N.nodes.new('ShaderNodeTexImage'); d.image = bpy.data.images.load(T[k][2]); d.image.colorspace_settings.name = 'Non-Color'; d.image.pack(); e = N.nodes.new('ShaderNodeNormalMap'); N.links.new(d.outputs['Color'], e.inputs['Color']); N.links.new(e.outputs['Normal'], I['Normal'])
    if al < 1: N.links.new(a.outputs['Alpha'], I['Alpha']); t.surface_render_method = 'BLENDED'
    if gl: I['Emission Color'].default_value = (*c, 1); I['Emission Strength'].default_value = 1.4
def put(name, m, k, parent, s=1.):
    if k in METRE: i = np.abs(np.cross(m.v[:, 1]-m.v[:, 0], m.v[:, 2]-m.v[:, 0])).argmax(1); m = Mesh(m.v, m.n, np.where((i == 2)[:, None, None], m.v[..., :2], np.stack([np.where((i == 0)[:, None], m.v[..., 1], m.v[..., 0]), m.v[..., 2]], -1))/METRE[k])
    v = m.v.reshape(-1, 3)*s; n = m.n.reshape(-1, 3); key = np.round(np.c_[v/s*2000, n*200, m.uv.reshape(-1, 2)*500]).astype(np.int64); _, i, w = np.unique(key, axis=0, return_index=True, return_inverse=True); w = w.ravel(); f = w.reshape(-1, 3); ok = (f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2]); f = f[ok]
    me = bpy.data.meshes.new(name); me.from_pydata(v[i].tolist(), [], f.tolist()); me.shade_smooth(); uv = m.uv.reshape(-1, 2)[i]/(4. if k in ('glass', 'slot_glass', 'glass_top') else 1.); me.uv_layers.new(name='UVMap').data.foreach_set('uv', uv[f.reshape(-1)].reshape(-1).astype(np.float32)); me.normals_split_custom_set_from_vertices(n[i].tolist()); me.materials.append(mat[k]); o = bpy.data.objects.new(name, me); o.parent = parent; C.objects.link(o); return len(f)
def halves(m):
    """too many triangles for one part: cut across the longest side"""
    if len(m.v) <= CAP: return [m]
    c = m.v.mean(1); a = np.ptp(c, 0).argmax(); k = c[:, a] < np.median(c[:, a]); return halves(Mesh(m.v[k], m.n[k], m.uv[k]))+halves(Mesh(m.v[~k], m.n[~k], m.uv[~k]))
def scene(s, tag):
    root = bpy.data.objects.new(tag, None); C.objects.link(root); n = cnt = 0; big = 0
    for name, (m, k) in P.items():
        h = halves(m)
        for i, q in enumerate(h): t = put(name+(f'_{i+1}' if len(h) > 1 else ''), q, k, root, s); n += t; cnt += 1; big = max(big, t)
    print(tag, 'meshes', cnt, 'triangles', n, 'largest', big); return root
def export(path): bpy.ops.export_scene.gltf(filepath=path, export_format='GLB', export_animations=False, export_yup=True)
def clear():
    for o in list(bpy.data.objects): bpy.data.objects.remove(o)
    for m in list(bpy.data.meshes): bpy.data.meshes.remove(m)
P = tower.parts(); scene(SCALE, 'LotteWorldTower'); export(os.path.join(OUT, 'lotte_world_tower_roblox.glb')); clear(); scene(1., 'LotteWorldTower'); export(os.path.join(OUT, 'lotte_world_tower.glb'))
w = bpy.data.worlds.new('sky'); w.use_nodes = True; w.node_tree.nodes['Background'].inputs[0].default_value = (.55, .70, .90, 1); bpy.context.scene.world = w; l = bpy.data.lights.new('sun', 'SUN'); l.energy = 3.5; lo = bpy.data.objects.new('sun', l); lo.rotation_euler = (.9, .1, .6); C.objects.link(lo); cam = bpy.data.cameras.new('view'); cam.clip_end = 5000; cam.lens = 32; co = bpy.data.objects.new('view', cam); co.location = (-560, -640, 60)
from mathutils import Vector
co.rotation_euler = (Vector((0, 0, 255))-co.location).to_track_quat('-Z', 'Y').to_euler(); C.objects.link(co); bpy.context.scene.camera = co
for s in bpy.data.screens:
    for a in s.areas:
        for sp in a.spaces:
            if sp.type == 'VIEW_3D': sp.shading.type = 'MATERIAL'; sp.clip_end = 5000
for o in bpy.data.objects:          # the pictures lie on top of each other, so the Blender file opens with them hidden
    if o.name.startswith('Show_'): o.hide_render = True; o.hide_set(True)
bpy.ops.wm.save_as_mainfile(filepath=os.path.join(OUT, 'lotte_world_tower.blend'), compress=True)
