"""python build.py out_dir -> jamsil.glb (everything placed), jamsil_roblox.glb (one of each repeated thing),
JamsilSetup.lua, JamsilCollision.lua and textures. Needs numpy, shapely, pillow."""
import json, math, os, sys, time
from lib import *
import tex, ground, buildings, landmarks, props, roblox

def main(out):
    t0 = time.time()
    os.makedirs(out, exist_ok=True)
    book = tex.make(os.path.join(out, 'tex'))
    bag = Bag()
    L = ground.build(bag)
    print('ground', bag.count(), round(time.time()-t0, 1), 's')
    info, kinds = buildings.build(bag, L)
    print('buildings', kinds, bag.count(), round(time.time()-t0, 1), 's')
    landmarks.build(bag, L)
    print('landmarks', bag.count())
    houses = clean_union([b.g for b, *_ in info])
    isle = landmarks.island()
    keep = unary_union([Point(buildings.TOWER).buffer(48)] +
                       [Point(x, y).buffer(r) for x, y, r in ((-225, -413, 20), (-178, -431, 11), (-249, -480, 16), (-206, -368, 8), (-187, -396, 10), (-237, -452, 15), (-287, -428, 44))] +
                       [i.g.buffer(4) for i in has('railway', 'subway_entrance')] + [i.g.buffer(1) for i in has('man_made', 'bridge') if i.g.geom_type != 'Point'])
    spots = props.place(L, houses, keep)
    P = props.prototypes()
    P = {k: v.meshes() for k, v in P.items()}
    # a mesh name for each material of each prototype
    P = {k: {f'{k}__{m}': (m, V, U) for _, (m, V, U) in v.items()} for k, v in P.items()}
    mark = Bag(False)
    mark.box('black', (0, 0, -5.5), (1, 1, 1), group='Marker_O', bottom=True)
    mark.box('black', (100, 0, -5.5), (1, 1, 1), group='Marker_X', bottom=True)
    # sort meshes into their groups
    groups = {}
    for (name, mat), chunks in bag.d.items():
        one = Bag(False)
        one.d = {(name, mat): chunks}
        group = 'Ground' if name.startswith('T') and name[1:].isdigit() else name
        groups.setdefault(group, {}).update(one.meshes())
    for (name, mat), chunks in mark.d.items():
        groups[name] = {name: (mat, np.concatenate([a for a, _ in chunks]), np.concatenate([b for _, b in chunks]))}
    n, m = write_glb(os.path.join(out, 'jamsil.glb'), groups, book.mat, book.folder, P, spots)
    print('jamsil.glb: meshes', m, 'triangles', n)
    # Roblox: prototypes stand once, in a row under the map
    rgroups = dict(groups)
    origins = {}
    for k, (name, content) in enumerate(P.items()):
        o = np.array((-100.0+k*18.0, -100.0, -12.0))
        origins[name] = tuple(o)
        rgroups['Proto_'+name] = {mn: (mt, V+o, U) for mn, (mt, V, U) in content.items()}
    n, m = write_glb(os.path.join(out, 'jamsil_roblox.glb'), rgroups, book.mat, book.folder)
    biggest = max(len(V) for g in rgroups.values() for _, V, _ in g.values())
    span = max(float(np.ptp(V.reshape(-1, 3), 0).max()) for g in rgroups.values() for _, V, _ in g.values())
    print('jamsil_roblox.glb: meshes', m, 'triangles', n, 'largest mesh', biggest, 'longest part', round(span, 1), 'm')
    roblox.write(out, L, info, spots, origins)
    from collections import Counter
    print(Counter(s[0] for s in spots))
    print('done', round(time.time()-t0, 1), 's')

if __name__ == '__main__':
    main(os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else 'out'))
