# S-Class (2026 facelift / model year 2027, long wheelbase) – 3D model

`s-class-2027.glb` – web-ready glTF 2.0, Draco compressed, 418 separate parts. Not wired into any page yet.

- Units are metres; ground at y = 0; the nose points to -X; front axle at the origin.
- Assemblies (node names): DoorFront/DoorRear `_L/_R`, Hood, Trunk, Fender, BumperFront, BumperRear, Grille, Headlight, Taillight, Windscreen, RearScreen, Roof, Body, Frame, Engine, EngineBay, Cooling, Driveline, Suspension, Exhaust, Underbody, Interior, Trunk_Compartment, Wheels.
- Doors, hood and boot lid have hinge pivots; every `wheel_*_spin` node turns around its axle.
- Animation clips (2 s each): `Doors_Open`, `Hood_Open`, `Trunk_Open`, `Wheels_Spin`, `Explode`. `Explode` and an `_Open` clip can be combined.
- Change the body colour through the material named `paint`.
- Loading in three.js needs `GLTFLoader` with `DRACOLoader`.

## How it was made

The body is a parametric surface digitised from a four-view drawing and solved against silhouettes traced in front, side and rear photographs (`source/contours.json`, `source/cams.json`). Lamps, grille, doors, glass and bumpers are cut by outlines projected from the same views. The mechanical parts, frame and interior are plausible reconstructions, not measured.

Rebuild (Python 3.11): `pip install bpy==4.5.18 numpy scipy scikit-image`, then in `source/`:
`python build.py .016 car.blend && python export_glb.py car.blend raw.glb`
(`gltf-transform weld / simplify / draco` produces the compressed file.)

Unofficial fan model. Mercedes-Benz, S-Class and the three-pointed star are trademarks of Mercedes-Benz Group AG; no affiliation.
