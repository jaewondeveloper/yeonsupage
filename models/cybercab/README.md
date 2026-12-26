# Tesla Cybercab (2026 production car) – 3-D model

`cybercab.glb` – web-ready glTF 2.0, Draco compressed, 345 separate parts, metres, y up. Not wired into any page.

| Clip | What moves |
|---|---|
| `Doors_Open` | both butterfly doors, 74.5° about one slanted hinge line in the foot of the windscreen pillar |
| `Hatch_Open` | rear hatch, 58° on two swan-neck hinges; the gas struts follow |
| `Hood_Open` | bonnet |
| `Wheels_Spin` | all four wheels |
| `Explode` | every assembly pulls apart |

Assemblies: Door L/R, Hatch, Hood, Roof, Windscreen, Fender L/R, Lightbar, BumperFront, BumperRear, Body, Wipers, Struts, Interior, Frame, Battery, Drive, Cooling, Bay, Suspension, Wheels, Underbody.

## Size
Published 4,475 x 1,753 x 1,407 mm and 145 mm ground clearance. The 2,667 mm wheelbase is a press figure that agrees with the photographs. Wheels are staggered (about 704 mm front, 762 mm rear), measured from photographs.

## How it was made
- `source/survey.py` solves six photograph cameras and the true position of about 45 points picked by eye.
- `source/curves.py` holds every shut line, lamp outline and lettering stroke, drawn by eye over the photographs.
- `source/shape.py`, `fit_shape.py` describe the body as one smooth surface; `body.py` cuts it into panels.
- `source/opening.py` door and boot frames with seals, inner door and hatch shells, hinges, struts and the cabin lining. Hinge lines and opening angles are solved from press photographs of the open car. `source/check_open.py` swings door and hatch and lists anything they touch.
- `source/cabin.py` seats, armrest, belts, dashboard, 21-inch screen, overhead console and the ribbed luggage tub, which is closed off from the cabin. Sizes come from five cabin and boot pictures solved the same way as the outside.
- `source/mech.py` wheels, structure, battery, drive unit, suspension. Hidden mechanical parts are representative, not measured.
- `source/textures.py` draws every texture from scratch (leather, carpet, cloth, plastic grain, metallic paint, the picture on the screen); they are inside the GLB, mapped at true size.
- `source/export_doors.py car.blend doors.glb doors.blend` writes a file with one looping clip, doors open and close, without Draco so that any viewer plays it. `source/thin.mjs` reduces hidden parts and leaves painted panels exact.
- `cybercab_roblox.glb` + `CybercabDoors.lua` for Roblox Studio: about 290,000 triangles in 100 meshes, the largest 9,500, because Studio crushes any mesh above 20,000. Import with Scale Unit = Meter, put the script inside the model, press E at a door or the boot. Written by `source/roblox.mjs`; hidden mechanics are left out.
- `python source/build.py .012 cybercab.blend`, then `python source/export_glb.py cybercab.blend out.glb` (needs `bpy` 4.5, `scipy`, `scikit-image`).

The reference photographs are not included. Tesla and Cybercab are trademarks of Tesla, Inc.; this is an unofficial fan model.
