# Tesla Cybercab (2026 production car) – 3-D model

`cybercab.glb` – web-ready glTF 2.0, Draco compressed, 370 separate parts, metres, y up. Not wired into any page.

| Clip | What moves |
|---|---|
| `Doors_Open` | both butterfly doors, 74.5° about one slanted hinge line in the foot of the windscreen pillar |
| `Hatch_Open` | rear hatch, 58° on two swan-neck hinges; the gas struts follow |
| `Hood_Open` | bonnet |
| `Wipers_Wipe` | both wipers, one wipe up and down; each blade rocks on its arm to stay on the curved glass |
| `Seats_Move` | both seats lean back 22° while sliding 28 cm forward, because the boot wall is close behind |
| `Wheels_Spin` | all four wheels |
| `Explode` | every assembly pulls apart |

Assemblies: Door L/R, Hatch, Hood, Roof, Windscreen, Fender L/R, Lightbar, BumperFront, BumperRear, Body, Wiper_driver, Wiper_passenger, Struts, Seat L/R, Seatback L/R, Interior, Frame, Battery, Drive, Cooling, Bay, Suspension, Wheels, Underbody.

## Size
Published 4,475 x 1,753 x 1,407 mm and 145 mm ground clearance. The 2,667 mm wheelbase is a press figure that agrees with the photographs. Wheels are staggered (about 704 mm front, 762 mm rear), measured from photographs.

## How it was made
- `source/survey.py` solves six photograph cameras and the true position of about 45 points picked by eye.
- `source/curves.py` holds every shut line, lamp outline and lettering stroke, drawn by eye over the photographs.
- `source/shape.py`, `fit_shape.py` describe the body as one smooth surface; `body.py` cuts it into panels. The side from the lamp to the door is one sheet that may not go hollow; it is solved once with `clarabel` and kept in `side.npz` until `shape.py` changes.
- `source/opening.py` door and boot frames with seals, inner door and hatch shells, hinges, struts and the cabin lining. Hinge lines and opening angles are solved from press photographs of the open car. `source/check_open.py` swings door and hatch and lists anything they touch.
- On request two things differ from the photographs: the white light line in the front lamps is thicker (`Lightbar/light_line` in `source/body.py`; the lamp opening itself is as photographed) and the dashboard is lower and flatter (`low` in `source/cabin.py`).
- `source/cabin.py` seats, armrest, belts, dashboard, 21-inch screen, overhead console and the ribbed luggage tub, which is closed off from the cabin. Sizes come from five cabin and boot pictures solved the same way as the outside.
- `source/mech.py` wheels, structure, battery, drive unit, suspension. Hidden mechanical parts are representative, not measured.
- `source/wipers.py` turning axes and blade motion of the wipers. The two cameras per side (a pyramid on the wing, a hollow in the glass behind the door) follow Tesla's own drawings.
- `source/seats.py` seat movement; `source/check_seats.py` moves a seat through its range and lists anything it touches.
- `source/check_skin.py` compares every piece of visible skin with the true surface and lists small flaws.
- `source/textures.py` draws every texture from scratch (leather, carpet, cloth, plastic grain, metallic paint, the picture on the screen); they are inside the GLB, mapped at true size.
- `source/export_doors.py car.blend doors.glb doors.blend` writes a file with three looping clips, doors, wipers and seats, without Draco so that any viewer plays it. `source/thin.mjs` reduces hidden parts and leaves painted panels exact.
- `cybercab_roblox.glb` + `CybercabDoors.lua` for Roblox Studio: about 432,000 triangles in 141 meshes, the largest 15,000, because Studio crushes any mesh above 20,000. Import with Scale Unit = Meter, put the script inside the model, press E at a door or the boot R for the wipers and T at a seat. The front light line is three parts (`Light_Line_L`, `_Centre`, `_R`, parted at the bonnet joints), the square lamps are `Light_Squares_L` and `_R`. Written by `source/roblox.mjs`; hidden mechanics are left out, the boot's gas struts are in and follow the lid. Lamps are separate parts on the left and right (`_L`, `_R`): `Headlight_Cover_glass`, `Headlight_Housing`, `Headlight_Bezels`, `Light_Squares`, `Light_Line` (with `_Centre`), `Side_Marker`, `Rear_Reflector_Red`, `Rear_Light_White`, `Hatch_light_red`, `Hatch_light_channel`. The blue line in the dashboard is `Interior_Ambient_Light`.
- `python source/build.py .012 cybercab.blend`, then `python source/export_glb.py cybercab.blend out.glb` (needs `bpy` 4.5, `scipy`, `scikit-image`).

The reference photographs are not included. Tesla and Cybercab are trademarks of Tesla, Inc.; this is an unofficial fan model.
