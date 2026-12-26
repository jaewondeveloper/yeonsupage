# Tesla Cybercab (2026 production car) – 3-D model

`cybercab.glb` – web-ready glTF 2.0, Draco compressed, 285 separate parts, metres, y up. Not wired into any page.

| Clip | What moves |
|---|---|
| `Doors_Open` | both butterfly doors |
| `Hatch_Open` | rear hatch |
| `Hood_Open` | bonnet |
| `Wheels_Spin` | all four wheels |
| `Explode` | every assembly pulls apart |

Assemblies: Door L/R, Hatch, Hood, Roof, Windscreen, Fender L/R, Lightbar, BumperFront, BumperRear, Body, Interior, Frame, Battery, Drive, Cooling, Bay, Suspension, Wheels, Underbody.

## Size
Published 4,475 x 1,753 x 1,407 mm and 145 mm ground clearance. The 2,667 mm wheelbase is a press figure that agrees with the photographs. Wheels are staggered (about 704 mm front, 762 mm rear), measured from photographs.

## How it was made
- `source/survey.py` solves six photograph cameras and the true position of about 45 points picked by eye.
- `source/curves.py` holds every shut line, lamp outline and lettering stroke, drawn by eye over the photographs.
- `source/shape.py`, `fit_shape.py` describe the body as one smooth surface; `body.py` cuts it into panels.
- `source/mech.py` wheels, cabin, structure, battery, drive unit, suspension. Hidden mechanical parts are representative, not measured.
- `python source/build.py .012 cybercab.blend`, then `python source/export_glb.py cybercab.blend out.glb` (needs `bpy` 4.5, `scipy`, `scikit-image`).

The reference photographs are not included. Tesla and Cybercab are trademarks of Tesla, Inc.; this is an unofficial fan model.
