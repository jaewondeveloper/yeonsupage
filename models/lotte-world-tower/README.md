# Lotte World Tower (Seoul), exterior

A fan-made model of the outside of the tower. It is an asset only and is not used on any page yet.

- `lotte_world_tower.glb`: real size in metres (555 m), Draco compressed, for the web.
- `lotte_world_tower_roblox.glb`: one fifth of real size (111 m, about 400 studs). 338 parts, about 480,000 triangles, no part over 15,000. Import it into Studio with Scale Unit = Meter. Scale it with the model's Scale property; 5 is real size, and no part reaches the 2048 stud limit below 8.
- `LotteTowerLights.lua`: the evening lights, for a Script inside the tower model (see below).
- `source/`: `python build.py out` writes both files and a Blender file (bpy 4.5, numpy, scipy, Pillow). `form.py` holds the shape and the floor levels, `tower.py` every part, `media.py` the pictures on the facade, `check.py` the limits, `dents.py` that the outline never dips inwards (by more than 0.1 m).

## Parts

Names ending in `_A` and `_B` are the two halves of the building; `_1` to `_4` are height zones (0-180, 180-309, 309-418, 418-507 m).

- Wall: `Glass`, `Glass_Top`, `Fins`, `Fin_Brackets`, `Floor_Lines`, `Window_Bars`, `Window_Posts`, `Louvres`, `Louvre_Slats` (plant floors)
- Slots: `Slot_Glass`, `Slot_Frames`, `Slot_Edges`, `Slot_Joints`, `Terrace_*`, `Sky_Deck_A_*`, `Sky_Deck_B_*`
- Crown: `Crown_Fins`, `Crown_Edges`, `Crown_Steel`, `Crown_Walkways`, `Diagrid_Lower`, `Diagrid_Crown`, `Sky_Bridge_*`, `Roof`, `Roof_Screen`
- Ground: `Canopy*`, `Doors`, `Door_Frames`, `Mall_Link_*`, `Plinth`, `Plaza`
- Lights, which the script turns to Neon in the evening: `Show_*`, `Night_Windows_*`, `Night_Lobby`, `Slot_Light_*`, `Diagrid_Light_*`, `Crown_Light`, `Canopy_Ceiling_Light`, `Canopy_Edge_Light`, `Beacons_*`

If the model has to be lighter, `Fin_Brackets_*`, `Window_Bars_*` and `Window_Posts_*` can be deleted without changing the look from afar. Without the light show, `Show_*` can go too.

## Evening lights

As on the real tower, the building stays dark and lines of light at the storeys form pictures. The crown and the crossing steel under it glow in colours that go with the picture, white lines run up both slots (every `LINE_REST` seconds light travels along them from the foot, from the top or from the middle, on both sides at once), rooms are lit, and red warning lights blink about every 88 m.

Put the script into a Script inside the tower model. The lights come on at `Lighting.ClockTime` 18 and go out at 6; set ClockTime to 19 or `ALWAYS_ON = true` to see them at once. `PROGRAMME` lists the pictures in order: `Taegeukgi`, `Korea`, `Rocord`, `Blossom`, `Heart`, `Moon`, `Santa`, `Tree`. Take out any that are not wanted. `REALISTIC = false` leaves the Lighting settings of the place alone.

A picture is a set of parts `Show_<picture>_<frame>_<colour>`. The script hides them until their turn, so in edit mode they lie on the glass as plain strips. The flag hangs upright, once on one side and once on the opposite side; the other pictures are on all four. They are redrawn here after the kinds of picture shown on the real tower (flag, hearts, blossom, moon rabbits, Santa, tree), not copied; `Rocord` is the owner's own logo. The script was tested in a stand-in for Roblox, not in Studio.

## Where the shape comes from

- Outline: solved from six photographs together with their cameras, then smoothed so that the outline never dips inwards; the finished model is 0.5 to 1.2 m off the traced outlines.
- Plan, slot and storey heights: structural paper on the tower in the Magazine of the Korea Concrete Institute (2014) and the architect's section drawing. Width of the glass 71.8 m.
- Estimated by eye from photographs: depth of fins and slots, the steelwork and stairs in the crown, terraces, sky decks, canopy and doors. The crown follows the photographs, which show it wider than the early section drawing.
- Not modelled: the interior and the shopping mall. The block on one side only marks where the mall joins on.

No photographs or drawings are included in this folder.
