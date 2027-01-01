# Lotte World Tower (Seoul), exterior

A fan-made model of the outside of the tower. It is an asset only and is not used on any page yet.

- `lotte_world_tower.glb`: real size in metres (555 m), Draco compressed, for the web.
- `lotte_world_tower_roblox.glb`: one fifth of real size (111 m, about 400 studs). 173 parts, about 358,000 triangles, no part over 15,000. Import it into Studio with Scale Unit = Meter. Scale it with the model's Scale property; 5 is real size, and no part reaches the 2048 stud limit below 15.
- `source/`: `python build.py out` writes both files and a Blender file (bpy 4.5, numpy, scipy, Pillow). `form.py` holds the shape and the floor levels, `tower.py` every part, `check.py` the limits.

## Parts

Names ending in `_A` and `_B` are the two halves of the building; `_1` to `_4` are height zones (0-180, 180-309, 309-418, 418-507 m).

- Wall: `Glass`, `Glass_Top`, `Fins`, `Fin_Brackets`, `Floor_Lines`, `Window_Bars`, `Window_Posts`, `Louvres`, `Louvre_Slats` (plant floors)
- Slots: `Slot_Glass`, `Slot_Frames`, `Slot_Edges`, `Slot_Joints`, `Terrace_*`, `Sky_Deck_A_*`, `Sky_Deck_B_*`
- Crown: `Crown_Fins`, `Crown_Edges`, `Crown_Steel`, `Crown_Walkways`, `Diagrid_Lower`, `Diagrid_Crown`, `Sky_Bridge_*`, `Roof`, `Roof_Screen`
- Ground: `Canopy*`, `Doors`, `Door_Frames`, `Mall_Link_*`, `Plinth`, `Plaza`
- Lights, to be set to Neon: `Slot_Light_1` to `_5`, `Crown_Light`, `Canopy_Ceiling_Light`, `Canopy_Edge_Light`

If the model has to be lighter, `Fin_Brackets_*`, `Window_Bars_*` and `Window_Posts_*` can be deleted without changing the look from afar.

## Where the shape comes from

- Outline: solved from six photographs together with their cameras; the finished model is 0.5 to 1.1 m off the traced outlines.
- Plan, slot and storey heights: structural paper on the tower in the Magazine of the Korea Concrete Institute (2014) and the architect's section drawing. Width of the glass 71.8 m.
- Estimated by eye from photographs: depth of fins and slots, the steelwork and stairs in the crown, terraces, sky decks, canopy and doors. The crown follows the photographs, which show it wider than the early section drawing.
- Not modelled: the interior and the shopping mall. The block on one side only marks where the mall joins on.

No photographs or drawings are included in this folder.
