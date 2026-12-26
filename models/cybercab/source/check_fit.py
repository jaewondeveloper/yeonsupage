"""Everything that belongs inside the car must stay inside the body surface (prints offenders, depth in mm)."""
import numpy as np, body, mech, opening, shape
_, skin = body.build(.02); mech.build(skin); opening.build(body.add, body.raw, .02); bad = 0
for n, (m, _) in body.P.items():
    if n.split('/')[0] in ('Interior', 'Frame', 'Battery', 'Drive', 'Cooling', 'Bay'):
        f = -shape.field(m.v[:, 0], m.v[:, 1], m.v[:, 2]); d = f.min()
        if d < -.002: bad += 1; print(n, round(1000*d), m.v[f.argmin()].round(2).tolist())
print('parts outside:', bad)
