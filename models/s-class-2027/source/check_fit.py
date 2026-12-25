"""Report hidden parts whose vertices come through the outer body surface."""
import warnings; warnings.filterwarnings('ignore')
import mech, parts, numpy as np
from shape import *
mech.build()
for n, (m, mt) in sorted(parts.P.items()):
    if n.endswith('_L') or n.split('/')[0] in ('Exhaust', 'Suspension', 'Driveline'): continue
    v = m.v; f = field(v[:, 0], np.abs(v[:, 1]), v[:, 2]); k = f > -.002; k &= v[:, 2] > .20
    if k.any(): i = f.argmax(); print(f'{n:36s} {k.sum():5d} pts  worst {1000*f[i]:.0f} mm at', v[i].round(2))
