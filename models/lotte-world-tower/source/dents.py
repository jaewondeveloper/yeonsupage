"""How far the finished outline dips inwards, seen from every side: the gap between the outline and a tight string along it. python dents.py"""
import numpy as np, tower
from scipy.spatial import ConvexHull
def outline(names, z, th):
    V = np.concatenate([m.v for k, (m, _) in tower.parts().items() if k.startswith(names)]); D = np.stack([np.cos(th), np.sin(th)], 1); H = np.full((len(z), len(th)), -1e9)
    for a, b in ((0, 1), (1, 2), (2, 0)):
        p, q = V[:, a], V[:, b]; s = p[:, 2] > q[:, 2]; lo, hi = np.where(s[:, None], q, p), np.where(s[:, None], p, q); d = hi[:, 2]-lo[:, 2]
        for i, h in enumerate(z):
            k = (lo[:, 2] <= h) & (hi[:, 2] >= h) & (d > 1e-6)
            if k.any(): f = ((h-lo[k, 2])/d[k])[:, None]; H[i] = np.maximum(H[i], ((lo[k]*(1-f)+hi[k]*f)[:, :2]@D.T).max(0))
    return H
def dents(H, z):
    O = np.zeros_like(H)
    for j in range(H.shape[1]):
        P = np.c_[z, H[:, j]]; c = ConvexHull(np.vstack([P, [[z[0], H.min()-50], [z[-1], H.min()-50]]])).vertices; c = np.sort(c[c < len(z)]); O[:, j] = np.interp(z, z[c], H[c, j])-H[:, j]
    return O
if __name__ == '__main__':
    z = np.arange(62.3, 553, 5.1); th = np.radians(np.arange(0, 180, 7.5))
    for n in (('Glass_', 'Slot_Edges', 'Crown_Edges'), ('Glass_', 'Slot_Edges', 'Crown_Edges', 'Fins_', 'Crown_Fins')):
        O = dents(outline(n, z, th), z); i, j = np.unravel_index(O.argmax(), O.shape); print(n[-1], 'deepest dip %.3f m at z %.0f seen along %.0f deg' % (O.max(), z[i], np.degrees(th[j])), ' by height:', {int(a): round(float(O[(z >= a) & (z < a+50)].max()), 2) for a in range(60, 560, 50)})
