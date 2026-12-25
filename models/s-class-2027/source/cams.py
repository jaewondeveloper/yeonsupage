"""Photo-matched cameras: maps car coordinates (m) to pixels of the reference photographs, fitted from known points."""
import numpy as np, json, os
from scipy.optimize import least_squares
F = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'cams.json')
BASE = dict(side=np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float),     # rows: image right, image down, view direction
            front=np.array([[0, -1, 0], [0, 0, -1], [1, 0, 0]], float), rear=np.array([[0, 1, 0], [0, 0, -1], [-1, 0, 0]], float))
def R3(a, b, c):
    ca, sa, cb, sb, cc, sc = np.cos(a), np.sin(a), np.cos(b), np.sin(b), np.cos(c), np.sin(c)
    return np.array([[cc, -sc, 0], [sc, cc, 0], [0, 0, 1]])@np.array([[1, 0, 0], [0, cb, -sb], [0, sb, cb]])@np.array([[ca, 0, sa], [0, 1, 0], [-sa, 0, ca]])
def project(view, q, P):
    """car coordinates -> pixels; q = position, three angles, focal length and optional radial distortion"""
    M = R3(*q[3:6])@BASE[view]; p = (np.asarray(P, float)-q[:3])@M.T; a = 1000*q[6]*p[..., :2]/p[..., 2:3]
    k = q[7] if len(q) > 7 else 0.; r2 = (a**2).sum(-1, keepdims=True)/750**2; return a*(1+k*r2)+[750, 500]
def rays(view, q, px):
    """camera position and unit directions through pixels"""
    a = np.asarray(px, float)-[750, 500]; k = q[7] if len(q) > 7 else 0.; b = a.copy()
    for _ in range(12): b = a/(1+k*(b**2).sum(-1, keepdims=True)/750**2)
    d = np.concatenate([b/(1000*q[6]), np.ones(b.shape[:-1]+(1,))], -1)@(R3(*q[3:6])@BASE[view]); return q[:3], d/np.linalg.norm(d, axis=-1, keepdims=True)
def load():
    j = json.load(open(F)); B = j.pop('_base', {})
    for k, b in B.items(): BASE[k] = np.array(b)
    return {k: np.array(v) for k, v in j.items()}
