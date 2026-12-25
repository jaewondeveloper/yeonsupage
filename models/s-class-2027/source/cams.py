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
    M = R3(*q[3:6])@BASE[view]; p = (np.asarray(P, float)-q[:3])@M.T
    return np.stack([750+q[6]*1000*p[..., 0]/p[..., 2], 500+q[6]*1000*p[..., 1]/p[..., 2]], -1)
def load():
    j = json.load(open(F)); B = j.pop('_base', {})
    for k, b in B.items(): BASE[k] = np.array(b)
    return {k: np.array(v) for k, v in j.items()}
