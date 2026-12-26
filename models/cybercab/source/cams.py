"""Photo-matched cameras: car coordinates (m; x rearward from the front axle, y to the car's right, z up) <-> photo pixels."""
import numpy as np, json, os
HERE = os.path.dirname(os.path.abspath(__file__))
SIZE = dict(side=(2048, 1366), f34=(2048, 1366), low=(1200, 800), r34=(1920, 1080), top=(1668, 1254), front=(1200, 675))
SIDE = dict(side=1, f34=1, low=1, r34=-1, top=-1, front=1)            # which flank (+y = right) each picture shows
def frame(q):
    """rows: image right, image down, view direction"""
    a, b, c = q[3:6]; f = np.array([np.cos(b)*np.cos(a), np.cos(b)*np.sin(a), np.sin(b)]); r = np.cross(f, [0, 0, 1.]); r /= np.linalg.norm(r); d = np.cross(f, r)
    return np.stack([r*np.cos(c)+d*np.sin(c), d*np.cos(c)-r*np.sin(c), f])
def project(v, q, P, depth=False):
    p = (np.asarray(P, float)-q[:3])@frame(q).T; w, h = SIZE[v]; a = q[6]*p[..., :2]/p[..., 2:3]; a = a*(1+q[7]*(a**2).sum(-1, keepdims=True)); o = a*w+[w/2, h/2]
    return (o, p[..., 2]/(q[6]*w)) if depth else o
def rays(v, q, px):
    w, h = SIZE[v]; a = (np.asarray(px, float)-[w/2, h/2])/w; b = a.copy()
    for _ in range(15): b = a/(1+q[7]*(b**2).sum(-1, keepdims=True))
    d = np.concatenate([b/q[6], np.ones(b.shape[:-1]+(1,))], -1)@frame(q); return q[:3], d/np.linalg.norm(d, axis=-1, keepdims=True)
def load(): return {k: np.array(v) for k, v in json.load(open(os.path.join(HERE, 'survey.json')))['q'].items()}
