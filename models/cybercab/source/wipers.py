"""The two windscreen wipers: shape, turning axes, and how each blade rocks on its arm so the rubber stays on the curved glass."""
import numpy as np, shape as SH
from scipy.optimize import least_squares
SET = dict(driver=(-.545, -.500, .130, .052), passenger=(-.020, .060, .560, .040))          # pivot y, blade from y to y, distance from the glass base
DEG = dict(driver=84, passenger=84); N = 13; _C = {}
xc = lambda y: SH.FOOT[0]-SH.COWL*(1-(np.abs(y)/SH.FOOT[1])**2.2)
on = lambda y, d, h: (lambda X: np.stack([X, y, SH.top(X, y)+h], 1))(xc(y)+d)
def turn(v, a, t):
    """rotate vectors v by angle t (radians) about unit axis a"""
    return v*np.cos(t)+np.cross(a, v)*np.sin(t)+np.outer(v@a, a)*(1-np.cos(t))
def rvec(v, r): t = np.linalg.norm(r); return v if t < 1e-12 else turn(v, r/t, t)
def centre(n): return on(np.array([SET[n][0]]), .012, .010)[0]
def clip(n): p, a, b, d = SET[n]; y = np.array([(a+b)/2]); return on(y, d+.002, .020)[0]          # where the arm holds the blade
def motion(n):
    """-> pivot, axis, clip point, angles [rad], blade shift [m] and blade rotation vector at each angle, both in the resting arm's frame"""
    if n in _C: return _C[n]
    p, y0, y1, d0 = SET[n]; R = on(np.linspace(y0, y1, 24), d0, .0055); o, c = centre(n), clip(n); f0 = SH.field(*R.T)
    g = np.array([SH.field(*(o+e))-SH.field(*(o-e)) for e in np.eye(3)*1e-3]); nz = g/np.linalg.norm(g); u = np.cross(nz, [0, 1, 0]); u /= np.linalg.norm(u); w = np.cross(nz, u); T = np.radians(np.linspace(0, DEG[n], N))
    ax = lambda q: (lambda a: -a/np.linalg.norm(a))(nz+q[0]*u+q[1]*w); a = ax(least_squares(lambda q: np.concatenate([SH.field(*(o+turn(R-o, ax(q), t)).T)-f0 for t in T]), [0, 0]).x)
    along = R[-1]-R[0]; along /= np.linalg.norm(along); side = np.cross(a, along); side /= np.linalg.norm(side); S, V, left = [], [], []; x = np.zeros(3)
    def pose(x, t): return o+turn(c+rvec(R-c, x[1]*side+x[2]*along)-a*x[0]-o, a, t)                # lift, rock along the blade, roll
    for t in T:
        x = least_squares(lambda x: np.r_[(SH.field(*pose(x, t).T)-f0)*1e3, x[2]*12], x).x if t else x; S.append(-a*x[0]); V.append(x[1]*side+x[2]*along); left.append(SH.field(*pose(x, t).T)-f0)
    lift = np.maximum(0, -np.min(left, 1)); S = np.array(S)-np.outer(lift, a)          # never into the glass
    _C[n] = o, a, c, T, S, np.array(V); motion.left = np.array(left)+lift[:, None]; return _C[n]
def key(n, k):
    """k = 0 parked .. 1 fully up -> angle, blade place seen from the pivot, blade rotation vector"""
    o, a, c, T, S, V = motion(n); t = k*T[-1]; f = lambda A: np.array([np.interp(t, T, A[:, i]) for i in range(3)]); return t, c-o+f(S), f(V)
def store(o, name, **paths):
    import bpy
    o.rotation_mode = 'QUATERNION'; ad = o.animation_data_create(); act = bpy.data.actions.new(f'{name}__{o.name}'); ad.action = act
    for path, vals in paths.items():
        base = getattr(o, path).copy()
        for f, v in vals: setattr(o, path, v); o.keyframe_insert(path, frame=f)
        setattr(o, path, base)
    for c in act.fcurves:
        for p in c.keyframe_points: p.interpolation = 'LINEAR'
    tr = ad.nla_tracks.new(); tr.name = name; s = tr.strips.new(name, 1, act); s.name = name; ad.action = None; return tr
def animate(ob, blade, n, frames, name, end=60):
    """one wipe up and down over `end` frames"""
    from mathutils import Quaternion, Vector
    a = Vector(motion(n)[1]); A, B, C = [], [], []
    for f in range(0, frames+1, 2):
        t, p, v = key(n, .5-.5*np.cos(2*np.pi*f/end)); v = Vector(v); A.append((1+f, Quaternion(a, t))); B.append((1+f, Vector(p))); C.append((1+f, Quaternion(v.normalized(), v.length) if v.length > 1e-9 else Quaternion()))
    return store(ob, name, rotation_quaternion=A), store(blade, name, location=B, rotation_quaternion=C)
if __name__ == '__main__':
    SH.load()
    for n in SET: o, a, c, T, S, V = motion(n); print(n, 'pivot', o.round(3), 'axis', a.round(4), 'gap to glass mm', (motion.left.min()*1000).round(2), (motion.left.max()*1000).round(2), 'blade shift mm', (np.linalg.norm(S, axis=1).max()*1000).round(1), 'rock deg', np.degrees(np.linalg.norm(V, axis=1).max()).round(1))
