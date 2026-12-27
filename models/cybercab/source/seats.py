"""The two seats lean back about the hip while the whole seat slides forward, because the boot wall is close behind."""
import numpy as np
HIP = np.array([1.645, .335, .485]); BACK, SLIDE = 22., .28          # degrees, metres
def pose(k):
    """k = 0 upright .. 1 leaned back -> (angle of the backrest in degrees, slide forward in metres)"""
    return BACK*k, SLIDE*k
def cycle(t):
    """0..1 -> upright, back, upright, with short rests"""
    s = lambda x: (lambda u: u*u*(3-2*u))(min(max(x, 0), 1)); return s((t-.05)/.35)-s((t-.55)/.35)
def animate(seat, back, frames, name, store):
    from mathutils import Quaternion, Vector
    A, B, R = [], [], []; a0, b0 = seat.location.copy(), back.location.copy()
    for f in range(0, frames+1, 2):
        a, d = pose(cycle(f/frames)); v = Vector((-d, 0, 0)); A.append((1+f, a0+v)); B.append((1+f, b0+v)); R.append((1+f, Quaternion((0, 1, 0), np.radians(a))))
    return store(seat, name, location=A), store(back, name, location=B, rotation_quaternion=R)
