"""Registration of the lamp close-up photographs onto the body surface: thin-plate warps between close-up pixels and
surface coordinates (s = wrap distance, z = height), tied at features visible in both photographs."""
import numpy as np, json, cams
from scipy.interpolate import RBFInterpolator
import fit_shape as FS
from shape import X0, X1
a = lambda X, Y: (640+X/3.71, 540+Y/3.71)
HLP = [((262,297),'q46',a(195,225)),((330,658),'q46',a(243,405)),((1608,197),'q46',a(868,140)),((1240,160),'q46',a(697,108)),((650,495),'q46',a(425,297)),((712,360),'q46',a(427,237)),((545,540),'q46',a(352,335)),((795,540),'q46',a(490,322)),((1068,455),'q46',a(648,250)),((1138,308),'q46',a(663,186)),((957,500),'q46',a(572,293)),((1255,505),'q46',a(732,287)),((1400,470),'q46',a(790,262))]
TLP = [((313,30),'rear',(921,546)),((800,168),'rear',(1086,533)),((630,372),'rear',(1068,588)),((1700,300),'side',(1282.5,547)),((662,165),'rear',(1041.5,540)),((563,222),'rear',(1024,566)),((712,272),'rear',(1064,565)),
 ((885,232),'rear',(1100,538)),((743,305),'rear',(1083,564)),((957,350),'rear',(1121,561)),((1235,283),'rear',(1151,534)),((1013,378),'rear',(1137,559)),((1500,375),'side',(1306,551)),((1572,232),'side',(1293,538.5))]
SM = .003
def poly(X, Y):
    """quadratic map plus a stiff thin-plate residual, so a straight edge in the photo stays a clean curve on the car"""
    m, d = X.mean(0), X.std(0); f = RBFInterpolator((X-m)/d, Y, kernel='thin_plate_spline', degree=2, smoothing=SM*10); return lambda Z: f((np.asarray(Z, float)-m)/d)
class Warp:
    def __init__(s, pts, rear):
        px = np.array([p for p, _, _ in pts], float); X = np.array([FS.hit(v, [q])[0] for _, v, q in pts]); X[:, 1] = np.abs(X[:, 1]); s.rear = rear
        s.sz = s.coords(X); s.px = px; s.scale = np.median(np.hypot(*(px[1:]-px[0]).T)/np.hypot(*(s.sz[1:]-s.sz[0]).T))
        s.fwd = poly(px/1000, s.sz); s.inv = poly(s.sz, px/1000)
        s.err = np.hypot(*(s.fwd(px/1000)-s.sz).T)*1000
    def coords(s, p): return np.stack([p[:, 1]+.9*((X1-p[:, 0]) if s.rear else (p[:, 0]-X0)), p[:, 2]], 1)
    def to_sz(s, px): return s.fwd(np.asarray(px, float)/1000)
    def to_px(s, p): return s.inv(s.coords(p))*1000
def warps(): return Warp(HLP, False), Warp(TLP, True)
if __name__ == '__main__':
    for w, o in zip(warps(), ([(262,297),(700,228),(1240,158),(1470,168),(1608,197),(1575,265),(1480,395),(1350,505),(1200,575),(1000,625),(700,640),(420,655),(330,658),(215,490)], [(313,30),(800,168),(985,235),(1310,265),(1580,240),(1700,300),(1500,375),(1250,460),(1080,510),(960,520),(850,495),(720,425),(630,372),(460,205)])):
        print('tie-point error mm', w.err.round(1), 'px/m', round(w.scale)); print(w.to_sz(o).round(3).tolist())
