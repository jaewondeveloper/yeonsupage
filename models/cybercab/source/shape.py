"""Body surface of the Cybercab as one smooth implicit field built from a few low-order curves (metres; right half, mirrored)."""
import numpy as np, json, os
from scipy.interpolate import CubicSpline, PchipInterpolator
WB, RF, RR = 2.667, .352, .381
FIT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'fit.json')
# curve name: (knots, hand-drawn start values)
C0 = dict(
 hood=([-.86,-.72,-.55,-.35,-.15,.35], [.576,.665,.749,.823,.877,.911]), hoodc=([-.75,-.3,.3], [.058,.044,.042]),
 roof=([.15,.50,.90,1.30,1.80,2.50,3.55], [.86,1.065,1.28,1.38,1.385,1.250,.872]), roofc=([.4,2.0,3.5], [.030,.062,.050]),
 cy=([-.55,-.32,-.12,.10,.40,.80,1.2,1.7,2.2,3.1], [.782,.848,.8725,.8785,.8762,.8706,.8640,.8551,.8460,.8290]), upa=([-.5,-.1,.4,.9,1.4,1.9,3.3], [.10,.165,.215,.155,.085,.035,.0]),
 lo=([-.2,.5,3.4], [.884,.874,.834]), lob=([.3,3.3], [.30,.30]), shc=([-.5,.4,.9,1.4,1.9,3.4], [.52,.52,.64,.80,.93,1.50]),
 glg=([.5,1.2,1.9,2.25,2.55,3.4], [.36,.38,.45,.70,1.05,1.60]),
 sw=([.30,.60,1.10], [.170,.080,.070]),
 nose=([.25,.42,.60], [-.8275,-.8545,-.864]), nosek=([.25,.62], [.52,.52]), nosec=([.25,.62], [.45,.45]),
 tail=([.20,.45,.70,.90,1.0], [3.5655,3.553,3.5405,3.5305,3.5255]), tailk=([.3,.9], [.325,.325]))
C = {}
COWL = .060                                                                     # how far the foot of the windscreen bows forward in the middle
FOOT = (.376, .746)                                                             # corner of the windscreen, where the pillar meets the bonnet
SEAM = [-.740, .527, .200, -.006]                                               # front end (x, y) of the bonnet joint, and its bow
PILLAR = (-.377, .196)                                                          # course of the pillar's inner edge behind the corner
FX, FALL = np.array([-.74, -.45, -.15, .10, .33]), np.array([0.0, 0.51, 0.56, 0.8, 0.9])          # how steeply the wing falls away outside that line
FILL, FADE = np.array([.0015, .043, .10]), np.array([.36, .53])                  # crease between bonnet and pillar: sharp at the edge line, opening into a wide sweep down the side; and where the fall ends on the pillar
HOLLOW = .027                                                                  # depth of the bonnet's hollow beside the ridge
XC = 3.385
def setp(V):
    for k, (x, _) in C0.items():
        n = len(x); C[k] = (np.array(x), np.array(V[k], float)); f = CubicSpline(x, V[k], bc_type='natural') if n > 2 else np.poly1d(np.polyfit(x, V[k], 1)); lo, hi = x[0], x[-1]
        if k == 'nose': F[k] = np.poly1d(np.polyfit(x, V[k], 2)); continue                  # a parabola: the same bend from top to bottom, so reflections stay clean
        if n > 2:
            a, b = float(f(lo, 1)), float(f(hi, 1)); F[k] = lambda t, f=f, lo=lo, hi=hi, a=a, b=b: f(np.clip(t, lo, hi))+a*np.minimum(np.asarray(t)-lo, 0)+b*np.maximum(np.asarray(t)-hi, 0)
        else: F[k] = lambda t, f=f, lo=lo, hi=hi: f(np.clip(t, lo, hi))
    global XC
    for _ in range(30): e = float(edge(XC)); XC = .5*XC+.5*float(tail_x(e, float(top(XC, e))))               # the tail corner: hatch edge, tail and shoulder all run through it
F = {}
def sstep(x, a, b): t = np.clip((np.asarray(x, float)-a)/(b-a), 0, 1); return t*t*(3-2*t)
def smax(a, b, k): h = np.maximum(k-np.abs(a-b), 0)/k; return np.maximum(a, b)+h*h*h*k/6
def smin(a, b, k): return -smax(-a, -b, k)
def bend(x, y, deg):
    """one smooth curve through hand-measured points (least squares, low order, so it cannot wobble)"""
    c = np.polynomial.Polynomial.fit(x, y, deg); d = c.deriv(); lo, hi = x[0], x[-1]
    return lambda t: c(np.clip(t, lo, hi))+d(lo)*np.minimum(np.asarray(t, float)-lo, 0)+d(hi)*np.maximum(np.asarray(t, float)-hi, 0)
SHOULDER = bend([.40,.80,1.20,1.60,1.90,2.30,2.66,2.99,3.20,3.41], [.783,.816,.850,.884,.908,.929,.934,.926,.911,.887], 4)
XC = globals().get('XC', 3.385)                                                  # station of the tail corner: shoulder, hatch edge and tail meet in this one point
def crease(x):
    """height of the shoulder line: a single arc from the front door edge to the tail corner"""
    return SHOULDER(x)+(top(XC, edge(XC))-SHOULDER(XC))*sstep(x, 2.6, XC)
EDGE = bend([.90,1.20,1.50,1.90,2.243,2.494,2.80,3.10,3.41], [.655,.626,.611,.602,.598,.604,.625,.657,.704], 4)
def edge(x):
    """plan line of the cabin edge: roof rail, hatch edge and tail corner are one curve"""
    return EDGE(x)
def belt(x):
    """height of the glass base above the shoulder line"""
    return .124+.225*np.maximum(np.asarray(x, float)-1.78, 0)**2.2
def cyb(x):
    """widest line of the side less what it leans in up to the shoulder"""
    return F['cy'](x)-.14*np.maximum(F['upa'](x), 0)
def cy(x):
    """half width along the shoulder line; behind the rear wheel it closes in one steady curve to the tail corner"""
    return cyb(x)-(cyb(XC)-edge(XC))*(np.maximum(np.asarray(x, float)-2.5, 0)/(XC-2.5))**5
_T = np.linspace(.3, 3.7, 400)
def lean(x, name):
    """slopes of the side: shoulder facet ('shc') and glass plane ('glg'). The glass always lands on the cabin edge; behind it one facet joins shoulder and hatch edge"""
    t = _T; e = edge(t); c = crease(t); zr = top(t, e); r = (cy(t)-e)/np.maximum(zr-c, .004); facet = np.interp(t, t[(t > 1.7) & (t < 3.36)], r[(t > 1.7) & (t < 3.36)]); sh = F['shc'](t)+(facet-F['shc'](t))*sstep(t, 1.85, 2.55)
    if name == 'shc': return np.interp(x, t, sh)
    b = belt(t); ok = (zr-c-b > .035) | (t < 1.5); g = np.interp(t, t[ok & (t < 2.8)], np.clip((flank(t, c+b)-e)/np.maximum(zr-c-b, .03), .2, 1.9)[ok & (t < 2.8)]); return np.interp(x, t, F['glg'](t)+(g-F['glg'](t))*sstep(t, .55, 1.0))
def flank(x, z, part=None):
    """half width of the body side: sill, door and shoulder facets"""
    c = crease(x); y = cy(x); t_ = np.clip((c-z)/.28, -1, 1); up = y+.14*np.maximum(F['upa'](x), 0)*(1-(1-t_)**2)+.16*sstep(x, 2.88, 3.38)*(c-z); lo = F['lo'](x)+F['lob'](x)*(z-.30)-.95*np.maximum(.50-z, 0)**2*(1-sstep(x, .0, 3.0)); dh = np.maximum(top(x, edge(x))-c, .003); u = np.clip((z-c)/dh, 0, 1); sh = y-lean(x, 'shc')*(z-c)+.040*np.minimum(dh/.12, 1)**2*u*(1-u)*sstep(x, 1.7, 2.75)*(1-sstep(x, 2.8, 3.4))
    if part: return sh if part == 'up' else smin(up, lo, .16)                                       # one side of the shoulder line on its own
    return smin(smin(up, lo, .16), sh, .004+.061*(1-sstep(x, .45, 1.40))+.035*(1-sstep(x, -.45, .75)))
def glass(x, z):
    """side glass plane: it stands on the shoulder facet along the belt line and falls away behind it below that line"""
    zb = crease(x)+belt(x); w = 1-sstep(x, .55, 1.05); e = .012+.043*w; return flank(x, zb)-lean(x, 'glg')*(z-zb)-(lean(x, 'glg')+1.2)*e*np.logaddexp(0, (zb-.035-.105*w-z)/e)          # towards the foot of the pillar it lets go gently, or a hollow shows
def ridge(x):
    """where the side really meets roof and hatch: the panel seam lies exactly on this edge"""
    t = np.linspace(1.40, 3.45, 210); a = edge(t)
    for _ in range(60): z = top(t, a); a = .5*a+.5*(np.maximum(flank(t, z), glass(t, z))-tuck(t, z))
    return np.interp(x, t, a)
def cabin_side(x, y, z): a = np.abs(y)+tuck(x, z); return smin((a-flank(x, z))*.92, (a-glass(x, z))*.92, .005)
def corner(z):
    """half width of the tail corner at height z: where side and tail meet"""
    z = np.asarray(z, float); y = 0*z+.72
    for _ in range(50): y = .5*y+.5*flank(tail_x(y, z), z)
    return y
def foot(y):
    """line in plan where the glass comes straight down onto the bonnet and ends"""
    return FOOT[0]-COWL*(1-(np.abs(y)/FOOT[1])**2.2)
def lean_back(a): a = np.minimum(np.abs(a), .80); return .068*np.maximum(1-(a/.74)**2, 0)+(foot(a)-.2958-.1841*a**2.2)/.93          # puts the windscreen exactly on that line
def top(x, y):
    """windscreen, roof and hatch"""
    a = np.abs(y); r = (a/.74)**2; xs = x-F['sw'](x)*r*(1-sstep(x, 1.0, 2.7))-lean_back(a)*.08*np.logaddexp(0, (1.15-x)/.08)/.85; return F['roof'](xs)-F['roofc'](x)*(a/.6)**2.2-.007*(1-sstep(a, .180, .212))*sstep(x, 1.05, 1.5)*(1-sstep(x, 2.3, 2.9))
WX, WING = np.array([-.86, -.62, -.38, -.14, .10, .35]), np.array([[0.0020, 0.0102, 0.0163, 0.0104, -0.0020, -0.0139], [0.0031, 0.0057, 0.0055, 0.0099, 0.0167, 0.0214], [0.0119, 0.0305, 0.0459, 0.0514, 0.0301, 0.0000]])          # corrections in metres at six stations: whole width, crown of the wings, outer shoulder
def wing_basis(a): return np.ones_like(a), sstep(a, .10, .60), sstep(a, .52, .86)
def wing(x, a):
    """fuller wings beside a flatter middle: fitted to the outline of bonnet and wings in three photographs"""
    return sum(CubicSpline(WX, w, bc_type=((2, 0.), (1, 0.)))(np.clip(x, WX[0], WX[-1]))*b for w, b in zip(WING, wing_basis(a)))
LIP = np.array([.10, .17, .22, .27, .32, .37, .42, .47, .52, .60, .75]), np.array([0, .4, 2.6, 6.2, 10.2, 14., 16.8, 17.6, 11., 0, 0])*1e-3          # millimetres the bonnet must come down at the nose to run straight into the lamp opening
def lip(x, a): return PchipInterpolator(*LIP)(np.clip(a, .10, .75))*(1-sstep(x, -.84, -.42))
def bonnet(x, y):
    """bonnet height. A crisp ridge runs from the windscreen down to the light bar (traced in two photographs); outside it the wing falls away, inside it the panel drops into a soft hollow and comes up again to the crowned middle"""
    a = np.abs(y); x_ = np.minimum(x, .35); e = a-(.452+.09*np.clip(x+.70, 0, .9)); k = .0035+.007*sstep(x, -.20, .25); w = .042+.058*sstep(x, -.95, -.15); t = k*np.logaddexp(0, -e/k)/w          # the hollow narrows towards the nose
    dip = HOLLOW*(w/.10)*sstep(x, -.79, -.50)*(1-.94*sstep(x, -.14, .27))*sstep(a, 0, .26)*t*np.exp(1-t)
    return F['hood'](x_)+wing(x_, a)-F['hoodc'](x_)*(a/.7)**2.4-lip(x, a)-.20*.004*np.logaddexp(0, e/.004)*(1-.6*sstep(x, -.6, .5))-dip+.60*sstep(x, .45, 1.6)
def nose_x(y, z):
    """front face: one plain convex surface that leans back towards the grille"""
    return F['nose'](z)+F['nosek'](z)*np.abs(y)**2.5+F['nosec'](z)*np.abs(y)**6
def tail_x(y, z): return F['tail'](z)-F['tailk'](z)*np.abs(y)**2.2
def belly(x): return .165+.095*sstep(x, 2.95, 3.25)-.050*np.exp(-((x+.395)/.085)**2)*(x < .5)+.010*sstep(-x, .50, .75)
def front_edge(x):
    """the one line that runs along the bonnet joint, turns at the windscreen corner and climbs the pillar: half width at x"""
    x = np.asarray(x, float); f, g, k, k2 = SEAM; p = lambda t: g+(FOOT[1]-g)*t+k*t*(1-t)+k2*t*(1-t)*(1-2*t)-.10*t**4*(1-t)
    t = np.clip((x-f)/(FOOT[0]-f), -.2, 1); d = np.clip(x, -.2, 1.45)-FOOT[0]; a = p(t)+.05*np.maximum(x-FOOT[0], 0); b = FOOT[1]+PILLAR[0]*d+PILLAR[1]*d*d; return -.0010*np.logaddexp(-a/.0010, -b/.0010)          # the turn at the corner has a small radius
def fall(x): return PchipInterpolator(FX, FALL)(np.clip(x, FX[0], FX[-1]))*(1-sstep(x, FADE[0], FADE[1]))
CLIMB = .0
TUCK, REACH = .030, 1.70
def tuck(x, z):
    """how much narrower the car is at the front lower corner of the side window than the plain side: measured on two photographs from the front"""
    u = np.maximum(REACH-x, 0)/(REACH-.50); u = np.where(u > 1, 2*u-1, u*u); zb = np.interp(x, [.30, 1.4], [.885, .955]); v = np.clip((z-zb+.24)/.24, 0, 1)**2; return TUCK*np.minimum(u, 1.5)*v          # bulging outwards all the way, along the car and in height; it ends at the foot of the window
def rearward(z): return CLIMB*.035*np.logaddexp(0, (z-.90)/.035)          # the sheet's rear border: upright, or climbing with the pillar
PATCH, STIFF, REAR, FRONT = None, 1., .48, -.62                                                        # STIFF: how much more the sheet resists bending along the car than up and down
def parts(x, y, z, side=None):
    """body skin: one side wall, and above it bonnet and cabin blended with a soft fillet, so the pillar flows into the wing"""
    a = np.abs(y); b = a+tuck(x, z); wall = smin((b-flank(x, z))*.92, (b-glass(x, z))*.92, .005+.055*(1-sstep(x, .50, 1.20)))
    lid = (z-bonnet(x, y)-.227*np.clip((x+.35)/1.3, 0, .62)**2*sstep(a, .46, .92))*.9; kk = .0032+.0330*np.maximum(sstep(a, .52, .80), sstep(x, -.85, -.15))-.0205*sstep(x, -.35, .22)-.0040*sstep(x, .55, 1.2)-.0107*sstep(x, 1.35, 2.0)
    up_ = inn = smin(lid+1.5*sstep(x, .5, 1.0), (z-top(x, y))*.86, FILL[0]+FILL[1]*sstep(a-front_edge(x), 0, FILL[2])*(1-sstep(x, .75, 1.2)))
    if side in ('lid', 'screen'): return lid if side == 'lid' else (z-top(x, y))*.86          # the two surfaces that meet at the foot of the glass, each on its own
    up_ = up_+.88*fall(x)*{None: lambda d: .002*np.logaddexp(0, d/.002), 'in': lambda d: 0*d, 'out': lambda d: d}[side](a-front_edge(x))
    f = kk*np.logaddexp(np.logaddexp(wall/kk, up_/kk), (nose_x(y, z)-x)/kk)
    if PATCH is None and side != 'in': return f
    x, a, z, f, inn = np.broadcast_arrays(x, a, z, f, inn); m = sstep(x, FRONT-.10, FRONT-.01)*(1-sstep(x-rearward(z), REAR+.24, REAR+FAR))*sstep(z, .48, .55); i = (m > 0) & (a > .35)
    if not i.any(): return f
    out = None if side == 'in' else (a[i]-PATCH.ev(x[i], z[i]))*.75; new = {None: lambda: smax(inn[i], out, .003), 'in': lambda: inn[i], 'out': lambda: out}[side](); f = np.array(f); f[i] += m[i]*(new-f[i]); return f
def field(x, y, z, side=None):
    """negative inside the body; side = "in" or "out": the surface on that side of the edge line, carried on past it"""
    f = smax(parts(x, y, z, side), x-tail_x(y, z), .006); return smax(f, belly(x)-z, .03)
def grad(p, h=4e-4):
    p = np.atleast_2d(p); g = np.empty_like(p, float)
    for i in range(3): d = np.zeros(3); d[i] = h; g[:, i] = field(*(p+d).T)-field(*(p-d).T)
    return g/(2*h)
def nrm(p): g = grad(p); return g/np.linalg.norm(g, axis=1)[:, None]
def front_edge_z(x):
    """height of the edge line"""
    x = np.asarray(x, float); y = front_edge(x); a, b = np.full(x.shape, .50), np.full(x.shape, 1.45)
    for _ in range(40): m = (a+b)/2; f = field(x, y, m, 'in') < 0; a = np.where(f, m, a); b = np.where(f, b, m)
    return a
def sharp(p):
    """distance to the lines that are meant to be sharp: edge of bonnet and pillar, shoulder, roof edge, tail lip, tail corner"""
    x, y, z = p.T; T = x-tail_x(y, z); U = z-top(x, y); d = np.full(len(x), 9.); d = np.where((x > -.75) & (x < 1.) & (z > .5), np.minimum(d, np.abs(y-front_edge(x))), d); d = np.where((x > .15) & (x < .60) & (z > .80) & (y < front_edge(x)), np.minimum(d, np.abs(x-foot(y))), d); d = np.where(x > .72, np.minimum(d, np.abs(z-crease(x))), d); d = np.where((x > 1.5) & (z > .87), np.minimum(d, np.abs(y-ridge(np.minimum(x, XC)))), d)
    d = np.where(x > 3.0, np.minimum(d, np.hypot(T, U)), d); return np.where(x > 3.0, np.minimum(d, np.hypot(T, y-corner(np.clip(z, .17, .95)))), d)
GRIP, EVEN, NEAR, ROUND, TURN, UPTO, FAR, SHY, STORE, SPREAD = 2e4, 10., .09, .30, .10, .95, .50, .10, True, 30.
def sweep(h=.010):
    """side of the car from the lamp over the foot of the pillar to the door: one fair sheet, bent as little as possible (thin plate) and nowhere hollow, held by the edge line above and by lamp, sill and door around it"""
    global PATCH
    import hashlib; from scipy.interpolate import RectBivariateSpline; keep = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'side.npz'); key = hashlib.md5(open(__file__, 'rb').read()+(open(FIT, 'rb').read() if os.path.exists(FIT) else b'')).hexdigest()
    if STORE and os.path.exists(keep):
        d = np.load(keep)
        if str(d['key']) == key: PATCH = RectBivariateSpline(d['X'], d['Z'], d['w'].astype(float), s=0); return          # solved before for this very shape
    import clarabel; from scipy.sparse import coo_matrix, vstack, diags, triu
    PATCH = None; X = np.arange(-.80, 1.30, h); Z = np.arange(.42, 1.42, h); nx, nz = len(X), len(Z); XX, ZZ = np.meshgrid(X, Z, indexing='ij'); ez = front_edge_z(X); ey = front_edge(X)
    lo, hi = np.full(XX.shape, .40), np.full(XX.shape, 1.)
    for _ in range(28): m = (lo+hi)/2; f = field(XX, m, ZZ) < 0; lo = np.where(f, m, lo); hi = np.where(f, hi, m)
    seen = ZZ < ez[:, None]-.012; grip = 900*10**(-7*np.clip(np.minimum(np.minimum((ZZ-.56)/.12, (XX-FRONT)/.14), (REAR+.24-XX+rearward(ZZ))/.24), 0, 1))*seen*10**(-7*(1-sstep(ez[:, None]-ZZ, .015, SHY))*(XX > FRONT)); free = grip < 1          # the hold on the surroundings lets go gradually
    n = np.arange(nx*nz).reshape(nx, nz); N = nx*nz
    def rows(t, w): k = t[0].size; return coo_matrix((np.concatenate([np.full(q.size, c, float) for q, c in zip(t, w)]), (np.tile(np.arange(k), len(t)), np.concatenate([q.ravel() for q in t]))), (k, N)).tocsr()
    A = vstack([rows([n[:-2], n[1:-1], n[2:]], [STIFF, -2*STIFF, STIFF]), rows([n[:, :-2], n[:, 1:-1], n[:, 2:]], [1, -2, 1]), rows([n[:-1, :-1], n[1:, :-1], n[:-1, 1:], n[1:, 1:]], [2**.5, -2**.5, -2**.5, 2**.5]), rows([n[:-3], n[1:-2], n[2:-1], n[3:]], [-EVEN, 3*EVEN, -3*EVEN, EVEN]), rows([n[:, :-3], n[:, 1:-2], n[:, 2:-1], n[:, 3:]], [-EVEN, 3*EVEN, -3*EVEN, EVEN])])
    on = (free | ~seen)[1:-1, 1:-1] & (XX < REAR+ROUND+rearward(ZZ))[1:-1, 1:-1] & (XX > FRONT+.05)[1:-1, 1:-1] & (ZZ < np.minimum(ez[:, None]-.004, UPTO))[1:-1, 1:-1] & ((XX < .47) | (ZZ < .87))[1:-1, 1:-1]; away = np.hypot(XX-FOOT[0]-.01, ZZ-.893)[1:-1, 1:-1][on]          # where the sheet must not be hollow, looked at in four directions
    C = vstack([rows([n[1-a:nx-1-a, 1-b:nz-1-b][on], n[1:-1, 1:-1][on], n[1+a:nx-1+a, 1+b:nz-1+b][on]], [1/w, -2/w, 1/w]) for a, b, w in ((1, 0, 1), (0, 1, 1), (1, 1, 2), (1, -1, 2))]).tocsr()
    j = np.clip(((ez-Z[0])/h).astype(int), 0, nz-2); t = (ez-Z[0])/h-j; k = np.arange(nx); E = coo_matrix((np.r_[1-t, t], (np.r_[k, k], np.r_[n[k, j], n[k, j+1]])), (nx, N)).tocsr(); c = n[seen]; P_ = coo_matrix((np.ones(len(c)), (np.arange(len(c)), c)), (len(c), N)).tocsr(); G_ = diags(grip[seen]); least = lo[seen]; tie = np.where(XX[seen] < .20, least-.002, np.where(XX[seen] < .47, 0, least)); q_ = (tie > 0) & ((ez[:, None]-ZZ)[seen] > NEAR)
    K = A.T@A+GRIP*E.T@E+P_.T@G_@P_; r = GRIP*E.T@ey+P_.T@(G_@least); opt = clarabel.DefaultSettings(); opt.verbose = False; opt.max_iter = 60
    soft = np.tile(away < TURN, 4); g_ = np.nonzero(soft)[0]; m = len(g_); I_ = coo_matrix((np.ones(m), (g_, np.arange(m))), (C.shape[0], m)); W_ = SPREAD*(.3+(np.tile(away, 4)[g_]/TURN)**2)          # round the corner some hollow is unavoidable: it may stay, spread as thinly as possible
    from scipy.sparse import bmat, eye; K = bmat([[K, None], [None, diags(W_)]]).tocsr(); r = np.r_[r, np.zeros(m)]
    G = bmat([[C, -I_], [-P_[q_], None], [None, -eye(m)]]).tocsc(); sol = clarabel.DefaultSolver(triu(K*2e-2).tocsc(), -r*2e-2, G, np.r_[np.zeros(C.shape[0]), -tie[q_], np.zeros(m)], [clarabel.NonnegativeConeT(G.shape[0])], opt).solve(); w = np.array(sol.x)[:N]
    sweep.left = str(sol.status), float((C@w).max()/h/h), float((tie-P_@w)[q_].max()*1e3); w = w.reshape(nx, nz)
    for _ in range(3): PATCH = RectBivariateSpline(X, Z, w, s=0); w = w+(ey-PATCH.ev(X, ez))[:, None]*np.exp(-np.maximum(ez[:, None]-ZZ, 0)/.05)          # exactly through the edge line
    if STORE: np.savez_compressed(keep, X=X, Z=Z, w=w.astype('f4'), key=key)
    PATCH = RectBivariateSpline(X, Z, w, s=0)
def load(): setp(json.load(open(FIT)) if os.path.exists(FIT) else {k: v for k, (_, v) in C0.items()}); sweep()
load()
def body_mesh(res):
    """marching cubes on the right half, vertices pulled onto the exact surface"""
    from skimage.measure import marching_cubes; import kit
    def axis(a, b, fine):
        """grid lines, closer together inside the bands (from, to, factor) that hold a tight edge"""
        t = np.linspace(a, b, 6000); w = 1+sum((f-1)*sstep(t, p-.03, p)*(1-sstep(t, q, q+.03)) for p, q, f in fine); c = np.r_[0, np.cumsum((w[1:]+w[:-1])/2*np.diff(t))]; return np.interp(np.arange(0, c[-1], res), c, t)
    X, Y, Z = axis(-1.0, 3.75, [(-.90, -.74, 2.6)]), np.arange(-2, int(.95/res)+2)*res, axis(.10, 1.46, [(.580, .625, 3.2), (1.20, 1.32, 1.5)]); V = np.stack([field(x, *np.meshgrid(Y, Z, indexing='ij')) for x in X])
    v, f, _, _ = marching_cubes(V, 0., spacing=(1.,)*3); v = np.stack([np.interp(v[:, i], np.arange(len(a)), a) for i, a in enumerate((X, Y, Z))], 1)
    for _ in range(4): g = grad(v); v -= g*(field(*v.T)/np.maximum((g**2).sum(1), .05))[:, None]
    m = kit.Mesh(v, nrm(v), f); a, b, c = (v[f[:, i]] for i in range(3)); fn = np.cross(b-a, c-a)
    if (fn*m.n[f[:, 0]]).sum() < 0: m.f = f[:, ::-1]
    r = m.split(-v[:, 1])[0]; e = np.abs(r.v[:, 1]) < .16*res; r.v[e, 1] = 0; r.n[e, 1] = 0; r.n /= np.linalg.norm(r.n, axis=1)[:, None]
    from scipy.spatial import cKDTree; j = np.arange(len(r.v)); c = np.nonzero(e)[0]                                            # centreline points that all but coincide become one, so no sliver faces remain
    for p, q in sorted(cKDTree(r.v[c]).query_pairs(.30*res)): j[c[q]] = j[c[p]]
    f = j[r.f]; return kit.Mesh(r.v, r.n, f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])]).compact()
