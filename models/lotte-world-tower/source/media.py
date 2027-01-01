"""Pictures on the facade. The wall is a coarse screen: one line of lights at every storey (more for the flag and the logo), two dots to a window bay.
Every frame of every picture is a set of small meshes, one per colour, which the Roblox script switches on and off. All pictures are drawn here."""
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from form import *
from mesh import *
import tower as T
FL = FLOORS
PX, X0, Z0, Z1 = 4, 34., 50., 436.          # drawing: pixels per metre, half width, lowest and highest line
COL = dict(white=1, red=2, blue=3, pink=4, rose=5, yellow=6, green=7, skin=8); NAME = {v: k for k, v in COL.items()}
def sheet(): im = Image.new('P', (int(2*X0*PX), int((Z1-Z0)*PX))); return im, ImageDraw.Draw(im)
at = lambda x, z: ((x+X0)*PX, (Z1-z)*PX)
def disc(d, x, z, r, c, rz=None): rz = rz or r; d.ellipse([*at(x-r, z+rz), *at(x+r, z-rz)], fill=c)
def poly(d, P, c): d.polygon([at(*p) for p in P], fill=c)
def flag(phase, D=24., zc=247.):
    """one Taegeukgi hung upright, in its official proportions: turned 90 degrees to the right, so that the trigram ri is at the top left. It moves a little in the wind"""
    im, _ = sheet(); h, w = im.size[1], im.size[0]; z, y = np.mgrid[:h, :w]; z = Z1-z/PX-zc; y = y/PX-X0-.6-1.3*np.sin(z/13-phase)*np.clip((40-z)/76, 0, 1); x, z = -z-.5*np.sin(y/9-phase), y; R = D/2          # from here on x and z run along and across the flag itself
    b = np.arctan(2/3); u, v = x*np.cos(b)-z*np.sin(b), x*np.sin(b)+z*np.cos(b); red = np.where(np.hypot(u+R/2, v) < R/2, True, np.where(np.hypot(u-R/2, v) < R/2, False, v > 0)); o = np.where((np.abs(x) < 1.5*D) & (np.abs(z) < D), 1, 0); o = np.where(np.hypot(x, z) < R, np.where(red, 2, 3), o)
    for bars, sx, sz in (((1, 1, 1), -1, 1), ((0, 0, 0), 1, -1), ((0, 1, 0), 1, 1), ((1, 0, 1), -1, -1)):
        ex, ez = sx*3/13**.5, sz*2/13**.5; u = x*ex+z*ez-(R+D/4+D/6); w_ = -x*ez+z*ex
        for i, full in enumerate(bars): on = (np.abs(u-(i-1)*D/8) < D/24) & (np.abs(w_) < D/4) & (full | (np.abs(w_) > D/40)); o = np.where(on, 0, o)
    return o
def heart(s):
    im, d = sheet(); t = np.linspace(0, 2*np.pi, 90); H = lambda k, c: poly(d, [(k*16*np.sin(a)**3/16*25, 262+k*(13*np.cos(a)-5*np.cos(2*a)-2*np.cos(3*a)-np.cos(4*a))/16*30) for a in t], c); H(s*1.25, 2); H(s*.86, 0); H(s*.76, 4); return np.array(im)
def blossom(f, n=6):
    im, d = sheet(); r = np.random.default_rng(5); H = Z1-96.
    for i in range(17):
        x = -26+52*((i*.618) % 1); z = 96+(i*H/17-f*H/n/3) % H; x += 3*np.sin(z/19+i); q = 5.2+1.8*(i % 3 == 0); a = r.random()*6
        for k in range(5): b = a+k*2*np.pi/5; disc(d, x+q*.62*np.cos(b), z+q*.62*np.sin(b), q*.50, 4 if i % 4 else 5)
        disc(d, x, z, q*.30, 1)
    return np.array(im)
def moon(up):
    im, d = sheet(); zc = 268.; disc(d, 0, zc, 30, 6)
    def rabbit(x, s, arm):
        disc(d, x, zc-9, 5.2, 0, 8); disc(d, x+s*1.5, zc+4.5, 4.3, 0); [poly(d, [(x+s*1.5+e-1.3, zc+7), (x+s*1.5+e+1.3, zc+7), (x+s*(.2)+e*1.5+.9, zc+19), (x+s*(.2)+e*1.5-1.0, zc+19)], 0) for e in (-2, 1.8)]; disc(d, x+s*2, zc-15.5, 5.0, 0, 2.6); y = zc+13 if arm else zc+1; poly(d, [(x+s*2, zc-2), (x+s*3, zc-6), (x+s*10, y-3), (x+s*9, y+1)], 0); poly(d, [(x+s*8.2, y-9), (x+s*10.4, y-9), (x+s*10.4, y+7), (x+s*8.2, y+7)], 0); disc(d, x+s*9.3, y-8, 2.6, 0, 3.4)
    rabbit(-13.5, 1, up); rabbit(13.5, -1, not up); poly(d, [(-6, zc-11), (6, zc-11), (4, zc-20), (-4, zc-20)], 0); poly(d, [(-3, zc-19), (3, zc-19), (5, zc-25), (-5, zc-25)], 0); return np.array(im)
def santa(wink):
    im, d = sheet(); z = 250.; poly(d, [(-26, z+30), (-20, z+62), (2, z+88), (20, z+84), (25, z+52), (26, z+30)], 2); disc(d, 24, z+56, 7.5, 1); disc(d, 0, z+6, 27, 8, 32); disc(d, 0, z-28, 30, 1, 34); poly(d, [(-30, z+26), (30, z+26), (30, z+38), (-30, z+38)], 1); disc(d, 0, z+2, 22, 8, 17); disc(d, -11, z-9, 13, 1, 7); disc(d, 11, z-9, 13, 1, 7); disc(d, 0, z-17, 6.5, 0, 4); disc(d, 0, z-15.5, 4.6, 2, 3)
    for x in (-10, 10):
        if wink and x > 0: poly(d, [(x-5, z+8), (x+5, z+8), (x+5, z+12), (x-5, z+12)], 0)
        else: disc(d, x, z+11, 3.9, 0, 6.5); disc(d, x+1.3, z+13, 1.5, 1, 2.2)
    disc(d, 0, z-1, 6.2, 2, 6.2); return np.array(im)
def tree(f):
    im, d = sheet(); z = 130.; poly(d, [(-5, z), (5, z), (5, z+22), (-5, z+22)], 8)
    for a, w, h in ((18, 29, 88), (68, 24, 80), (114, 18, 74), (154, 12, 60)): poly(d, [(-w, z+a), (w, z+a), (0, z+a+h)], 7)
    r = np.random.default_rng(2)
    for i in range(20):
        zz = 26+168*i/20; w = np.interp(zz, [26, 196], [22, 4]); x = w*np.sin(i*2.4); disc(d, x, z+zz, 4.4, 0, 6); disc(d, x, z+zz, 3.3, [2, 6, 1, 5][(i+f) % 4], 4.6)
    zs = z+222; poly(d, [(q*np.sin(a), zs+q*1.15*np.cos(a)) for a, q in ((k*np.pi/5, 14 if k % 2 == 0 else 5.8) for k in range(10))], 6); return np.array(im)
def words(text, c=1, size=48., top=326.):
    import subprocess; f = subprocess.run(['fc-match', '-f', '%{file}|%{index}', 'sans:bold:lang=ko'], capture_output=True, text=True).stdout.split('|'); F = ImageFont.truetype(f[0], int(size*PX), index=int(f[1] or 0)); im = Image.new('L', (int(2*X0*PX), int((Z1-Z0)*PX))); d = ImageDraw.Draw(im); [d.text(((X0)*PX, (Z1-top+size*1.16*(i+.5))*PX), ch, font=F, fill=255, anchor='mm', stroke_width=5, stroke_fill=255) for i, ch in enumerate(text)]; return np.where(np.array(im) > 128, c, 0)
# the Rocord logo, letter by letter: outlines and holes, each letter in a box 0..1 wide and 0..1 high from the top
R_ = ([[(0, 0), (.80, 0), (.96, .21), (.80, .40), (.68, .25), (0, .25)], [(0, .68), (.28, .68), (.28, 1), (0, 1)], [(.37, .57), (.67, .57), (1, 1), (.70, 1)]], [])
O_ = ([[(0, 0), (1, 0), (1, 1), (.27, 1), (0, .68)]], [[(.30, .19), (.70, .19), (.70, .81), (.48, .81), (.30, .57)]])
C_ = ([[(0, 0), (1, 0), (.87, .19), (.30, .19), (.30, .81), (1, .81), (.87, 1), (0, 1)]], [])
D_ = ([[(0, 0), (.74, 0), (1, .5), (.74, 1), (0, 1)]], [[(.29, .19), (.53, .19), (.69, .5), (.53, .81), (.29, .81)]])
def logo(top=386., w=32., h=41., gap=8.):
    """the letters stand one below the other, all of one size. Each is fitted to whole storeys, so that no stroke falls between two lines;
    only the letters are lit, nothing behind them"""
    im, d = sheet(); rows = [(a[0], a[2][:, 1].min(), a[2][:, 1].max()) for a in Wall(2).rows][::-1]; zs, lo, hi = map(np.array, zip(*rows)); s = zs[:-1]-zs[1:]; z = top
    for solid, holes in (R_, O_, C_, O_, R_, D_):
        r = int(np.argmin(np.abs(zs-z))); n = int(round(h/s[r+9])); q = zs[r:r+n]; x = (lo[r+n//2]+hi[r+n//2])/2-w/2; Z = lambda v: float(np.interp(v*n-.5, np.arange(-1, n+1), np.r_[2*q[0]-q[1], q, 2*q[-1]-q[-2]]))
        for P, c in [(p, 1) for p in solid]+[(p, 0) for p in holes]: poly(d, [(x+u*w, Z(v)) for u, v in P], c)
        z = zs[r]-h-gap
    return np.array(im)
def shows():
    """name -> frames, lines to a storey, faces: the flag hangs once on one side and once on the opposite side, the rest is on all four"""
    S_ = dict(Taegeukgi=[flag(2*np.pi*i/12) for i in range(12)], Korea=[words('대한민국')], Rocord=[logo()], Blossom=[blossom(i, 4) for i in range(12)][:12], Heart=[heart(s) for s in (.88, .98, 1.06)], Moon=[moon(0), moon(1)], Santa=[santa(0), santa(1)], Tree=[tree(i) for i in range(4)]); return {n: (F, dict(Taegeukgi=3, Rocord=2).get(n, 1), (0,) if n == 'Taegeukgi' else (0, 1)) for n, F in S_.items()}
class Wall:
    """all dots of a face, and quads for any choice of them"""
    def __init__(s, sub=1, lo=.09, hi=.165, off=.10):
        s.rows = []
        for i in range(1, len(FL)-1):
            for f in range(sub):
                z, h = FL[i]+(FL[i+1]-FL[i])*f/sub, FL[i+1]-FL[i]
                if not Z0 < z < 434: continue
                t = float(T.W.tip(z)); k = np.arange(int(2*(t-.35)), -1, -1)/2; p, n = T.W.at(k, z+h*lo, off); q, m = T.W.at(k, z+h*hi, off); s.rows.append((z+h*(lo+hi)/2, k, p, n, q, m, (i+f/sub+lo, i+f/sub+hi)))
    def picked(s, img, z, p, turn): y = (p[:-1, 1]+p[1:, 1])/2*(-1 if turn else 1); return img[min(max(int((Z1-z)*PX), 0), img.shape[0]-1), np.clip(((y+X0)*PX).astype(int), 0, img.shape[1]-1)]
    def mesh(s, img, c, faces=(0, 1)):
        """the face towards +x and the one towards +y, which is its mirror image, so there the picture is read from right to left"""
        L = []
        for turn in faces:
            g = (lambda a: a[..., [1, 0, 2]]) if turn else (lambda a: a)
            for z, k, p, n, q, m, i in s.rows:
                e = np.flatnonzero(np.diff(np.r_[0, (s.picked(img, z, p, turn) == c).astype(int), 0]))
                for a, b in zip(e[::2], e[1::2]):
                    x = list(range(a, b, 4)) if k[b] > 9 else list(range(a, b, 2)); x = np.array(x+[b]); u, v = x[:-1], x[1:]; w = (v, u) if turn else (u, v); uv = lambda r, f: np.c_[-k[r], np.full(len(r), f)]; u, v = w
                    L.append(quads(g(p[u]), g(p[v]), g(q[v]), g(q[u]), (g(n[u]), g(n[v]), g(m[v]), g(m[u])), (uv(u, i[0]), uv(v, i[0]), uv(v, i[1]), uv(u, i[1]))))
        if not L: return None
        a = merge(L); return merge([a, a.turn()])
def frames():
    O = {}
    for n, (F, sub, faces) in shows().items():
        w = Wall(sub)
        for f, img in enumerate(F, 1):
            for c in sorted(set(np.unique(img))-{0}):
                m = w.mesh(img, c, faces)
                if m: O[f'Show_{n}_{f:02d}_{NAME[c]}'] = m
    return O
if __name__ == '__main__':
    O = frames(); print(len(O), 'parts', sum(len(m.v) for m in O.values()), 'triangles', 'largest', max(len(m.v) for m in O.values())); S = shows(); im = Image.new('RGB', (len(S)*210, 900), (4, 5, 10)); d = ImageDraw.Draw(im); C = {1: (236, 240, 250), 2: (225, 25, 45), 3: (30, 60, 230), 4: (255, 130, 185), 5: (235, 50, 120), 6: (250, 215, 60), 7: (30, 170, 70), 8: (225, 150, 110)}
    for s, (n, (F, sub, _)) in enumerate(S.items()):
        for z, k, p, *_ in Wall(sub).rows:
            y = (p[:-1, 1]+p[1:, 1])/2; img = F[min(1, len(F)-1)]; r = min(int((Z1-z)*PX), img.shape[0]-1); o = img[max(r, 0), np.clip(((y+X0)*PX).astype(int), 0, img.shape[1]-1)]
            for a, b, c in zip(p[:-1, 1], p[1:, 1], o):
                if c: d.rectangle([s*210+105+a*2.9, 880-(z-Z0)*2.25-1.4, s*210+105+b*2.9-.5, 880-(z-Z0)*2.25], fill=C[int(c)])
    import sys; im.save(sys.argv[1])
