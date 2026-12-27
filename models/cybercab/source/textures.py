"""Seamless textures made from scratch (no photographs): leather, carpet, cloth, moulded plastic, rubber, metallic paint, and the picture on the screen."""
import numpy as np, os
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.spatial import cKDTree
from PIL import Image, ImageDraw, ImageFont
TILE = dict(leather=.070, carpet=.090, cloth=.040, plastic=.070, rubber=.080, paint=.160)          # metres per repeat
USE = dict(leather='leather', stitch=None, seat_dark='leather', carpet='carpet', fabric='cloth', headliner='cloth', pillar='cloth', dash_light='plastic', dash_band='plastic', belt='cloth', interior_dark='plastic', black_plastic='plastic', trim_black='plastic', dash_top='plastic', boot='plastic', rubber='rubber', paint='paint', wheel_gold='paint')
R = np.random.default_rng(7); N = 512
def soft(s, n=N): a = gaussian_filter(R.standard_normal((n, n)), s, mode='wrap'); return a/a.std()
def cells(k, n=N):
    """distance to the border between neighbouring cells, repeating at the edges"""
    p = R.random((k, 2)); q = np.concatenate([p+[i, j] for i in (-1, 0, 1) for j in (-1, 0, 1)]); g = (np.stack(np.meshgrid(np.arange(n), np.arange(n), indexing='ij'), -1)+.5)/n; w = np.stack([soft(9, n), soft(9, n)], -1)*.0035; d = cKDTree(q).query((g+w).reshape(-1, 2), k=2)[0]; return ((d[:, 1]-d[:, 0]).reshape(n, n))*np.sqrt(k)
def normal(h, s):
    x, y = (np.roll(h, -1, 1)-np.roll(h, 1, 1))*s, (np.roll(h, -1, 0)-np.roll(h, 1, 0))*s; n = np.stack([-x, y, np.ones_like(h)], -1); n /= np.linalg.norm(n, axis=-1, keepdims=True); return Image.fromarray(np.uint8(np.round((n*.5+.5)*255)))
def srgb(c): c = np.clip(c, 0, 1); return np.where(c < .0031308, c*12.92, 1.055*c**(1/2.4)-.055)
def tint(rgb, m): return Image.fromarray(np.uint8(np.round(srgb(np.array(rgb)*m[..., None])*255)))
def screen(w=1600, h=1010):
    """driving view as on the car's 21 inch display, drawn here"""
    S = 2; im = Image.new('RGB', (w*S, h*S), (13, 14, 17)); d = ImageDraw.Draw(im); P = lambda x, y: (x*S, y*S); hz = 250; vx = 860
    def F(s, b=False):
        for p in ('/usr/share/fonts/opentype/inter/Inter-%s.otf' % ('SemiBold' if b else 'Medium'), 'DejaVuSans%s.ttf' % ('-Bold' if b else '')):
            try: return ImageFont.truetype(p, s*S)
            except OSError: pass
        return ImageFont.load_default(s*S)
    for y in range(hz, 900): k = (y-hz)/650; c = int(18+16*k); d.line([P(0, y), P(w, y)], fill=(c, c+1, c+4), width=S)
    at = lambda x, t: (vx+(x-vx)*t**1.0, hz+650*t)
    def strip(x, a, b, wd, col): p, q = at(x, a), at(x, b); d.polygon([P(p[0]-wd*a/2, p[1]), P(p[0]+wd*a/2, p[1]), P(q[0]+wd*b/2, q[1]), P(q[0]-wd*b/2, q[1])], fill=col)
    dash = [(1/(1+u*.55), 1/(1+(u+.42)*.55)) for u in range(0, 26)]
    for x in (-900, 2350): strip(x, 1, .02, 16, (120, 122, 128))
    for x in (60, 1580):
        for a, b in dash: strip(x, a, b, 16, (205, 207, 212))
    for x in (690, 730): strip(x, 1, .02, 13, (214, 160, 40))
    d.polygon([P(*q) for q in ((vx-3, hz+14), (vx+5, hz+14), (at(1262, .66)[0], at(0, .66)[1]), (at(1088, .66)[0], at(0, .66)[1]))], fill=(46, 104, 232))
    def car(cx, y, s, col, dk): d.rounded_rectangle([P(cx-62*s, y-34*s), P(cx+62*s, y+40*s)], 14*s*S, fill=col); d.polygon([P(cx-46*s, y-32*s), P(cx+46*s, y-32*s), P(cx+33*s, y-78*s), P(cx-33*s, y-78*s)], fill=dk); d.rectangle([P(cx-58*s, y-14*s), P(cx+58*s, y-9*s)], fill=(235, 40, 40)); d.rectangle([P(cx-60*s, y+38*s), P(cx-40*s, y+52*s)], fill=(8, 8, 9)); d.rectangle([P(cx+40*s, y+38*s), P(cx+60*s, y+52*s)], fill=(8, 8, 9))
    car(505, 520, .62, (88, 91, 98), (60, 62, 68)); car(1330, 455, .48, (88, 91, 98), (60, 62, 68)); car(at(1175, .74)[0], at(0, .74)[1], 1.0, (196, 148, 72), (120, 88, 40))
    d.text(P(70, 92), 'On the way', font=F(24), fill=(150, 152, 158)); d.text(P(70, 128), 'Arriving in', font=F(44, True), fill=(244, 245, 247)); d.text(P(70, 184), '4 min at 1:08 pm', font=F(44, True), fill=(244, 245, 247))
    d.rounded_rectangle([P(1250, 60), P(1550, 330)], 18*S, fill=(27, 29, 34)); [d.line([P(*a), P(*b)], fill=(52, 55, 62), width=5*S) for a, b in (((1250, 150), (1550, 120)), ((1340, 60), (1370, 330)), ((1250, 260), (1550, 235)), ((1470, 60), (1490, 330)))]
    d.line([P(*q) for q in ((1305, 300), (1330, 200), (1420, 180), (1440, 105), (1510, 96))], fill=(66, 128, 255), width=9*S, joint='curve'); d.ellipse([P(1292, 287), P(1318, 313)], fill=(255, 255, 255)); d.ellipse([P(1498, 84), P(1522, 108)], fill=(236, 62, 62))
    d.rectangle([P(0, 905), P(w, h)], fill=(9, 10, 12)); T = lambda x, s, z=25, c=(214, 216, 221): d.text(P(x, 958), s, font=F(z), fill=c, anchor='mm')
    T(110, 'Open Door'); T(800, '68°', 40, (244, 245, 247)); T(735, '‹', 40); T(866, '›', 40); T(1500, 'Support')
    for x, c in ((330, (38, 190, 92)), (410, (232, 62, 78)), (490, (225, 70, 140)), (570, (92, 96, 104))): d.rounded_rectangle([P(x-26, 932), P(x+26, 984)], 13*S, fill=c); d.ellipse([P(x-10, 948), P(x+10, 968)], fill=(250, 250, 250))
    for x in (1010, 1100, 1190, 1290): d.ellipse([P(x-15, 943), P(x+15, 973)], outline=(200, 202, 207), width=4*S)
    return im.resize((w, h), Image.LANCZOS)
def make(out, colours):
    """write every texture; -> {material: (colour file, normal file, strength, tile)}"""
    os.makedirs(out, exist_ok=True); f = lambda n: os.path.join(out, n); c = gaussian_filter(cells(1500), 1.1, mode='wrap'); pebble = 1-np.exp(-(c/.24)**1.2)+.03*soft(1.6)
    H = dict(leather=(.55*pebble+.10*soft(7), .75), carpet=(soft(1.3)*.55+soft(3)*.35, 2.6), plastic=(soft(1.6)+.5*soft(3.5), .28), rubber=(soft(1.1)+.4*soft(5), .22))
    y, x = np.mgrid[:N, :N]/N*2*np.pi*28; ov = np.sign(np.sin(x/2)*np.sin(y/2)); wv = np.where(ov > 0, np.abs(np.sin(x)), np.abs(np.sin(y)))+.12*soft(1.); H['cloth'] = (wv, 1.5)
    for n, (h, s) in H.items(): normal(h, s).save(f(n+'_normal.png'))
    shade = dict(leather=.95+.06*pebble, carpet=np.clip(1+.34*(soft(1.1)*.7+soft(2.4)*.4), .35, 1.9), cloth=np.clip(.72+.40*wv, .5, 1.3), paint=np.clip(1+.045*soft(.8)+.020*soft(2.2), .8, 1.25)); o = {}
    for m, t in USE.items():
        if not t: continue
        cf = None
        if t in shade: cf = f(m+'_color.jpg'); tint(colours[m], shade[t]).save(cf, quality=90)
        o[m] = (cf, f(t+'_normal.png') if t in H else None, (.16 if m in ('dash_light', 'dash_band', 'dash_top') else dict(leather=.30, carpet=.9, cloth=.6, plastic=.5, rubber=.6).get(t, 1)), TILE[t])
    screen().save(f('screen.jpg'), quality=93); return o
