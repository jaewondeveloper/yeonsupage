"""Every picture used by the map, drawn here (no photographs)."""
import os, random, subprocess
import numpy as np
from PIL import Image, ImageDraw, ImageFont

def _font(size):
    f = subprocess.run(['fc-match', '-f', '%{file}', 'NanumGothic:bold'], capture_output=True, text=True).stdout or '/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc'
    return ImageFont.truetype(f, size)

def noise(w, h, scale, seed, octaves=3):
    """smooth tileable noise around 0"""
    r = np.random.default_rng(seed)
    out = np.zeros((h, w))
    amp = 1.0
    for o in range(octaves):
        s = max(1, int(scale/2**o))
        g = r.standard_normal((max(1, h//s), max(1, w//s)))
        g = np.tile(g, (3, 3))
        im = Image.fromarray(g.astype(np.float32), mode='F').resize((w*3, h*3), Image.BICUBIC)
        out += amp*np.asarray(im)[h:2*h, w:2*w]
        amp *= 0.55
    return out

def rgb(w, h, c, seed=0, grain=6.0, cloud=8.0, scale=64):
    r = np.random.default_rng(seed+99)
    a = np.ones((h, w, 3))*np.array(c, float)
    a += (noise(w, h, scale, seed)*cloud)[..., None]+(r.standard_normal((h, w))*grain)[..., None]
    return np.clip(a, 0, 255).astype(np.uint8)

class Book:
    def __init__(s, folder):
        s.folder = folder
        os.makedirs(folder, exist_ok=True)
        s.mat = {}

    def save(s, name, img, rough=0.85, metal=0.0, mr=None, alpha=None, double=False):
        if isinstance(img, np.ndarray):
            img = Image.fromarray(img)
        img.save(os.path.join(s.folder, name+'.png'), optimize=True)
        m = dict(color=name+'.png', rough=rough, metal=metal)
        if mr is not None:
            Image.fromarray(mr).save(os.path.join(s.folder, name+'_mr.png'), optimize=True)
            m['mr'] = name+'_mr.png'
        if alpha:
            m['alpha'] = alpha
        if double:
            m['double'] = True
        s.mat[name] = m

    def plain(s, name, c, rough=0.7, metal=0.0, grain=2.0, cloud=2.0, **k):
        s.save(name, rgb(64, 64, c, len(name), grain, cloud, 16), rough, metal, **k)

# ---------------------------------------------------------------- facades
def curtain(book, name, glass, frame, bays, floors, seed, w=512, h=512, spandrel=None, mullion=3):
    """curtain wall: every pane a slightly different tint, darker spandrel band at each floor"""
    r = random.Random(seed)
    im = Image.new('RGB', (w, h), frame)
    d = ImageDraw.Draw(im)
    mr = Image.new('RGB', (w, h), (255, 110, 40))          # roughness in G, metal in B
    md = ImageDraw.Draw(mr)
    bw, fh = w/bays, h/floors
    sp = spandrel or tuple(int(c*0.62) for c in glass)
    for i in range(floors):
        for j in range(bays):
            x0, y0 = j*bw, i*fh
            t = r.uniform(-9, 11)
            lit = r.random()
            base = tuple(int(max(0, min(255, c+t))) for c in glass)
            cut = y0+fh*0.74
            for k in range(8):
                ya, yb = y0+(cut-y0)*k/8, y0+(cut-y0)*(k+1)/8
                g = 16-k*4
                d.rectangle([x0+mullion/2, ya, x0+bw-mullion/2, yb], fill=tuple(max(0, min(255, c+g)) for c in base))
            if lit < 0.2:
                d.rectangle([x0+mullion/2, y0+2, x0+bw-mullion/2, y0+(cut-y0)*r.uniform(.15, .5)], fill=tuple(int(c*.55+110*.45) for c in base))
            d.rectangle([x0+mullion/2, cut, x0+bw-mullion/2, y0+fh-2], fill=sp)
            md.rectangle([x0+mullion/2, y0+2, x0+bw-mullion/2, cut], fill=(255, 22, 190))
            md.rectangle([x0+mullion/2, cut, x0+bw-mullion/2, y0+fh-2], fill=(255, 60, 140))
        d.rectangle([0, i*fh+fh*0.74-1, w, i*fh+fh*0.74+1], fill=frame)
    book.save(name, im, mr=np.asarray(mr).copy())

def _window(d, md, x0, y0, x1, y1, r, frame=(232, 232, 228), panes=2, glass=(62, 82, 100)):
    d.rectangle([x0-3, y0-3, x1+3, y1+3], fill=frame)
    t = r.uniform(-12, 14)
    g = tuple(int(max(0, min(255, c+t))) for c in glass)
    d.rectangle([x0, y0, x1, y1], fill=g)
    d.polygon([(x0, y0), (x0+(x1-x0)*.55, y0), (x0, y0+(y1-y0)*.8)], fill=tuple(min(255, c+18) for c in g))
    if r.random() < .35:
        d.rectangle([x0, y0, x1, y0+(y1-y0)*r.uniform(.2, .6)], fill=(196, 192, 180))
    for k in range(1, panes):
        xm = x0+(x1-x0)*k/panes
        d.line([xm, y0, xm, y1], fill=frame, width=3)
    md.rectangle([x0, y0, x1, y1], fill=(255, 30, 160))

def punched(book, name, wall, bays, floors, win, seed, w=512, h=512, stone=0, brick=False, sill=True, frame=(232, 232, 228), panes=2):
    """masonry wall with windows. win = (width share, height share, bottom share)"""
    r = random.Random(seed)
    a = rgb(w, h, wall, seed, 5, 5, 48)
    im = Image.fromarray(a)
    d = ImageDraw.Draw(im)
    if brick:
        bh, bw_ = 8, 20
        for row, y in enumerate(range(0, h, bh)):
            off = (row % 2)*bw_//2
            for x in range(-off, w, bw_):
                t = r.uniform(-16, 14)
                d.rectangle([x+1, y+1, x+bw_-1, y+bh-1], fill=tuple(int(max(0, min(255, c+t))) for c in wall))
    if stone:
        for y in range(0, h, stone):
            d.line([0, y, w, y], fill=tuple(int(c*.8) for c in wall), width=2)
        for row, y in enumerate(range(0, h, stone)):
            for x in range((row % 2)*stone, w, stone*2):
                d.line([x, y, x, y+stone], fill=tuple(int(c*.84) for c in wall), width=2)
    mr = Image.new('RGB', (w, h), (255, 215, 0))
    md = ImageDraw.Draw(mr)
    bw, fh = w/bays, h/floors
    ww, wh, wb = win
    for i in range(floors):
        for j in range(bays):
            cx = (j+.5)*bw
            yb = (i+1)*fh-fh*wb
            _window(d, md, cx-bw*ww/2, yb-fh*wh, cx+bw*ww/2, yb, r, frame, panes)
            if sill:
                d.rectangle([cx-bw*ww/2-5, yb+3, cx+bw*ww/2+5, yb+9], fill=tuple(min(255, int(c*1.18)) for c in wall))
    book.save(name, im, mr=np.asarray(mr).copy())

def apartment(book, name, wall, accent, seed, w=512, h=512):
    """Korean apartment front: a glazed balcony the whole width of each flat, floor slab edge, a coloured pier between flats"""
    r = random.Random(seed)
    im = Image.fromarray(rgb(w, h, wall, seed, 3, 4, 64))
    d = ImageDraw.Draw(im)
    mr = Image.new('RGB', (w, h), (255, 210, 0))
    md = ImageDraw.Draw(mr)
    floors, bays = 4, 2
    bw, fh = w/bays, h/floors
    for i in range(floors):
        y = i*fh
        for j in range(bays):
            x = j*bw
            _window(d, md, x+26, y+fh*.16, x+bw*.68, y+fh*.80, r, (238, 238, 236), 4, (70, 92, 108))
            _window(d, md, x+bw*.74, y+fh*.24, x+bw-22, y+fh*.74, r, (238, 238, 236), 2, (70, 92, 108))
            d.rectangle([x+20, y+fh*.62, x+bw*.69, y+fh*.64], fill=(214, 214, 210))
            if r.random() < .4:
                d.rectangle([x+bw*.75, y+fh*.78, x+bw*.9, y+fh*.94], fill=(205, 206, 202))
        d.rectangle([0, y+fh-6, w, y+fh], fill=tuple(int(c*.86) for c in wall))
    for j in range(bays+1):
        x = j*bw
        d.rectangle([x-10, 0, x+10, h], fill=accent)
    book.save(name, im, mr=np.asarray(mr).copy())

SHOPS = [('카페 모모', (92, 64, 45), (248, 236, 214)), ('24시 편의점', (24, 122, 92), (255, 255, 255)), ('튼튼약국', (36, 140, 74), (255, 255, 255)), ('바삭치킨', (196, 48, 40), (255, 232, 90)),
         ('김밥 분식', (238, 120, 30), (255, 255, 255)), ('헤어살롱 결', (40, 40, 46), (235, 220, 190)), ('행복부동산', (30, 70, 150), (255, 255, 255)), ('빵 굽는 집', (150, 92, 40), (255, 244, 220)),
         ('잠실국밥', (120, 30, 26), (255, 255, 255)), ('밝은안경', (24, 98, 170), (255, 255, 255)), ('송파서점', (44, 86, 66), (250, 240, 200)), ('휴대폰 할인점', (230, 40, 120), (255, 255, 255))]
SIGNS = [('수학 영어 학원', (255, 214, 40), (30, 30, 30)), ('연세내과의원', (255, 255, 255), (20, 80, 160)), ('필라테스', (60, 44, 80), (245, 230, 255)), ('코인노래방', (36, 30, 88), (255, 90, 190)),
         ('PC방', (18, 18, 24), (60, 220, 255)), ('치과', (245, 250, 255), (30, 130, 150)), ('법무사 사무소', (30, 50, 100), (255, 255, 255)), ('삼겹살 갈비', (170, 30, 26), (255, 235, 120)),
         ('태권도', (255, 255, 255), (190, 30, 30)), ('한의원', (52, 90, 60), (245, 235, 200)), ('네일 아트', (250, 190, 200), (90, 30, 50)), ('당구장', (20, 90, 60), (255, 255, 255))]

def _text(d, box_, text, fill, size):
    x0, y0, x1, y1 = box_
    while size > 10:
        f = _font(size)
        l, t, rr, b = d.textbbox((0, 0), text, font=f, stroke_width=1)
        if rr-l <= (x1-x0)-10 and b-t <= (y1-y0)-4:
            break
        size -= 2
    d.text(((x0+x1)/2, (y0+y1)/2), text, font=f, fill=fill, anchor='mm', stroke_width=1, stroke_fill=fill)

def storefronts(book, name, seed, order, w=1024, h=192):
    """a run of six shop fronts 24 m long and 4.5 m high, each with its sign"""
    r = random.Random(seed)
    im = Image.fromarray(rgb(w, h, (150, 146, 140), seed, 4, 4, 32))
    d = ImageDraw.Draw(im)
    mr = Image.new('RGB', (w, h), (255, 200, 0))
    md = ImageDraw.Draw(mr)
    sw = w/6
    for i in range(6):
        t, bg, fg = SHOPS[order[i % len(order)]]
        x = i*sw
        d.rectangle([x+3, 6, x+sw-3, 52], fill=bg)
        _text(d, (x+3, 6, x+sw-3, 52), t, fg, 30)
        if r.random() < .6:
            for k in range(int(sw-6)//14):
                d.polygon([(x+3+k*14, 54), (x+3+k*14+14, 54), (x+3+k*14+14, 70), (x+3+k*14, 70)], fill=bg if k % 2 else (236, 232, 224))
        top = 72
        d.rectangle([x+8, top, x+sw-8, h-10], fill=(44, 52, 58))
        d.rectangle([x+12, top+4, x+sw-12, h-14], fill=(96+r.randrange(40), 104+r.randrange(30), 100+r.randrange(30)))
        for k in range(14):
            px, py = r.uniform(x+14, x+sw-34), r.uniform(h-70, h-36)
            d.rectangle([px, py, px+r.uniform(6, 22), h-16], fill=(r.randrange(60, 230), r.randrange(60, 200), r.randrange(60, 190)))
        dx = x+sw*(.32 if r.random() < .5 else .68)
        d.rectangle([dx-18, top+4, dx+18, h-12], outline=(30, 34, 38), width=5)
        d.line([dx+10, h-52, dx+10, h-40], fill=(220, 220, 220), width=3)
        for k in (.25, .5, .75):
            d.line([x+12+(sw-24)*k, top+4, x+12+(sw-24)*k, h-14], fill=(40, 46, 50), width=2)
        md.rectangle([x+12, top+4, x+sw-12, h-14], fill=(255, 40, 140))
    d.rectangle([0, h-10, w, h], fill=(96, 92, 88))
    book.save(name, im, mr=np.asarray(mr).copy())

def signfloors(book, name, wall, seed, w=512, h=512):
    """upper floors of a Korean shop building: windows and a signboard under each, 12 m by 3 floors"""
    r = random.Random(seed)
    im = Image.fromarray(rgb(w, h, wall, seed, 4, 4, 48))
    d = ImageDraw.Draw(im)
    mr = Image.new('RGB', (w, h), (255, 200, 0))
    md = ImageDraw.Draw(mr)
    fh = h/3
    order = r.sample(range(len(SIGNS)), len(SIGNS))
    n = 0
    for i in range(3):
        y = i*fh
        for j in range(4):
            _window(d, md, j*w/4+10, y+10, (j+1)*w/4-10, y+fh*.56, r)
        x = 6
        while x < w-40:
            sw = r.choice((168, 168, 250, 120))
            sw = min(sw, w-6-x)
            if r.random() < .82 and sw > 80:
                t, bg, fg = SIGNS[order[n % len(order)]]
                n += 1
                d.rectangle([x, y+fh*.64, x+sw-8, y+fh-10], fill=bg, outline=(60, 60, 60))
                _text(d, (x, y+fh*.64, x+sw-8, y+fh-10), t, fg, 36)
            x += sw
    book.save(name, im, mr=np.asarray(mr).copy())

def digits(book):
    """white plates with one character each, for apartment block numbers and subway exits"""
    for ch in '0123456789':
        im = Image.new('RGB', (64, 96), (244, 243, 238))
        d = ImageDraw.Draw(im)
        d.text((32, 48), ch, font=_font(84), fill=(44, 62, 96), anchor='mm', stroke_width=2, stroke_fill=(44, 62, 96))
        book.save('num'+ch, im, rough=.7)
    im = Image.new('RGB', (64, 96), (244, 243, 238))
    ImageDraw.Draw(im).text((32, 48), '동', font=_font(58), fill=(44, 62, 96), anchor='mm', stroke_width=1, stroke_fill=(44, 62, 96))
    book.save('numdong', im, rough=.7)

def board(book, name, w, h, bg, rows, rough=.5):
    """a sign board: rows of (text, colour, size, y share)"""
    im = Image.new('RGB', (w, h), bg)
    d = ImageDraw.Draw(im)
    d.rectangle([4, 4, w-5, h-5], outline=(255, 255, 255), width=4)
    for t, c, s, y in rows:
        _text(d, (6, int(h*y)-s, w-6, int(h*y)+s), t, c, s)
    book.save(name, im, rough=rough)

# ---------------------------------------------------------------- the whole set
def make(folder):
    b = Book(folder)
    # ground
    a = rgb(512, 512, (74, 76, 80), 1, 11, 4, 96)
    b.save('asphalt', a, rough=.92)
    im = Image.fromarray(rgb(512, 512, (168, 160, 150), 2, 6, 4, 64)); d = ImageDraw.Draw(im); rr = random.Random(2)
    for row in range(16):
        for col in range(-1, 8):
            x, y = col*64+(row % 2)*32, row*32
            t = rr.choice((-14, -6, 0, 0, 6, 10))
            d.rectangle([x+1, y+1, x+63, y+31], fill=(168+t, 160+t, 150+t) if rr.random() > .12 else (150+t, 118+t, 104+t))
    b.save('paver', im, rough=.9)
    im = Image.fromarray(rgb(512, 512, (178, 176, 170), 3, 7, 5, 96)); d = ImageDraw.Draw(im)
    for k in range(0, 512, 128):
        d.line([k, 0, k, 512], fill=(136, 134, 130), width=3); d.line([0, k, 512, k], fill=(136, 134, 130), width=3)
    b.save('plaza', im, rough=.85)
    g = rgb(512, 512, (86, 112, 54), 4, 16, 12, 80)
    b.save('grass', g, rough=.95)
    b.save('path', rgb(256, 256, (170, 152, 126), 5, 11, 6, 48), rough=.95)
    b.save('bikepath', rgb(256, 256, (142, 82, 70), 6, 8, 5, 48), rough=.9)
    b.save('curb', rgb(128, 128, (188, 188, 184), 7, 6, 4, 24), rough=.85)
    im = Image.fromarray(rgb(512, 512, (128, 122, 112), 8, 8, 6, 48)); d = ImageDraw.Draw(im); rr = random.Random(8)
    for row in range(8):
        x = -rr.randrange(60)
        while x < 512:
            wdt = rr.randrange(60, 130); t = rr.uniform(-18, 14)
            d.rectangle([x+2, row*64+2, x+wdt-2, row*64+62], fill=(int(128+t), int(122+t), int(112+t))); x += wdt
    b.save('stone', im, rough=.9)
    xx, yy = np.meshgrid(np.linspace(0, 2*np.pi, 256, False), np.linspace(0, 2*np.pi, 256, False))
    wave = np.sin(xx*3+np.sin(yy*2)*2)+np.sin(yy*5+xx*2)*.6
    wa = np.ones((256, 256, 3))*(46, 82, 92)+(wave*5)[..., None]
    b.save('water', wa.astype(np.uint8), rough=.08, metal=.25)
    b.save('mark_white', rgb(64, 64, (226, 226, 220), 9, 10, 8, 16), rough=.7)
    b.save('mark_yellow', rgb(64, 64, (232, 178, 40), 10, 10, 8, 16), rough=.7)
    b.save('mark_blue', rgb(64, 64, (40, 110, 200), 12, 10, 8, 16), rough=.7)
    b.save('wood', rgb(128, 128, (132, 98, 66), 11, 7, 10, 32), rough=.85)
    # walls
    curtain(b, 'glass_blue', (84, 116, 148), (196, 200, 204), 4, 4, 1)
    curtain(b, 'glass_teal', (78, 122, 124), (180, 188, 188), 4, 4, 2)
    curtain(b, 'glass_grey', (100, 110, 122), (82, 86, 92), 4, 4, 3)
    curtain(b, 'glass_bronze', (118, 98, 82), (60, 52, 46), 4, 4, 4)
    curtain(b, 'lobby', (70, 98, 112), (190, 192, 194), 3, 1, 5, 512, 512, (52, 64, 70), 7)
    punched(b, 'office_beige', (190, 170, 146), 4, 4, (.66, .56, .22), 11, stone=43)
    punched(b, 'office_white', (214, 212, 206), 2, 4, (.96, .46, .28), 12, sill=False, frame=(120, 124, 130), panes=6)
    punched(b, 'office_red', (150, 96, 80), 4, 4, (.6, .58, .2), 13, stone=32)
    punched(b, 'villa_brick', (150, 84, 62), 3, 3, (.5, .42, .28), 14, brick=True)
    punched(b, 'villa_stone', (188, 182, 172), 3, 3, (.5, .42, .28), 15, stone=40)
    punched(b, 'villa_brown', (116, 84, 68), 3, 3, (.5, .42, .28), 16, brick=True)
    apartment(b, 'apt_white', (226, 224, 216), (196, 184, 164), 21)
    apartment(b, 'apt_cream', (224, 208, 178), (178, 110, 84), 22)
    punched(b, 'apt_end', (226, 222, 212), 4, 4, (.14, .24, .38), 23, sill=False)
    punched(b, 'resi_tower', (196, 180, 156), 3, 4, (.78, .68, .14), 24, sill=False, frame=(70, 72, 76), panes=3)
    # mall and department store
    im = Image.fromarray(rgb(512, 512, (212, 196, 170), 31, 4, 5, 64)); d = ImageDraw.Draw(im); mr = Image.new('RGB', (512, 512), (255, 180, 10)); md = ImageDraw.Draw(mr)
    for j in range(4):
        x = j*128
        d.rectangle([x+54, 0, x+124, 512], fill=(86, 112, 130)); md.rectangle([x+54, 0, x+124, 512], fill=(255, 30, 170))
        for y in range(0, 512, 64):
            d.line([x+54, y, x+124, y], fill=(188, 192, 196), width=3)
        d.line([x+89, 0, x+89, 512], fill=(188, 192, 196), width=2)
    for y in range(0, 512, 128):
        d.rectangle([0, y, 512, y+7], fill=(232, 220, 198))
    b.save('mall', im, mr=np.asarray(mr).copy())
    im = Image.fromarray(rgb(512, 512, (216, 206, 188), 32, 4, 6, 96)); d = ImageDraw.Draw(im)
    for y in range(0, 512, 32):
        d.line([0, y, 512, y], fill=(188, 178, 160), width=2)
    for row in range(16):
        for x in range((row % 2)*32, 512, 64):
            d.line([x, row*32, x, row*32+32], fill=(194, 184, 166), width=2)
    for y in (96, 352):
        d.rectangle([0, y, 512, y+30], fill=(92, 104, 112))
        for x in range(0, 512, 32):
            d.line([x, y, x, y+30], fill=(180, 180, 176), width=3)
    b.save('dept', im, rough=.75)
    storefronts(b, 'shops_a', 41, [0, 1, 2, 3, 4, 5])
    storefronts(b, 'shops_b', 42, [6, 7, 8, 9, 10, 11])
    storefronts(b, 'shops_c', 43, [3, 8, 0, 11, 2, 7])
    signfloors(b, 'signs_a', (196, 188, 176), 51)
    signfloors(b, 'signs_b', (156, 100, 82), 52)
    signfloors(b, 'signs_c', (214, 214, 210), 53)
    # roofs
    b.save('roof_green', rgb(256, 256, (88, 136, 102), 61, 6, 9, 64), rough=.75)
    b.save('roof_grey', rgb(256, 256, (140, 140, 136), 62, 9, 8, 48), rough=.9)
    b.plain('unit', (180, 184, 186), .55, .3)
    b.plain('metal_white', (226, 228, 230), .42, .3)
    b.plain('metal_grey', (128, 134, 140), .45, .55)
    b.plain('metal_dark', (48, 52, 58), .5, .4)
    b.plain('black', (20, 22, 24), .6)
    b.save('glass_clear', rgb(64, 64, (150, 186, 200), 63, 1, 2, 16), rough=.05, metal=.6)
    # landmarks
    punched(b, 'castle_wall', (226, 214, 196), 2, 2, (.22, .44, .26), 71, stone=36, frame=(140, 110, 80))
    for name, c in (('roof_blue', (62, 104, 168)), ('roof_red', (178, 72, 66)), ('roof_teal', (60, 140, 132)), ('roof_gold', (206, 164, 66))):
        im = Image.fromarray(rgb(256, 256, c, 72+len(name), 5, 8, 48)); d = ImageDraw.Draw(im)
        for y in range(0, 256, 16):
            d.line([0, y, 256, y], fill=tuple(int(v*.72) for v in c), width=2)
        b.save(name, im, rough=.55, metal=.15)
    for name, c in (('paint_red', (196, 44, 44)), ('paint_yellow', (240, 188, 40)), ('paint_pink', (232, 150, 170)), ('paint_mint', (150, 206, 188)), ('paint_blue', (52, 110, 190)), ('paint_green', (52, 140, 88)), ('paint_cream', (238, 224, 190))):
        b.plain(name, c, .55)
    # greenery
    b.save('bark', rgb(64, 128, (92, 72, 56), 81, 12, 14, 16), rough=.95)
    for name, c, seed in (('leaf_green', (74, 112, 48), 82), ('leaf_dark', (44, 82, 46), 83), ('leaf_ginkgo', (142, 150, 52), 84), ('leaf_cherry', (238, 184, 200), 85), ('leaf_pine', (36, 70, 48), 86), ('bush', (70, 104, 46), 87)):
        b.save(name, rgb(128, 128, c, seed, 24, 14, 10), rough=.95)
    # street signs and lamps
    b.plain('lamp_glass', (246, 240, 214), .3)
    b.plain('sig_red', (96, 24, 22), .35)
    b.plain('sig_yellow', (100, 78, 20), .35)
    b.plain('sig_arrow', (22, 70, 40), .35)
    b.plain('sig_green', (20, 74, 52), .35)
    board(b, 'sign_road_olympic', 512, 256, (26, 84, 60), [('올림픽로', (255, 255, 255), 66, .28), ('Olympic-ro', (255, 255, 255), 34, .54), ('←  종합운동장    석촌호수  →', (255, 255, 255), 34, .80)])
    board(b, 'sign_road_songpa', 512, 256, (26, 84, 60), [('송파대로', (255, 255, 255), 66, .28), ('Songpa-daero', (255, 255, 255), 34, .54), ('↑  잠실역    가락시장  ↓', (255, 255, 255), 34, .80)])
    board(b, 'sign_subway', 512, 128, (22, 126, 72), [('②⑧  잠실역  Jamsil', (255, 255, 255), 58, .50)])
    board(b, 'sign_bus', 256, 128, (30, 82, 156), [('버스정류장', (255, 255, 255), 42, .36), ('Bus Stop', (255, 255, 255), 28, .74)])
    board(b, 'sign_mall', 1024, 160, (150, 20, 34), [('WORLD  MALL', (255, 255, 255), 104, .50)])
    board(b, 'sign_dept', 1024, 160, (46, 40, 36), [('DEPARTMENT  STORE', (236, 214, 166), 92, .50)])
    board(b, 'sign_world', 1024, 192, (40, 60, 140), [('어 드 벤 처', (255, 225, 80), 110, .50)])
    board(b, 'sign_office', 512, 128, (236, 234, 228), [('송파구청', (40, 40, 40), 74, .50)])
    digits(b)
    return b
