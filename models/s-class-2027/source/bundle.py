"""Photogrammetry: points picked by eye in up to five photographs -> cameras + true 3-D positions (|y| = half-car coordinate)."""
import numpy as np, json, os, cams
from scipy.optimize import least_squares
A = lambda X, Y: (310+X/2, 330+Y/2); B = lambda X, Y: (260+X/2.1, 430+Y/2.1)      # grids of the front / rear three-quarter views
SG = dict(side=-1, front=-1, rear=1, q46=-1, q47=1)
P = dict(
 hub_f=dict(side=(344.5,682), q46=A(1213,765), q47=B(1868,495)), hub_r=dict(side=(1121.4,677.6), q46=A(1884,613), q47=B(1278,738)),
 hl_tip=dict(side=(271,581.5), q46=A(1127,495)), hl_inbot=dict(front=(992.8,628.3), q46=A(793,637)), hl_intop=dict(front=(975.6,565.6), q46=A(765,543)), hood_lamp=dict(front=(1075.6,528), q46=A(1033,480)),
 badge=dict(front=(748.5,543), q46=A(422,481)), star=dict(front=(748.5,499), q46=A(466,411), side=(238.5,537)),
 plate_f_t=dict(front=(859,713.5), q46=A(537,767)), plate_f_b=dict(front=(859,762), q46=A(535,848)), plate_f_l=dict(front_=(638,714), q46_=A(244,745)),
 intake=dict(front=(950,738), q46=A(688,820)), door_f_bot=dict(side=(526.4,701), q46=A(1420,757)), b_bot=dict(side=(798,697), q46=A(1655,672), q47=B(1590,642)), win_f=dict(side=(528.5,533.5), q46=A(1390,328)),
 b_belt=dict(side=(802.2,517), q46=A(1628,272), q47=B(1556,263)), win_r=dict(side=(1115,514), q47=B(1240,316), q46=A(1835,258)), b_top=dict(side=(817.6,421), q46=A(1532,64), q47=B(1432,70)), door_r_bot=dict(side=(1008.6,685), q47=B(1407,705)),
 hnd_f1=dict(side=(716.5,558), q46=A(1602,368)), hnd_f2=dict(side=(774,548), q46=A(1645,352)), hnd_r1=dict(side=(1001,550), q47=B(1417,380)), hnd_r2=dict(side=(1058,543), q47=B(1352,376)),
 fuel_1=dict(side=(1135.2,533), q47=B(1230,410)), fuel_2=dict(side=(1197.5,543), q47=B(1122,375)), tl_tip=dict(side=(1281.4,547), q47=B(1037,447)), tl_seam_b=dict(rear=(1069,587.5), q47=B(722,503)), tl_seam_t=dict(rear=(1088,527), q47=B(783,425)),
 tl_in=dict(rear=(921,546), q47=B(543,433)), rstar=dict(rear=(772,502), q47=B(391,368)), plate_r_t=dict(rear=(903.5,562), q47=B(552,458)), plate_r_b=dict(rear=(903.5,620), q47=B(539,533)), plate_r_tl=dict(rear_=(641,562), q47_=B(277,437)), plate_r_bl=dict(rear_=(641,620), q47_=B(268,508)),
 chrome_end=dict(side=(1293,537.4), q47=B(997,424)), refl_out=dict(rear=(1169,705), q47=B(837,683)), refl_in=dict(rear=(1043,707), q47=B(652,667)), lip_cut=dict(rear=(1097.8,480), q47=B(838,360)), boot_glass=dict(rear=(1076.7,421.7), q47=B(1015,280)),
 seam_arch=dict(side=(1184,599), q47=B(1237,553)), sens_r=dict(side=(1277,625), q47=B(1091,668)), sens_f=dict(side=(233,656), q46=A(1096,717)), vent=dict(side=(446.7,566), q46=A(1337,424)), roofglass=dict(side=(1017,414.5), q47=B(1195,68)))
for k in ('fuel_1', 'fuel_2'): P.pop(k)                        # charging and fuel flaps differ left/right
P['hub_r'].pop('q46')
a = lambda X, Y: (640+X/3.71, 540+Y/3.71); a2 = lambda X, Y: (320+(X-977)/3.71, 540+Y/3.71); b = lambda X, Y: (500+(X-977)/3.71, 560+(Y-977)/3.71)      # finer zooms
for k, v in dict(hl_tip=a(868,140), hood_lamp=a(697,108), hl_intop=a(195,225), hl_inbot=a(243,405), intake=a(45,745), sens_f=a(808,550), badge=a2(1725,115), plate_f_t=a2(1937,648), plate_f_b=a2(1932,790)).items(): P[k]['q46'] = v
P['plate_f_l']['q46_'] = a2(1390,607)
for k, v in dict(tl_in=b(1055,1265), tl_tip=b(1915,1280), tl_seam_b=b(1370,1388), tl_seam_t=b(1452,1250), chrome_end=b(1862,1245), lip_cut=b(1575,1130), refl_out=b(1565,1698), refl_in=b(1240,1668)).items(): P[k]['q47'] = v
P.update(sA=dict(front=(1030,590), q46=a(425,297)), sA_u=dict(front=(1028,566), q46=a(425,235)), sA_l=dict(front=(1013,603), q46=a(352,335)), sA_r=dict(front=(1047,597.5), q46=a(490,322)),
 sB=dict(front=(1079.5,574), q46=a(648,250)), sB_u=dict(front=(1078,545), q46=a(660,190)), sB_l=dict(front=(1061.5,586), q46=a(572,293)), sB_r=dict(front=(1097.5,580), q46=a(730,285)),
 slat1=dict(front=(989,716), q46=a(190,685)), slat2=dict(front=(998,744), q46=a(232,780)), gr_r=dict(front=(954.5,607), q46=a(77,330)), gr_l=dict(front_=(542,604), q46_=a2(1213,275)), intake_l=dict(front_=(547,738), q46_=a2(1232,655)), bar_t=dict(front=(748.5,567), q46=a2(1690,190)), bar_b=dict(front=(748.5,712), q46=a2(1660,622)),
 t1u=dict(rear=(1041.5,540), q47=b(1350,1272)), t1l=dict(rear=(1024,566), q47=b(1283,1330)), t1r=dict(rear=(1064,565), q47=b(1400,1335)), t2u=dict(rear=(1100,538), q47=b(1500,1272)), t2l=dict(rear=(1083,564), q47=b(1430,1335)), t2r=dict(rear=(1121,561), q47=b(1567,1335)),
 t3u=dict(rear=(1151,534), q47=b(1705,1272)), t3l=dict(rear=(1137,559), q47=b(1602,1335)), t3r=dict(rear=(1167,555), q47=b(1780,1325)))
P.update(roof=dict(front=(748.5,278.6), rear=(772,252.9), side=(872.2,399.5)), fen_f=dict(front=(1114.5,680)), fen_fl=dict(front_=(382.5,680)), fen_r=dict(rear=(1200.5,668)), fen_rl=dict(rear_=(343.5,668)))
KNOWN = dict(roof=(2.10, 0, 1.503), fen_f=(-.02, .952, .62), fen_fl=(-.02, .952, .62), fen_r=(3.25, .9605, .66), fen_rl=(3.25, .9605, .66))      # official height and width
P['hl_inbot']['side'] = (188.8, 617.5); P['hl_intop']['side'] = (191.5, 584.5)
P.update(int_o=dict(front=(1116.5, 744), side=(213.5, 702), q46=a(740, 785)), loop_o=dict(front=(1108, 744), side=(204, 699), q46=a(688, 812)), int_t=dict(front=(1080, 663), side=(187, 644), q46=a(480, 540)), int_b=dict(front=(1060, 787), side=(198, 719), q46=a(480, 940)))
SYM = [('gr_r', 'gr_l'), ('intake', 'intake_l'), ('plate_f_t', 'plate_f_l'), ('plate_r_t', 'plate_r_tl'), ('plate_r_b', 'plate_r_bl')]
Y0 = ('badge', 'star', 'rstar', 'bar_t', 'bar_b')
def look(p, t): f = np.array(t, float)-p; f /= np.linalg.norm(f); r = np.cross(f, [0, 0, 1]); r /= np.linalg.norm(r); return np.stack([r, -np.cross(r, f), f])
cams.BASE['q46'] = look(np.array([-6., -5, 1.6]), np.array([1.2, 0, .7])); cams.BASE['q47'] = look(np.array([9., 5, 1.8]), np.array([2.4, 0, .7]))
VS = ('side', 'front', 'rear', 'q46', 'q47')
def run(verbose=True):
    Q = {k: v for k, v in cams.load().items() if k in VS}; Q.setdefault('q46', np.array([-6., -5, 1.6, 0, 0, 0, 2.])); Q.setdefault('q47', np.array([9., 5, 1.8, 0, 0, 0, 2.])); N = list(P); X0 = []
    import fit_shape as FS
    for n in N:
        v, px = next(iter(P[n].items())); v = v.rstrip('_'); h = None
        if v in ('side', 'front', 'rear'): h = FS.hit(v, [px])[0]
        X0.append(np.abs(h)*[np.sign(h[0]), 1, 1] if h is not None and np.isfinite(h).all() else [-.45 if 'int_' in n or 'loop' in n else 0, .85, .4])
    X0 = np.array(X0)
    for k, p in KNOWN.items(): X0[N.index(k)] = p
    X0[N.index('hub_f')] = [0, .915, .362]; X0[N.index('hub_r')] = [3.216, .929, .362]; X0[N.index('star')] = [-.69, 0, .90]; q0 = np.concatenate([np.r_[Q[v], 0][:8] for v in VS]); nq = len(q0)
    obs = [(i, VS.index(v.rstrip('_')), SG[v.rstrip('_')]*(-1 if v.endswith('_') else 1), px) for i, n in enumerate(N) for v, px in P[n].items()]
    def res(u, full=False):
        q = u[:nq].reshape(-1, 8); X = u[nq:].reshape(-1, 3); r = []
        for k, v in enumerate(VS):
            ii = [o for o in obs if o[1] == k]; r.append((cams.project(v, q[k], np.array([X[i]*[1, s, 1] for i, _, s, _ in ii]))-np.array([p for *_, p in ii])))
        if full: return np.concatenate(r)
        c = []; I = N.index
        c += list((X[I('hub_f')]-[0, .915, .362])*[400, 6, 400])+list((X[I('hub_r')]-[3.216, .929, .362])*[400, 6, 400])+[(X[I('hub_r')][1]-X[I('hub_f')][1]-.014)*300]
        c += [X[I(n)][1]*400 for n in Y0]+[(X[I('seam_arch')][1]-.957)*400]+[(X[I(k)][1]-.260)*500 for k in ('plate_f_t', 'plate_f_b', 'plate_f_l', 'plate_r_t', 'plate_r_b', 'plate_r_tl', 'plate_r_bl')]      # EU number plate, 520 mm
        c += list((X-X0).ravel()*1.)+list((q[:, 5])*60)+list(q[:, 7]*60)
        for k, p in KNOWN.items(): c += list((X[I(k)]-p)*([12, 400, 400] if k == 'roof' else ([4, 60, 4] if k.startswith('fen_f') else [15, 250, 15])))
        for m, n in SYM: c += list((X[I(m)]-X[I(n)])*250)
        return np.r_[np.concatenate(r).ravel(), c]
    u = np.r_[q0, X0.ravel()]; xs = np.r_[np.tile([.5, .5, .2, .05, .05, .02, .3, .03], 5), np.full(X0.size, .05)]
    for f in (30, 8, 2): u = least_squares(res, u, x_scale=xs, loss='soft_l1', f_scale=f, max_nfev=200).x
    r = np.hypot(*res(u, True).T); X = u[nq:].reshape(-1, 3); q = u[:nq].reshape(-1, 8); lab = [(VS[o[1]], N[o[0]]) for k in range(5) for o in obs if o[1] == k]
    if verbose:
        print('median px', np.median(r).round(2)); print('worst', [(l, round(float(a), 1)) for a, l in sorted(zip(r, lab), key=lambda t: -t[0])[:14]])
        for v, a in zip(VS, q): print(v, a.round(3))
    return dict(zip(N, X)), dict(zip(VS, q))
if __name__ == '__main__':
    import shape
    X, q = run(); json.dump(dict(X={k: v.tolist() for k, v in X.items()}, q={k: v.tolist() for k, v in q.items()}, base={k: cams.BASE[k].tolist() for k in ('q46', 'q47')}), open('survey.json', 'w')); print({k: X[k].round(3).tolist() for k in ('star', 'badge', 'plate_f_t', 'plate_r_t', 'rstar', 'gr_r', 'bar_t', 'bar_b')}); print('surface error of the current model at the surveyed points (mm, + = car is outside my surface)')
    for n, p in X.items():
        if n in Y0+('hub_f', 'hub_r') or 'plate' in n or n[:2] in ('sA', 'sB', 't1', 't2', 't3', 'sl', 'gr', 'fe', 'ro'): continue
        print(f'{n:11s}', p.round(3), round(1000*float(shape.field(p[0], p[1], p[2]))))
