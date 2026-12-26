"""Bring the hand-drawn curves onto the surveyed points and photographed silhouettes; stiff priors keep them smooth."""
import numpy as np, json, cams, shape, sys
import curves as CV
from scipy.optimize import least_squares
S = json.load(open('survey.json'))['X']; Q = cams.load()
OFF = {k: 0 for k in 'door_rt door_rb win_r win_f glass_t glass_b hatch_w door_fa door_fb sill_r ws_b ws_t lamp_t lamp_l hood_bar gr_t mark_t mark_b tail_t arch_rb fen'.split()}; OFF.update(pl_tr=.012, pl_br=.012)
SIL = dict(
 side=[(312,957),(350,943),(400,922),(450,904),(500,886),(560,867),(620,850),(700,837),(780,821),(850,811),(900,807),(960,803),(1020,803),(1060,805),(1100,815),(1150,838),(1200,865),(1250,894),(1300,925),(1400,961),(1450,965),(1500,972),(1550,984),(1600,1003),(1650,1031),(1690,1058),(1710,1082),(1709,1120),(1704,1165),(303,1080),(299,1150)],
 front=[(600,261),(640,263),(670,267),(688,272),(695.5,276),(700.5,282),(705.5,288),(709,294),(713,300),(716,306),(719.5,312),(723,318),(740,355),(750,370),(755,390),(757,430)],
 f34=[(320,653),(360,636),(420,610),(470,590),(530,566),(600,548),(700,540)],
 r34=[(545,722),(620,665),(680,634),(740,622)])
def main(n=40):
    K = list(shape.C0); X0 = {k: np.array(v, float) for k, (_, v) in shape.C0.items()}; cur = {k: shape.C[k][1] for k in K}; ln = [len(X0[k]) for k in K]; cut = np.cumsum(ln)[:-1]; pk = lambda D: np.concatenate([D[k] for k in K]); un = lambda u: dict(zip(K, np.split(u, cut)))
    a, b = np.array(S['win_r']), np.array(S['tail_t']); E = []                                  # the hatch edge runs straight in plan between the glass and the tail corner
    for px in ((560, 884), (500, 901.5), (450, 917), (400, 932.5)):
        o, d = cams.rays('side', Q['side'], np.array([px], float)); d = d[0]; k = (b[1]-a[1])/(b[0]-a[0]); t = (a[1]+k*(o[0]-a[0])-o[1])/(d[1]-k*d[0]); E.append((o+d*t).tolist())
    # edge of the windscreen, triangulated between the front and side photographs
    E += [[.379, .718, .907], [.439, .702, .959], [.505, .686, 1.011], [.582, .670, 1.064], [.666, .651, 1.117]]
    BB = np.concatenate([CV.bar3(e, np.array([0, .1, .2, .3, .4, .5, .6, .68, .74])) for e in 'TB'])
    P = np.array([S[k] for k in OFF]+E+[[S['roof'][0], 0, 1.405], S['cowl']]+BB.tolist()); off = np.r_[list(OFF.values()), 0, 0, 0, 0, .002, .002, .002, .002, .002, 0, 0, np.zeros(len(BB))]; G = []
    for v, px in SIL.items():
        o, d = cams.rays(v, Q[v], np.array(px, float)); d = d*[1, cams.SIDE[v], 1]; o = o*[1, cams.SIDE[v], 1]; c = np.array([1.35, 0, .7])@np.eye(3)-o; t0 = np.linalg.norm(c); t = np.linspace(max(t0-2.8, .5), t0+2.8, 260); G.append(o+d[:, None]*t[None, :, None])
    G = np.concatenate(G); LOCK = ('tail', 'tailk', 'lob', 'shc')                                  # door, shoulder and glass lean are set by hand: straight, never bent to chase a stray point
    w = {k: (.0008 if k in LOCK else .006 if k == 'hood' else .0015 if k == 'nose' else .10 if k == 'nosek' else .30 if k == 'nosec' else .03 if k == 'hoodc' else .03) for k in K}; w.update(cy=np.array([.02,.004,.0008,.0008,.0008,.0008,.003,.003]), sw=np.array([.02,.03,.03]), roofc=np.array([.03,.01,.001]), upa=np.array([.06,.03,.001,.001,.001]), lo=np.array([.012,.003,.003]), glg=np.array([.10,.06,.01,.02,.02,.02])); W = np.concatenate([np.broadcast_to(w[k], l) for k, l in zip(K, ln)]); x0 = pk(X0)
    wp = np.array([.003 if k in ('win_f', 'win_r', 'glass_t', 'glass_b', 'door_rt', 'ws_b', 'hatch_w') else .006 for k in OFF]+[.006]*(len(P)-len(OFF)-len(BB))+[.0025]*len(BB))
    def smooth(e): return np.concatenate([np.diff(a, 2)/np.max(w[k])*1.6 for k, a in un(e).items() if len(a) > 2])
    def res(u):
        shape.setp(un(u)); f = shape.field(*np.moveaxis(G, -1, 0)).min(1); return np.r_[(shape.field(*P.T)-off)/wp, f/.006, (u-x0)/W*.4, smooth(u-x0), np.diff(un(u)['nosek'])/.02, np.diff(un(u)['nosec'])/.05, np.diff(un(u)['hoodc'])/.006]
    s = least_squares(res, np.clip(pk(cur), x0-3*W, x0+3*W), loss='soft_l1', f_scale=1.5, max_nfev=n, x_scale=W); u = s.x; r = res(u)*6; m = len(P); r[:m] *= wp/.006
    print('points mm', {k: round(a) for k, a in zip([*OFF, 'edge1', 'edge2', 'edge3', 'edge4', 'scr1', 'scr2', 'scr3', 'scr4', 'scr5', 'crown', 'cowl', *['T%d' % i for i in range(9)], *['B%d' % i for i in range(9)]], r[:m])}); i = m
    for v, px in SIL.items(): print(v, 'silhouette mm', r[i:i+len(px)].round().astype(int).tolist()); i += len(px)
    json.dump({k: [round(float(a), 4) for a in v] for k, v in un(u).items()}, open('fit.json', 'w')); print({k: v.round(3).tolist() for k, v in un(u).items()})
    z = np.linspace(.2, 1, 200); print('length', shape.tail_x(0, z).max()-shape.nose_x(0, z).min())
main(int(sys.argv[1]) if len(sys.argv) > 1 else 25)
