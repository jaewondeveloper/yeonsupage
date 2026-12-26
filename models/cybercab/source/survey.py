"""Photogrammetry: points picked by eye in six photographs -> cameras and true 3-D positions, scaled by the published size and the 12 x 6 in number plate."""
import numpy as np, json, os, cams
from scipy.optimize import least_squares
L = lambda X, Y: (220+X/2.405, 400+Y/2.405); R = lambda X, Y: (380+X/1.9565, 380+Y/1.9565); T = lambda X, Y: (560+X/3, 320+Y/3)
# a trailing underscore marks the opposite flank
P = dict(
 hub_f=dict(side=(1479,1156.5), f34=(945,912), low=L(598,705), r34=R(138,942), top=T(188,555)), hub_r=dict(side=(555,1140.5), f34=(401,788), low=L(88,660), r34=R(1050,992), top=T(586,1135)),
 door_rt=dict(side=(817,916.5), f34=(527,642), r34=R(800,652), top=T(503,602)), door_rk=dict(f34=(516,677), top=T(447,660)), door_rb=dict(side=(897,1156.5), f34=(557,837), r34=R(691,990)),
 win_r=dict(side=(633,868), f34=(464,597), r34=R(1062,582), top=T(683,640)), win_f=dict(side=(1295,961), f34=(801,700), r34=R(318,697), top=T(268,350), low=L(492,300)),
 glass_t=dict(side=(838,830), r34=R(835,527), f34=(553,572)), glass_b=dict(side=(853,919), r34=R(768,652), f34=(549,646)), hatch_w=dict(side=(718,848), r34=R(965,550), top=T(640,545)),
 door_fa=dict(side=(1376,1056), f34=(841,800), r34=R(217,822)), door_fb=dict(side=(1330,1176), f34=(817,906), r34=R(272,980), low=L(497,730)), sill_r=dict(side=(704,1147), f34=(465,813), r34=R(888,990), low=L(158,680)),
 ws_b=dict(side=(1346,964), f34=(848,711), low=L(561,304), front=(477,338)), ws_b2=dict(low_=L(1443,303), front_=(721,338)), ws_t=dict(f34=(710,559), low=L(510,68), front=(513,268)), ws_t2=dict(front_=(684,268), low_=L(1125,80)),
 lamp_t=dict(side=(1615,1046), f34=(1055,815), low=L(748,450), front=(451,388)), lamp_t2=dict(front_=(747,386)), lamp_l=dict(side=(1637,1069), f34=(1082,843), low=L(768,498), front=(451,399)),
 hood_bar=dict(f34=(1198,832), low=L(1048,500), front=(494,401)), hood_bar2=dict(low_=L(1743,470), front_=(705,399)),
 pl_tr=dict(f34=(1292,838), low=L(1347,545), front=(569,420)), pl_br=dict(f34=(1290,888), low=L(1345,670), front=(569,451)), pl_tl=dict(f34_=(1342,823), low_=L(1568,543), front_=(630,420)), pl_bl=dict(f34_=(1340,875), low_=L(1568,675), front_=(630,451)),
 gr_t=dict(f34=(1200,930), low=L(990,705), front=(483,455)), gr_t2=dict(low_=L(1797,692), front_=(715,455)), mark_t=dict(side=(1613,1110), f34=(1039,884), low=L(707,592)), mark_b=dict(side=(1631,1180), f34=(1059,954), low=L(728,742)),
 tail_t=dict(side=(312,960), r34=R(1408,740), top=T(808,1062), f34=(321,653)), tail_b=dict(side=(316,1096), r34=R(1380,945), top=T(770,1272)), arch_rb=dict(side=(410,1104), r34=R(1225,948)),
 cam_pod=dict(side=(1385,1024), f34=(856,775), r34=R(207,772), top=T(210,402)),
 fen=dict(front=(442.3,430)), fen2=dict(front_=(756.5,430)), roof=dict(front=(600,261), side=(975,802.8)), cowl=dict(front=(600,337), side=(1392,961)), nose=dict(front=(600,411)),
 gnd_f=dict(side=(1481,1275)), gnd_r=dict(side=(553,1275)))
KNOWN = dict(pl_tr=(None, .1525, None), pl_br=(None, .1525, None), pl_tl=(None, .1525, None), pl_bl=(None, .1525, None))
SYM = [('ws_b', 'ws_b2'), ('ws_t', 'ws_t2'), ('lamp_t', 'lamp_t2'), ('hood_bar', 'hood_bar2'), ('gr_t', 'gr_t2'), ('pl_tr', 'pl_tl'), ('pl_br', 'pl_bl'), ('fen', 'fen2')]
VS = list(cams.SIZE); N = list(P)
G = dict(hub_f=(0,.80,.37), hub_r=(2.65,.80,.38), door_rt=(1.9,.80,1.0), door_rk=(1.9,.86,.9), door_rb=(1.65,.86,.33), win_r=(2.45,.70,1.13), win_f=(.52,.78,.9), glass_t=(1.85,.62,1.25), glass_b=(1.8,.79,1.0), hatch_w=(2.2,.62,1.2), door_fa=(.29,.86,.66), door_fb=(.43,.86,.3), sill_r=(2.2,.86,.34),
 ws_b=(.38,.68,.9), ws_t=(1.1,.52,1.33), lamp_t=(-.4,.80,.68), lamp_l=(-.45,.80,.62), hood_bar=(-.70,.50,.62), pl_tr=(-.8,.15,.52), pl_br=(-.8,.15,.37), gr_t=(-.75,.55,.30), mark_t=(-.38,.84,.5), mark_b=(-.44,.84,.3), tail_t=(3.35,.70,.87), tail_b=(3.35,.72,.48), arch_rb=(3.05,.84,.47), cam_pod=(.27,.88,.76), gnd_f=(0,.85,0), gnd_r=(2.65,.85,0), fen=(0,.8765,.5), roof=(1.6,0,1.407), cowl=(.2,0,.90), nose=(-.88,0,.6))
for a, b in SYM: G[b] = G[a]
at = lambda p, t, f: (lambda d: [*p, np.arctan2(d[1], d[0]), np.arcsin(d[2]/np.linalg.norm(d)), 0, f, 0])(np.array(t, float)-p)
Q0 = dict(side=at((1.4,7,1.2),(1.4,0,1.0+.3),.95), f34=at((-3.5,5.,1.7),(1.2,0,.9),1.0), low=at((-6.,2.2,.6),(.3,0,.9),1.3), r34=at((4.6,-6,1.2),(1.2,0,.9),1.2), top=at((7.,-4,5.5),(1.8,0,.7),1.6), front=at((-9,0,1.7),(0,0,1.2),2.2))
def run():
    obs = [(i, VS.index(v.rstrip('_')), cams.SIDE[v.rstrip('_')]*(-1 if v[-1] == '_' else 1), px) for i, n in enumerate(N) for v, px in P[n].items()]
    X0 = np.array([G[n] for n in N], float); q0 = np.concatenate([Q0[v] for v in VS]); nq = len(q0); I = N.index
    W = np.array([800/cams.SIZE[VS[o[1]]][0]*2 for k in range(6) for o in obs if o[1] == k])          # compare all pictures at the same scale
    def res(u, full=False):
        q = u[:nq].reshape(-1, 8); X = u[nq:].reshape(-1, 3); r = []
        for k, v in enumerate(VS):
            ii = [o for o in obs if o[1] == k]; r.append(cams.project(v, q[k], np.array([X[i]*[1, s, 1] for i, _, s, _ in ii]))-np.array([o[3] for o in ii]))
        r = np.concatenate(r)*W[:, None]
        if full: return r
        c = [X[I('hub_f')][0]*2000, X[I('gnd_f')][2]*1000, X[I('gnd_r')][2]*1000, X[I('gnd_f')][0]*100, (X[I('gnd_r')][0]-X[I('hub_r')][0])*100, (X[I('gnd_f')][1]-.80)*50, (X[I('gnd_r')][1]-.80)*50]
        c += [(X[I('hub_f')][1]-X[I('hub_r')][1])*100, (X[I('hub_r')][0]-2.667)*2000, (X[I('fen')][1]-.8765)*2000, X[I('fen')][0]*100, (X[I('roof')][2]-1.403)*1500, X[I('roof')][1]*400, X[I('nose')][1]*400, X[I('cowl')][1]*400, (X[I('hub_f')][1]-.835)*60, (X[I('door_rk')][1]-.870)*60]
        for n, p in KNOWN.items(): c += [(X[I(n)][1]-.156)*150]
        c += [(X[I('pl_tr')][2]-X[I('pl_br')][2]-.156)*100]+[a for m, n in SYM for a in (X[I(m)]-X[I(n)])*300]
        c += list((X-X0).ravel()*2)+list(q[:, 5]*40)+list(q[:, 7]*30)+list(np.log(np.abs(q[:, 6]/q0.reshape(-1, 8)[:, 6]))*3); return np.r_[r.ravel(), c]
    u = np.r_[q0, X0.ravel()]; xs = np.r_[np.tile([.5, .5, .2, .05, .05, .02, .1, .05], 6), np.full(X0.size, .05)]
    for f in (60, 20, 5, 2): u = least_squares(res, u, x_scale=xs, loss='soft_l1', f_scale=f, max_nfev=150).x
    r = np.hypot(*res(u, True).T); lab = [(VS[o[1]], N[o[0]]) for k in range(6) for o in obs if o[1] == k]
    print('median', np.median(r).round(2), 'worst', [(l, round(float(a), 1)) for a, l in sorted(zip(r, lab), key=lambda t: -t[0])[:16]])
    X = u[nq:].reshape(-1, 3); q = u[:nq].reshape(-1, 8)
    for v, a in zip(VS, q): print(v, a.round(3))
    for n, p in zip(N, X): print(f'{n:9s}', p.round(3), end='  ')
    json.dump(dict(X=dict(zip(N, X.tolist())), q=dict(zip(VS, q.tolist()))), open(os.path.join(cams.HERE, 'survey.json'), 'w'), indent=0)
if __name__ == '__main__': run()
