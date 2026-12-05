"""Goal-seeing BC on script demos -> closed-loop rollouts. usage: bc_check.py TRAIN.npz [--hist H]"""
import sys, os, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, torch, torch.nn as nn
p = argparse.ArgumentParser(); p.add_argument("data"); p.add_argument("--steps", type=int, default=20000)
p.add_argument("--hist", type=int, default=0, help="also feed previous H actions"); p.add_argument("--eval", type=int, default=60)
p.add_argument("--only-success", type=int, default=1); a = p.parse_args()
torch.manual_seed(0); torch.set_num_threads(2)
d = np.load(a.data); O, A = d["obs"], d["actions"]; G, E, T, D = O.shape
keep = (d["first_success_step"] > 0).reshape(-1) if a.only_success else np.ones(G * E, bool)
O = O.reshape(G * E, T, D)[keep]; A = A.reshape(G * E, T, 7)[keep]
def feats(O, A):   # [N,T,D],[N,T,7] -> inputs with previous H actions
    if not a.hist: return O
    prev = [np.concatenate([np.zeros_like(A[:, :h + 1]), A[:, :-h - 1]], 1) for h in range(a.hist)]
    return np.concatenate([O] + prev, -1)
X = feats(O, A).reshape(-1, D + 7 * a.hist); Y = A.reshape(-1, 7)
mu, sd = X.mean(0), X.std(0) + 1e-6; Xt = torch.tensor((X - mu) / sd, dtype=torch.float32); Yt = torch.tensor(Y)
net = nn.Sequential(nn.Linear(Xt.shape[1], 512), nn.GELU(), nn.Linear(512, 512), nn.GELU(), nn.Linear(512, 512), nn.GELU(), nn.Linear(512, 7))
opt = torch.optim.AdamW(net.parameters(), 3e-4, weight_decay=1e-4); sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.steps)
for it in range(a.steps):
    i = torch.randint(len(Xt), (512,)); loss = ((net(Xt[i]) - Yt[i]) ** 2).mean()
    opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    if it % 5000 == 0 or it == a.steps - 1: print(f"it {it} mse {loss.item():.4f}", flush=True)
print(f"train episodes {keep.sum()}  action var {Y.var(0).mean():.4f}")
W = [(l.weight.detach().numpy().T, l.bias.detach().numpy()) for l in net if isinstance(l, nn.Linear)]
np.savez("bc_net.npz", mu=mu, sd=sd, hist=a.hist, T=T, n_eval=a.eval, **{f"w{i}": w for i, (w, b) in enumerate(W)}, **{f"b{i}": b for i, (w, b) in enumerate(W)})
print("saved bc_net.npz")
