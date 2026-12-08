"""Goal-hidden, endpoint-conditioned motor transformer for direct ManiSkill demonstrations."""
import torch
from torch import nn
from torch.nn import functional as F

LAGS = (10, 4, 1, 0)
FUTURE = (1, 3, 6, 12)
CHUNK = 5
MODES = 5


def mlp(dims):
    layers = []
    for i, (a, b) in enumerate(zip(dims, dims[1:])):
        layers.append(nn.Linear(a, b))
        if i < len(dims)-2:
            layers.append(nn.SiLU())
    return nn.Sequential(*layers)


def yaw_basis(x):
    # q and -q produce the same horizontal frame.
    w, a, b, c = x[..., 24:28].unbind(-1)
    return F.normalize(torch.stack((1 - 2*(b*b+c*c), 2*(w*c+a*b)), -1), dim=-1, eps=1e-5)


def body(xy, basis):
    a, b = xy.unbind(-1)
    c, s = basis.unbind(-1)
    return torch.stack((c*a+s*b, c*b-s*a), -1)


def world(xy, basis):
    a, b = xy.unbind(-1)
    c, s = basis.unbind(-1)
    return torch.stack((c*a-s*b, s*a+c*b), -1)


def describe(s, a):
    """One token per demo from visible motion and issued actions, including its endpoint."""
    end = s[..., -1, 21:23]
    yaw = yaw_basis(s[..., -1, :])
    relative_trace = (s[..., (0, 3, 6, 9), 21:23] - end.unsqueeze(-2)) / .12
    return torch.cat((end, relative_trace.flatten(-2), yaw,
                      (s[..., -1, 14:17] - s[..., -1, 21:24])/.12,
                      a.abs().mean(dim=(-1,-2)).unsqueeze(-1), a[..., -1, :].abs().mean(-1, keepdim=True)), -1)


class EndpointTransformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.empty = nn.Parameter(torch.tensor([-.156, 0.]))
        self.project = nn.Linear(17, 48)
        layer = nn.TransformerEncoderLayer(48, 4, 96, dropout=0., batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        self.score = nn.Linear(48, 1)
        self.offset = nn.Linear(48, 2)
        nn.init.zeros_(self.offset.weight)
        nn.init.zeros_(self.offset.bias)

    def forward(self, demos):
        if demos.shape[1] == 0:
            return self.empty.expand(demos.shape[0], 2)
        end = demos[..., :2]
        # The median protects a prompt from failed pushes. Attention can discount
        # inconsistent traces even when too few trajectories agree on an endpoint.
        center = end.quantile(.5, dim=1, keepdim=True)
        delta = (end-center)/.025
        z = self.encoder(self.project(torch.cat((delta.clamp(-8, 8), demos[..., 2:]), -1)))
        weights = (self.score(z) - .8*delta.norm(dim=-1, keepdim=True).clamp_max(12)).softmax(1)
        return (weights * (end + .012*self.offset(z).tanh())).sum(1)


def frame_features(h, goal):
    basis = yaw_basis(h)
    obj = h[..., 21:23]
    tok = body(h[..., 14:16]-obj, basis)
    err = body(goal[:, None]-obj, basis)
    tip_motion = (h[..., 14:17]-h[:, -1:, 14:17])/.045
    obj_motion = body(obj-obj[:, -1:], basis)/.025
    return torch.cat((tok/.12, torch.asinh(tok/.025), err/.12, torch.asinh(err/.02),
                      basis, (h[..., 16:17]-.02)/.045, (h[..., 23:24]-.02)/.025,
                      body(tip_motion[..., :2], basis), tip_motion[..., 2:], obj_motion), -1).clamp(-12, 12)


def arm_features(x):
    # Current measured configuration, velocities and tilt. The stick's axial rotation
    # has no bearing on its pushing surface.
    w, a, b, c = x[..., 17:21].unbind(-1)
    tilt = torch.stack((2*(a*c+w*b), 2*(b*c-w*a), 1-2*(a*a+b*b)), -1)
    return torch.cat((x[..., :7], x[..., 7:14], tilt, (x[..., 14:17]+x.new_tensor((.156,0.,0.)))/.2), -1)


class MotorTransformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.context = EndpointTransformer()
        self.project = nn.Linear(17, 80)
        self.pos = nn.Parameter(torch.zeros(1, len(LAGS), 80))
        layer = nn.TransformerEncoderLayer(80, 4, 160, dropout=0., activation=F.gelu,
                                           batch_first=True, norm_first=True)
        self.history = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        self.geometry = mlp((80+17, 192, 192))
        self.paths = nn.Linear(192, MODES*len(FUTURE)*3)
        self.prob = nn.Linear(192, MODES)
        self.commands = mlp((192+20, 256, 192, MODES*CHUNK*7))
        self.inverse = mlp((20+3, 256, 256, 128, 7))
        self.register_buffer("tip_scale", torch.tensor([.016,.04,.065,.085]).reshape(1, 4, 1))

    def encode_history(self, h, goal):
        frames = frame_features(h, goal)
        z = self.history(self.project(frames)+self.pos)[:, -1]
        return self.geometry(torch.cat((z, frames[:, -1]), -1))

    def readouts(self, z, x):
        paths = self.paths(z).reshape(-1, MODES, len(FUTURE), 3)
        cmds = self.commands(torch.cat((z, arm_features(x)), -1)).reshape(-1, MODES, CHUNK, 7)
        return self.prob(z), paths, cmds

    def heads(self, h, goal):
        return self.readouts(self.encode_history(h, goal), h[:, -1])

    def inverse_action(self, x, local_velocity):
        delta = torch.cat((world(local_velocity[..., :2], yaw_basis(x)), local_velocity[..., 2:]), -1)
        return self.inverse(torch.cat((arm_features(x), delta), -1))

    def targets(self, x, poses):
        delta = poses - x[:, None, 14:17]
        return torch.cat((body(delta[..., :2], yaw_basis(x)[:, None]), delta[..., 2:]), -1)/self.tip_scale

    def loss(self, h, goal, y, poses):
        scores, paths, commands = self.heads(h, goal)
        path_target = self.targets(h[:, -1], poses)
        target = path_target[:,None].expand_as(paths)
        per_path = F.smooth_l1_loss(paths, target, beta=.20, reduction="none").mean((-1,-2))
        per_act = F.smooth_l1_loss(commands, y[:,None].expand_as(commands), beta=.25, reduction="none").mean((-1,-2))
        winner = (per_path + .35*per_act).detach().argmin(-1)
        idx = torch.arange(len(y), device=y.device)
        inv = self.inverse_action(h[:, -1], path_target[:, 0])
        return ((per_path[idx,winner]+per_act[idx,winner]).mean() +
                .20*F.cross_entropy(scores, winner) + F.smooth_l1_loss(inv, y[:,0], beta=.2))

    def act(self, h, goal, mode):
        scores, paths, cmds = self.heads(h, goal)
        idx = torch.arange(len(h), device=h.device)
        win = scores.argmax(-1)
        if mode == "inverse":
            return self.inverse_action(h[:, -1], paths[idx,win,0]).clamp(-1,1)[:,None,:]
        return cmds[idx,win].clamp(-1,1)
