"""Independent coupling conditional flow matching. All dynamics live in 961 coordinates."""
import torch
from torch import nn
from torch.nn import functional as F

from model import unpack


class Velocity(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(966, 192),
            nn.SiLU(),
            nn.Linear(192, 192),
            nn.SiLU(),
            nn.Linear(192, 961),
        )

    def forward(self, x, t, c):
        return self.net(torch.cat((x, t, c), 1))


def integrate(net, x, c, steps):
    action = x.new_zeros(len(x))
    for step in range(steps):
        v = net(x, x.new_full((len(x), 1), step / steps), c)
        action = action + v.square().mean(1) / steps
        x = x + v / steps
    return x, action.mean()


def bandwidth(target):
    return torch.pdist(target).square().median().clamp_min(1e-5)


def conditional_mmd(x, y, c, bw):
    def k(a, b):
        d = torch.cdist(a, b).square()
        return sum(torch.exp(-d / (2 * bw * s)) for s in (0.25, 1, 4)) / 3

    scores = []
    for condition in c.unique(dim=0):
        keep = (c == condition).all(1)
        a, b = x[keep], y[keep]
        scores.append(k(a, a).mean() + k(b, b).mean() - 2 * k(a, b).mean())
    return torch.stack(scores).mean()


def train_flow(net, src, tgt, cond, bw, steps, seed, weight=None, endpoint=False):
    """Train CFM. endpoint adds terminal MMD. weight also adds BB action.

    Old BB runs used weight=0.2, which turned on both MMD and action.
    V016 sets endpoint=True with weight=None to isolate the terminal term.
    """
    device = src.device
    rng = torch.Generator(device="cpu").manual_seed(seed)
    opt = torch.optim.AdamW(net.parameters(), lr=0.001)

    def draw(n):
        return torch.randint(n, (32,), generator=rng).to(device)

    for _ in range(steps):
        idx = draw(len(tgt))
        a, b, c = src[draw(len(src))], tgt[idx], cond[idx]
        t = torch.rand((len(a), 1), generator=rng).to(device)
        loss = F.mse_loss(net(a.lerp(b, t), t, c), b - a)
        if endpoint or weight is not None:
            end, action = integrate(net, src[draw(len(src))], c, 4)
            loss = loss + 5 * conditional_mmd(end, b, c, bw)
            if weight is not None:
                loss = loss + weight * action
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 5, error_if_nonfinite=True)
        opt.step()


@torch.no_grad()
def evaluate(net, vae, src, tgt, cond, bw, steps=16):
    x, action = integrate(net, src, cond, steps)
    predictions = vae.predict(unpack(x))
    exact = sum(p is not None and p.condition() == c for p, c in zip(predictions, cond.tolist()))
    return dict(
        action=action.item(),
        mmd2=conditional_mmd(x, tgt, cond, bw).item(),
        condition_exact=exact / len(x),
        template_accept=1 - predictions.count(None) / len(x),
        groups=len(cond.unique(dim=0)),
        singleton_groups=int((cond.unique(dim=0, return_counts=True)[1] == 1).sum()),
    )
