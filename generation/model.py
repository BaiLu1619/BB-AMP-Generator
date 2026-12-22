import torch
from torch import nn
from torch.nn import functional as F
from graphs import Peptide, AA, CAP, graph

ATTR_CHANNELS = ("aa", "stereo", "n_term", "c_term")

def parse_attr_mask(spec):
    """Parse 'aa,stereo' / 'all' / '' into a frozenset of attribute channel names."""
    if spec in (None, "", "none", "None"):
        return frozenset()
    if spec == "all":
        return frozenset(ATTR_CHANNELS)
    names = {part.strip() for part in spec.split(",") if part.strip()}
    unknown = names - set(ATTR_CHANNELS)
    if unknown:
        raise ValueError(f"unknown attr mask channels: {sorted(unknown)}")
    return frozenset(names)

def pool(h, owner, size, mode, score):
    group = owner[:,None]
    if mode == 'attention':
        s = score(h)
        peak = h.new_full((size,1),-torch.inf).scatter_reduce_(0,group,s.detach(),'amax')
        w = (s-peak[owner]).exp()
    else:
        w = h.new_ones((len(h),1))
    if mode != 'sum':
        denom = h.new_zeros((size,1)).index_add_(0,owner,w)
        w = w / denom[owner]
    return h.new_zeros((size,h.size(1))).index_add_(0,owner,h*w), w

class Message(nn.Module):
    def __init__(self, width, kinds):
        super().__init__()
        self.edge = nn.Embedding(kinds,width)
        self.net = nn.Sequential(nn.Linear(width,width),nn.SiLU(),nn.Linear(width,width))
        self.norm = nn.LayerNorm(width)

    def forward(self,h,edges):
        src,dst,kind = edges.T
        msg = F.relu(h[src]+self.edge(kind))
        return self.norm(h+self.net(h+torch.zeros_like(h).index_add_(0,dst,msg)))

def pack(content, mask):
    length = torch.logit((mask.sum(1,keepdim=True)-0.5)/64)
    return torch.cat((length[:,:,None].expand(-1,64,1), content*mask[:,:,None]),dim=2)

def prefix(z):
    return torch.arange(64,device=z.device)[None,:] < 64*z[:,:,0].mean(1,keepdim=True).sigmoid()

def flatten(z):
    return torch.cat((z[:,:,0].mean(1,keepdim=True),z[:,:,1:].flatten(1)),1)

def unpack(x):
    return torch.cat((x[:,:1,None].expand(-1,64,1),x[:,1:].reshape(-1,64,15)),2)

class GraphVAE(nn.Module):
    def __init__(self,width=48,mode='attention',branch='both',topology=False,attr_mask=frozenset()):
        super().__init__()
        self.mode,self.branch,self.topology = mode,branch,topology
        self.attr_mask = frozenset(attr_mask)
        self.atom = nn.ModuleList(nn.Embedding(k,width) for k in (4,2,3))
        self.lower = nn.ModuleList(Message(width,3) for _ in range(3))
        self.score = nn.Linear(width,1,bias=False)
        self.attr = nn.ModuleList(nn.Embedding(k,width) for k in (20,2,len(CAP),2))
        self.fuse = nn.Linear(2*width,width)
        self.upper = nn.ModuleList(Message(width,6) for _ in range(2))
        self.posterior = nn.Linear(width,30)
        self.readout = nn.Sequential(nn.Linear(15,width),nn.SiLU(),nn.Linear(width,width),nn.SiLU())
        self.heads = nn.ModuleList(nn.Linear(width,k) for k in (20,2,len(CAP),2))
        if topology:
            self.cycle = nn.Linear(2*width,1)
            self.pair = nn.Linear(width,16)

    def encode(self,data,sample=False):
        x,owner,e,y,r,slots = data
        h = sum(layer(t) for layer,t in zip(self.atom,x.T))
        for block in self.lower:
            h = block(h,e)
        a,w = pool(h,owner,len(y),self.mode,self.score)
        parts = [layer(t) for layer,t in zip(self.attr,y.T)]
        for index,name in enumerate(ATTR_CHANNELS):
            if name in self.attr_mask:
                parts[index] = torch.zeros_like(parts[index])
        attr = sum(parts)
        if self.branch=='atom':
            attr = torch.zeros_like(attr)
        if self.branch=='residue':
            a = torch.zeros_like(a)
        h = self.fuse(torch.cat((a,attr),1))
        for block in self.upper:
            h = block(h,r)
        mu,lv = self.posterior(h).chunk(2,1)
        lv = lv.clamp(-10,6)
        z = mu + torch.randn_like(mu)*(lv/2).exp() if sample else mu
        kl = 0.5*(mu.square()+lv.exp()-1-lv).sum(1).mean()
        b = int(slots[-1].item())//64+1
        out = z.new_zeros((b*64,15)).index_copy_(0,slots,z)
        valid = torch.zeros(b*64,dtype=torch.bool,device=z.device)
        valid[slots] = True
        return pack(out.view(b,64,15),valid.view(b,64)),kl,w

    def decode(self,z):
        mask = prefix(z)
        h = self.readout(z[:,:,1:])
        rows = torch.arange(len(z),device=z.device)
        last = h[rows,mask.sum(1)-1]
        logits = [head(value) for head,value in zip(self.heads,[h,h,h[:,0],last])]
        if self.topology:
            u = self.pair(h)
            logits += [self.cycle(torch.cat((h[:,0],last),1)).flatten(),u@u.transpose(1,2)/4]
        return mask,logits

    def objective(self,data,beta,sample=True):
        z,kl,_ = self.encode(data,sample)
        mask,logits = self.decode(z)
        y,r,slots = data[3:]
        a,d,n,c = logits[:4]
        first = slots%64==0
        last = torch.roll(first,-1)
        rec = (F.cross_entropy(a[mask],y[:,0])+
               F.cross_entropy(d[mask],y[:,1],weight=z.new_tensor([1.,5.]))+
               F.cross_entropy(n,y[first,2])+F.cross_entropy(c,y[last,3]))
        if self.topology:
            cy,ss = logits[4:]
            truth = torch.zeros_like(ss)
            closure = torch.zeros_like(cy)
            for kind in (2,4):
                src,dst,_ = r[r[:,2]==kind].T
                i,j = slots[src],slots[dst]
                if kind==2:
                    closure[i//64] = 1
                else:
                    truth[i//64,i%64,j%64] = 1
            valid = (mask[:,:,None]&mask[:,None,:]).triu(1)
            rec = rec+F.binary_cross_entropy_with_logits(cy,closure)
            if valid.any():
                rec = rec+F.binary_cross_entropy_with_logits(ss[valid],truth[valid])
        return rec+beta*kl,rec,kl

    @torch.no_grad()
    def predict(self,z):
        mask,logits = self.decode(z)
        a,d,n,c = [t.argmax(-1) for t in logits[:4]]
        out = []
        for b,l in enumerate(mask.sum(1).tolist()):
            seq = ''.join(AA[i] for i in a[b,:l].tolist())
            sites = tuple(d[b,:l].nonzero().flatten().tolist())
            cycle,ss = False,()
            if self.topology:
                cycle = bool(logits[4][b]>0)
                ss = tuple(map(tuple,(logits[5][b,:l,:l]>0).triu(1).nonzero().tolist()))
            try:
                out.append(Peptide(seq,sites,int(n[b]),int(c[b]),cycle,ss))
            except ValueError:
                out.append(None)
        return out

    def reconstruct_graphs(self,z):
        return [graph(p) if p is not None else None for p in self.predict(z)]
