"""Template heavy-atom graphs. No inference of unannotated crosslinks or 3D chirality."""
from dataclasses import dataclass
from pathlib import Path
from collections import Counter
import json
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
AA = "ACDEFGHIKLMNPQRSTVWY"
CAP = ("NONE", "ACETYLATION", "HEXANOYLATION", "OCTANOYLATION", "DECANOYLATION",
       "DODECANOYLATION", "MYRISTOYLATION", "PALMITOYLATION", "STEAROYLATION")
CARBONS = (0, 2, 6, 8, 10, 12, 14, 16, 18)
# Side atoms numbered from 1, 0 is CA. Negative parent encodes a double bond.
# Lowercase atoms use aromatic bonds within a ring.
SIDE = {
    "A": "C0", "C": "C0 S1", "D": "C0 C1 O-2 O2", "E": "C0 C1 C2 O-3 O3",
    "F": "C0 c1 c2 c3 c4 c5 c6", "G": "", "H": "C0 c1 n2 c3 n4 c5",
    "I": "C0 C1 C1 C2", "K": "C0 C1 C2 C3 N4", "L": "C0 C1 C2 C2",
    "M": "C0 C1 S2 C3", "N": "C0 C1 O-2 N2", "P": "C0 C1 C2",
    "Q": "C0 C1 C2 O-3 N3", "R": "C0 C1 C2 N3 C4 N-5 N5",
    "S": "C0 O1", "T": "C0 O1 C1", "V": "C0 C1 C1",
    "W": "C0 c1 c2 n3 c4 c5 c6 c7 c8 c9", "Y": "C0 c1 c2 c3 c4 c5 c6 O5"
}
CLOSE = {"F": [(7,2)], "Y": [(7,2)], "H": [(6,2)], "W": [(10,2),(10,5)]}

@dataclass(frozen=True)
class Peptide:
    seq: str
    d: tuple = ()  # zero-based positions
    n: int = 0
    c: int = 0
    cyclic: bool = False
    ss: tuple = ()

    def __post_init__(self):
        if not 1 <= len(self.seq) <= 64 or set(self.seq) - set(AA):
            raise ValueError("length_or_alphabet")
        if not 0 <= self.n < len(CAP) or self.c not in (0,1):
            raise ValueError("cap")
        if any(not 0 <= i < len(self.seq) for i in self.d):
            raise ValueError("site")
        if any(self.seq[i] == 'G' for i in self.d):
            raise ValueError("D_glycine")
        if self.cyclic and (self.n or self.c or len(self.seq) < 3):
            raise ValueError("cycle_ends")
        used = set()
        for i,j in self.ss:
            if not (0 <= i < j < len(self.seq) and self.seq[i] == self.seq[j] == 'C'
                    and not used.intersection((i,j))):
                raise ValueError("disulfide")
            used.update((i,j))

    def condition(self):
        return [self.c, int(bool(self.d)), int(self.n == 1), int(self.n > 1)]

def read_records():
    folder = ROOT / 'data/modified_peptides'
    ids = ROOT / "representation" / "split_ids"
    result, audit, groups = {}, {}, {}
    for role, name in [('source','source_natural_amp'),('target','target_common_modified_amp')]:
        with (folder / (name+'.jsonl')).open() as f:
            raw = [json.loads(line) for line in f]
        lookup = {x['peptide_id']:x for x in raw}
        assert len(raw) == len(lookup)
        for split in ('train','val','test'):
            key = role+'_'+split
            out, rejected = [], {}
            with np.load(ids / (key+'.npz')) as data:
                for pid, seq, cond in zip(data['peptide_ids'],data['sequences'],data['modification_conditions']):
                    x = lookup[pid]
                    assert x['split'] == split and x['sequence'] == seq
                    assert len(seq) == len(x['mods']) == len(x['stereo'])
                    assert all(pair in [('NONE','L'),('D_ISOMER','D')] for pair in zip(x['mods'],x['stereo']))
                    try:
                        p = Peptide(str(seq),tuple(i for i,v in enumerate(x['stereo']) if v=='D'),
                                    CAP.index(x['n_term']), ('NONE','AMIDATION').index(x['c_term']))
                    except ValueError as err:
                        rejected[str(pid)] = str(err)
                        continue
                    assert p.condition() == cond[:4].tolist()
                    out.append((str(pid), p))
                    groups.setdefault(split,set()).update(x.get('combined_cluster_ids') or [x['cluster_id']])
            result[key] = out
            audit[key] = dict(kept=len(out), rejected=rejected, duplicate_structures=len(out)-len(set(p for _,p in out)),
                              lengths=[min(len(p.seq) for _,p in out),max(len(p.seq) for _,p in out)],
                              conditions=dict(Counter(''.join(map(str,p.condition())) for _,p in out)))
    seqs = {s:{p.seq for role in ('source','target') for _,p in result[role+'_'+s]} for s in groups}
    for a,b in [('train','val'),('train','test'),('val','test')]:
        audit[a+'_'+b] = dict(shared_sequences=len(seqs[a]&seqs[b]),shared_clusters=len(groups[a]&groups[b]))
    return result, audit

def graph(p):
    atoms, owner, edges, residues, links, sulfur = [], [], [], [], [], {}
    def atom(symbol, stereo=0):
        atoms.append(['CNOS'.index(symbol.upper()), int(symbol.islower()), stereo])
        owner.append(i)
        return len(atoms)-1
    def bond(a,b,kind=0):
        edges.extend([(a,b,kind),(b,a,kind)])
    def link(a,b,kind):
        links.extend([(a,b,kind),(b,a,kind+1)])
    for i,aa in enumerate(p.seq):
        d = int(i in p.d)
        residues.append([AA.index(aa),d,p.n if i==0 else 0,p.c if i==len(p.seq)-1 else 0])
        n,ca,co,o = atom('N'),atom('C',0 if aa=='G' else 1+d),atom('C'),atom('O')
        bond(n,ca)
        bond(ca,co)
        bond(co,o,1)
        if i:
            bond(prev,n)
            link(i-1,i,0)
        else:
            first = n
            if p.n:
                tail = atom('C')
                bond(n,tail)
                bond(tail,atom('O'),1)
                for _ in range(CARBONS[p.n]-1):
                    nxt = atom('C')
                    bond(tail,nxt)
                    tail = nxt
        prev = co
        side = [ca]
        for token in SIDE[aa].split():
            parent = int(token[1:])
            a = side[abs(parent)]
            b = atom(token[0])
            bond(a,b,2 if atoms[a][1] and atoms[b][1] else int(parent<0))
            side.append(b)
        for a,b in CLOSE.get(aa,[]):
            bond(side[a],side[b],2)
        if aa=='P':
            bond(side[-1],n)
        if aa=='C':
            sulfur[i] = side[2]
    if p.cyclic:
        bond(prev,first)
        link(i,0,2)
    else:
        bond(prev,atom('N' if p.c else 'O'))
    for a,b in p.ss:
        bond(sulfur[a],sulfur[b])
        link(a,b,4)
    return (torch.tensor(atoms),torch.tensor(owner),torch.tensor(edges),torch.tensor(residues),
            torch.tensor(links,dtype=torch.long).reshape(-1,3))

def batch(graphs):
    chunks = []
    na = nr = 0
    for b,(x,g,e,y,r) in enumerate(graphs):
        chunks.append((x,g+nr,e+torch.tensor([na,na,0]),y,r+torch.tensor([nr,nr,0]),
                       torch.arange(len(y))+64*b))
        na += len(x)
        nr += len(y)
    return tuple(torch.cat(items) for items in zip(*chunks))
