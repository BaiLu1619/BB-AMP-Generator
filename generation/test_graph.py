import unittest

import torch

from device_util import move_batch, resolve_device
from flow import Velocity, conditional_mmd, integrate
from graphs import AA, Peptide, batch, graph
from model import GraphVAE, flatten, parse_attr_mask, pool, prefix, unpack

torch.set_num_threads(2)


class Checks(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)
        self.p = Peptide("KWR", (1,), 1, 1)
        self.gs = [graph(p) for p in (Peptide("G"), self.p, Peptide("A" * 64))]
        self.net = GraphVAE()

    def test_example(self):
        x, g, e, y, r = self.gs[1]
        self.assertEqual(g.bincount().tolist(), [12, 14, 12])
        self.assertEqual(e.shape, (78, 3))
        self.assertEqual((x[:, 2] == 2).nonzero().flatten().numel(), 1)
        self.assertEqual(
            y.tolist(),
            [[AA.index("K"), 0, 1, 0], [AA.index("W"), 1, 0, 0], [AA.index("R"), 0, 0, 1]],
        )
        self.assertEqual(r.shape, (4, 3))
        self.assertEqual(
            [len(graph(Peptide(a))[0]) - 1 for a in AA],
            [5, 6, 8, 9, 11, 4, 10, 8, 9, 8, 8, 8, 7, 9, 11, 6, 7, 7, 14, 12],
        )

    def test_maps(self):
        data = batch(self.gs)
        z, _, w = self.net.encode(data)
        self.assertEqual(z.shape, (3, 64, 16))
        torch.testing.assert_close(torch.zeros(68, 1).index_add_(0, data[1], w), torch.ones(68, 1))
        singles = torch.cat([self.net.encode(batch([g]))[0] for g in self.gs])
        torch.testing.assert_close(z, singles, atol=1e-5, rtol=0)
        self.assertEqual(prefix(z).sum(1).tolist(), [1, 3, 64])
        self.assertEqual(z[:, :, 1:][~prefix(z)].count_nonzero(), 0)
        self.assertEqual(flatten(z).shape, (3, 961))
        torch.testing.assert_close(z, unpack(flatten(z)))

    def test_pool(self):
        h = torch.tensor([[1.0], [3.0], [7.0]])
        group = torch.tensor([0, 0, 1])
        for mode, value in [("mean", 2.0), ("sum", 4.0), ("attention", 2.0)]:
            p, _ = pool(h, group, 2, mode, lambda x: x * 0 + 1000)
            torch.testing.assert_close(p, torch.tensor([[value], [7.0]]))

    def test_topology(self):
        ring = Peptide("CAC", cyclic=True, ss=((0, 2),))
        g = graph(ring)
        self.assertEqual(g[4][:, 2].tolist(), [0, 1, 0, 1, 2, 3, 4, 5])
        with self.assertRaises(ValueError):
            Peptide("KWR", n=1, cyclic=True)
        with self.assertRaises(ValueError):
            Peptide("CCC", ss=((0, 1), (0, 2)))
        with self.assertRaises(ValueError):
            Peptide("G", (0,))
        net = GraphVAE(topology=True)
        loss = net.objective(batch(self.gs + [g]), 0.001)[0]
        loss.backward()
        for part in (net.lower[0], net.upper[0], net.score, net.pair, net.cycle, net.posterior):
            grad = next(part.parameters()).grad
            self.assertTrue(torch.isfinite(grad).all() and grad.abs().sum() > 0)

    def test_roundtrip(self):
        data = batch([self.gs[1]])
        opt = torch.optim.Adam(self.net.parameters(), lr=0.005)
        for _ in range(80):
            opt.zero_grad()
            self.net.objective(data, 0.001)[0].backward()
            opt.step()
        z = self.net.encode(data)[0]
        self.assertEqual(self.net.predict(z), [self.p])
        for a, b in zip(self.net.reconstruct_graphs(z)[0], self.gs[1]):
            self.assertTrue(torch.equal(a, b))

    def test_flow(self):
        v = Velocity()
        x, c = torch.randn(4, 961), torch.zeros(4, 4)
        y, action = integrate(v, x, c, 4)
        m = conditional_mmd(y, x, c, 961.0)
        self.assertAlmostEqual(float(conditional_mmd(x, x, c, 961.0)), 0.0, places=5)
        for term in (m, action):
            grad = torch.autograd.grad(term, v.net[-1].weight, retain_graph=True)[0]
            self.assertTrue(torch.isfinite(grad).all() and grad.abs().sum() > 0)

    def test_attr_mask(self):
        self.assertEqual(parse_attr_mask("aa,stereo"), frozenset({"aa", "stereo"}))
        self.assertEqual(parse_attr_mask("all"), frozenset({"aa", "stereo", "n_term", "c_term"}))
        with self.assertRaises(ValueError):
            parse_attr_mask("foo")
        data = batch([self.gs[1]])
        masked = GraphVAE(attr_mask=frozenset({"aa", "stereo"}))
        z0 = self.net.encode(data)[0]
        z1 = masked.encode(data)[0]
        self.assertEqual(z0.shape, z1.shape)
        self.assertFalse(torch.equal(z0, z1))

    def test_pyrrole_sanitize(self):
        from chem_validate import _try_rdkit, sanitize_template

        Chem = _try_rdkit()
        if Chem is None:
            self.skipTest("rdkit unavailable")
        for seq in ("H", "W", "HW", "F", "Y", "FF"):
            result = sanitize_template(Chem, Peptide(seq))
            self.assertTrue(result["ok"], (seq, result["reason"]))

    def test_device_roundtrip(self):
        device = resolve_device("auto")
        net = GraphVAE().to(device)
        data = move_batch(batch([self.gs[1]]), device)
        z, kl, _ = net.encode(data)
        self.assertEqual(z.device.type, device.type)
        loss = net.objective(data, 0.001)[0]
        loss.backward()
        self.assertTrue(torch.isfinite(loss).all())


if __name__ == "__main__":
    unittest.main()
