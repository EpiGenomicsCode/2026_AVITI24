#!/usr/bin/env python
"""Adversarial particle swarm optimization (APSO) + integrated gradients on a trained cell classifier.

Vectorized re-implementation of Swarm_Observer.PSO / BirdParticle (EpiGenomicsCode/Adversarial_Observation, commit
fed915d with the local Clerc-Kennedy constriction patch) as used by swarm_analysis_AVITI24.py. Update rules, random
number order and initialization are identical (verified by tests/test_06_apso_equivalence.py):
  * particles start as U(0,1) vectors with a fraction `sparsity` of entries zeroed; velocities U(0,1)
  * cost = softmax probability of the target class (model in eval mode)
  * v <- chi * (w v + c1 r1 (pbest - x) + c2 r2 (gbest - x)), r1, r2 ~ U(0,1) per particle per step
  * x <- x + v, then each particle is min-max rescaled to [0, 1]
  * personal best updated when cost >= best; global best updated synchronously after each step (strict >),
    initialized to particle 0
After the final step, integrated gradients (zero baseline, 50 steps) are computed for every particle, and the
per-run averages of particle positions and attributions are stored (as in average_tsv.py / merge_TSV.py).
"""
import argparse
import math
import os
import sys

import numpy as np
import pandas as pd
import torch
from captum.attr import IntegratedGradients

sys.path.insert(0, os.path.dirname(__file__))
from train_cnn import SimpleCNN  # noqa: E402


class BatchedPSO:
    def __init__(self, positions, cost_fn, w=0.8, c1=0.5, c2=0.5, device='cpu'):
        self.dev = device
        self.x = positions.clone().to(device)
        n, d = self.x.shape
        self.v = torch.rand(n, d).to(device)              # same draw order as BirdParticle.__init__
        self.cost_fn = cost_fn
        self.pbest = self.x.clone()
        self.pbest_cost = torch.full((n,), -1.0, device=device)
        self.gbest = self.x[0].clone()
        self.gbest_cost = -1.0
        phi = c1 + c2
        self.chi = 2 / abs(2 - phi + math.sqrt(phi ** 2 - 4 * phi)) if phi > 4 else 1.0
        self.w, self.c1, self.c2 = w, c1, c2

    def _evaluate(self):
        c = self.cost_fn(self.x)
        better = c >= self.pbest_cost
        self.pbest[better] = self.x[better]
        self.pbest_cost[better] = c[better]
        return c

    def step(self):
        self._evaluate()
        r = torch.rand(self.x.shape[0], 2).to(self.dev)  # r1, r2 per particle, drawn in particle order
        r1, r2 = r[:, :1], r[:, 1:]
        self.v = self.chi * (self.w * self.v + self.c1 * r1 * (self.pbest - self.x) + self.c2 * r2 * (self.gbest - self.x))
        x = self.x + self.v
        mn, mx = x.min(dim=1, keepdim=True).values, x.max(dim=1, keepdim=True).values
        self.x = (x - mn) / (mx - mn)
        c = self._evaluate()
        i = int(torch.argmax(c))
        if float(c[i]) > self.gbest_cost:
            self.gbest, self.gbest_cost = self.x[i].clone(), float(c[i])
        return c


def initial_points(n, d, sparsity):
    pts = []
    for _ in range(n):  # same numpy draw order as swarm_analysis_AVITI24.py
        arr = np.random.rand(1, d)
        mask = np.random.choice([0, 1], size=arr.shape, p=[sparsity, 1 - sparsity])
        pts.append(arr * mask)
    return torch.tensor(np.array(pts), dtype=torch.float32).reshape(-1, d)


def load_model(path, device):
    ck = torch.load(path, map_location=device, weights_only=False)
    labels = [ck['label_map'][k] for k in sorted(ck['label_map'], key=int)]
    model = SimpleCNN(len(ck['features']), len(labels))
    model.load_state_dict(ck['model_state_dict'])
    return model.to(device).eval(), labels, ck['features']


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--model', required=True)
    ap.add_argument('--classes', nargs='*', help='class labels to target (default: all)')
    ap.add_argument('--n_runs', type=int, default=100)
    ap.add_argument('--particles', type=int, default=500)
    ap.add_argument('--epochs', type=int, default=20)
    ap.add_argument('--sparsity', type=float, default=0.95)
    ap.add_argument('--w', type=float, default=0.8)
    ap.add_argument('--c1', type=float, default=0.5)
    ap.add_argument('--c2', type=float, default=0.5)
    ap.add_argument('--ig_steps', type=int, default=50)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out_dir', required=True)
    args = ap.parse_args()

    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model, labels, feats = load_model(args.model, dev)
    ig = IntegratedGradients(model)
    os.makedirs(args.out_dir, exist_ok=True)
    for cls in (args.classes or labels):
        t = labels.index(cls)

        @torch.no_grad()
        def cost(x):
            return torch.softmax(model(x), dim=1)[:, t]

        part, grad, rows = [], [], []
        for run in range(args.n_runs):
            seed = args.seed + 1000 * t + run
            np.random.seed(seed)
            torch.manual_seed(seed)
            pso = BatchedPSO(initial_points(args.particles, len(feats), args.sparsity), cost,
                             args.w, args.c1, args.c2, dev)
            for _ in range(args.epochs):
                c = pso.step()
            attr = ig.attribute(pso.x, target=t, n_steps=args.ig_steps, internal_batch_size=4096)
            part.append(pso.x.mean(0).cpu().numpy())
            grad.append(attr.mean(0).detach().cpu().numpy())
            with torch.no_grad():
                pg = torch.softmax(model(pso.gbest[None]), dim=1)[0].cpu().numpy()
            rows.append({'class': cls, 'run': run, 'seed': seed, 'gbest_prob_target': float(pg[t]),
                         'gbest_pred': labels[int(pg.argmax())], 'mean_particle_prob': float(c.mean()),
                         'frac_particles_pred_target': float((torch.softmax(model(pso.x), 1).argmax(1) == t).float().mean())})
        pd.DataFrame(np.array(part).T, index=feats, columns=[f'run{r}' for r in range(args.n_runs)]).to_csv(
            os.path.join(args.out_dir, f'{cls}_particle_avg.tsv'), sep='\t')
        pd.DataFrame(np.array(grad).T, index=feats, columns=[f'run{r}' for r in range(args.n_runs)]).to_csv(
            os.path.join(args.out_dir, f'{cls}_grad_avg.tsv'), sep='\t')
        pd.DataFrame(rows).to_csv(os.path.join(args.out_dir, f'{cls}_runs.tsv'), sep='\t', index=False)
        r = pd.DataFrame(rows)
        print(f"{cls}: runs={len(r)} gbest_prob>=0.9: {(r.gbest_prob_target >= 0.9).mean():.2f} "
              f"mean particle prob {r.mean_particle_prob.mean():.3f}", flush=True)


if __name__ == '__main__':
    main()
