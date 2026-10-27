#!/usr/bin/env python
"""Verify that bin/apso.py BatchedPSO reproduces the original Swarm_Observer PSO step-for-step (CPU, same seeds)."""
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'bin'))
sys.path.insert(0, sys.argv[1])  # directory containing util/Adversarial_Observation (original, patched)
import math, builtins  # noqa: E401  (BirdParticle uses `math` without importing it)
builtins.math = math
from apso import BatchedPSO, initial_points  # noqa: E402
from train_cnn import SimpleCNN  # noqa: E402
from util.Adversarial_Observation.Swarm_Observer.Swarm import PSO  # noqa: E402

torch.manual_seed(123)
model = SimpleCNN(796, 4).eval()
target, n, steps = 2, 25, 5


def cost_single(m, x, tc):
    with torch.no_grad():
        return torch.softmax(m(x.unsqueeze(0)), dim=-1)[0, tc].item()


np.random.seed(7)
init = initial_points(n, 796, 0.95)
torch.manual_seed(11)
orig = PSO(init.clone(), lambda m, x, tc: cost_single(m, x, target), model, target_class=target, w=0.8, c1=0.5, c2=0.5)
for _ in range(steps):
    orig.step()
torch.manual_seed(11)
new = BatchedPSO(init.clone(), lambda x: torch.softmax(model(x), 1)[:, target].detach(), 0.8, 0.5, 0.5)
for _ in range(steps):
    new.step()

dx = (orig.getPoints() - new.x).abs().max().item()
dg = (orig.pos_best_g - new.gbest).abs().max().item()
print(f'max |position diff| = {dx:.2e}; max |global-best diff| = {dg:.2e}; '
      f'global best cost orig {orig.cos_best_g:.6f} new {new.gbest_cost:.6f}')
ok = dx < 1e-5 and dg < 1e-5 and abs(orig.cos_best_g - new.gbest_cost) < 1e-6
print('PASS' if ok else 'FAIL')
sys.exit(0 if ok else 1)
