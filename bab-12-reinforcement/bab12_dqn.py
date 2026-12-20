"""Bab 12: Deep Q-Network (DQN) dengan experience
replay dan jaringan target, di dunia grid gudang."""
import random
from collections import deque

import numpy as np
import torch
from torch import nn

from bab12_qlearning import (HALANG, PANAH, TUJUAN,
                             langkah)

torch.manual_seed(12)
random.seed(12)
gamma = 0.9


def jaringan():             # keadaan (16) -> Q (4)
    return nn.Sequential(nn.Linear(16, 32), nn.ReLU(),
                         nn.Linear(32, 4))


net, target = jaringan(), jaringan()
target.load_state_dict(net.state_dict())
opt = torch.optim.Adam(net.parameters(), lr=0.01)
memori = deque(maxlen=2000)     # experience replay
I = torch.eye(16)               # one-hot keadaan
total = 0
for ep in range(1, 301):
    eps = max(0.05, 1 - ep / 150)
    s, selesai, n = 0, False, 0
    while not selesai and n < 100:
        if random.random() < eps:
            a = random.randrange(4)
        else:
            a = int(net(I[s]).argmax())
        s2, r, selesai = langkah(s, a)
        memori.append((s, a, r, s2, selesai))
        s, n, total = s2, n + 1, total + 1
        if len(memori) >= 64:
            b = random.sample(memori, 32)
            S, A, R, S2, D = map(torch.tensor,
                                 zip(*b))
            with torch.no_grad():
                maks = target(I[S2]).max(1)[0]
                y = R + gamma * maks * (~D)
            q = net(I[S]).gather(1, A[:, None])[:, 0]
            loss = ((q - y) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        if total % 50 == 0:    # salin ke target
            target.load_state_dict(net.state_dict())
    if ep % 100 == 0:
        print(f"episode {ep}: eps {eps:.2f},",
              f"langkah episode ini {n}")
with torch.no_grad():
    Q = net(I).numpy()
peta = ["#" if s in HALANG else "T" if s == TUJUAN
        else PANAH[int(np.argmax(Q[s]))]
        for s in range(16)]
for b in range(4):
    print(" ".join(peta[b * 4:b * 4 + 4]))
