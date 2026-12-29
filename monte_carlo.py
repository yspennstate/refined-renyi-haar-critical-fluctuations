"""Sample m*Delta_{p,d,m} at p = P(d) for Haar vectors on C^d x C^m x C^d x C^m.

usage: monte_carlo.py d P m samples seed
"""
import ctypes
import json
import os
import sys
import time

if os.name == "nt":   # BelowNormal
    k = ctypes.windll.kernel32
    k.GetCurrentProcess.restype = ctypes.c_void_p
    k.SetPriorityClass(ctypes.c_void_p(k.GetCurrentProcess()), 0x4000)

import numpy as np


def entropy(M, p):
    """Entropy of the normalised p-th power of the reduced state M M* (smaller side)."""
    if M.shape[0] > M.shape[1]:
        M = M.T
    ev = np.linalg.eigvalsh(M @ M.conj().T)
    ev = np.clip(ev, 0, None)
    w = (ev / ev.sum()) ** p
    w /= w.sum()
    w = w[w > 0]
    return float(-(w * np.log(w)).sum())


def defect(psi, d, m, p):
    # psi has axes (A, B, C, O)
    B = psi.transpose(1, 0, 2, 3).reshape(m, -1)
    AB = psi.reshape(d * m, -1)
    BC = psi.transpose(1, 2, 0, 3).reshape(m * d, -1)
    ABC = psi.reshape(-1, m)
    return entropy(AB, p) + entropy(BC, p) - entropy(B, p) - entropy(ABC, p)


d, P, m, n, seed = int(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
rng = np.random.default_rng(seed)
vals = np.empty(n)
t0 = time.time()
for i in range(n):
    psi = rng.standard_normal((d, m, d, m)) + 1j * rng.standard_normal((d, m, d, m))
    vals[i] = m * defect(psi, d, m, P)
mean, var = vals.mean(), vals.var(ddof=1)
c4 = ((vals - mean) ** 4).mean()
print(json.dumps(dict(d=d, p=P, m=m, samples=n, seed=seed, mean=mean, mean_se=(var / n) ** 0.5,
                      variance=var, variance_se=((c4 - var ** 2) / n) ** 0.5,
                      prob_negative=float((vals < 0).mean()),
                      skew=float(((vals - mean) ** 3).mean() / var ** 1.5),
                      excess_kurtosis=float(c4 / var ** 2 - 3), seconds=round(time.time() - t0, 1))))
