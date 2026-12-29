"""Data and vector figures for the paper.

figures.py sample   draws Haar states; stores m*Delta at p = P(2) and the fraction negative at P(2)+s/m
figures.py plot     writes fig-histogram.pdf and fig-window.pdf
"""
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
P = 4.188812110056119
VAR = 4.046421290656909
SLOPE = -0.038006075243
INDEPENDENT = 9.117710893      # variance if the four cuts were uncorrelated
SIZES = [(16, 20000, 11), (48, 6000, 12), (128, 1200, 13)]


def spectra(psi, d, m, np):
    """Eigenvalues of the four reduced states AB, BC, B, ABC, each normalised to sum one."""
    mats = (psi.reshape(d * m, -1), psi.transpose(1, 2, 0, 3).reshape(m * d, -1),
            psi.transpose(1, 0, 2, 3).reshape(m, -1), psi.reshape(-1, m).T)
    out = []
    for M in mats:
        ev = np.clip(np.linalg.eigvalsh(M @ M.conj().T), 1e-300, None)
        out.append(ev / ev.sum())
    return out


def defect_from(sp, ps, np):
    """Delta_p = S(AB) + S(BC) - S(B) - S(ABC) for every order p in the array ps."""
    total = 0.0
    for sign, ev in zip((1, 1, -1, -1), sp):
        lw = np.outer(ps, np.log(ev))
        lw -= lw.max(axis=1, keepdims=True)
        w = np.exp(lw)
        w /= w.sum(axis=1, keepdims=True)
        total = total - sign * np.sum(w * np.log(np.where(w > 0, w, 1.0)), axis=1)
    return total


def sample():
    if os.name == "nt":   # BelowNormal
        import ctypes
        k = ctypes.windll.kernel32
        k.GetCurrentProcess.restype = ctypes.c_void_p
        k.SetPriorityClass(ctypes.c_void_p(k.GetCurrentProcess()), 0x4000)
    import numpy as np
    d = 2
    s = np.arange(-100, 101, 25.0)
    vals, win = {}, {"s": s}
    for m, n, seed in SIZES:
        rng = np.random.default_rng(seed)
        ps = np.concatenate(([P], P + s / m))
        use = ps > 0.3
        v = np.empty(n)
        neg = np.zeros(len(s))
        for i in range(n):
            psi = rng.standard_normal((d, m, d, m)) + 1j * rng.standard_normal((d, m, d, m))
            D = np.full(len(ps), np.nan)
            D[use] = defect_from(spectra(psi, d, m, np), ps[use], np)
            v[i] = m * D[0]
            neg += D[1:] < 0
        key = "m%d" % m
        vals[key] = v
        win[key] = np.where(use[1:], neg / n, np.nan)
        print(m, n, "var", round(float(v.var(ddof=1)), 4), "mean", round(float(v.mean()), 4),
              np.round(win[key], 3).tolist(), flush=True)
    np.savez_compressed(os.path.join(HERE, "samples.npz"), **vals)
    np.savez_compressed(os.path.join(HERE, "window.npz"), **win)


def path(points, fx, fy):
    return " -- ".join("(%.3f,%.3f)" % (fx(a), fy(b)) for a, b in points)


def axes(out, xticks, yticks, fx, fy, x0, x1, y0, y1, xlabel, ylabel):
    out.append(r"\draw[line width=.4pt] (%.3f,%.3f) -- (%.3f,%.3f);" % (fx(x0), fy(y0), fx(x1), fy(y0)))
    out.append(r"\draw[line width=.4pt] (%.3f,%.3f) -- (%.3f,%.3f);" % (fx(x0), fy(y0), fx(x0), fy(y1)))
    for t in xticks:
        out.append(r"\draw[line width=.4pt] (%.3f,%.3f) -- ++(0,-.07) node[below] {\footnotesize $%g$};"
                   % (fx(t), fy(y0), t))
    for t in yticks:
        out.append(r"\draw[line width=.4pt] (%.3f,%.3f) -- ++(-.07,0) node[left] {\footnotesize $%g$};"
                   % (fx(x0), fy(t), t))
    out.append(r"\node[below] at (%.3f,%.3f) {\footnotesize %s};" % (fx((x0 + x1) / 2), fy(y0) - 0.45, xlabel))
    out.append(r"\node[rotate=90,above] at (%.3f,%.3f) {\footnotesize %s};"
               % (fx(x0) - 0.85, fy((y0 + y1) / 2), ylabel))


def plot():
    import numpy as np
    data = np.load(os.path.join(HERE, "samples.npz"))
    win = np.load(os.path.join(HERE, "window.npz"))
    sd = math.sqrt(VAR)
    head = [r"\definecolor{mid}{RGB}{196,106,43}", r"\definecolor{pale}{RGB}{185,201,211}",
            r"\definecolor{leaf}{RGB}{79,127,50}", r"\begin{tikzpicture}[x=1cm,y=1cm]"]

    def normal(x, var):
        return math.exp(-x * x / (2 * var)) / math.sqrt(2 * math.pi * var)

    # density of m*Delta: histogram at m=128 against the two normal laws
    fx, fy = (lambda v: (v + 7) * 10.4 / 14), (lambda v: v * 4.6 / 0.30)
    out = list(head)
    edges = np.linspace(-7, 7, 29)
    height, _ = np.histogram(data["m128"], bins=edges, density=True)
    for a, b, h in zip(edges[:-1], edges[1:], height):
        if h > 0:
            out.append(r"\filldraw[fill=pale,draw=white,line width=.3pt] (%.3f,0) rectangle (%.3f,%.3f);"
                       % (fx(a), fx(b), fy(h)))
    xs = np.linspace(-7, 7, 141)
    out.append(r"\draw[ink,line width=1pt] %s;" % path([(v, normal(v, VAR)) for v in xs], fx, fy))
    out.append(r"\draw[mid,line width=.8pt,dashed] %s;"
               % path([(v, normal(v, INDEPENDENT)) for v in xs], fx, fy))
    axes(out, range(-6, 7, 2), (0.0, 0.1, 0.2, 0.3), fx, fy, -7, 7, 0, 0.30,
         r"$m\,\Delta_{P(2),2,m}$", "density")
    out += [r"\filldraw[fill=pale,draw=white] (.35,4.32) rectangle (.85,4.50);",
            r"\node[right] at (.9,4.41) {\footnotesize samples, $m=128$};",
            r"\draw[ink,line width=1pt] (.35,3.91) -- (.85,3.91);",
            r"\node[right] at (.9,3.91) {\footnotesize limit, variance $\sigma_2^2$};",
            r"\draw[mid,line width=.8pt,dashed] (.35,3.41) -- (.85,3.41);",
            r"\node[right] at (.9,3.41) {\footnotesize cuts uncorrelated};", r"\end{tikzpicture}"]
    open(os.path.join(HERE, "fig-histogram.tex"), "w", encoding="utf-8").write("\n".join(out) + "\n")

    # probability of a violation at P(2)+s/m
    fx, fy = (lambda v: (v + 110) * 10.4 / 220), (lambda v: v * 4.6)
    out = list(head)
    xs = np.linspace(-110, 110, 111)
    out.append(r"\draw[ink,line width=1pt] %s;" % path(
        [(v, 0.5 * (1 + math.erf(v * abs(SLOPE) / sd / math.sqrt(2)))) for v in xs], fx, fy))
    marks = {16: r"\draw[mid,line width=.7pt] (%.3f,%.3f) ++(-.08,-.08) rectangle ++(.16,.16);",
             48: r"\draw[ink,line width=.7pt] (%.3f,%.3f) circle (.09);",
             128: r"\draw[leaf,line width=.7pt] (%.3f,%.3f) ++(-.1,-.07) -- ++(.2,0) -- ++(-.1,.17) -- cycle;"}
    for m, mark in marks.items():
        for s, v in zip(win["s"], win["m%d" % m]):
            if np.isfinite(v):
                out.append(mark % (fx(s), fy(v)))
    axes(out, (-100, -50, 0, 50, 100), (0.0, 0.25, 0.5, 0.75, 1.0), fx, fy, -110, 110, 0, 1.0,
         r"$s$, where $p=P(2)+s/m$", r"$\mathbb P\{\Delta_{p,2,m}<0\}$")
    out += [r"\draw[ink,line width=1pt] (.35,4.45) -- (.85,4.45);",
            r"\node[right] at (.9,4.45) {\footnotesize limit $\Phi(s\,|G_2'(P(2))|/\sigma_2)$};"]
    for k, m in enumerate((16, 48, 128)):
        y = 3.98 - 0.45 * k
        out.append(marks[m] % (0.6, y))
        out.append(r"\node[right] at (.9,%.3f) {\footnotesize $m=%d$};" % (y, m))
    out.append(r"\end{tikzpicture}")
    open(os.path.join(HERE, "fig-window.tex"), "w", encoding="utf-8").write("\n".join(out) + "\n")


if __name__ == "__main__":
    {"sample": sample, "plot": plot}[sys.argv[1]]()
