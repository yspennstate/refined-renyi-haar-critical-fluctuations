# Gaussian fluctuations at the first strong subadditivity violation for refined Rényi entropy

Paper: [critical-fluctuations.pdf](critical-fluctuations.pdf)

Yitzchak Shmalo

For a Haar random pure state on four systems of dimensions d, m, d, m, the strong subadditivity
defect of the refined Rényi entropies changes sign, as m grows, at one order P(d). The paper
finds the fluctuations of the defect there: m times the defect has a normal limit, the
probability of a violation at P(d) tends to one half, and the first violating order of the state
has a normal limit law on the scale 1/m.

- `critical-fluctuations.pdf`, with source `critical-fluctuations.tex` and figures `fig-*.tex`
- `certify_variance.py`: interval enclosure of the limiting variance for d = 2 (standard library)
- `check_series.py`: the values in Table 1 (NumPy, SciPy)
- `monte_carlo.py d P m samples seed`: samples of m times the defect; `mc.jsonl` records the runs
  at m = 16 and m = 48
- `figures.py sample`, then `figures.py plot`: the data (`samples.npz`, `window.npz`) and the two
  figures

Build the paper with three runs of `pdflatex critical-fluctuations.tex`.
