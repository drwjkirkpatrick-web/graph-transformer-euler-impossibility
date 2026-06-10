# Backlog: Sibling Proof Targets

These are the remaining proof projects scaffolded from Clifford Pickover's
*The Math Book* index pages. Each has a `~/projects/<slug>/` directory with
standard proof-project structure (THEOREM.md, proof/, empirical/, tests/).

| # | Slug | Gap | Tractability | Empirical Plan | Effort |
|---|---|---|---|---|---|
| 2 | `pigeonhole-attention-collision` | Collision probability lower bound for anisotropic attention queries | Pure linear algebra + concentration | Sample query covariances from trained checkpoints | 2–3 days |
| 3 | `ca-finite-context-barrier` | No fixed-context transformer can simulate Rule 110 for t > C steps | Information-theoretic: light-cone cuts context | Train small transformers on CA; plot accuracy vs t | 4–5 days |
| 4 | `penrose-aperiodicity-barrier` | No finite-state/bounded-context model generates correct infinite Penrose tiling | Group theory: finite-state = ultimately periodic | Test GPT-style on Ammann-bar matching rules | 3–4 days |
| 5 | `relu-frequency-tradeoff` | Depth–width lower bound for approximating K-frequency functions | Ridgelet / spectral bias arguments | Sweep L,W,K on sums of sines; measure spectral recovery | 5–7 days |
| 6 | `birthday-attention-collision` | Anisotropic birthday paradox for non-uniform attention distributions | Concentration on effective dimension | Extract query distributions; measure collision vs bound | 4–5 days |
| 7 | `cantor-approximation-lower-bound` | ReLU network depth lower bound for Cantor function | Total variation + piecewise-linear argument | Fit MLPs to Cantor function; verify scaling law | 5–7 days |
| 8 | `softmax-lyapunov-stability` | Top Lyapunov exponent ≤ 0 for iterated softmax attention | Jacobian spectral radius < 1 on bounded domains | Compute Lyapunov spectra using existing Jacobian code | 5–7 days |

## Pipeline Notes

- All projects use the same toolchain: PyTorch empirical + pytest on Jetson.
- The `neural-network-expressivity` skill (loaded automatically) provides
  templates, tolerance scaling rules, and common pitfall warnings.
- Project #1 proved the scaffolding works end-to-end: theorem → proof →
  empirical → tests → git commit in under one session.
- Recommended next pick: **#2 (pigeonhole-attention-collision)** — shortest
  path to another completed proof paper.
