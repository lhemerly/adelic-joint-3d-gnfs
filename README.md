# Adelic-Joint-3D: Multi-Skew Archimedean–Ultrametric Root Optimization, Full-GPU Murphy E Rescoring & `B1024*`

**Authors:** Luiz Hemerly & Google Neon  
**Paper:** [`paper/adelic_joint3d_gnfs_paper.pdf`](paper/adelic_joint3d_gnfs_paper.pdf) ([LaTeX source](paper/adelic_joint3d_gnfs_paper.tex))  
**New RSA-1024 Polynomial (`B1024*`):** [`polynomials/B1024_star.poly`](polynomials/B1024_star.poly)

## Highlight: Pareto-Dominating Bai et al.'s 1,000-CPU-Hour `B1024` in 20.59s on a Single T4 GPU

Using a **Mega-Primorial 2D Adelic fiber** ($P_u = 4\cdot 9\cdot 25\cdot 7\cdot 11\cdot 13\cdot 17\cdot 19 = 290{,}990{,}700$, `409.1M` mega-primorial candidates/s, `8.39B` candidates $\equiv 2.44\times 10^{18}$ Euclidean points + `86.5 ms` Top-16,384 GPU exact Murphy $E$), we discovered **`B1024*`** at `(u = -427349706300, v = -118800)` in **`20.59 s`**, strictly dominating `B1024` (Bai et al., *Math. Comp.* 2016) on **both** size and root properties:

| Metric | `B1024` (Bai et al., 1,000 CPU-hrs) | **`B1024*` (Single T4 GPU, `20.59 s`)** | Gain |
| :--- | :---: | :---: | :---: |
| $\log L_2$ (Bai Eq. 2.2) | `91.9027` | **`91.8706`** | **`-0.0322` nats** |
| $\alpha(F)$ ($p \le 2000$) | `-8.1689` | **`-8.2499`** | **`-0.0810` nats** |
| Effective Norm ($\log L_2 + \alpha$) | `83.7338` | **`83.6207`** | **`-0.1131` nats** |
| Murphy $E$ ($B_1{=}B_2{=}10^{11}, A{=}10^{18}$) | `9.1460e-12` | **`9.1706e-12`** | **`+0.269%`** |

## Complete Verified Benchmark Suite (RSA-768 & RSA-1024)

| Experiment | Hardware | Wall Time | Murphy $E$ Gain | Significance / Verification |
| :--- | :--- | :--- | :--- | :--- |
| **50-Poly RSA-768 CPU Shootout** | Xeon 6985P-C (1 core) | `32.4 ms` (**-12%**) | **+5.1%** Narrow / **+7.7%** Wide | 36/50 ($t=+3.26$), 37/50 ($t=+5.34$) |
| **20-Poly RSA-768 Full-GPU Proof** | Colab T4 vs 500 ms CPU | `126.5 ms` vs `797.9 ms` (**6.31×**) | **1.188×** | **20/20** ($t=+17.68$), GPU Murphy $E$ `1.42 ms`, `3.32e-14` parity |
| **20-Poly RSA-1024 Full-GPU Proof** | Colab T4 vs 500 ms CPU | `128.1 ms` vs `801.7 ms` (**6.26×**) | **1.146×** (+2.5% Multi-Skew) | **20/20** ($t=+6.46$), MS `13/20` ($t=+3.55$), `9.01e-15` parity |
| **Vulkan 1.1 Scaling (7.93M cands)** | Radeon RX 6600 XT | `8.48 ms` device | `935.0M` cand/s (**343.8×**) | `verified_slices=1`, exact parity |
| **Raw `B768` (Bai et al. Table 3)** | Colab T4 Full-GPU | `2.06 s` (**9.1× faster** than `CADO`) | **+8.65%** vs prior Vulkan anchor | `(230, 1072, -897)`, `alpha=-7.03`, `1.7e-16` parity |
| **Published `A1024` (Table 4)** | Colab T4 Full-GPU | `2.11 s` | **1.47× (+47%)** | `(417, 3, 0)`, `alpha: -2.23 -> -5.01` |
| **Published `B1024` -> `B1024*`** | Colab T4 Mega-Primorial | `20.59 s` (`409.1M` cand/s) | **Strict Pareto Dominance** | `F(m1,m2) == 5 * RSA-1024` verified |

> **Scope Note:** Adelic-Joint-3D is a constant-factor Stage-1.5/Stage-2 polynomial-selection optimization inside classical GNFS ($L_N[1/3, 1.923]$); it does not alter subexponential scaling or render RSA-1024/RSA-2048 factorable.

## Quick Start

```bash
# Reproduce B1024* (20.59s on NVIDIA T4)
nvcc -O3 -arch=sm_75 -Wno-deprecated-declarations cuda/b1024_moonshot_v2.cu -lcrypto -lm -o b1024_moonshot_v2
./b1024_moonshot_v2

# Reproduce 20-Poly RSA-1024 & RSA-768 Full-GPU Proofs
nvcc -O3 -arch=sm_75 -Wno-deprecated-declarations cuda/adelic_rsa1024_fullgpu.cu -lcrypto -lm -o adelic_rsa1024_fullgpu && ./adelic_rsa1024_fullgpu
nvcc -O3 -arch=sm_75 -Wno-deprecated-declarations cuda/adelic_fullgpu_proof.cu -lcrypto -lm -o adelic_fullgpu_proof && ./adelic_fullgpu_proof
```

## License
MIT License — see [`LICENSE`](LICENSE).
