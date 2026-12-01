# Adelic-Joint-3D: Multi-Skew Archimedean–Ultrametric Free-Energy Root Optimization & Full-GPU Murphy E Rescoring for GNFS

**Author:** Luiz Hemerly  
**Paper:** [`paper/adelic_joint3d_gnfs_paper.pdf`](paper/adelic_joint3d_gnfs_paper.pdf) ([LaTeX source](paper/adelic_joint3d_gnfs_paper.tex))

## Overview

**Adelic-Joint-3D** reformulates Stage-2 General Number Field Sieve (GNFS) polynomial root optimization on an **Adelic Primorial-Fiber surface** by locking exact $p^2$-lifted local ground states modulo $P \in \{36, 180\}$ via the Chinese Remainder Theorem (CRT) and sieving strictly along $u = U_{\mathrm{crt}}(v, w) + k_u P$.

Because the fiber compresses each sieve line to 33–121 slots (132–484 bytes), the entire 3D quadratic rotation sieve ($w \neq 0$) fits inside ~2 KB of GPU workgroup shared memory. Pairing this with **Multi-Skew joint free-energy scoring** and a **Full-GPU exact Dickman-$\rho$ Murphy $E$ rescoring kernel** eliminates the ~190 ms single-threaded host rescoring bottleneck.

## Key Verified Results (RSA-768 Degree-6)

| Experiment | Hardware | Wall Time | Murphy $E$ Gain | Significance / Verification |
| :--- | :--- | :--- | :--- | :--- |
| **50-Poly CPU Paired Shootout** | Xeon 6985P-C (1 core) | `32.4 ms` (**-12%**) | **+5.1%** vs Narrow / **+7.7%** vs Wide | 36/50 ($t=+3.26$), 37/50 ($t=+5.34$) |
| **20-Poly Full-GPU Proof** (17.3M cands + Top-256 GPU Murphy $E$) | Colab T4 vs 500 ms CPU | `126.5 ms` vs `797.9 ms` (**6.31× faster**) | **1.188×** (`2.207e-15` vs `1.858e-15`) | **20/20 wins** ($t=+17.68$), GPU Murphy $E$ `1.42 ms`, `3.32e-14` parity, `20/20` `BIGNUM` |
| **20-Poly Multi-Skew Ablation** (1.08M cands, equal time) | Colab T4 | Equal time | **+6.3%** vs Fixed-$s_0$ | 14/20 wins ($t=+4.74$, $p \approx 1.4\times 10^{-4}$) |
| **Vulkan 1.1 Scaling** (7.93M cands) | Radeon RX 6600 XT | `8.48 ms` device | `935.0M` cand/s (**343.8×** vs 1-core CPU) | `verified_slices=1`, exact parity |
| **Raw `B768` (Bai et al. Table 3)** | Colab T4 Full-GPU | `2.06 s` (**9.1× faster** than 18.80 s `CADO-NFS`) | **+8.65%** over prior Vulkan anchor (`alpha=-7.03`) | `(230, 1072, -897)`, `1.7e-16` GPU/CPU parity |

> **Scope Note:** Adelic-Joint-3D is a constant-factor Stage-1.5/Stage-2 polynomial-selection optimization inside classical GNFS ($L_N[1/3, 1.923]$); it does not alter subexponential scaling or threaten RSA-1024/RSA-2048.

## Quick Start

### CUDA (Full-GPU 20-Poly Proof & Raw A768/B768)
```bash
nvcc -O3 -arch=sm_75 -Wno-deprecated-declarations cuda/adelic_fullgpu_proof.cu -lcrypto -lm -o adelic_fullgpu_proof
./adelic_fullgpu_proof

nvcc -O3 -arch=sm_75 -Wno-deprecated-declarations cuda/adelic_a768_b768_exact.cu -lcrypto -lm -o adelic_a768_b768_exact
./adelic_a768_b768_exact
```

### CPU Paired Shootout
```bash
gcc -O3 -march=native cpu/gnfs_sota_tournament.c -lcrypto -lm -o gnfs_sota_tournament
./gnfs_sota_tournament --prefilter-shootout
```

### Vulkan 1.1 Compute Shader
```bash
glslangValidator -V vulkan/adelic_joint3d.comp -o adelic_joint3d.spv
gcc -O3 vulkan/vulkan_adelic_host.c -lvulkan -lm -o vulkan_adelic_host
```

## License
MIT License — see [`LICENSE`](LICENSE).
