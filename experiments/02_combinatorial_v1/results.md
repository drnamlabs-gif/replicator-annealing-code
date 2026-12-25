# Replicator Annealing, binary benchmarks

12 fresh instances x 3 seeds per cell; 16 random configs per algorithm tuned on 3 separate instances x 2 seeds ((1+1)-EA: 15; noSel and Random: none to tune). A run stops when it reaches the optimum/reference. Gap = best loss - reference, lower is better. Wilcoxon signed-rank paired over the 12 instances (seed means), Holm-corrected; gap is compared first, evaluations used only if every gap ties. The ablation rows in the first head-to-head table are confounded by separate config draws; prefer the recheck at the end.

## onemax n=100, budget 20000

| algorithm | gap median [IQR] | success | evals used median [IQR] | CPU ms median | us/eval | vs SA | config |
|---|---|---|---|---|---|---|---|
| RA-product | 0 [0, 0] | 100% | 1048 [957, 1302] | 0.30 | 0.267 | worse (evals, p=0.0044) | N=50 alpha=0.7 c0=0.03 cdec=1 ess rho=0.1 R=3 |
| RA-tree | 0 [0, 0] | 100% | 2576 [2395, 2822] | 5.87 | 2.206 | worse (evals, p=0.0039) | N=200 alpha=1 c0=0.1 cdec=1 ess rho=0.3 R=3 |
| RA-prod-noSel | 30 [29.8, 31] | 0% | 20000 [20000, 20000] | 4.56 | 0.232 | worse (gap, p=0.0044) | - |
| RA-prod-noMut | 0 [0, 0] | 100% | 1467 [1424, 1604] | 0.47 | 0.307 | worse (evals, p=0.0044) | N=200 alpha=1 ess rho=0.1 R=3 |
| RA-prod-trunc | 0 [0, 0] | 100% | 740 [673, 950] | 0.22 | 0.293 | worse (evals, p=0.0044) | N=50 alpha=1 tau=0.3 R=3 c0=0.01 cdec=0 |
| RA-tree-noMut | 0 [0, 0] | 100% | 2824 [2617, 2999] | 6.29 | 2.240 | worse (evals, p=0.0039) | N=200 alpha=0.7 ess rho=0.3 R=3 |
| RA-tree-trunc | 0 [0, 0] | 100% | 2520 [2354, 2619] | 8.66 | 3.440 | worse (evals, p=0.0039) | N=50 alpha=0.2 tau=0.3 R=1 c0=0.003 cdec=0 |
| SA | 0 [0, 0] | 100% | 548 [440, 617] | 0.01 | 0.014 | - | t0=0.1 t1=0.1 R=10 |
| (1+1)-EA | 0 [0, 0] | 100% | 536 [466, 667] | 0.05 | 0.092 | n.s. (evals, p=1) | chi=0.5 R=1 |
| GA | 0 [0, 0] | 100% | 1157 [1042, 1314] | 0.65 | 0.560 | worse (evals, p=0.0044) | N=50 tour=5 pc=1 elit=1 R=1 |
| PBIL/UMDA | 0 [0, 0] | 100% | 1151 [1113, 1205] | 0.34 | 0.295 | worse (evals, p=0.0044) | N=100 alpha=1 tau=0.3 R=1 |
| Random | 30 [29, 31] | 0% | 20000 [20000, 20000] | 3.14 | 0.156 | worse (gap, p=0.0044) | - |

## onemax n=500, budget 60000

| algorithm | gap median [IQR] | success | evals used median [IQR] | CPU ms median | us/eval | vs SA | config |
|---|---|---|---|---|---|---|---|
| RA-product | 0 [0, 0] | 100% | 6988 [6623, 7428] | 8.71 | 1.235 | worse (evals, p=0.0044) | N=50 alpha=0.7 c0=0.03 cdec=1 ess rho=0.1 R=3 |
| RA-prod-noSel | 202 [201, 204] | 0% | 60000 [60000, 60000] | 70.07 | 1.170 | worse (gap, p=0.0044) | - |
| RA-prod-noMut | 0 [0, 0] | 100% | 14066 [13824, 14323] | 18.28 | 1.299 | worse (evals, p=0.0044) | N=200 alpha=0.7 ess rho=0.7 R=1 |
| RA-prod-trunc | 0 [0, 0] | 100% | 5081 [4548, 5578] | 6.33 | 1.237 | worse (evals, p=0.0044) | N=50 alpha=1 tau=0.3 R=3 c0=0.01 cdec=0 |
| SA | 0 [0, 0] | 100% | 3644 [3142, 4108] | 0.05 | 0.014 | - | t0=0.1 t1=0.1 R=10 |
| (1+1)-EA | 0 [0, 0] | 100% | 3547 [3128, 4318] | 0.45 | 0.127 | n.s. (evals, p=1) | chi=0.5 R=1 |
| GA | 0 [0, 0] | 100% | 7484 [6957, 8512] | 19.29 | 2.580 | worse (evals, p=0.0044) | N=50 tour=5 pc=1 elit=1 R=1 |
| PBIL/UMDA | 0 [0, 0] | 100% | 5050 [4586, 5440] | 6.05 | 1.212 | worse (evals, p=0.0044) | N=100 alpha=1 tau=0.3 R=1 |
| Random | 202 [200, 205] | 0% | 60000 [60000, 60000] | 43.52 | 0.723 | worse (gap, p=0.0044) | - |

## leadingones n=50, budget 50000

| algorithm | gap median [IQR] | success | evals used median [IQR] | CPU ms median | us/eval | vs SA | config |
|---|---|---|---|---|---|---|---|
| RA-product | 0 [0, 0] | 100% | 3090 [2559, 3882] | 0.52 | 0.173 | worse (evals, p=0.0044) | N=50 alpha=0.7 c0=0.03 cdec=1 ess rho=0.1 R=3 |
| RA-tree | 0 [0, 0] | 100% | 5530 [4266, 6749] | 3.44 | 0.625 | worse (evals, p=0.0039) | N=200 alpha=1 c0=0.1 cdec=1 ess rho=0.3 R=3 |
| RA-prod-noSel | 35 [34, 35] | 0% | 50000 [50000, 50000] | 6.59 | 0.132 | worse (gap, p=0.0044) | - |
| RA-prod-noMut | 0 [0, 0] | 92% | 7502 [6826, 8497] | 1.32 | 0.178 | n.s. (gap, p=0.25) | N=400 alpha=0.7 ess rho=0.3 R=1 |
| RA-prod-trunc | 0 [0, 0] | 100% | 3593 [2911, 5714] | 0.71 | 0.193 | worse (evals, p=0.0044) | N=50 alpha=0.2 tau=0.05 R=1 c0=0.001 cdec=0 |
| RA-tree-noMut | 0 [0, 0] | 94% | 19449 [18526, 20297] | 19.73 | 0.987 | n.s. (gap, p=0.5) | N=100 alpha=0.1 geo b1=50 R=1 |
| RA-tree-trunc | 0 [0, 0] | 100% | 11582 [8742, 14203] | 13.45 | 1.172 | worse (evals, p=0.0039) | N=50 alpha=0.7 tau=0.3 R=1 c0=0.01 cdec=0 |
| SA | 0 [0, 0] | 100% | 1448 [1161, 1614] | 0.02 | 0.017 | - | t0=0.5 t1=0.1 R=10 |
| (1+1)-EA | 0 [0, 0] | 100% | 1282 [1130, 1432] | 0.12 | 0.103 | n.s. (evals, p=1) | chi=0.5 R=1 |
| GA | 0 [0, 0] | 100% | 2966 [2572, 3176] | 1.09 | 0.363 | worse (evals, p=0.0044) | N=50 tour=5 pc=1 elit=1 R=1 |
| PBIL/UMDA | 0 [0, 0] | 100% | 4450 [4093, 4806] | 0.93 | 0.209 | worse (evals, p=0.0044) | N=200 alpha=1 tau=0.05 R=3 |
| Random | 34.5 [33, 35] | 0% | 50000 [50000, 50000] | 4.81 | 0.096 | worse (gap, p=0.0044) | - |

## trap5 n=50, budget 100000

| algorithm | gap median [IQR] | success | evals used median [IQR] | CPU ms median | us/eval | vs SA | config |
|---|---|---|---|---|---|---|---|
| RA-product | 7.5 [6, 8] | 0% | 100000 [100000, 100000] | 17.32 | 0.174 | worse (gap, p=0.0044) | N=50 alpha=0.7 c0=0.03 cdec=1 ess rho=0.1 R=3 |
| RA-tree | 4 [3, 5.25] | 6% | 100000 [100000, 100000] | 53.94 | 0.549 | worse (gap, p=0.0039) | N=800 alpha=0.2 c0=0.1 cdec=1 ess rho=0.2 R=1 |
| RA-prod-noSel | 15 [14, 15] | 0% | 100000 [100000, 100000] | 15.67 | 0.157 | worse (gap, p=0.0044) | - |
| RA-prod-noMut | 8 [7, 8] | 0% | 5400 [5000, 5600] | 1.07 | 0.200 | worse (gap, p=0.0044) | N=200 alpha=1 ess rho=0.1 R=3 |
| RA-prod-trunc | 8 [8, 9] | 0% | 100000 [100000, 100000] | 20.63 | 0.205 | worse (gap, p=0.0044) | N=200 alpha=1 tau=0.05 R=3 c0=0.1 cdec=0 |
| RA-tree-noMut | 8 [7, 8] | 0% | 100000 [100000, 100000] | 69.60 | 0.697 | worse (gap, p=0.0039) | N=400 alpha=0.1 geo b1=50 R=3 |
| RA-tree-trunc | 3 [2, 4] | 0% | 100000 [100000, 100000] | 40.97 | 0.404 | worse (gap, p=0.0073) | N=1600 alpha=0.7 tau=0.05 R=3 c0=0.001 cdec=1 |
| SA | 2 [1, 3] | 3% | 100000 [100000, 100000] | 2.94 | 0.029 | - | t0=2 t1=0.3 R=1 |
| (1+1)-EA | 7 [7, 8] | 0% | 100000 [100000, 100000] | 11.21 | 0.112 | worse (gap, p=0.0044) | chi=3 R=10 |
| GA | 7 [6, 7] | 0% | 100000 [100000, 100000] | 30.61 | 0.306 | worse (gap, p=0.0044) | N=200 tour=5 pc=0.7 elit=5 R=3 |
| PBIL/UMDA | 8 [7, 8] | 0% | 100000 [100000, 100000] | 21.37 | 0.214 | worse (gap, p=0.0044) | N=200 alpha=1 tau=0.05 R=3 |
| Random | 15 [14, 16] | 0% | 100000 [100000, 100000] | 11.51 | 0.115 | worse (gap, p=0.0044) | - |

## maxcut n=24, budget 5000

| algorithm | gap median [IQR] | success | evals used median [IQR] | CPU ms median | us/eval | vs SA | config |
|---|---|---|---|---|---|---|---|
| RA-product | 0.5 [0, 2] | 50% | 4991 [2747, 5000] | 1.18 | 0.248 | worse (gap, p=0.0044) | N=100 alpha=1 c0=0.001 cdec=1 ess rho=0.7 R=3 |
| RA-tree | 0 [0, 0] | 89% | 1329 [1016, 3105] | 0.62 | 0.459 | n.s. (gap, p=0.25) | N=200 alpha=1 c0=0.1 cdec=1 ess rho=0.3 R=3 |
| RA-prod-noSel | 6 [4.75, 6] | 0% | 5000 [5000, 5000] | 1.01 | 0.200 | worse (gap, p=0.0044) | - |
| RA-prod-noMut | 0 [0, 1] | 61% | 3856 [3542, 5000] | 0.88 | 0.220 | worse (gap, p=0.012) | N=50 alpha=0.1 geo b1=100 R=1 |
| RA-prod-trunc | 0 [0, 1] | 67% | 2816 [1114, 5000] | 0.77 | 0.262 | worse (gap, p=0.0049) | N=200 alpha=1 tau=0.05 R=3 c0=0.1 cdec=0 |
| RA-tree-noMut | 0 [0, 0] | 81% | 2742 [1364, 4658] | 1.31 | 0.473 | n.s. (gap, p=0.12) | N=200 alpha=0.7 ess rho=0.3 R=3 |
| RA-tree-trunc | 0 [0, 2] | 53% | 4087 [3043, 5000] | 1.50 | 0.369 | worse (gap, p=0.0073) | N=200 alpha=0.4 tau=0.2 R=1 c0=0.1 cdec=0 |
| SA | 0 [0, 0] | 100% | 378 [206, 981] | 0.01 | 0.027 | - | t0=0.25 t1=0.25 R=3 |
| (1+1)-EA | 0 [0, 0] | 97% | 433 [215, 882] | 0.09 | 0.209 | n.s. (gap, p=1) | chi=2 R=10 |
| GA | 0 [0, 1] | 53% | 3376 [1582, 5000] | 1.04 | 0.304 | worse (gap, p=0.0044) | N=200 tour=5 pc=0.7 elit=5 R=3 |
| PBIL/UMDA | 0 [0, 1] | 64% | 3214 [1166, 5000] | 0.83 | 0.263 | worse (gap, p=0.0044) | N=100 alpha=0.7 tau=0.2 R=3 |
| Random | 6 [5, 6.25] | 3% | 5000 [5000, 5000] | 0.91 | 0.181 | worse (gap, p=0.0044) | - |

## maxcut n=100, budget 50000

| algorithm | gap median [IQR] | success | evals used median [IQR] | CPU ms median | us/eval | vs SA | config |
|---|---|---|---|---|---|---|---|
| RA-product | 7 [4.75, 9] | 3% | 50000 [50000, 50000] | 36.00 | 0.725 | worse (gap, p=0.0044) | N=100 alpha=0.7 c0=0.03 cdec=1 ess rho=0.1 R=3 |
| RA-tree | 5.5 [3, 7.5] | 3% | 50000 [50000, 50000] | 115.63 | 2.125 | worse (gap, p=0.0039) | N=200 alpha=1 c0=0.1 cdec=1 ess rho=0.3 R=3 |
| RA-prod-noSel | 64.5 [62, 68] | 0% | 50000 [50000, 50000] | 34.14 | 0.686 | worse (gap, p=0.0044) | - |
| RA-prod-noMut | 9 [6, 11.2] | 0% | 50000 [50000, 50000] | 35.37 | 0.707 | worse (gap, p=0.0044) | N=200 alpha=0.1 geo b1=100 R=1 |
| RA-prod-trunc | 6 [3.75, 7] | 3% | 50000 [50000, 50000] | 37.88 | 0.755 | worse (gap, p=0.0044) | N=200 alpha=1 tau=0.05 R=3 c0=0.1 cdec=0 |
| RA-tree-noMut | 9 [6, 11] | 0% | 50000 [50000, 50000] | 169.07 | 3.381 | worse (gap, p=0.0039) | N=100 alpha=0.2 ess rho=0.7 R=3 |
| RA-tree-trunc | 10 [7, 12] | 0% | 50000 [50000, 50000] | 203.44 | 4.073 | worse (gap, p=0.0039) | N=50 alpha=0.7 tau=0.3 R=1 c0=0.01 cdec=0 |
| SA | 0 [0, 0] | 81% | 17166 [8946, 35786] | 0.38 | 0.022 | - | t0=0.5 t1=0.1 R=10 |
| (1+1)-EA | 2 [0, 5] | 31% | 50000 [43052, 50000] | 26.00 | 0.536 | worse (gap, p=0.0044) | chi=2 R=3 |
| GA | 7 [3, 10.2] | 3% | 50000 [50000, 50000] | 50.70 | 1.012 | worse (gap, p=0.0044) | N=1600 tour=8 pc=0.9 elit=2 R=1 |
| PBIL/UMDA | 7 [3.75, 10] | 6% | 50000 [50000, 50000] | 37.32 | 0.747 | worse (gap, p=0.0044) | N=50 alpha=0.1 tau=0.2 R=3 |
| Random | 64.5 [61.8, 67] | 0% | 50000 [50000, 50000] | 30.20 | 0.604 | worse (gap, p=0.0044) | - |

## spin2d n=100, budget 50000

| algorithm | gap median [IQR] | success | evals used median [IQR] | CPU ms median | us/eval | vs SA | config |
|---|---|---|---|---|---|---|---|
| RA-product | 6 [4, 8] | 3% | 50000 [50000, 50000] | 14.02 | 0.314 | worse (gap, p=0.0044) | N=800 alpha=1 c0=0.1 cdec=0 ess rho=0.1 R=1 |
| RA-tree | 4 [2, 4] | 14% | 50000 [50000, 50000] | 85.56 | 1.681 | worse (gap, p=0.0039) | N=1600 alpha=1 c0=0.03 cdec=0 geo b1=100 R=1 |
| RA-prod-noSel | 40 [38, 42] | 0% | 50000 [50000, 50000] | 19.17 | 0.390 | worse (gap, p=0.0044) | - |
| RA-prod-noMut | 6 [4, 8] | 0% | 50000 [50000, 50000] | 20.50 | 0.412 | worse (gap, p=0.0044) | N=200 alpha=0.1 geo b1=100 R=1 |
| RA-prod-trunc | 4 [2, 6] | 6% | 50000 [50000, 50000] | 23.11 | 0.451 | worse (gap, p=0.0044) | N=100 alpha=1 tau=0.2 R=3 c0=0.1 cdec=1 |
| RA-tree-noMut | 4 [3.5, 6] | 6% | 50000 [50000, 50000] | 154.48 | 3.085 | worse (gap, p=0.0039) | N=100 alpha=0.2 ess rho=0.7 R=3 |
| RA-tree-trunc | 4 [2, 6] | 3% | 50000 [50000, 50000] | 41.23 | 0.793 | worse (gap, p=0.0039) | N=800 alpha=0.2 tau=0.05 R=1 c0=0.001 cdec=0 |
| SA | 0 [0, 0.5] | 75% | 13829 [4827, 49845] | 0.28 | 0.019 | - | t0=0.5 t1=0.1 R=10 |
| (1+1)-EA | 0 [0, 2] | 67% | 23750 [6086, 50000] | 5.30 | 0.233 | n.s. (gap, p=1) | chi=1 R=3 |
| GA | 4 [2, 4.5] | 0% | 50000 [50000, 50000] | 34.63 | 0.681 | worse (gap, p=0.0044) | N=400 tour=8 pc=1 elit=1 R=3 |
| PBIL/UMDA | 6 [4, 8] | 3% | 50000 [50000, 50000] | 14.78 | 0.309 | worse (gap, p=0.0044) | N=100 alpha=0.7 tau=0.2 R=3 |
| Random | 40 [38, 42] | 0% | 50000 [50000, 50000] | 9.97 | 0.217 | worse (gap, p=0.0044) | - |

## sk n=64, budget 50000

| algorithm | gap median [IQR] | success | evals used median [IQR] | CPU ms median | us/eval | vs SA | config |
|---|---|---|---|---|---|---|---|
| RA-product | 0.722 [0.195, 1.96] | 17% | 50000 [50000, 50000] | 31.62 | 0.713 | worse (gap, p=0.0044) | N=800 alpha=1 c0=0.1 cdec=0 ess rho=0.1 R=1 |
| RA-tree | 0.762 [0.362, 1.16] | 3% | 50000 [50000, 50000] | 67.48 | 1.272 | worse (gap, p=0.0039) | N=400 alpha=1 c0=0.003 cdec=0 ess rho=0.3 R=3 |
| RA-prod-noSel | 11 [10.3, 12] | 0% | 50000 [50000, 50000] | 44.44 | 0.784 | worse (gap, p=0.0044) | - |
| RA-prod-noMut | 1.54 [0.589, 1.99] | 6% | 49400 [46750, 50000] | 49.38 | 1.135 | worse (gap, p=0.0044) | N=200 alpha=0.2 geo b1=50 R=1 |
| RA-prod-trunc | 0.501 [0.239, 0.954] | 11% | 50000 [50000, 50000] | 44.45 | 0.900 | worse (gap, p=0.0044) | N=100 alpha=1 tau=0.2 R=3 c0=0.1 cdec=1 |
| RA-tree-noMut | 0.929 [0.503, 1.33] | 0% | 50000 [50000, 50000] | 108.03 | 2.148 | worse (gap, p=0.0039) | N=100 alpha=0.2 ess rho=0.7 R=3 |
| RA-tree-trunc | 1.08 [0.614, 2.27] | 6% | 50000 [50000, 50000] | 72.53 | 1.466 | worse (gap, p=0.0039) | N=200 alpha=0.4 tau=0.2 R=1 c0=0.1 cdec=0 |
| SA | -0 [0, 0] | 81% | 11818 [4147, 42800] | 0.29 | 0.025 | - | t0=0.25 t1=0.1 R=10 |
| (1+1)-EA | 0.173 [0.0344, 0.393] | 17% | 50000 [50000, 50000] | 42.64 | 0.861 | worse (gap, p=0.0044) | chi=1.5 R=10 |
| GA | 0.437 [0.218, 1.05] | 8% | 50000 [50000, 50000] | 55.17 | 1.110 | worse (gap, p=0.0044) | N=200 tour=5 pc=0.7 elit=5 R=3 |
| PBIL/UMDA | 1.14 [0.519, 1.55] | 8% | 50000 [50000, 50000] | 50.15 | 1.014 | worse (gap, p=0.0044) | N=800 alpha=1 tau=0.05 R=3 |
| Random | 10.7 [9.91, 11.4] | 0% | 50000 [50000, 50000] | 43.59 | 0.878 | worse (gap, p=0.0044) | - |

## nk n=50, budget 50000

| algorithm | gap median [IQR] | success | evals used median [IQR] | CPU ms median | us/eval | vs SA | config |
|---|---|---|---|---|---|---|---|
| RA-product | 1.5 [1.04, 1.79] | 3% | 50000 [50000, 50000] | 14.24 | 0.285 | worse (gap, p=0.0044) | N=50 alpha=0.7 c0=0.03 cdec=1 ess rho=0.1 R=3 |
| RA-tree | 0.371 [0.0581, 0.598] | 19% | 50000 [50000, 50000] | 39.14 | 0.689 | n.s. (gap, p=0.068) | N=1600 alpha=0.7 c0=0.03 cdec=0 geo b1=5 R=1 |
| RA-prod-noSel | 5.84 [5.22, 6.13] | 0% | 50000 [50000, 50000] | 6.76 | 0.138 | worse (gap, p=0.0044) | - |
| RA-prod-noMut | 0.555 [0.0899, 1.14] | 8% | 50000 [50000, 50000] | 9.89 | 0.222 | worse (gap, p=0.014) | N=800 alpha=0.2 ess rho=0.1 R=1 |
| RA-prod-trunc | 0.69 [0.0849, 1.05] | 11% | 50000 [50000, 50000] | 14.67 | 0.307 | worse (gap, p=0.0049) | N=100 alpha=0.4 tau=0.3 R=3 c0=0.01 cdec=0 |
| RA-tree-noMut | 0.556 [0.283, 0.949] | 19% | 50000 [50000, 50000] | 40.48 | 0.831 | worse (gap, p=0.0039) | N=400 alpha=0.1 ess rho=0.2 R=1 |
| RA-tree-trunc | 0.732 [0.504, 0.965] | 8% | 50000 [50000, 50000] | 29.17 | 0.579 | worse (gap, p=0.0073) | N=1600 alpha=0.7 tau=0.3 R=1 c0=0.01 cdec=0 |
| SA | 0.0686 [-0, 0.248] | 39% | 50000 [41668, 50000] | 3.08 | 0.066 | - | t0=1 t1=0.2 R=1 |
| (1+1)-EA | 0.68 [0.329, 1.01] | 14% | 50000 [50000, 50000] | 10.99 | 0.220 | worse (gap, p=0.0044) | chi=1.5 R=10 |
| GA | 0.613 [0.315, 0.886] | 8% | 50000 [50000, 50000] | 19.07 | 0.383 | worse (gap, p=0.0044) | N=200 tour=5 pc=0.7 elit=5 R=3 |
| PBIL/UMDA | 0.682 [0.173, 0.988] | 8% | 50000 [50000, 50000] | 10.32 | 0.210 | worse (gap, p=0.0044) | N=800 alpha=0.2 tau=0.05 R=1 |
| Random | 5.94 [5.38, 6.46] | 0% | 50000 [50000, 50000] | 7.25 | 0.156 | worse (gap, p=0.0044) | - |

## Head-to-head and ablations (first named relative to second; Holm within row)

| comparison | onemax 100 | onemax 500 | leadingones 50 | trap5 50 | maxcut 24 | maxcut 100 | spin2d 100 | sk 64 | nk 50 |
|---|---|---|---|---|---|---|---|---|---|
| selection (vs none), product | better (gap, p=0.0044) | better (gap, p=0.0044) | better (gap, p=0.0044) | better (gap, p=0.0044) | better (gap, p=0.0044) | better (gap, p=0.0044) | better (gap, p=0.0044) | better (gap, p=0.0044) | better (gap, p=0.0044) |
| mutation (vs c=0), product | better (evals, p=0.017) | better (evals, p=0.0044) | n.s. (gap, p=1) | n.s. (gap, p=0.64) | n.s. (gap, p=1) | n.s. (gap, p=0.49) | n.s. (gap, p=1) | n.s. (gap, p=1) | worse (gap, p=0.0044) |
| replicator weights vs truncation, product | worse (evals, p=0.0044) | worse (evals, p=0.0044) | better (evals, p=0.012) | better (gap, p=0.012) | n.s. (gap, p=0.12) | worse (gap, p=0.049) | worse (gap, p=0.049) | n.s. (gap, p=0.12) | worse (gap, p=0.0044) |
| mutation (vs c=0), tree | n.s. (evals, p=0.26) | n/a | n.s. (gap, p=1) | better (gap, p=0.0039) | n.s. (gap, p=1) | better (gap, p=0.0039) | n.s. (gap, p=0.14) | n.s. (gap, p=0.26) | n.s. (gap, p=0.15) |
| replicator weights vs truncation, tree | n.s. (evals, p=0.073) | n/a | better (evals, p=0.0068) | n.s. (gap, p=0.073) | better (gap, p=0.021) | better (gap, p=0.0039) | n.s. (gap, p=0.15) | better (gap, p=0.021) | better (gap, p=0.021) |
| tree vs product inheritance | worse (evals, p=0.0039) | n/a | worse (evals, p=0.0039) | better (gap, p=0.0039) | better (gap, p=0.012) | n.s. (gap, p=0.22) | better (gap, p=0.0039) | n.s. (gap, p=0.22) | better (gap, p=0.0039) |
| RA-product vs PBIL | n.s. (evals, p=1) | worse (evals, p=0.0044) | better (evals, p=0.017) | n.s. (gap, p=0.49) | n.s. (gap, p=0.84) | n.s. (gap, p=1) | n.s. (gap, p=0.91) | n.s. (gap, p=1) | worse (gap, p=0.0078) |
| RA-product vs GA | n.s. (evals, p=1) | better (evals, p=0.0078) | n.s. (evals, p=1) | n.s. (gap, p=0.1) | n.s. (gap, p=1) | n.s. (gap, p=1) | n.s. (gap, p=0.28) | n.s. (gap, p=0.1) | worse (gap, p=0.0044) |
| RA-tree vs GA | worse (evals, p=0.0039) | n/a | worse (evals, p=0.0039) | better (gap, p=0.0039) | better (gap, p=0.039) | n.s. (gap, p=0.33) | n.s. (gap, p=0.32) | n.s. (gap, p=0.33) | n.s. (gap, p=0.33) |
| RA-product vs EA | worse (evals, p=0.0044) | worse (evals, p=0.0044) | worse (evals, p=0.0044) | n.s. (gap, p=0.69) | worse (gap, p=0.021) | worse (gap, p=0.0078) | worse (gap, p=0.0044) | worse (gap, p=0.021) | worse (gap, p=0.0044) |
| RA-tree vs EA | worse (evals, p=0.0039) | n/a | worse (evals, p=0.0039) | better (gap, p=0.0039) | n.s. (gap, p=0.5) | worse (gap, p=0.015) | worse (gap, p=0.0039) | worse (gap, p=0.0039) | n.s. (gap, p=0.1) |

## OneMax scaling: median evaluations to optimum (tuned per n; success in brackets when <100%)

| algorithm | n=50 | n=100 | n=200 | n=400 | exponent of n (log-log fit) |
|---|---|---|---|---|---|
| RA-product | 411 | 900 | 2376 | 7544 | 1.40 |
| RA-tree | 1418 | 2680 | 6248 | n/a | 1.07 |
| SA | 226 | 476 | 1214 | 2898 | 1.24 |
| (1+1)-EA | 226 | 602 | 1284 | 3067 | 1.24 |
| GA | 590 | 1212 | 2528 | 6666 | 1.16 |
| PBIL/UMDA | 708 | 1151 | 1902 | 3806 | 0.80 |

## Free energy F_t (n=12, exact enumeration; annealed b, decreasing c)

frac_up = fraction of generations with F_{t+1} > F_t + 1e-10; 50 repetitions for finite N.

| problem | family | sched | alpha | N | steps | frac_up | max_up | median_final_F_minus_Lmin | rep_frac_with_any_up |
|---|---|---|---|---|---|---|---|---|---|
| nk | product | ess | 0.3 | inf | 80 | 0.0000 | -3.994e-04 | 0.3914 | 0.00 |
| nk | product | ess | 0.3 | 100 | 4000 | 0.3663 | 1.228e-02 | 0.0631 | 0.66 |
| nk | product | ess | 0.3 | 1000 | 4000 | 0.0053 | 3.002e-03 | 0.0005 | 0.26 |
| nk | product | ess | 1 | inf | 80 | 0.0000 | -1.310e-05 | 0.0005 | 0.00 |
| nk | product | ess | 1 | 100 | 4000 | 0.5890 | 9.383e-02 | 0.0637 | 0.70 |
| nk | product | ess | 1 | 1000 | 4000 | 0.1250 | 1.551e-02 | 0.0005 | 0.42 |
| nk | product | geo | 0.3 | inf | 80 | 0.0000 | -9.257e-04 | 0.0145 | 0.00 |
| nk | product | geo | 0.3 | 100 | 4000 | 0.0275 | 1.907e-02 | 0.3588 | 0.92 |
| nk | product | geo | 0.3 | 1000 | 4000 | 0.0005 | 1.364e-03 | 0.3588 | 0.04 |
| nk | product | geo | 1 | inf | 80 | 0.0000 | -3.586e-04 | 0.0036 | 0.00 |
| nk | product | geo | 1 | 100 | 4000 | 0.0478 | 9.363e-02 | 0.3594 | 0.98 |
| nk | product | geo | 1 | 1000 | 4000 | 0.0035 | 1.273e-02 | 0.3594 | 0.24 |
| nk | tree | ess | 0.3 | inf | 80 | 0.0000 | -7.914e-06 | 0.0003 | 0.00 |
| nk | tree | ess | 0.3 | 100 | 4000 | 0.0462 | 4.303e-03 | 0.0003 | 0.10 |
| nk | tree | ess | 0.3 | 1000 | 4000 | 0.0000 | -7.914e-06 | 0.0003 | 0.00 |
| nk | tree | ess | 1 | inf | 80 | 0.0000 | -7.907e-06 | 0.0003 | 0.00 |
| nk | tree | ess | 1 | 100 | 4000 | 0.1608 | 1.108e-01 | 0.0003 | 0.24 |
| nk | tree | ess | 1 | 1000 | 4000 | 0.0000 | -7.907e-06 | 0.0003 | 0.00 |
| nk | tree | geo | 0.3 | inf | 80 | 0.0000 | -2.139e-04 | 0.0021 | 0.00 |
| nk | tree | geo | 0.3 | 100 | 4000 | 0.0265 | 4.080e-02 | 0.0021 | 0.90 |
| nk | tree | geo | 0.3 | 1000 | 4000 | 0.0005 | 2.211e-04 | 0.0021 | 0.04 |
| nk | tree | geo | 1 | inf | 80 | 0.0000 | -2.138e-04 | 0.0021 | 0.00 |
| nk | tree | geo | 1 | 100 | 4000 | 0.0663 | 4.168e-01 | 0.3620 | 0.98 |
| nk | tree | geo | 1 | 1000 | 4000 | 0.0020 | 1.476e-02 | 0.0021 | 0.16 |
| sk | product | ess | 0.3 | inf | 80 | 0.0000 | 3.553e-15 | 2.7001 | 0.00 |
| sk | product | ess | 0.3 | 100 | 4000 | 0.0950 | 3.542e-02 | 0.0006 | 0.68 |
| sk | product | ess | 0.3 | 1000 | 4000 | 0.0393 | 1.259e-02 | 0.0006 | 0.72 |
| sk | product | ess | 1 | inf | 80 | 0.0000 | 3.553e-15 | 0.0006 | 0.00 |
| sk | product | ess | 1 | 100 | 4000 | 0.2288 | 3.366e-02 | 0.0006 | 0.38 |
| sk | product | ess | 1 | 1000 | 4000 | 0.0905 | 2.786e-02 | 0.0006 | 0.16 |
| sk | product | geo | 0.3 | inf | 80 | 0.0000 | -4.355e-03 | 0.0248 | 0.00 |
| sk | product | geo | 0.3 | 100 | 4000 | 0.0050 | 5.006e-03 | 0.0179 | 0.34 |
| sk | product | geo | 0.3 | 1000 | 4000 | 0.0000 | -4.512e-04 | 0.0166 | 0.00 |
| sk | product | geo | 1 | inf | 80 | 0.0000 | -1.100e-03 | 0.0072 | 0.00 |
| sk | product | geo | 1 | 100 | 4000 | 0.0625 | 1.061e-01 | 0.0425 | 1.00 |
| sk | product | geo | 1 | 1000 | 4000 | 0.0022 | 2.308e-03 | 0.0138 | 0.18 |
| sk | tree | ess | 0.3 | inf | 80 | 0.0000 | -1.512e-04 | 0.1793 | 0.00 |
| sk | tree | ess | 0.3 | 100 | 4000 | 0.0120 | 6.056e-03 | 0.0004 | 0.08 |
| sk | tree | ess | 0.3 | 1000 | 4000 | 0.0158 | 2.113e-03 | 0.0004 | 0.06 |
| sk | tree | ess | 1 | inf | 80 | 0.0000 | -1.446e-05 | 0.0006 | 0.00 |
| sk | tree | ess | 1 | 100 | 4000 | 0.0408 | 7.431e-02 | 0.0004 | 0.30 |
| sk | tree | ess | 1 | 1000 | 4000 | 0.0003 | 1.035e-06 | 0.0004 | 0.02 |
| sk | tree | geo | 0.3 | inf | 80 | 0.0000 | -4.069e-04 | 0.1679 | 0.00 |
| sk | tree | geo | 0.3 | 100 | 4000 | 0.0297 | 6.946e-02 | 0.0153 | 0.88 |
| sk | tree | geo | 0.3 | 1000 | 4000 | 0.0008 | 3.328e-03 | 0.0386 | 0.06 |
| sk | tree | geo | 1 | inf | 80 | 0.0000 | -4.795e-04 | 0.0153 | 0.00 |
| sk | tree | geo | 1 | 100 | 4000 | 0.0570 | 3.000e-01 | 0.0195 | 1.00 |
| sk | tree | geo | 1 | 1000 | 4000 | 0.0022 | 3.061e-02 | 0.0102 | 0.16 |

## Ablation recheck: 40 configs, identical config list for all RA variants and PBIL, 12 new instances x 3 seeds

Added after seeing the first tables, because the first ablation gave each variant its own random config draw. Cells: mean gap (median; success).

| algorithm | trap5 50 | spin2d 100 | nk 50 | maxcut 100 |
|---|---|---|---|---|
| RA-product | 8.28 (8.00; 0%) [N=50 alpha=0.7 c0=0.03 cdec=1 ess rho=0.1 R=1] | 4.22 (4.00; 8%) [N=200 alpha=0.7 c0=0.1 cdec=0 geo b1=10 R=3] | 0.62 (0.52; 11%) [N=400 alpha=0.1 c0=0.03 cdec=0 geo b1=100 R=1] | 7.61 (8.00; 3%) [N=50 alpha=0.7 c0=0.1 cdec=1 geo b1=5 R=1] |
| RA-tree | 4.17 (4.00; 8%) [N=800 alpha=0.2 c0=0.01 cdec=0 ess rho=0.3 R=1] | 1.56 (2.00; 39%) [N=1600 alpha=1 c0=0.003 cdec=1 ess rho=0.5 R=1] | 0.56 (0.41; 6%) [N=1600 alpha=1 c0=0.003 cdec=1 ess rho=0.5 R=1] | n/a |
| RA-prod-noMut | 8.67 (9.00; 0%) [N=100 alpha=1 ess rho=0.3 R=3] | 5.17 (6.00; 6%) [N=100 alpha=0.2 geo b1=20 R=3] | 0.88 (0.82; 3%) [N=200 alpha=0.1 geo b1=5 R=1] | 7.25 (7.00; 0%) [N=100 alpha=0.2 geo b1=20 R=3] |
| RA-prod-trunc | 9.61 (10.00; 0%) [N=100 alpha=1 tau=0.2 R=3 c0=0.003 cdec=0] | 2.50 (2.00; 28%) [N=50 alpha=1 tau=0.3 R=3 c0=0.03 cdec=0] | 0.67 (0.60; 3%) [N=800 alpha=0.7 tau=0.1 R=3 c0=0.001 cdec=0] | 7.47 (6.00; 6%) [N=200 alpha=0.2 tau=0.05 R=1 c0=0.1 cdec=1] |
| RA-tree-trunc | 1.92 (2.00; 19%) [N=1600 alpha=0.2 tau=0.1 R=1 c0=0.01 cdec=0] | 3.33 (4.00; 14%) [N=50 alpha=1 tau=0.3 R=3 c0=0.03 cdec=0] | 0.47 (0.37; 14%) [N=200 alpha=0.7 tau=0.2 R=3 c0=0.1 cdec=0] | n/a |
| SA | 2.22 (2.00; 6%) [t0=2 t1=0.3 R=1] | 0.56 (0.00; 72%) [t0=0.5 t1=0.05 R=10] | 0.14 (0.05; 33%) [t0=1 t1=0.05 R=10] | 0.39 (0.00; 69%) [t0=0.5 t1=0.05 R=10] |
| PBIL/UMDA | 9.69 (10.00; 0%) [N=100 alpha=1 tau=0.2 R=3] | 4.06 (4.00; 8%) [N=50 alpha=1 tau=0.3 R=3] | 0.76 (0.77; 6%) [N=200 alpha=0.7 tau=0.3 R=3] | 6.78 (6.00; 3%) [N=200 alpha=0.7 tau=0.1 R=3] |

| comparison (first relative to second; Holm within row) | trap5 50 | spin2d 100 | nk 50 | maxcut 100 |
|---|---|---|---|---|
| mutation (vs c=0), product | n.s. (gap, p=0.53) | n.s. (gap, p=0.067) | better (gap, p=0.0098) | n.s. (gap, p=0.64) |
| replicator weights vs truncation, product | better (gap, p=0.002) | worse (gap, p=0.045) | n.s. (gap, p=1) | n.s. (gap, p=1) |
| replicator weights vs truncation, tree | worse (gap, p=0.0015) | better (gap, p=0.0098) | n.s. (gap, p=0.27) | n/a |
| tree vs product inheritance | better (gap, p=0.0015) | better (gap, p=0.0015) | n.s. (gap, p=0.57) | n/a |
| RA-product vs PBIL | better (gap, p=0.0039) | n.s. (gap, p=1) | n.s. (gap, p=0.9) | n.s. (gap, p=0.9) |
| RA-product vs SA | worse (gap, p=0.002) | worse (gap, p=0.002) | worse (gap, p=0.002) | worse (gap, p=0.002) |
| RA-tree vs SA | worse (gap, p=0.0029) | worse (gap, p=0.016) | worse (gap, p=0.0029) | n/a |
