# Replicator Annealing (RA), continuous and neural-network tests

## A. Continuous problems
Setup: 1000*d function evaluations (RA +1 for the final mean). Initial distribution N(0, 9 I); optimum uniform in [-3,3]^d per seed; the ellipsoid (condition 1e6) is randomly rotated. Each method got 8 configurations x 3 tuning seeds per (problem, d), Random none; then 15 fresh seeds. GD/Adam: 1 gradient charged as 3 evaluations (333*d gradients), start at 0, no restarts. CMA-ES stops at 1e-14 (reported as <1e-10). Metric: best loss found, median [Q1, Q3].
RA's grid was chosen after an exploratory sweep on seeds 900-903; baseline grids were set without such a sweep, which favours RA.

| problem | d | RA-full | RA-diag | CMA-ES | DE | SA | (1+1)-ES | Random | GD | Adam |
|---|---|---|---|---|---|---|---|---|---|---|
| sphere | 10 | <1e-10 [<1e-10, 1.9e-07] | <1e-10 [<1e-10, <1e-10] | <1e-10 [<1e-10, <1e-10] | <1e-10 [<1e-10, <1e-10] | 1.6e-08 [1.4e-08, 2.4e-08] | <1e-10 [<1e-10, <1e-10] | 1.0e+01 [8.9e+00, 1.1e+01] | <1e-10 [<1e-10, <1e-10] | <1e-10 [<1e-10, <1e-10] |
| ellipsoid | 10 | <1e-10 [<1e-10, <1e-10] | 9.4e+02 [3.9e+02, 1.5e+03] | <1e-10 [<1e-10, <1e-10] | 3.8e+00 [2.2e+00, 1.4e+01] | 1.9e+02 [1.3e+02, 6.8e+02] | 1.9e+02 [9.3e+01, 3.6e+02] | 5.3e+04 [3.1e+04, 6.0e+04] | 1.6e+03 [1.1e+03, 2.1e+03] | 4.7e+00 [4.1e+00, 9.0e+00] |
| rosenbrock | 10 | 4.2e+00 [3.9e+00, 5.2e+00] | 6.3e+00 [6.1e+00, 6.4e+00] | <1e-10 [<1e-10, <1e-10] | 9.7e-02 [6.2e-05, 1.1e+00] | 1.4e+00 [1.1e+00, 4.1e+00] | 1.4e+00 [1.1e+00, 1.9e+00] | 2.2e+03 [1.7e+03, 2.6e+03] | 5.7e+00 [4.7e+00, 6.6e+00] | <1e-10 [<1e-10, 3.5e-07] |
| rastrigin | 10 | 4.0e+00 [3.5e+00, 5.5e+00] | 9.9e-01 [6.3e-02, 1.5e+00] | 2.0e+00 [1.0e+00, 2.2e+00] | 9.9e-01 [5.0e-01, 1.5e+00] | 3.6e+01 [2.9e+01, 4.5e+01] | 4.4e+01 [3.5e+01, 5.7e+01] | 6.9e+01 [6.2e+01, 7.2e+01] | 3.0e+01 [2.9e+01, 3.7e+01] | 3.0e+01 [2.9e+01, 3.7e+01] |
| ackley | 10 | 1.3e-08 [8.2e-09, 2.1e-08] | <1e-10 [<1e-10, <1e-10] | <1e-10 [<1e-10, <1e-10] | 1.9e-09 [1.4e-09, 3.4e-09] | 6.8e+00 [5.7e+00, 7.1e+00] | 2.8e+00 [1.8e+00, 4.9e+00] | 5.3e+00 [5.1e+00, 5.5e+00] | 5.0e-01 [3.8e-01, 6.1e-01] | 5.7e+00 [5.6e+00, 6.1e+00] |
| step | 10 | <1e-10 [<1e-10, <1e-10] | <1e-10 [<1e-10, <1e-10] | <1e-10 [<1e-10, <1e-10] | <1e-10 [<1e-10, 3.1e-02] | <1e-10 [<1e-10, <1e-10] | <1e-10 [<1e-10, <1e-10] | 1.0e+01 [8.4e+00, 1.2e+01] | 3.2e+01 [2.5e+01, 3.3e+01] | 3.2e+01 [2.5e+01, 3.3e+01] |
| sphere | 30 | 1.6e-09 [8.2e-10, 4.6e-09] | <1e-10 [<1e-10, <1e-10] | <1e-10 [<1e-10, <1e-10] | <1e-10 [<1e-10, <1e-10] | 8.8e-08 [8.4e-08, 9.6e-08] | <1e-10 [<1e-10, <1e-10] | 1.0e+02 [9.5e+01, 1.0e+02] | <1e-10 [<1e-10, <1e-10] | <1e-10 [<1e-10, <1e-10] |
| ellipsoid | 30 | 4.7e-02 [2.0e-02, 1.6e-01] | 1.0e+04 [6.1e+03, 1.4e+04] | <1e-10 [<1e-10, <1e-10] | 2.3e+03 [1.7e+03, 3.3e+03] | 1.3e+03 [6.6e+02, 1.5e+03] | 1.6e+03 [1.3e+03, 1.9e+03] | 1.3e+06 [1.1e+06, 1.4e+06] | 1.4e+03 [1.1e+03, 1.6e+03] | 3.2e+00 [2.8e+00, 7.7e+00] |
| rosenbrock | 30 | 2.6e+01 [2.6e+01, 2.7e+01] | 2.6e+01 [2.6e+01, 2.7e+01] | 5.4e-01 [1.5e-01, 8.1e-01] | 2.4e+01 [2.4e+01, 2.8e+01] | 1.7e+01 [1.5e+01, 1.9e+01] | 1.9e+01 [1.8e+01, 2.0e+01] | 8.3e+04 [7.3e+04, 9.4e+04] | 2.1e+01 [1.3e+01, 2.3e+01] | <1e-10 [<1e-10, 2.0e+00] |
| rastrigin | 30 | 1.3e+01 [9.3e+00, 1.7e+01] | 8.0e+00 [5.5e+00, 1.0e+01] | 1.3e+01 [1.1e+01, 1.5e+01] | 7.9e+01 [6.8e+01, 9.2e+01] | 1.2e+02 [1.0e+02, 1.4e+02] | 8.3e+01 [6.9e+01, 9.6e+01] | 3.4e+02 [3.4e+02, 3.4e+02] | 8.4e+01 [7.5e+01, 8.8e+01] | 8.4e+01 [7.5e+01, 8.8e+01] |
| ackley | 30 | 2.6e-04 [1.0e-04, 1.2e-03] | <1e-10 [<1e-10, <1e-10] | <1e-10 [<1e-10, <1e-10] | 1.2e-09 [8.3e-10, 1.5e-09] | 7.3e+00 [7.1e+00, 7.4e+00] | 5.1e+00 [4.3e+00, 5.2e+00] | 7.8e+00 [7.7e+00, 8.0e+00] | 5.4e+00 [5.3e+00, 5.6e+00] | 5.3e+00 [5.2e+00, 5.5e+00] |
| step | 30 | <1e-10 [<1e-10, <1e-10] | <1e-10 [<1e-10, <1e-10] | <1e-10 [<1e-10, <1e-10] | <1e-10 [<1e-10, <1e-10] | <1e-10 [<1e-10, <1e-10] | <1e-10 [<1e-10, <1e-10] | 9.9e+01 [9.5e+01, 1.0e+02] | 7.9e+01 [7.4e+01, 8.4e+01] | 7.9e+01 [7.4e+01, 8.4e+01] |

Solved (<1e-6) out of 15:

| problem | d | RA-full | RA-diag | CMA-ES | DE | SA | (1+1)-ES | Random | GD | Adam |
|---|---|---|---|---|---|---|---|---|---|---|
| sphere | 10 | 12 | 15 | 15 | 15 | 15 | 15 | 0 | 15 | 15 |
| ellipsoid | 10 | 15 | 0 | 15 | 0 | 0 | 0 | 0 | 0 | 0 |
| rosenbrock | 10 | 0 | 0 | 15 | 3 | 0 | 0 | 0 | 0 | 12 |
| rastrigin | 10 | 0 | 2 | 0 | 3 | 0 | 0 | 0 | 0 | 0 |
| ackley | 10 | 14 | 15 | 14 | 15 | 3 | 2 | 0 | 0 | 0 |
| step | 10 | 14 | 13 | 15 | 11 | 15 | 15 | 0 | 0 | 0 |
| sphere | 30 | 15 | 15 | 15 | 15 | 15 | 15 | 0 | 15 | 15 |
| ellipsoid | 30 | 0 | 0 | 15 | 0 | 0 | 0 | 0 | 0 | 0 |
| rosenbrock | 30 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 10 |
| rastrigin | 30 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| ackley | 30 | 0 | 13 | 15 | 15 | 0 | 0 | 0 | 0 | 0 |
| step | 30 | 15 | 14 | 13 | 14 | 15 | 15 | 0 | 0 | 0 |

Mann-Whitney two-sided vs CMA-ES (losses clipped at 1e-10, uncorrected):

- sphere d=10: RA-full worse (p=0.018); RA-diag tie (p=0.35)
- ellipsoid d=10: RA-full tie (p=1); RA-diag worse (p=6.9e-07)
- rosenbrock d=10: RA-full worse (p=6.9e-07); RA-diag worse (p=6.9e-07)
- rastrigin d=10: RA-full worse (p=7.9e-05); RA-diag BETTER (p=0.015)
- ackley d=10: RA-full worse (p=2.2e-05); RA-diag tie (p=0.35)
- step d=10: RA-full tie (p=0.35); RA-diag tie (p=0.16)
- sphere d=30: RA-full worse (p=6.9e-07); RA-diag tie (p=1)
- ellipsoid d=30: RA-full worse (p=6.9e-07); RA-diag worse (p=6.9e-07)
- rosenbrock d=30: RA-full worse (p=3.4e-06); RA-diag worse (p=3.4e-06)
- rastrigin d=30: RA-full tie (p=1); RA-diag BETTER (p=0.0017)
- ackley d=30: RA-full worse (p=6.9e-07); RA-diag tie (p=0.16)
- step d=30: RA-full tie (p=0.16); RA-diag tie (p=0.55)

### Separability check (tuned the same way, CMA popsize multipliers 4-40)
```
rastrigin      10 CMA-ES(big)            3.0/10               med 1.99e+00 [1.0e+00,2.2e+00] solved  0/15
rastrigin      10 sep-CMA                3.0/20               med 5.34e-01 [2.0e-01,1.8e+00] solved  0/15
rastrigin      30 CMA-ES(big)            1.0/4                med 1.29e+01 [1.1e+01,1.5e+01] solved  0/15
rastrigin      30 sep-CMA                3.0/20               med 2.03e+00 [1.0e+00,3.6e+00] solved  0/15
rot-rastrigin  10 CMA-ES(big)            1.0/10               med 1.99e+00 [5.4e-01,2.7e+00] solved  0/15
rot-rastrigin  10 sep-CMA                3.0/20               med 9.24e-03 [1.0e-03,1.0e+00] solved  0/15
rot-rastrigin  10 RA-full                15/0.3/1.0           med 3.23e+00 [2.0e+00,4.5e+00] solved  0/15
rot-rastrigin  10 RA-diag                15/0.1/1.0           med 4.98e+00 [3.5e+00,6.6e+00] solved  0/15
rot-rastrigin  30 CMA-ES(big)            3.0/4                med 1.19e+01 [1.0e+01,1.4e+01] solved  0/15
rot-rastrigin  30 sep-CMA                1.0/20               med 4.86e+00 [2.7e+00,5.1e+00] solved  0/15
rot-rastrigin  30 RA-full                5/0.3/0.3            med 1.60e+01 [1.2e+01,2.3e+01] solved  0/15
rot-rastrigin  30 RA-diag                5/0.3/1.0            med 1.09e+01 [9.5e+00,1.4e+01] solved  0/15
```
Rastrigin and Ackley are separable, which favours RA-diag. Against sep-CMA (same diagonal bias) or after rotation the RA-diag advantage goes away.

### Ablations (test seeds, not used for selection)
"viol" = share of generations with ESS below half the target.
```
sphere         10 RA-full:b monotone, c=0 (default) 5/.3/.3              med 6.91e-13 [5.9e-13,1.1e-12] solved 15/15 | L(mean) 6.9e-13 sd 1.8e-06 b 1.3e+11 minESS/N 0.26 viol 0.01
sphere         10 RA-full:b free [breaks Thm3] 5/.3/.3              med 1.74e-12 [1.3e-12,2.4e-12] solved 15/15 | L(mean) 1.7e-12 sd 2.7e-06 b 6.0e+10 minESS/N 0.30 viol 0.00
sphere         10 RA-full:no 1/ESS cov correction 5/.3/.3              med 6.49e-14 [5.7e-14,1.1e-13] solved 15/15 | L(mean) 6.5e-14 sd 5.2e-07 b 1.5e+12 minESS/N 0.26 viol 0.01
sphere         10 RA-full:b growth cap 10x 5/.3/.3              med 6.91e-13 [6.1e-13,1.1e-12] solved 15/15 | L(mean) 6.9e-13 sd 1.8e-06 b 1.3e+11 minESS/N 0.26 viol 0.01
sphere         10 RA-full:c=1e-3 const   5/.3/.3              med 3.37e-03 [2.4e-03,3.9e-03] solved  0/15 | L(mean) 3.4e-03 sd 1.5e-01 b 3.6e+01 minESS/N 0.11 viol 0.26
sphere         10 RA-full:c=1e-2 decaying 5/.3/.3              med 8.00e-13 [6.9e-13,1.3e-12] solved 15/15 | L(mean) 8.0e-13 sd 1.9e-06 b 1.1e+11 minESS/N 0.26 viol 0.01
ellipsoid      10 RA-full:b monotone, c=0 (default) 5/.3/.3              med 5.67e-09 [4.7e-09,9.2e-09] solved 15/15 | L(mean) 5.7e-09 sd 5.6e-05 b 1.5e+07 minESS/N 0.27 viol 0.01
ellipsoid      10 RA-full:b free [breaks Thm3] 5/.3/.3              med 1.30e-08 [9.7e-09,2.0e-08] solved 15/15 | L(mean) 1.3e-08 sd 8.4e-05 b 6.7e+06 minESS/N 0.30 viol 0.00
ellipsoid      10 RA-full:no 1/ESS cov correction 5/.3/.3              med 8.32e-10 [5.8e-10,1.2e-09] solved 15/15 | L(mean) 8.3e-10 sd 2.0e-05 b 1.3e+08 minESS/N 0.25 viol 0.01
ellipsoid      10 RA-full:b growth cap 10x 5/.3/.3              med 5.67e-09 [4.6e-09,8.9e-09] solved 15/15 | L(mean) 5.7e-09 sd 5.5e-05 b 1.6e+07 minESS/N 0.27 viol 0.01
ellipsoid      10 RA-full:c=1e-3 const   5/.3/.3              med 1.68e+02 [1.3e+02,2.0e+02] solved  0/15 | L(mean) 1.7e+02 sd 8.8e-01 b 6.2e-04 minESS/N 0.14 viol 0.13
ellipsoid      10 RA-full:c=1e-2 decaying 5/.3/.3              med 1.22e-08 [1.1e-08,2.1e-08] solved 15/15 | L(mean) 1.2e-08 sd 9.1e-05 b 6.7e+06 minESS/N 0.27 viol 0.01
rosenbrock     10 RA-full:b monotone, c=0 (default) 5/.3/.3              med 4.21e+00 [3.4e+00,4.5e+00] solved  0/15 | L(mean) 4.2e+00 sd 4.7e-03 b 1.6e+02 minESS/N 0.12 viol 0.19
rosenbrock     10 RA-full:b free [breaks Thm3] 5/.3/.3              med 4.47e+00 [3.6e+00,4.9e+00] solved  0/15 | L(mean) 4.5e+00 sd 8.3e-03 b 5.5e+01 minESS/N 0.30 viol 0.00
rosenbrock     10 RA-full:no 1/ESS cov correction 5/.3/.3              med 4.84e+00 [4.0e+00,5.2e+00] solved  0/15 | L(mean) 4.8e+00 sd 3.2e-03 b 2.7e+02 minESS/N 0.13 viol 0.18
rosenbrock     10 RA-full:b growth cap 10x 5/.3/.3              med 4.21e+00 [3.4e+00,4.5e+00] solved  0/15 | L(mean) 4.2e+00 sd 4.7e-03 b 1.7e+02 minESS/N 0.12 viol 0.19
rosenbrock     10 RA-full:c=1e-3 const   5/.3/.3              med 8.23e+00 [7.9e+00,8.6e+00] solved  0/15 | L(mean) 8.5e+00 sd 1.6e-01 b 3.3e-01 minESS/N 0.13 viol 0.22
rosenbrock     10 RA-full:c=1e-2 decaying 5/.3/.3              med 4.19e+00 [3.4e+00,4.6e+00] solved  0/15 | L(mean) 4.2e+00 sd 4.8e-03 b 1.6e+02 minESS/N 0.12 viol 0.18
rastrigin      10 RA-full:b monotone, c=0 (default) 5/.3/.3              med 2.98e+00 [1.5e+00,3.0e+00] solved  0/15 | L(mean) 3.0e+00 sd 1.6e-04 b 7.2e+04 minESS/N 0.09 viol 0.24
rastrigin      10 RA-full:b free [breaks Thm3] 5/.3/.3              med 1.99e+00 [2.0e+00,2.7e+00] solved  0/15 | L(mean) 2.0e+00 sd 4.8e-03 b 8.5e+01 minESS/N 0.30 viol 0.00
rastrigin      10 RA-full:no 1/ESS cov correction 5/.3/.3              med 2.98e+00 [2.0e+00,3.0e+00] solved  0/15 | L(mean) 3.0e+00 sd 5.3e-06 b 6.3e+07 minESS/N 0.10 viol 0.14
rastrigin      10 RA-full:b growth cap 10x 5/.3/.3              med 1.99e+00 [9.9e-01,3.0e+00] solved  2/15 | L(mean) 2.0e+00 sd 2.7e-04 b 2.5e+04 minESS/N 0.08 viol 0.26
rastrigin      10 RA-full:c=1e-3 const   5/.3/.3              med 3.48e+00 [2.7e+00,8.1e+00] solved  0/15 | L(mean) 3.5e+00 sd 1.7e-01 b 1.5e-01 minESS/N 0.07 viol 0.51
rastrigin      10 RA-full:c=1e-2 decaying 5/.3/.3              med 2.98e+00 [3.0e+00,4.0e+00] solved  0/15 | L(mean) 3.0e+00 sd 2.9e-04 b 2.9e+04 minESS/N 0.10 viol 0.26
ackley         10 RA-full:b monotone, c=0 (default) 5/.3/.3              med 1.05e-06 [8.8e-07,1.3e-06] solved  6/15 | L(mean) 1.1e-06 sd 1.7e-06 b 9.9e+05 minESS/N 0.09 viol 0.14
ackley         10 RA-full:b free [breaks Thm3] 5/.3/.3              med 4.23e-06 [3.5e-06,4.8e-06] solved  0/15 | L(mean) 4.2e-06 sd 6.8e-06 b 2.2e+05 minESS/N 0.30 viol 0.00
ackley         10 RA-full:no 1/ESS cov correction 5/.3/.3              med 2.55e-07 [1.9e-07,2.9e-07] solved 15/15 | L(mean) 2.5e-07 sd 3.5e-07 b 4.8e+06 minESS/N 0.12 viol 0.13
ackley         10 RA-full:b growth cap 10x 5/.3/.3              med 1.05e-06 [8.8e-07,1.3e-06] solved  6/15 | L(mean) 1.0e-06 sd 1.7e-06 b 9.9e+05 minESS/N 0.09 viol 0.14
ackley         10 RA-full:c=1e-3 const   5/.3/.3              med 9.56e-02 [8.5e-02,1.1e-01] solved  0/15 | L(mean) 9.6e-02 sd 1.5e-01 b 7.0e+00 minESS/N 0.09 viol 0.48
ackley         10 RA-full:c=1e-2 decaying 5/.3/.3              med 1.13e-06 [9.4e-07,1.4e-06] solved  5/15 | L(mean) 1.1e-06 sd 1.8e-06 b 9.2e+05 minESS/N 0.09 viol 0.14
step           10 RA-full:b monotone, c=0 (default) 5/.3/.3              med 0.00e+00 [0.0e+00,0.0e+00] solved 15/15 | L(mean) 0.0e+00 sd 3.2e-02 b 1.1e+27 minESS/N 0.22 viol 0.01
step           10 RA-full:b free [breaks Thm3] 5/.3/.3              med 0.00e+00 [0.0e+00,0.0e+00] solved 15/15 | L(mean) 0.0e+00 sd 3.2e-02 b 4.1e+28 minESS/N 0.30 viol 0.00
step           10 RA-full:no 1/ESS cov correction 5/.3/.3              med 0.00e+00 [0.0e+00,0.0e+00] solved 15/15 | L(mean) 0.0e+00 sd 2.6e-02 b 3.0e+20 minESS/N 0.21 viol 0.01
step           10 RA-full:b growth cap 10x 5/.3/.3              med 0.00e+00 [0.0e+00,0.0e+00] solved 15/15 | L(mean) 0.0e+00 sd 3.2e-02 b 2.9e+87 minESS/N 0.22 viol 0.00
step           10 RA-full:c=1e-3 const   5/.3/.3              med 0.00e+00 [0.0e+00,0.0e+00] solved 15/15 | L(mean) 0.0e+00 sd 1.6e-01 b 2.3e+01 minESS/N 0.08 viol 0.43
step           10 RA-full:c=1e-2 decaying 5/.3/.3              med 0.00e+00 [0.0e+00,0.0e+00] solved 15/15 | L(mean) 0.0e+00 sd 3.2e-02 b 2.8e+27 minESS/N 0.22 viol 0.01
sphere         30 RA-full:b monotone, c=0 (default) 5/.3/.3              med 1.36e-07 [1.2e-07,2.0e-07] solved 15/15 | L(mean) 1.4e-07 sd 3.6e-04 b 1.3e+06 minESS/N 0.26 viol 0.01
sphere         30 RA-full:b free [breaks Thm3] 5/.3/.3              med 2.14e-07 [1.8e-07,2.9e-07] solved 15/15 | L(mean) 2.1e-07 sd 4.7e-04 b 7.6e+05 minESS/N 0.30 viol 0.00
sphere         30 RA-full:no 1/ESS cov correction 5/.3/.3              med 5.94e-08 [5.2e-08,8.3e-08] solved 15/15 | L(mean) 5.9e-08 sd 2.2e-04 b 3.4e+06 minESS/N 0.26 viol 0.01
sphere         30 RA-full:b growth cap 10x 5/.3/.3              med 1.36e-07 [1.2e-07,2.0e-07] solved 15/15 | L(mean) 1.4e-07 sd 3.6e-04 b 1.3e+06 minESS/N 0.26 viol 0.01
sphere         30 RA-full:c=1e-3 const   5/.3/.3              med 1.09e-02 [8.9e-03,1.3e-02] solved  0/15 | L(mean) 1.1e-02 sd 1.8e-01 b 7.5e+00 minESS/N 0.17 viol 0.09
sphere         30 RA-full:c=1e-2 decaying 5/.3/.3              med 1.40e-07 [1.2e-07,2.0e-07] solved 15/15 | L(mean) 1.4e-07 sd 3.7e-04 b 1.3e+06 minESS/N 0.26 viol 0.01
ellipsoid      30 RA-full:b monotone, c=0 (default) 5/.3/.3              med 4.73e-02 [2.0e-02,1.6e-01] solved  0/15 | L(mean) 4.7e-02 sd 2.2e-02 b 2.6e+01 minESS/N 0.24 viol 0.01
ellipsoid      30 RA-full:b free [breaks Thm3] 5/.3/.3              med 1.14e-01 [2.9e-02,2.4e-01] solved  0/15 | L(mean) 1.1e-01 sd 2.4e-02 b 1.6e+01 minESS/N 0.30 viol 0.00
ellipsoid      30 RA-full:no 1/ESS cov correction 5/.3/.3              med 2.59e-01 [5.8e-02,5.9e-01] solved  0/15 | L(mean) 3.2e-01 sd 2.3e-02 b 1.5e+01 minESS/N 0.24 viol 0.01
ellipsoid      30 RA-full:b growth cap 10x 5/.3/.3              med 4.73e-02 [2.0e-02,1.6e-01] solved  0/15 | L(mean) 4.7e-02 sd 2.2e-02 b 2.6e+01 minESS/N 0.24 viol 0.01
ellipsoid      30 RA-full:c=1e-3 const   5/.3/.3              med 1.17e+03 [8.7e+02,1.3e+03] solved  0/15 | L(mean) 1.2e+03 sd 6.9e-01 b 1.1e-04 minESS/N 0.20 viol 0.01
ellipsoid      30 RA-full:c=1e-2 decaying 5/.3/.3              med 5.09e-02 [2.3e-02,1.7e-01] solved  0/15 | L(mean) 5.1e-02 sd 2.1e-02 b 2.4e+01 minESS/N 0.25 viol 0.01
rosenbrock     30 RA-full:b monotone, c=0 (default) 5/.3/.3              med 2.64e+01 [2.6e+01,2.7e+01] solved  0/15 | L(mean) 2.6e+01 sd 6.1e-03 b 5.8e+01 minESS/N 0.19 viol 0.04
rosenbrock     30 RA-full:b free [breaks Thm3] 5/.3/.3              med 2.66e+01 [2.6e+01,2.7e+01] solved  0/15 | L(mean) 2.7e+01 sd 7.4e-03 b 3.3e+01 minESS/N 0.30 viol 0.00
rosenbrock     30 RA-full:no 1/ESS cov correction 5/.3/.3              med 2.65e+01 [2.6e+01,2.7e+01] solved  0/15 | L(mean) 2.7e+01 sd 5.4e-03 b 6.5e+01 minESS/N 0.18 viol 0.04
rosenbrock     30 RA-full:b growth cap 10x 5/.3/.3              med 2.64e+01 [2.6e+01,2.7e+01] solved  0/15 | L(mean) 2.6e+01 sd 6.1e-03 b 5.8e+01 minESS/N 0.19 viol 0.04
rosenbrock     30 RA-full:c=1e-3 const   5/.3/.3              med 3.15e+01 [3.1e+01,3.2e+01] solved  0/15 | L(mean) 3.2e+01 sd 1.9e-01 b 6.7e-02 minESS/N 0.16 viol 0.06
rosenbrock     30 RA-full:c=1e-2 decaying 5/.3/.3              med 2.64e+01 [2.6e+01,2.7e+01] solved  0/15 | L(mean) 2.6e+01 sd 5.9e-03 b 5.7e+01 minESS/N 0.18 viol 0.04
rastrigin      30 RA-full:b monotone, c=0 (default) 5/.3/.3              med 1.26e+01 [9.3e+00,1.7e+01] solved  0/15 | L(mean) 1.3e+01 sd 1.4e-02 b 2.4e+00 minESS/N 0.10 viol 0.23
rastrigin      30 RA-full:b free [breaks Thm3] 5/.3/.3              med 3.06e+01 [2.5e+01,6.9e+01] solved  0/15 | L(mean) 3.1e+01 sd 7.6e-02 b 1.4e-01 minESS/N 0.30 viol 0.00
rastrigin      30 RA-full:no 1/ESS cov correction 5/.3/.3              med 9.96e+00 [7.7e+00,1.4e+01] solved  0/15 | L(mean) 1.0e+01 sd 6.6e-03 b 8.0e+00 minESS/N 0.12 viol 0.17
rastrigin      30 RA-full:b growth cap 10x 5/.3/.3              med 1.75e+01 [1.4e+01,2.2e+01] solved  0/15 | L(mean) 1.8e+01 sd 1.6e-02 b 1.9e+00 minESS/N 0.11 viol 0.23
rastrigin      30 RA-full:c=1e-3 const   5/.3/.3              med 1.16e+02 [1.0e+02,1.3e+02] solved  0/15 | L(mean) 1.4e+02 sd 3.6e-01 b 4.4e-02 minESS/N 0.11 viol 0.39
rastrigin      30 RA-full:c=1e-2 decaying 5/.3/.3              med 1.15e+01 [1.0e+01,1.8e+01] solved  0/15 | L(mean) 1.2e+01 sd 1.5e-02 b 2.0e+00 minESS/N 0.11 viol 0.22
ackley         30 RA-full:b monotone, c=0 (default) 5/.3/.3              med 2.46e-04 [2.3e-04,3.2e-04] solved  0/15 | L(mean) 2.5e-04 sd 3.3e-04 b 7.0e+03 minESS/N 0.13 viol 0.10
ackley         30 RA-full:b free [breaks Thm3] 5/.3/.3              med 5.95e-04 [5.2e-04,6.6e-04] solved  0/15 | L(mean) 5.9e-04 sd 8.0e-04 b 2.7e+03 minESS/N 0.30 viol 0.00
ackley         30 RA-full:no 1/ESS cov correction 5/.3/.3              med 1.57e-04 [1.4e-04,1.9e-04] solved  0/15 | L(mean) 1.6e-04 sd 1.8e-04 b 1.2e+04 minESS/N 0.14 viol 0.09
ackley         30 RA-full:b growth cap 10x 5/.3/.3              med 2.46e-04 [2.3e-04,3.2e-04] solved  0/15 | L(mean) 2.5e-04 sd 3.3e-04 b 7.0e+03 minESS/N 0.13 viol 0.10
ackley         30 RA-full:c=1e-3 const   5/.3/.3              med 1.05e-01 [8.9e-02,1.2e-01] solved  0/15 | L(mean) 1.1e-01 sd 1.8e-01 b 6.5e+00 minESS/N 0.10 viol 0.36
ackley         30 RA-full:c=1e-2 decaying 5/.3/.3              med 2.47e-04 [2.4e-04,3.2e-04] solved  0/15 | L(mean) 2.5e-04 sd 3.3e-04 b 6.9e+03 minESS/N 0.13 viol 0.10
step           30 RA-full:b monotone, c=0 (default) 5/.3/.3              med 0.00e+00 [0.0e+00,0.0e+00] solved 15/15 | L(mean) 0.0e+00 sd 3.3e-02 b 7.0e+32 minESS/N 0.25 viol 0.00
step           30 RA-full:b free [breaks Thm3] 5/.3/.3              med 0.00e+00 [0.0e+00,0.0e+00] solved 15/15 | L(mean) 0.0e+00 sd 3.3e-02 b 1.1e+32 minESS/N 0.30 viol 0.00
step           30 RA-full:no 1/ESS cov correction 5/.3/.3              med 0.00e+00 [0.0e+00,0.0e+00] solved 15/15 | L(mean) 0.0e+00 sd 3.1e-02 b 3.7e+33 minESS/N 0.21 viol 0.01
step           30 RA-full:b growth cap 10x 5/.3/.3              med 0.00e+00 [0.0e+00,0.0e+00] solved 15/15 | L(mean) 0.0e+00 sd 3.3e-02 b 2.9e+106 minESS/N 0.25 viol 0.00
step           30 RA-full:c=1e-3 const   5/.3/.3              med 0.00e+00 [0.0e+00,0.0e+00] solved 15/15 | L(mean) 0.0e+00 sd 1.9e-01 b 6.0e+00 minESS/N 0.16 viol 0.12
step           30 RA-full:c=1e-2 decaying 5/.3/.3              med 0.00e+00 [0.0e+00,0.0e+00] solved 15/15 | L(mean) 0.0e+00 sd 3.3e-02 b 7.5e+32 minESS/N 0.23 viol 0.01
-- aggressive N=5d rho=.1 alpha=1: does the monotone b cause the stall?
sphere         30 RA-full:mono           5/.1/1               med 1.79e+01 [1.5e+01,1.9e+01] solved  0/15 | sd at gens 5/20/last 4.4e-01 6.9e-03 9.7e-15 ESS/N 0.013 viol 0.37
sphere         30 RA-full:free [breaks Thm3] 5/.1/1               med 1.78e+01 [1.5e+01,1.9e+01] solved  0/15 | sd at gens 5/20/last 4.5e-01 6.9e-03 2.9e-10 ESS/N 0.105 viol 0.00
sphere         30 RA-full:c=1e-2 decaying 5/.1/1               med 7.98e-15 [6.6e-15,9.1e-15] solved 13/15 | sd at gens 5/20/last 6.1e-01 1.3e-01 5.3e-08 ESS/N 0.100 viol 0.08
rosenbrock     30 RA-full:mono           5/.1/1               med 3.82e+03 [2.4e+03,5.6e+03] solved  0/15 | sd at gens 5/20/last 7.4e-01 1.6e-02 3.7e-15 ESS/N 0.017 viol 0.38
rosenbrock     30 RA-full:free [breaks Thm3] 5/.1/1               med 3.82e+03 [2.4e+03,5.6e+03] solved  0/15 | sd at gens 5/20/last 7.4e-01 1.6e-02 1.1e-10 ESS/N 0.103 viol 0.00
rosenbrock     30 RA-full:c=1e-2 decaying 5/.1/1               med 1.08e+02 [3.7e+01,1.4e+02] solved  0/15 | sd at gens 5/20/last 8.3e-01 1.4e-01 7.3e-07 ESS/N 0.087 viol 0.18
-- longer budget, Rosenbrock d=10, default setting
rosenbrock     10 RA-full B=10000        5/.3/.3              med 4.21e+00 [3.4e+00,4.5e+00] solved  0/15
rosenbrock     10 RA-full B=40000        5/.3/.3              med 3.62e+00 [2.8e+00,4.2e+00] solved  0/15
rosenbrock     10 RA-full B=160000       5/.3/.3              med 3.62e+00 [2.8e+00,4.2e+00] solved  0/15
```
Premature variance collapse is real. It comes from estimating a covariance from too few effective samples (ESS around d or less with alpha=1), not from the non-decreasing b: letting b fall gives the same stall. A decaying immigrant rate c_t (allowed by Theorem 3) fixes it on the sphere (17.9 -> 8e-15) and reduces it on Rosenbrock (3.8e3 -> 1.1e2). A constant c blocks precise convergence. The Rosenbrock stall in the default setting is fixed neither by free b nor by 16x budget.

## B. Digits, MLP 64-16-10 (1210 weights), 5 seeds, 3000 updates, batch 100
```
gradcheck 1.5768506500535295e-09
measured backprop/forward time ratio 1.64
tanh  RA learned hidden                     cfg 0.1/1.0/0.3     test acc med 0.932 [0.927,0.935] | at step 90/300/1000: 0.892/0.945/0.924 | train 0.998 | fwd-equiv 300000 | 7.6s/run | ESS/N 0.06
tanh  RA frozen hidden                      cfg 0.1/1.0/0.1     test acc med 0.846 [0.844,0.851] | at step 90/300/1000: 0.673/0.748/0.809 | train 0.844 | fwd-equiv 300000 | 5.6s/run | ESS/N 0.02
tanh  Adam backprop                         cfg 0.01/adam       test acc med 0.975 [0.975,0.975] | at step 90/300/1000: 0.940/0.970/0.972 | train 1.000 | fwd-equiv 9000 | 0.3s/run | ESS/N 0.00
tanh  SGD backprop                          cfg 0.1/sgd         test acc med 0.962 [0.960,0.967] | at step 90/300/1000: 0.786/0.924/0.955 | train 0.988 | fwd-equiv 9000 | 0.2s/run | ESS/N 0.00
tanh  Adam frozen hidden                    cfg 0.3/adam        test acc med 0.859 [0.846,0.869] | at step 90/300/1000: 0.776/0.826/0.834 | train 0.878 | fwd-equiv 9000 | 0.3s/run | ESS/N 0.00
sign  RA learned hidden                     cfg 0.1/1.0/0.3     test acc med 0.917 [0.909,0.922] | at step 90/300/1000: 0.771/0.889/0.877 | train 0.976 | fwd-equiv 300000 | 7.4s/run | ESS/N 0.05
sign  RA frozen hidden                      cfg 0.1/1.0/0.3     test acc med 0.542 [0.486,0.544] | at step 90/300/1000: 0.486/0.486/0.514 | train 0.569 | fwd-equiv 300000 | 6.6s/run | ESS/N 0.09
sign  Adam STE                              cfg 0.03/adam       test acc med 0.955 [0.952,0.962] | at step 90/300/1000: 0.932/0.952/0.952 | train 1.000 | fwd-equiv 9000 | 0.4s/run | ESS/N 0.00
sign  SGD STE                               cfg 1.0/sgd         test acc med 0.957 [0.955,0.962] | at step 90/300/1000: 0.927/0.945/0.955 | train 1.000 | fwd-equiv 9000 | 0.4s/run | ESS/N 0.00
sign  Adam frozen hidden                    cfg 0.03/adam       test acc med 0.521 [0.491,0.544] | at step 90/300/1000: 0.514/0.509/0.542 | train 0.570 | fwd-equiv 9000 | 0.5s/run | ESS/N 0.00
sign  Adam true gradient (hidden grad = 0)  cfg 0.03/adam       test acc med 0.521 [0.491,0.544] | at step 90/300/1000: 0.514/0.509/0.542 | train 0.570 | fwd-equiv 9000 | 0.5s/run | ESS/N 0.00
```
Cost: RA uses 100 forward passes per update; backprop is charged 3 (measured time ratio backprop/forward 1.2-1.6, so 3 is generous to RA). Ratio 33x by that count, about 20-30x in wall time.
RA configurations were tuned with 600-update runs, backprop with full runs, on one tuning split.
Post hoc on the same test seeds, tanh, hence optimistic:
```
free b [breaks Thm3] test acc @90/300/1000/3000 & ESS/N [0.874 0.947 0.965 0.97  0.312] IQR final [0.967 0.97 ]
monotone b, alpha .3 test acc @90/300/1000/3000 & ESS/N [0.748 0.919 0.96  0.97  0.078] IQR final [0.967 0.975]
```
With minibatches, a non-decreasing b ratchets up on noisy batches (ESS/N 0.06 against a target of 0.30) and test accuracy falls late in training. Letting b fall cures it but BREAKS Theorem 3 (Theorem 1 still holds per step). Smaller alpha also cures it and stays inside Theorem 3's conditions.

## C. Theory, infinite-population limit
```
C1 continuous Gaussian: steps 18278 | max F increase, fixed b: 5.55e-17 | max Thm1 lower-bound violation (rel) 2.84e-15 | max F increase with annealing jumps up to 10x: 4.34e-19 | min sd 2.0e-02, runs stopped at grid limit 194
C2 2-D full covariance: steps 415 max F increase -1.09e-03
C3 finite-grid family: grad identity err 7.6e-11 | max Phi decrease 2.7e-15 | times above D^2 bound 0 of 36000 | median min|grad|^2 at T=10,100,1000: [6.47770116e-03 3.75527112e-11 5.76776177e-25]
```
Rate data: theory_rate.csv.
Scope: finite-N Gaussian RA has no theorem (Theorem 6 is Bernoulli only); minibatch loss is also outside the theory. Theorem 2's gradient bound needs bounded T, so it does not apply to a Gaussian on R^d as written; C3 tests it on a finite grid. With c=0 the variance can go to 0, so there need be no interior limit point. b is chosen from the same samples it weights.
