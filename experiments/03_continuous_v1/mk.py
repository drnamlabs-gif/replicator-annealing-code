A=open("summ.txt").read();sep="".join(l for l in open("runA2.log") if "rastrigin" in l and "RA-full:" not in l);abl="".join(l for l in open("runA2.log") if "RA-full:" in l or "RA-full B" in l or l.startswith("--"))
open("results.md","w").write(f"""# Replicator Annealing (RA), continuous and neural-network tests

## A. Continuous problems
Setup: 1000*d function evaluations (RA +1 for the final mean). Initial distribution N(0, 9 I); optimum uniform in [-3,3]^d per seed; the ellipsoid (condition 1e6) is randomly rotated. Each method got 8 configurations x 3 tuning seeds per (problem, d), Random none; then 15 fresh seeds. GD/Adam: 1 gradient charged as 3 evaluations (333*d gradients), start at 0, no restarts. CMA-ES stops at 1e-14 (reported as <1e-10). Metric: best loss found, median [Q1, Q3].
RA's grid was chosen after an exploratory sweep on seeds 900-903; baseline grids were set without such a sweep, which favours RA.

{A}
### Separability check (tuned the same way, CMA popsize multipliers 4-40)
```
{sep}```
Rastrigin and Ackley are separable, which favours RA-diag. Against sep-CMA (same diagonal bias) or after rotation the RA-diag advantage goes away.

### Ablations (test seeds, not used for selection)
"viol" = share of generations with ESS below half the target.
```
{abl}```
Premature variance collapse is real. It comes from estimating a covariance from too few effective samples (ESS around d or less with alpha=1), not from the non-decreasing b: letting b fall gives the same stall. A decaying immigrant rate c_t (allowed by Theorem 3) fixes it on the sphere (17.9 -> 8e-15) and reduces it on Rosenbrock (3.8e3 -> 1.1e2). A constant c blocks precise convergence. The Rosenbrock stall in the default setting is fixed neither by free b nor by 16x budget.

## B. Digits, MLP 64-16-10 (1210 weights), 5 seeds, 3000 updates, batch 100
```
{open("nnB.log").read()}```
Cost: RA uses 100 forward passes per update; backprop is charged 3 (measured time ratio backprop/forward 1.2-1.6, so 3 is generous to RA). Ratio 33x by that count, about 20-30x in wall time.
RA configurations were tuned with 600-update runs, backprop with full runs, on one tuning split.
Post hoc on the same test seeds, tanh, hence optimistic:
```
{open("nnB2.log").read()}```
With minibatches, a non-decreasing b ratchets up on noisy batches (ESS/N 0.06 against a target of 0.30) and test accuracy falls late in training. Letting b fall cures it but BREAKS Theorem 3 (Theorem 1 still holds per step). Smaller alpha also cures it and stays inside Theorem 3's conditions.

## C. Theory, infinite-population limit
```
{open("theoryC.log").read()}```
Rate data: theory_rate.csv.
Scope: finite-N Gaussian RA has no theorem (Theorem 6 is Bernoulli only); minibatch loss is also outside the theory. Theorem 2's gradient bound needs bounded T, so it does not apply to a Gaussian on R^d as written; C3 tests it on a finite grid. With c=0 the variance can go to 0, so there need be no interior limit point. b is chosen from the same samples it weights.
""")
open("log.md","w").write("""# Log
1. Weights: all RA weights are exp(-b L) normalised (nnB.py asserts w>=0). nn.py's linear signed weights not reused.
2. b schedule: ties on the piecewise-constant loss keep ESS high for any b, so b would jump without limit. Fix: b grows at most 2x per generation; unchanged if all losses are equal. Allowed by Thm 3.
3. Weighted covariance shrinks by about (1-1/ESS) per generation. Fix: divide by (1-sum w^2). Finite-N estimator only; vanishes as N->inf. Ablated.
4. Premature collapse with N=5d, rho=.1, alpha=1. Cause: low-ESS covariance, not monotone b (free b stalls equally). Decaying c helps and respects Thm 3. The main benchmark uses c=0, not this fix; it was found afterwards and the benchmark was not re-run.
5. RA-diag beat CMA-ES on Rastrigin; suspected separability. Added rotated Rastrigin, sep-CMA and larger CMA populations: advantage gone.
6. Digits: RA accuracy fell after about 300 updates. Cause: minibatch noise ratchets b. Free b fixes it but breaks Thm 3; alpha=.3 with monotone b also fixes it. Both post hoc.
7. Known limits: 3 tuning seeds are noisy (RA-full on sphere d=10 was given alpha=1 and failed 3/15); in "solved" counts RA includes the final mean, which evals_to_1e-6 does not.
""")
