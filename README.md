# Replicator Annealing

Code and stored results for *Evolution as Credit Assignment: An Optimization Algorithm that Learns How to Inherit*.

Replicator annealing carries the state of a population as the natural parameter of an exponential
family rather than as a list of individuals. Each generation regresses loss on genes and gene pairs,
which is the selection gradient of quantitative genetics, and writes the result into the
distribution that produces the next generation:

    lambda <- (1 - alpha) * lambda + alpha * (lambda0 - beta * theta)
    theta  <- Cov(T)^-1 Cov(T, L)

The part of the loss the model cannot express is kept as an explicit residual, and comparing what a
step gained against what that residual cost gives a condition the population evaluates about itself
while it runs.

## Layout

| Path | What |
| --- | --- |
| `experiments/05_core_v2` | The algorithm as reported. `lib.py` defines the seven binary landscapes, `v2.py` the sampler, `base.py` the baselines (UMDA, PBIL, two-point GA, SA, LT-GOMEA) |
| `experiments/05_core_v2/seven.py` | Seven landscapes against all baselines; writes `seven_results.json` |
| `experiments/05_core_v2/verify_conv.py` | Numerical checks of the convergence propositions |
| `experiments/03_continuous_v1` | Continuous suite against CMA-ES, DE, gradient descent and Adam |
| `experiments/04_hidden_tree` | Hidden interaction structure, n up to 128 |
| `experiments/08_threshold_prereg` | Preregistered test of the finite-population bound. `PREREGISTRATION.md` was written before any measurement |
| `figures/` | Generated figures |

The per-experiment `log.md` files record protocol flaws found during the work and what was done
about them, including cases where a first result did not survive a stricter rerun.

## Running

Python 3 with numpy, scipy, matplotlib, pillow, cma and scikit-learn. Run each script from inside
its own directory:

    cd experiments/05_core_v2 && python seven.py

## Citation

H. N. Le, "Evolution as Credit Assignment: An Optimization Algorithm that Learns How to Inherit,"
submitted to IEEE Transactions on Evolutionary Computation.

## License

MIT, see `LICENSE`.
