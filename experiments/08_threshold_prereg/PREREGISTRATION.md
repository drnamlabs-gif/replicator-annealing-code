# Preregistration: when does pairwise heredity beat gene-only heredity?
Written BEFORE any finite-population measurement. One constant is fitted on one synthetic family; everything else is prediction.

## Setup
Landscape L on {-1,1}^n, exactly enumerable, min L = 0. Two heredity models inside Replicator Annealing:
- G (genes only): product distribution, k_G = n parameters.
- P (genes + pairs): pairwise model, k_P = n(n+1)/2 parameters.
Same schedule for both (alpha = 0.5; beta_{t+1} = max(beta_t, min(1.3 beta_t, 6/sd_t(L))); beta_0 = 1/sd_0), same number of generations T.

## Quantities computed in advance (infinite population, exact expectations)
- B_M = final E_p[L] of model M. Bias of the model class.
- s2_M = mean residual variance of the selection-gradient regression along the run.

## Prediction
Theorem 13 says the finite-population penalty is proportional to (unexplained variance) x (number of parameters) / N. In loss units:
    Loss_M(N) ~ B_M + c * s2_M * k_M / N
Therefore pairwise heredity overtakes gene-only heredity at
    N* = c * (s2_P k_P - s2_G k_G) / (B_G - B_P)
with ONE universal constant c. If B_G <= B_P, the prediction is that pairs never pay off.

## Protocol
1. Fit c on NK landscapes with n = 12, K = 2 only (median over instances).
2. Freeze c. Predict N* for every other landscape: other n, other K, and the five measured SARS-CoV-2 RBD landscapes (ACE2 and 4 antibodies, 2^15 genotypes, Moulana et al. 2023).
3. Measure the crossover by running both models at a grid of N (seeds >= 5), taking the smallest N at which the median final E[L] of P is below that of G.
4. Report predicted vs measured on a log-log plot. Success = points near the diagonal over a wide range; failure = no relation.

## What would falsify it
Measured crossovers that do not increase with the predicted value, or that are off by more than about an order of magnitude on the real landscapes.

## Amendment 1 (after two failed runs, before the next measurement)
Run 1 (ridge 0.02): every landscape crossed at the smallest N tested. Ridge shrinkage removes the parameter-count penalty, so there is no threshold to find. The theorem is about unregularised least squares.
Run 2 (least squares, no ridge): no landscape crossed at any N. Reason: with the annealing schedule both models collapse onto a point mass, and a point mass belongs to both model classes, so B_G - B_P is not a model-capacity bias. The quantity in the original formula was ill-posed. Recorded as a failure of the formulation, not of the theorem.

## Revised prediction (this is what is tested below)
Fix beta (no annealing) and alpha, exactly as Theorem 13 assumes. For a model with k parameters and mean unexplained variance s2 along the infinite-population run, the theorem says the finite-population penalty is proportional to s2 * k / N. So the gap between a finite population and the infinite-population limit should obey
    A := N * |E_N[L] - E_inf[L]|  ->  A = c * s2 * k,  independent of N.
Prediction: ONE constant c, fitted on NK landscapes with n = 12, K = 2 and the pairwise model only, predicts A for every other case: the gene-only model, other K, other n, and the two measured SARS-CoV-2 RBD landscapes (ACE2 and S309, 2^15 genotypes, Moulana et al. 2023).
Equivalently, to hold the error under a tolerance eps a population of N* = c * s2 * k / eps is needed.
Falsified if measured A does not grow in proportion to s2 * k, or if the real landscapes are off by more than about an order of magnitude.

## Amendment 2 (after the NAS landscapes; POST HOC, stated as such)
The preregistered form A = c*s2*k is dimensionally inconsistent: A has the units of L, while s2*k has the units of L^2, so c carries units of 1/L and the formula cannot transfer between landscapes measured on different scales. The synthetic landscapes were all normalised to a similar scale, which hid this.
It surfaced on NAS-Bench-201, where L is measured in accuracy percentage points: the preregistered form over-predicted by about 500x, against about 8x on the protein landscapes.
Dimensional analysis forces one factor with the units of L, and the natural one from the theorem is 1/beta:
    A = c * beta * s2 * k,   beta = 2/sd(L) as used in every run.
The constant was refit on the SAME four NK runs and on nothing else. This correction was made after seeing all three domains, so it is post hoc and is NOT a confirmed prediction. It needs its own prospective test on a landscape not used here.
