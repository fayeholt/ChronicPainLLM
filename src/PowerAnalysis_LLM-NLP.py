import pandas as pd


import numpy as np
from scipy.stats import beta

def cp_ci_lower(k, n, alpha=0.05):
    return 0.0 if k==0 else beta.ppf(alpha/2, k, n-k+1)

def simulate_power(N, prev=0.10, se=0.70, sp=0.90, alpha=0.05, thresh=0.50, reps=50000, rng=None):
    rng = np.random.default_rng(rng)
    # draw numbers of positives
    n_pos = rng.binomial(N, prev, size=reps)
    n_neg = N - n_pos

    # draw TP/TN
    tp = rng.binomial(n_pos, se)
    tn = rng.binomial(n_neg, sp)

    # compute lower bounds
    sens_lo = np.array([cp_ci_lower(k, n, alpha) if n>0 else np.nan for k, n in zip(tp, n_pos)])
    spec_lo = np.array([cp_ci_lower(k, n, alpha) if n>0 else np.nan for k, n in zip(tn, n_neg)])

    success = (sens_lo > thresh) & (spec_lo > thresh)
    return np.nanmean(success)  # power estimate

def find_sample_size(target_power=0.80, **kwargs):
    # coarse-to-fine search
    low, high = 50, 5000
    while low < high:
        mid = (low + high)//2
        pwr = simulate_power(mid, **kwargs)
        if pwr >= target_power:
            high = mid
        else:
            low = mid + 1
    return low

# Example usage
N_star = find_sample_size(prev=0.10, se=0.65, sp=0.90, thresh=0.40, alpha=0.05, target_power=0.80, reps=10000, rng=123)
print("Needed N ≈", N_star)


import numpy as np
from scipy.stats import beta
import matplotlib.pyplot as plt

# --- CI helper ---------------------------------------------------------------
def cp_ci_bounds(k, n, alpha=0.05):
    """Exact (Clopper–Pearson) CI for a binomial proportion k/n."""
    if n == 0:
        return np.nan, np.nan
    lo = 0.0 if k == 0 else beta.ppf(alpha/2, k, n-k+1)
    hi = 1.0 if k == n else beta.ppf(1 - alpha/2, k+1, n-k)
    return lo, hi

# --- Simulation of sensitivity CIs ------------------------------------------
def simulate_sens_ci_bounds(N, prev=0.10, se=0.70, reps=20000, alpha=0.05, rng=None):
    """
    Simulate 'reps' trials of size N.
    Return arrays of lower and upper CI bounds for sensitivity.
    """
    rng = np.random.default_rng(rng)
    n_pos = rng.binomial(N, prev, size=reps)
    tp    = rng.binomial(n_pos, se)

    lo_bounds = np.empty(reps)
    hi_bounds = np.empty(reps)
    for i, (k, n) in enumerate(zip(tp, n_pos)):
        lo, hi = cp_ci_bounds(k, n, alpha)
        lo_bounds[i] = lo
        hi_bounds[i] = hi
    return lo_bounds[~np.isnan(lo_bounds)], hi_bounds[~np.isnan(hi_bounds)]

# --- Build the plot ----------------------------------------------------------
def plot_ci_range_vs_N(Ns, prev=0.10, se=0.70, alpha=0.05, reps=20000, rng_seed=123):
    q = [5, 50, 95]  # percentiles to display
    lo_qs = {p: [] for p in q}
    hi_qs = {p: [] for p in q}

    for N in Ns:
        lo, hi = simulate_sens_ci_bounds(N, prev=prev, se=se, reps=reps,
                                         alpha=alpha, rng=rng_seed+N)
        for p in q:
            lo_qs[p].append(np.percentile(lo, p))
            hi_qs[p].append(np.percentile(hi, p))

    # Plot lower CI band
    plt.figure(figsize=(7,4))
    plt.fill_between(Ns, lo_qs[5], lo_qs[95], alpha=0.25, label='Lower CI 5th–95th pct')
    plt.plot(Ns, lo_qs[50], marker='o', linewidth=1, label='Lower CI median')

    # Plot upper CI band
    plt.fill_between(Ns, hi_qs[5], hi_qs[95], alpha=0.15, label='Upper CI 5th–95th pct')
    plt.plot(Ns, hi_qs[50], marker='s', linewidth=1, label='Upper CI median')

    plt.ylim(0, 1)
    plt.xlabel('Sample size (N)')
    plt.ylabel('Sensitivity CI bound')
    plt.title('Range of Sensitivity Confidence Intervals vs Sample Size')
    plt.legend()
    plt.tight_layout()
    plt.show()

# --- Run ---------------------------------------------------------------------
Ns = np.arange(50, 5001, 50)   # sample sizes to evaluate
plot_ci_range_vs_N(Ns, prev=0.10, se=0.65, alpha=0.05, reps=10000, rng_seed=123)

# Simulate CI bounds for N = 350
lo, hi = simulate_sens_ci_bounds(
    N=350,
    prev=0.10,
    se=0.65,
    reps=10000,
    alpha=0.05,
    rng=123
)

# Summarize the CI bounds
print("Lower CI bounds:")
print("Median:", np.percentile(lo, 50))
print("5th percentile:", np.percentile(lo, 5))
print("95th percentile:", np.percentile(lo, 95))

print("\nUpper CI bounds:")
print("Median:", np.percentile(hi, 50))
print("5th percentile:", np.percentile(hi, 5))
print("95th percentile:", np.percentile(hi, 95))


import numpy as np
from scipy.stats import norm

def agreement_to_kappa(agreement, marginals):

    marginals = np.array(marginals)

    # chance agreement
    pe = np.sum(marginals ** 2)

    # Cohen's kappa
    kappa = (agreement - pe) / (1 - pe)

    return kappa

marginals = [0.1, 0.1, 0.1, 0.7]

agreement = 0.80
kappa = agreement_to_kappa(agreement, marginals)

print("Agreement:", agreement)
print("Expected kappa:", round(kappa, 3))

def kappa_sample_size(k0=0.20, k1=0.583, alpha=0.05, power=0.80):
    
    z_alpha = norm.ppf(1 - alpha/2)
    z_beta = norm.ppf(power)
    
    var0 = (1 - k0**2)
    var1 = (1 - k1**2)
    
    N = ((z_alpha*np.sqrt(var0) + z_beta*np.sqrt(var1))**2) / ((k1 - k0)**2)
    
    return int(np.ceil(N))


N = kappa_sample_size()

print("Required sample size:", N)


