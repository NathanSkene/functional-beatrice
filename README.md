# Functional BEATRICE

Fine-mapping that learns the map from functional annotations to the prior
probability of causality **jointly with the causal posterior**, rather than
fixing that map in a separate upstream stage or constraining it to a
pre-chosen parametric form.

Two models:

- **`beatrice_annot.py`** — one locus. The uniform prior of BEATRICE is
  replaced by a neural prior that maps each variant's annotation vector to its
  prior causal probability, optimised in the same variational objective as the
  inference network. The prior is a LassoNet: a linear skip connection in
  parallel with a multilayer branch, with an L1 penalty and a hierarchy
  constraint, so annotations irrelevant to the trait are removed from the prior
  rather than merely down-weighted.
- **`beatrice_joint.py`** — many loci. One prior head is shared across all
  regions and trained jointly, so every optimiser step aggregates evidence from
  every region, while each region keeps its own posterior. This addresses the
  central weakness of learning an enrichment at a single locus: one region
  supplies too few causal variants to estimate a genome-wide quantity.

---

## Provenance and licence

This is a **fork of BEATRICE** (Ghosal et al. 2024,
<https://github.com/sayangsep/Beatrice-Finemapping>). The variational
formulation, the inference network, the likelihood evaluation, the
configuration scoring and the credible-set construction are theirs. The
annotation-conditioned prior, the LassoNet parameterisation and the
cross-region joint trainer are the additions here.

Upstream BEATRICE is MIT-licensed (Copyright (c) 2024 sayangsep). MIT requires
that notice to travel with the code, so `LICENSE` here carries the upstream
text verbatim with the original copyright line retained, plus a copyright line
for the additions, which are released under the same MIT terms. The fork did
not carry a `LICENSE` file across, so this one was reconstructed from the
upstream repository rather than inherited through the history.

If you use this, cite the original BEATRICE paper as well:

> Ghosal S, et al. (2024). BEATRICE: Bayesian fine-mapping from summary data
> using deep variational inference. *Bioinformatics*.

---

## Requirements

See `requirements.txt`: PyTorch, NumPy, pandas, `absl-py`, and — because the
single-locus trainer imports them unconditionally for its loss plots —
matplotlib, seaborn, imageio and tqdm. A GPU is optional; the models run on
CPU, and `scripts/device.py` handles placement.

```bash
pip install -r requirements.txt
```

The `--z` / `--LD` / `--annot` flags default to paths under `example_data/`,
which is not in this repository, so pass your own files rather than relying on
the defaults.

## Default hyperparameters

`n_caus`, `sigma_sq`, `sparse_concrete`, `prior_regularisation` and
`hierarchy_M` default to a tuned configuration: trial 401 of an Optuna study on
simulated fine-mapping data, chosen from 962 completed trials as the highest
average precision among those reaching a defensible posterior-mass ratio.
`lambda_l1` comes from a later sweep of that penalty alone. Every trial ran at
`--max_iter 2000`, so the values are optimal for that budget.

They were selected on simulated data with in-sample LD, so treat them as a
starting point rather than as universal — on real data, and especially on a
locus whose likely causal count differs from `n_caus`, they are worth
revisiting.

## Quickstart

[`examples/README.md`](examples/README.md) is a complete worked run on simulated
data — generate it, fit one locus, fit three jointly, and score the output
against the known answer — in about half a minute on a laptop CPU:

```bash
python examples/make_example_data.py
python beatrice_joint.py --manifest examples/data/manifest.tsv \
    --N 50000 --n_caus 3 --max_iter 1500 --prior_head lassonet
python examples/check_results.py examples/results_joint
```

## Running one locus

```bash
python beatrice_annot.py \
    --z region.z --LD region.ld --annot region.annot \
    --N 5000 --target results/
```

`--z`, `--LD` and `--annot` are the marginal z-scores, the LD matrix and the
per-variant annotation matrix. Results are written to `--target`: posterior
inclusion probabilities, and credible sets when `--get_cred` is set.

The prior is controlled by `--lambda_l1` (the L1 penalty on the skip
connections, which decides how many annotations the prior may use; see
[`examples/README.md`](examples/README.md#on---lambda_l1)),
`--hierarchy_M` (how much non-linearity an annotation is allowed relative to
its linear effect) and `--prior_neural_network` (the hidden layer widths).
`--return_weights` saves the trained prior so `--prior_weights` can reuse it.

## Running many loci jointly

```bash
python beatrice_joint.py \
    --manifest scenario.tsv --N 5000 \
    --prior_head lassonet --save_prior_weights prior.pt
```

`--manifest` is a tab-separated file with one region per line, giving that
region's z-scores, LD matrix, annotation matrix, output directory and sample
size. Every region is fitted under one shared prior head, and per-region
posterior inclusion probabilities and credible sets are written to each
region's own target directory.

`--prior_head` chooses the shared head: `lassonet`, or `linear` for a prior
linear in the annotations.

---

Joint training evaluates the shared prior once per step and splits its
probabilities and logits at the manifest boundaries. This avoids allocating
a full gradient per region. Any prior mass constraint still applies
separately in each region. Run the CPU comparison with
`BEATRICE_DEVICE=cpu python -m unittest scripts.test_joint_split`.

## Relationship to fine-mapping-benchmark

The evaluation of this method lives in a separate repository,
<https://github.com/lucassiu14/fine-mapping-benchmark>, which runs it against
other fine-mapping methods on common simulated data. That package calls this
code as an external tool: point its `beatrice_dir` argument at a clone of this
repository.

Nothing here depends on the benchmark.

## Marginal probabilities and conditional search

The fitted prior is shared across all configurations of a locus, including
the empty model. Training caches log Bayes factors, then adds the final log
prior once. The fitted support includes the empty model, every singleton,
the sampled configurations and any requested joint posterior completion.
This is a truncated posterior. Large multi-effect regions can still be
poorly covered. A high PIP on this support does not guarantee calibration.

`pip.csv` now reports the fitted marginal probabilities saved in `res`.
Previously the credible-set search could increase a lead's PIP just by
adding many configurations containing that lead. When constructing sets,
`search_pip.csv` records that post-search diagnostic separately. The
conditional search still constructs the sets. Their coverage needs its own
assessment. Regenerate results before comparing releases. Historical tuning
results predate the scoring correction.

Run these tests from the repository root with the runtime dependencies installed.

```bash
BEATRICE_DEVICE=cpu python -m unittest scripts.test_configuration_weights
BEATRICE_DEVICE=cpu python scripts/test_rss_rescale.py
```

The configuration tests compare to an independent Gaussian enumeration,
vary visit order, exercise the null and isolated-signal cases and check
that conditional search leaves the exported marginal probabilities alone.

## Checking the annotation prior

In joint fits, check the log for a warning about regions where the learned
neural contribution is zero for every variant. If this happens under the
default unanchored LassoNet, each variant with an all-zero annotation row
has prior probability 0.5. This is a property of the prior, before seeing
the locus likelihood. Report the optimizer seed and compare predeclared
replicates, including those with warnings.

For sensitivity analysis, pass `--prior_intercept` to `beatrice_joint.py`.
This adds one shared, trainable baseline logit, initialized at zero and
excluded from annotation sparsity and hierarchy constraints. The regularizer
on the resulting probabilities still applies. This option requires the
LassoNet head with no positive `--prior_mass`. It changes training and
does not guarantee better calibration. The default model is unchanged.

New checkpoints store feature importance as a list of numbers. The
single-region annotation trainer recognizes an intercept in joint weights
automatically and continues to train it. Use the same hidden dimensions.
Run `BEATRICE_DEVICE=cpu python -m unittest scripts.test_prior_intercept`
to check zero activations, initialization, model reload and option validation.

## Sparse genome-wide posterior (experimental)

An ascertained locus and an arbitrary block of a whole genome have very
different prior chances of containing an effect. The neural head's absolute
scale can be much too large for unselected blocks. A thresholded search can
also include a large model while omitting the model formed by dropping one
of its members. The following **opt-in** analysis addresses both issues.

    BEATRICE_DEVICE=cpu python beatrice_joint.py --genome_pairs --manifest genome.tsv

Use a tab-separated header with these columns in order.

    z   LD   annot   target   N   chrom   df

Supply disjoint blocks on at least two chromosomes, unique variant IDs, a
new or empty directory per block, ordered LD aligned to the two-column
ID and marginal t-statistic file, and identically ordered ID plus binary
annotation columns. Use identical annotation definitions in every block.
Orient LD to the same alleles as t. Match the covariate projection of LD
to the scan. Use univariate residual degrees of freedom, e.g. N minus
the rank of the baseline design including intercept, minus one. The score
uses the joint trainer's RSS adjustment with effective N = df + 2 and
effect variance `--sigma_sq` (default 0.0899). This model does not support
mixed sample sizes within blocks, external-LD correction or case-control
effective N conventions. Genome mode bypasses neural training and refuses
unrelated tuning flags.

Two ways to specify relative odds are supported.

* **Neural head.** Run the usual joint model with `--export_prior_odds` and
  append an eighth header field `odds` containing each path to the resulting
  prior_odds.tsv. This preserves the relative fitted odds and removes their
  genome-wide mean. Supply only discovery-derived or independent weights.
  Weights learned on the same scan still reuse data, even though the new
  scale calculation withholds the target chromosome. This is an empirical
  Bayes sensitivity analysis.
* **Annotation model averaging.** Without that column, the prior gives half
  its mass to a flat profile, dividing the rest equally among fourfold and
  one-quarter odds for each individual annotated feature. No interactions
  or neural head are fitted here. A matched flat-only control is returned
  in the additional flat_pip column.

For each profile multiply its weights by a common odds parameter. The
hyperprior is discrete uniform over zero and 13 half-decades from 1e-8 to
1e-2. Condition the Bernoulli product on at most two effects per block,
including its profile-dependent prior normalizer. Compute all singleton
and unordered pair Gaussian Bayes factors against empty. Multiply the
resulting marginal likelihoods of blocks on **other chromosomes** to learn
the hyperparameter distribution, then condition once on this block.
The calculation sums over the grid, without choosing the best setting.
A typical block requires quadratic time and workspace in its variant
count. The two-effect limit is a statistical assumption. Avoid this model
for dense local architectures. Correlated blocks, small discovery sets
and model misspecification can still compromise calibration.

Each directory receives pip.csv and genome_diagnostics.csv (block null
probability, expected count and mean baseline odds). There are no credible
sets in this mode. Compare false and true calls, ranking, posterior mass
and held-out performance across seeds. Lower call counts alone cannot
establish improvement.

For the original neural trainer, `--full_kl` evaluates the factorised
Bernoulli divergence over every variant. The original sampled top-k
likelihood approximation remains. This optional contrast isolates the
objective from the new posterior and does not enforce a sparse prevalence.
Defaults for existing neural runs are preserved.

    BEATRICE_DEVICE=cpu python -m unittest scripts.test_genome_posterior

Tests include independent multivariate normal enumeration, chromosome
isolation, correlated and tied markers, sign flips, input alignment, invalid
LD, a null model and unselected-variant gradients.

### Matched annotation comparisons and optional Blood kernel

For a matched block, evaluate the LD checks and likelihood once. The two
results keep separate prior weights and prior normalizers. Supply positive
relative neural odds in the same variant order as the summary statistics.

    from scripts.genome_posterior import paired_evidence
    neural, mixture = paired_evidence(z, ld, annotations, n, df, relative_odds=odds)

Build each chromosome-held-out prior from its own evidence. Any reuse of
training data by the network must still be disclosed. The statistical
model and two-effect cap are the same as in `evidence`.

NumPy is the default for all sparse comparisons. The optional Blood
kernel computes the pair determinants and quadratic forms in double
precision. Logarithms, rescaling, null mass and prior integration use
the existing NumPy code. Scales with a scalar type other than Python
float or NumPy float64 retain NumPy arithmetic to preserve rounding.
To test on macOS with Blood 0.0.26, run

    (cd pairmath && blood check && blood test && blood lint && BLOOD_CPU=native blood build pairmath --opt 3 --emit cdylib -o pairmath.dylib)
    BEATRICE_PAIRS=blood python -m unittest scripts.test_pair_terms scripts.test_genome_posterior scripts.test_effect_grid

On Linux use the filename `pairmath.so`. Build locally on each target,
use a trusted checkout and keep the NumPy default unless all checks pass.
The native code is experimental. A missing library during native execution or an unknown
backend raises an error. Set `BEATRICE_PAIRS=blood` for the desired run
and record the backend and compiler version with the results.

### Uncertain effect sizes in genome mode

The fixed Gaussian effect variance can strongly influence the inferred
inclusion rate. On standardized data, if causal variants each have large
effects, relatively few are needed to account for a given signal. For
weak effects a single large variance can therefore give too little
probability to causal variants across the genome.

An optional sensitivity analysis averages over a prespecified variance grid.

    BEATRICE_DEVICE=cpu python beatrice_joint.py --genome_pairs --manifest genome.tsv \
        --effect_variances=0.0025,0.01,0.04,0.16

Supply distinct, finite positive **variances**, in the units of
`--sigma_sq`. The example uses effect standard deviations 0.05, 0.10,
0.20 and 0.40. Do not combine the two options. Omitting the grid preserves
the original fixed-variance calculation. Both manifest formats work.

Each grid point is an alternative shared variance for the entire analysis.
The prior gives each point equal weight, so the grid and spacing matter.
Choose them before inspecting results. For each chromosome, infer the joint
distribution of variance, profile and odds from all other chromosomes.
Condition once on the target block, including its likelihood when averaging
across variances. The diagnostic columns `variance_weight_*` give probabilities
before that update for the primary profile or mixture. Neural weights learned
on the scan can still reuse data. Runtime and storage of block summaries scale
roughly linearly in the number of grid points.

This option is experimental. The posterior count may remain sensitive to
the assumed scales in weakly informative scans. The two-effect limit per
block still applies. Compare error rates, exact causal recovery, null scans
and ranking with a frozen fixed-scale control. A plausible total count
alone cannot establish calibration.

    BEATRICE_DEVICE=cpu python -m unittest scripts.test_effect_grid

## Diffuse posterior (experimental)

Use this separate CPU analysis for a genome partitioned into disjoint
blocks when a two-effect limit would exclude plausible configurations.

    python -m scripts.diffuse --manifest genome.tsv --fraction .001 \
        --budget .30 --seed 728 --chains 4 --burn 60 --draws 120 --batch 64

Use either extended genome manifest above, with new, empty target directories.
The optional odds file supplies **relative** functional odds in marker order.
Omitting it gives a flat prior. This command does no neural training. Use
independently trained weights or the cross-fitting procedure below to
avoid counting the same phenotype twice. The annotation files are checked for alignment only.
Check the order and allele orientation of unlabeled LD matrices independently.

In fixed mode both architecture inputs are required. The example values illustrate the
scale. Set them independently of evaluation data and include a sensitivity
analysis. For fraction q and M markers, a common shift in log odds makes
the prior probabilities sum to Mq. Independent nonzero effects have
variance budget / (Mq) in standardized units. The budget is the prior
expected sum of squared effects. Under weak information a posterior total
near Mq can occur even on null data. It cannot establish trait polygenicity.

The approximate summary likelihood uses n = residual df + 2, score
z = t sqrt((n-1)/(n-2+t²)), and z given effects b has mean sqrt(n) Rb
and covariance R within each block. Supply signed marginal t statistics
and matched residual LD. The model ignores cross-block LD. Each sweep
refreshes all effects in random order and then relocates one randomly
marked active effect per occupied block among all available positions,
including its current position. This gives correlated proxies a chance
to exchange support even when deleting the signal is improbable.
Alternate sweeps use a joint update in place of relocation. Mark one
of K occupied positions or a blank uniformly. Given the h remaining
positions, integrate out their coefficients. Weight each available
position by its prior odds times its conditional Bayes factor divided
by h+2. A blank has weight 1/(h+1) when h>0. Draw all coefficients
jointly given the chosen positions. This update leaves empty blocks
and conditioning sets larger than 12 unchanged for efficiency. The
single-site sweeps still allow any number of signals. Seeded draws
differ from the first experimental sampler.

Each target receives diffuse.csv with marginal pip, prior, posterior mean
beta_std (including zeros), and chain_range, the largest minus smallest
per-chain PIP estimate. PIPs and means average single-site conditional
expectations. There are no credible sets. Check diffuse_settings.csv for
per-block totals, seed and run parameters. Reproducibility requires the
same batching and marker order. Large chain differences are a warning.
Small differences cannot prove convergence. Check longer runs, repeat
seeds and inspect alternate LD proxies before using any individual call.
Never combine conditional PIPs across different assumptions as if they
came from one calibrated model.

    python -m unittest scripts.test_diffuse

### Cross-fitted odds

When separate models supply odds for held-out chromosomes, pass
`--fold-odds` as well as an odds file per block. For a target chromosome
the program fits the intercept using all its markers, across blocks.
Their mean prior probability equals the fixed fraction or that target's
estimate. Other chromosomes' odds cannot change this intercept. This
removes between-chromosome differences in mean enrichment and changes
the prior model. Record the option before fitting. Each settings file
records `odds_scope=chromosome` in this mode.

Every stage that *learns* the target weights must exclude its phenotypes,
including nuisance or scale estimation. The flag cannot verify that
condition or repair upstream leakage. A chromosome label identifies a
whole fold and must be consistent across the manifest. Fold isolation
applies to prior probabilities. Batched Monte Carlo draws can still share
a random stream, and a failed architecture check still declines the scan.

The default centres over the entire genome for externally fixed odds.
Combining weights learned on different folds under that default can feed
target signals back through weights on other chromosomes. Do not describe
such a fit as independent chromosome cross-fitting.

### Estimating the architecture from other chromosomes

    python -m scripts.diffuse --manifest genome.tsv --estimate folds.csv --seed 728

Use this alternative only on unselected genome-wide blocks with common
residual df, matched LD and consistent chromosome labels. Use at least
four chromosomes and a new diagnostics path. Omit both fixed inputs.
The estimator works with flat or externally trained relative odds.
It assumes homogeneous, independent spike-and-Gaussian effects to
estimate the overall scale, even if the downstream prior uses annotations.
Highly concentrated effects, LD-dependent enrichment, varying sample
sizes, confounding or incorrect LD can invalidate those assumptions.

For each target, omit that chromosome. Write L2 and L4 for the row sums
of R squared and raised to the fourth power elementwise. With M markers,
variance budget V, a = nV/M and b = a²(1/q − 1), the model implies

    E[z² − 1] = a L2
    E[z⁴ − 6z² + 3] / 3 = a² L2² + b L4

Solve the summed equations in order on the training chromosomes. Estimate
uncertainty by leaving out one more chromosome at a time. Require positive
a and b above three jackknife standard errors with interior estimates in
all training deletions, including 0 < V < 1. This heuristic detects weak
information. It provides neither a formal null test nor uncertainty
intervals for PIPs. The output uses plug-in q and V, conditional on a
shared non-null architecture. The diagnostic b is recorded as cumulant_scale.

If any target fails, the command writes the diagnostics with unresolved
rows, exits with an error and writes no variant results. In benchmarks,
record the abstention and coverage. Do not impute zeros. For a resolved
fit each chromosome uses its own training-only estimates, even across
batch boundaries. The diagnostics include the raw moment estimates, which
may lie outside the parameter space when information is weak.

    python -m unittest scripts.test_diffuse_estimation

### Experimental sensitivity to two effect sizes

A single Gaussian slab estimates an *effective* fraction. With many
small effects and a few large ones this can be substantially below
the fraction of nonzero effects. To test a fixed alternative, append
`--mixture P_WIDE VAR_RATIO` to a diffuse command. Choose both values
from independent evidence before fitting. The default is unchanged.
This setting has no effect on the neural or pair models.

Conditional on inclusion, the wide Gaussian has probability p in (0,1).
Its variance is r times the narrow variance, with r ≥ 1. Both are centred
at zero. For a mean slab variance S = V/(Mq), the narrow variance is
S/(1−p+pr). With a supplied fraction q and budget V these values are
used directly. With `--estimate`, define

    F = (1−p + pr²) / (1−p + pr)²
    b = a²(F/q − 1)
    q = F a²/(a² + b)

For r > 1 the diagnostics include effective_fraction (the one-slab
quantity q/F when estimable) and fourth_ratio (F). A mixture fit also
records wide_probability and variance_ratio. The reported slab is the
mean variance given inclusion. All previous signal checks still apply.
An implied fraction outside (0,1) on a fold or training deletion also
prevents fitting. Two moments cannot identify both shape inputs, q and
V together. The formula assumes independent, homogeneous effects.
Misspecified enrichment, LD or mixture shape can bias these estimates.

At each sweep, redraw the variance label independently for each
excluded site from its prior and for each active site conditional on
its effect using the two normal densities. Single-site updates and the
joint block refresh condition on those labels. The alternate relocation
move integrates over both variance labels at every available site to
help effects move between close proxies. Its new coefficient uses the
sampled component. A variance ratio of one uses the original
draw sequence. Check chain agreement and repeat sensitivity analyses
with a declared budget. A wider component can increase mixing time.
Do not choose a shape from the performance of a test scan.

    python -m unittest scripts.test_diffuse_mixture

### Unequal coverage in Gaussian meta-analysis

For independently sampled cohorts with known coverage and shared LD,
the diffuse command accepts an alternative score manifest. Include the
column `information` immediately after `df` and before optional `odds`.
Each entry points to a TSV with columns `variant_names` and `information`
in exact marker order. Use this format only for **transformed** Gaussian
scores with matching normalized information matrices. Supplying a list
of sample sizes alongside the raw z scores does not correct the likelihood.

For example, let N[j,c] be zero or the full size of independent cohort c
and n[j] the row sum. Assume standardized genotypes and effects with
shared population LD R. Set W[j,c] = sqrt(N[j,c] / n[j]). The raw
sample-size-weighted scores have design A = diag(sqrt(n)) R and noise
covariance C = R multiplied elementwise by W Wᵀ. Then form

    H = Aᵀ solve(C, A)
    h = Aᵀ solve(C, z_raw)
    S = diag(sqrt(diag(H)))

Use S⁻¹ h in the z file, S⁻¹ H S⁻¹ in the LD file and diag(H) in the
information file. Use a common reference N and df = N minus two. The
score mode skips the t adjustment. The sampler works on coefficients
S beta and returns posterior means on the original standardized scale.
Cross-fitted moments weight each LD column by its information on the
reference scale. The output setting score_information records this mode.

The paired implementation in the fine-mapping benchmark is
`scripts/arena/overlap.py`. It requires positive definite shared LD.
This model cannot infer unknown sample overlap, ancestry-specific LD
or heterogeneous effects. Only use cohort information compatible with
the score construction. Keep the no-coverage stress test separate.

    python -m unittest scripts.test_diffuse_information

### Runtime and reproducibility of diffuse fits

Single-site updates still take a uniform draw for every block and marker.
When no block draws a nonzero coefficient, only previously occupied rows
need a residual update. The normal draws, permutation and joint moves
keep their original order. The sampler still accumulates probabilities at
inactive sites, including sites where a coefficient was never drawn.

When fitting chromosome-specific intercepts, repeated log odds share
logistic evaluations. Each bisection step restores marker order before
computing the mean. This preserves the genome-wide prior mass and avoids
a change of reduction order. Continuous annotations still work. No change
to the chain lengths or convergence diagnostics is required.

### Optional compiled sweep for diffuse inference

The single-site loop in `scripts.diffuse` has an opt-in Cython backend.
It uses typed views of the existing arrays and reuses work vectors across
markers. NumPy still evaluates the logistic probabilities and supplies
the uniform and normal draws. Every site updates the residual before the
next site is visited. Permutations, burn-in, relocation,
joint refreshes and posterior summaries stay in the Python driver.

For a local build in a project environment with GCC or Clang, run from
the repository root

    python -m pip install "Cython>=3.2,<4" setuptools
    python build_sweep.py build_ext --inplace
    BEATRICE_SWEEP=cython python -m unittest scripts.test_diffuse_sweep \
        scripts.test_diffuse scripts.test_diffuse_estimation scripts.test_diffuse_information

Prefix the usual `python -m scripts.diffuse` command with
`BEATRICE_SWEEP=cython` to select the compiled loop. With the variable
unset or set to `python`, the original implementation runs without a
compiler. An explicit request for an unavailable extension raises an
error. The option affects only the diffuse sampler.

Rebuild with `--force` after changing Python or the compiler. Keep the
strict floating-point flags in the build script. Run the differential
tests in each new environment, including after changing NumPy. They
compare residuals, active sites, RNG state and posterior moments with
the Python path and check small models by enumeration. Compare seeded
results with identical batch size and numerical libraries.
