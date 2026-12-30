Use a milestone issue, a branch from main and a reviewed PR. Run both test commands
in README.md on CPU. Regenerate the simulated example after posterior changes and
check marginal probabilities separately from credible sets. Exclude fits, models,
panels and identifiers from commits.
For annotation head changes also run scripts.test_prior_intercept and check
that a saved joint prior loads in the single-region trainer. Keep baseline
changes opt-in pending independent evaluation on positive and null traits.
Run scripts.test_genome_posterior for genome and objective changes. Check
both extended manifests, keep the neural and averaged profiles distinct,
and report the two-effect limit and any reuse of fitted neural priors.
For changes to effect-size averaging run scripts.test_effect_grid. Preserve
one-point equivalence, cross-variance likelihood scales, exclusions by
chromosome and joint conditioning. Check fixed and grid CLI runs with
both manifest formats. A grid used in evaluation must be fixed in advance.
For diffuse inference run scripts.test_diffuse and both extended manifest
examples. Check exact small configurations, exchangeable proxies and chain
disagreement. Distinguish externally specified prior mass from evidence
of recovery. Retain null scans and avoid tuning on evaluation outcomes.
Run scripts.test_diffuse_estimation for architecture or sampler changes.
Verify held-out chromosome independence, unresolved scans, multi-block
residual updates and agreement with Gaussian enumeration under high LD.
For fold centring run scripts.test_fold_odds and perturb the other folds
while checking the target prior and within-fold odds ratios.
Run scripts.test_diffuse_information after changing score mode. Verify
full-coverage equivalence, unequal marker information in all moves,
ID alignment and direct enumeration under the raw cohort likelihood.
For runtime changes compare seeded probabilities, effects and chain ranges, including exits from active sites. Compare chromosome-specific priors to unfactored bisection for repeated and continuous odds.
For changes to either single-site backend, build the extension and run
scripts.test_diffuse_sweep plus all diffuse tests with BEATRICE_SWEEP set
to each backend. Check residuals and generator state after each sweep,
including removals and unequal information. Preserve strict floating-point
compilation. Keep generated C code, compiled modules and builds outside Git.
For two-scale sensitivity run scripts.test_diffuse_mixture on both
backends. Check direct enumeration, ratio-one identity, the moment
rescaling and boundary refusals. Fix both shape inputs externally
before fitting. Include the one-slab control and every refusal.
Check mixture relocation against direct conditional probabilities,
effect means and residuals for correlated proxies including padding.
Run scripts.test_pair_terms and scripts.test_genome_posterior on CPU with
NumPy and a locally built Blood library after pair arithmetic changes.
Compare both priors against separate NumPy evaluations. Never ship binaries.
For joint training changes run scripts.test_joint_split on CPU. Preserve
regional anchoring, gradient values, RNG state and per-variant probabilities.
