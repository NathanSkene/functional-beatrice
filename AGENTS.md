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
