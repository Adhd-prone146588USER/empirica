# Audit of EMPIRICA v0.1.0

Every file was read. Numbers come from `python scripts/audit_v01.py` (5 seeds, 10,000 rows, unless
stated). The original code is preserved at Git tag `v0.1.0`.

## Findings

### Critical

**1. The discovery test passes when there is nothing to discover.**
With the corruption probability set to zero and nothing else changed, the test
"injected failure region is near the top" still passes on 5 of 5 seeds. It asks only whether *any*
of the top 100 slices uses both x0 and x1. Those are the two strongest linear predictors, so errors
always cluster along their decision boundary. The project's central claim had no support.
*Fix:* tests now compare the same case with and without the fault and measure overlap with the true
region.

**2. The benchmark's mechanism could not be identified, even in principle.**
Flipping 48% of labels in a region of *every* split makes those labels look like coin tosses, exactly
as an inherently noisy region would. No analysis of the visible data can separate the two, and v0.1
offered no measurement that could. *Fix:* faults now differ between training and deployment, metered
measurements (label audit, feature re-measurement, data collection) exist, and cases without them
are graded on declining to answer.

**3. "Significant slice" was conflated with "failure".**
The null hypothesis was "error here equals error elsewhere". That is false wherever some labels are
noisier than others, so 184–574 slices were "significant" per run with no fault present. The
p-values were not wrong; they answered a different question. *Fix:* discovery claims only elevated
error. Whether it is a fault is a separate question with its own negative control.

### Serious

**4. Winner's curse.** Slices were chosen and measured on the same rows. The top slice's excess error
averaged 0.149 in sample and 0.108 on fresh data; with truly uniform error, the reported excess was
0.216 when the truth was 0. *Fix:* search on one split, estimate and test on another.

**5. The ranking favoured huge, vague slices.** The top slice covered 64% of the population on
average; the injected region covers about 9%. *Fix:* support cap, likelihood-ratio search, and
ranking by the lower confidence bound on excess error. On the new benchmark, whose faults are
stronger, the v0.1 scanner recovers regions as well as its replacement does.

**6. Final-test labels were corrupted too**, so any repair evaluation would have been scored against
wrong answers. *Fix:* sealed final data has clean labels.

**7. Ground truth travelled in the same object as investigator data.** Nothing but convention stopped
access. *Fix:* separate objects, import checks and a canary test. See
[ARCHITECTURE](ARCHITECTURE.md#isolation-of-ground-truth).

### Moderate

**8. Multiple testing.** Benjamini–Hochberg was applied to about 17,000 overlapping, complementary
slices. Its guarantee needs independence or positive dependence, and slices paired with their
complements are negatively dependent. In simulation it was conservative, not liberal (0 of 25
uniform-error datasets produced a discovery), so this was a gap in justification rather than an
observed failure. More importantly, false-discovery *rate* means little when one true region makes
hundreds of overlapping slices "true". *Fix:* Holm's method on at most three non-redundant,
pre-selected slices, valid under any dependence.

**9. Features after the sixth were silently ignored** (`max_features=6`). *Fix:* all are scanned.

**10. Reports lacked provenance** the charter promised: no model configuration, code hash or data
hash. *Fix:* the ledger.

**11. The charter named a validation partition that did not exist.** *Fix:* documented partitions with
tests that no row is shared.

## What was sound

Seeded generation was deterministic, the split preceded analysis, true labels were not columns in
the visible frames, the BH arithmetic was correct, and the README was candid that causal claims
were out of scope.

## Did the old tests establish the documented claims?

| Claim | Established by v0.1 tests? |
|---|---|
| Benchmark is reproducible | Yes |
| Hidden metadata is separate | Partly: only three column names were checked |
| Injected subgroup is discoverable | **No** (finding 1) |
| False discoveries are controlled | **No**: never tested |
