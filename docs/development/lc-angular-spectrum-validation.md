# LC angular-spectrum update — 8 December 2026

Implemented on `feature/lc-angular-spectrum-20261208`, based on
`fa39073a7f71ee159986c05acb316112a0049931`. Local only; not merged or published.

## Change

Static (fixed director and self-consistent), TD, longitudinal soliton and
transverse eigensoliton workflows now share scalar square-root diffraction
with the carrier removed and `n_ref = material.no`. The local index phase
response and its Strang ordering are unchanged. The existing optical-substep
policy is reused; material time steps and longitudinal sampling are unchanged.

The common envelope symbol is
`beta = sqrt((2*pi*no/lambda)^2 - (2*pi)^2*(fx^2+fy^2)) - 2*pi*no/lambda`.
The implementation rationalizes this difference to avoid near-axis cancellation.
Propagating and grazing modes are retained; evanescent modes are filtered.
Negative-distance kernels invert retained modes without amplifying evanescent
components. The eigenproblem operates in the retained Fourier subspace and
projects the local potential into that subspace.

Previously longitudinal solitons propagated with Fresnel diffraction and a
mean effective index, while their beta diagnostic used a different reference.
Transverse eigenmodes also used a mean effective index. The common `no` reference
removes that inconsistency. Old stationary profiles/beta values need not be
identical; this is an optical-model change, not just a plotting or phase shift.

Results identify dispersion, reference index, carrier convention and cutoff
policy. Checkpoints identify the optical model. Old checkpoint files remain
readable, but cannot silently continue a Fresnel run with angular-spectrum
steps. New checkpoint continuation remains supported.

## Validation

Local CPU tests, no cluster access, installation, jobs or manuscript changes.
Python 3.12 and scientific dependencies were read from the existing desktop
environment; source was loaded from the isolated branch. Pytest tooling was
copied into an ignored local directory. Bytecode writes were disabled. Nothing
was installed into either desktop environment.

- Regression selection: **233 passed, 3 skipped, 1 deselected** (58.99 s).
  Includes LC propagation/source, static local/relaxed/frozen workflows,
  soliton/eigenmode and existence checks, TD, checkpoint continuation,
  periodic translations, optical substeps, ownership facades, shared optics,
  PR static and transverse-static checks.
- Final focused selection: **23 passed** (10.94 s), including the new numerical
  tests, periodic-y trajectories and TD checkpoint tests.
- Additional unified execution and LC product checks: **20 passed** (18.35 s),
  including static/TD continuation and result handling.
- Independent plane-wave phase checks cover static and frozen-director TD;
  dtype, grazing/cutoff, semigroup and backward retained-band checks pass.
- The angular-spectrum correction approaches Fresnel with fourth-order
  transverse-frequency error, as expected.
- Weak-angle self-consistent static vs previous Fresnel kernel: relative field
  difference **7.24977e-7**; maximum director difference **1.89315e-12**.
- Weak-angle TD vs previous Fresnel kernel: relative field difference
  **7.24981e-7**; maximum director difference **3.72258e-13**.
- Frozen-director eigenmode residual **1.97e-13**. Relative propagation errors
  for 16, 32, 64 steps over 1 um: **1.52095e-7, 3.80236e-8, 9.50590e-9**;
  halving the step reduces error by four. Hermiticity and exclusion of
  evanescent eigenmodes pass, including a one-mode retained subspace.

Raw logs, JUnit numerical properties and preservation receipt are in the
adjacent `lc-angular-spectrum-evidence-20261208` directory. The numerical
comparisons are bounded regression cases, not a physical convergence claim
for every historical soliton or a new validation of long-duration LC TD.

## Investigated test failures and limits

The old long-distance periodic-centroid test assumed a single-ray slope for
a finite-width beam. That relation is not exact for nonseparable square-root
dispersion. The uniform-director test now compares its entire trajectory with
an independently evaluated homogeneous angular-spectrum solution, while both
uniform and biased cases still require monotonic motion and periodic wrapping.
The independent trajectory agrees within 5e-8 um, including roundoff amplified
when the circular first moment becomes small. No production physics was
modified to satisfy this test.

The pre-existing GUI test
`test_main_window_td_from_static_live_stop_and_reference_fields` fails because
its expected label omits `(z unspecified)`; failure cleanup then aborts on a
live QThread. The identical failure was reproduced on the untouched base and
excluded from the final regression selection. No GUI code was changed.

An initial Python 3.9 test attempt could not collect the Python >=3.10 code.
An initial eigenmode test unintentionally used a float32 grid; it was corrected
to float64 for a double-precision convergence test. A long existing 100/200/500
step soliton-TD diagnostic was interrupted and is not claimed as passed.

This remains a scalar reference-medium angular-spectrum plus local phase-screen
model. It does not add vector anisotropic Maxwell propagation, backward waves,
or LC GPU support. Spatially varying director cases still require optical-step
refinement. Evanescent filtering and absorbing boundaries can remove power.
Only equal-wavelength LC channel stacks are supported, as before.

## Preservation and review

The 50 source/installed file pairs from the preceding equation audit match
their saved hashes. All 23 pre-existing top-level LC core modules, including
normalization, director CN/Picard, bias, source, response and z marching, remain
byte-identical to the base. Shared optics, algorithms and PR source files are
unchanged. Original checkouts, both installations, saved beams/results and the
manuscript were not edited.

Next: review this branch and decide whether to adopt it. No merge, package
replacement, publication or research run has been performed.

## Focused review before PR publication

Review on 8 December 2026 checked shared dispersion/reference index, phase
sign/carrier removal, cutoff, eigenmode parity, checkpoint continuation and
physics isolation. One numerical issue was reproduced and corrected: parity
projection leaves a null complement in the Fourier eigensolver basis. Its
zero eigenvalues could compete with physical modes at zero or negative beta,
returning a near-zero projected field or the wrong even mode.

The solver now shifts only the requested parity subspace above that complement.
This changes numerical eigenvalue selection, not the physical operator or
eigenfields. Physical beta and residual diagnostics remove the shift. A seed
removed by parity/propagating-band projection is rejected explicitly.

Eight analytic cases cover 00, 10, 01 and 11 modes, with and without evanescent
frequencies on the grid. All match the free-medium propagation constant, unit
field norm and requested parity. The final selection (new optics tests, optical
substeps, soliton polishing/existence, TD checkpoints and unified execution)
passes **48 tests** in 7.09 seconds. No blocking findings remain in this focused
review. The pre-existing GUI failure remains an unrelated limitation.

[Machine-readable results](lc-angular-spectrum-review-results.json) record the
review numerical properties. The earlier 233-test regression predates the parity
correction; the final 48 tests check that correction and affected workflows.
Counts overlap and must not be added as unique tests.
