# Liquid-Crystal Model Contracts

This document is the canonical Product-level scientific contract for LCProp's
liquid-crystal (LC) workflows. It records the current equations,
normalization, boundary conditions, coupling cadence, supported numerical
choices, and scope limitations without reproducing historical development or
validation narratives.

## Coordinates, state, and units

The physical runtime grid uses micrometres. The LC director solvers use
dimensionless coordinates

```text
u = 2 x / d
v = 2 y / d
w = 2 z / d
```

where `d = x_aperture_um` is the LC thickness. The optical and director
grids share cell centres. Their spacings are `du = 2/Nx`,
`dv = 2 dy_um/d` and `dw = 2 dz_um/d`. The requested length must equal a
positive whole number of steps to within two binary64 units in the last
place. For incompatible input the error suggests an equal spacing. No
step or length is changed automatically.

The material state is the director angle `theta` in radians. Static
self-consistent results retain one accepted director plane per longitudinal
slice. TD results retain a director stack `theta(z, x, y)` at each accepted
material time. Retained LC volume coordinates identify slice midpoints,
`z_k = (k + 1/2) dz`.

## Static director equation

At one longitudinal slice, the normalized fully nonlinear static equation is

```text
0 = laplacian_uv(theta) + (b + bi I) sin(2 theta).
```

The x walls lie half a cell outside the first and last samples. Each
ghost angle is `2 theta_bc - theta_adjacent`, so their midpoint is the
prescribed wall angle. All cells contribute to the residual. The y
direction is periodic. The implicit solve uses a sine transform in x
on CPU or an equivalent endpoint correction for batched tridiagonal
solvers. Both use the periodic Fourier basis in y.

The analytic dark profile seeds a discrete Newton solve. For zero
anchoring angle the first discrete mode appears at
`b = 2 sin²(pi/(2 Nx))/du²`. The solver selects the positive branch
above that threshold. The equilibrium is tiled in y. If the initial
angle is exactly zero everywhere, torque can vanish even above an
optical threshold. A zero residual alone does not demonstrate stability.

The electrical coefficient is dimensionless:

```text
b = delta_epsilon epsilon_0 V_bias^2 / (8 K),
```

unless an explicit internal `b_override` is used. `K` is in N, voltage is in
V, and `delta_epsilon` is dimensionless.

The optical coefficient has units of square micrometres:

```text
bi = (ne^2 - no^2) d^2 P / (8 no c K),
```

with SI conversion applied in the implementation. New LC requests use
`ordinary_index_v1`. The scalar irradiance relation is
`P I = no ε0 c |E_peak|² / 2`. This fixed impedance approximation is
independent of the propagation reference. It neglects polarization and
walk-off corrections to the power conversion.

Untagged saved LC requests are read as `legacy_v1` (denominator 8 c K).
Use this setting for reproduction. For equivalent optical drive in a new
request, select the ordinary index and multiply every original incident
power by no. Absolute irradiance scales by no, while power fractions and
normalized fields remain unchanged for identical discretization and inputs.
Do not switch conventions during a checkpoint continuation. `P` is the total enabled
incident power. The launched channel fields are normalized so the director
intensity `I` is in `1/um^2`; consequently `bi I` is dimensionless.

## Time-dependent director equation

LC material time is nondimensional. With the production mobility equal to
one, the implemented continuous equation corresponding to the CN/Picard
update is

```text
partial_t theta = laplacian_uv(theta)
                + (b + bi I) sin(2 theta)
                + gamma_z partial_ww theta.
```

The optional longitudinal term uses the centred neighbor expression
`gamma_z*(theta_prev - 2 theta + theta_next)/dw^2`. At each end the ghost equals
the adjacent interior sample (zero flux). A dimensionless `gamma_z=1` gives isotropic
curvature. For nonzero coupling, the full elastic operator L acts at
both endpoints. With s = dt/(2 mobility) and F the existing drive, solve
(I - s L) delta = 2 s L(theta_old) + s (F_old + F_trial).
The increment has homogeneous wall data. A cell-centred cosine transform
in z reduces the implicit problem to independent transverse solves.
Each Picard correction recomputes the light from the same entrance on
the trial stack. Failure to satisfy the RMS update tolerance aborts
the interval. Coupled restarts require the stack_cn_neumann_v1 marker.
This path needs additional stack storage and optical passes.
Check timestep convergence separately when coupling is nonzero. `gamma_z=0` is the GUI/default contract. `dt` and
`Nt` are explicit fixed material-time controls. The solver does not infer a
physical time unit or stop automatically at steady state.

At zero coupling each accepted material interval uses one complete optical pass from the
entrance field through the frozen prior director stack. Every slice is then
updated from the corresponding midpoint optical intensity. Cancellation is
accepted only between complete material intervals, so a checkpoint always
contains an accepted state.

## Optical response and propagation

For extraordinary-polarized scalar propagation, the effective index is

```text
                  ne no
n_eff(theta) = ------------------------------.
               sqrt((ne cos theta)^2 +
                    (no sin theta)^2)
```

Over distance `dz`, the LC phase response is

```text
exp(i (2 pi / wavelength) dz (n_eff - n_ref)),
```

with `n_ref = no` in static, TD, longitudinal soliton and transverse
soliton workflows. LC's carrier-removed scalar angular-spectrum kernel is

```text
beta(fx,fy) = sqrt((2 pi no / wavelength)^2 - (2 pi)^2 (fx^2 + fy^2))
             - 2 pi no / wavelength
H(dz) = exp(i dz beta).
```

The carrier removal retains the established envelope phase convention.
Grazing modes are retained; evanescent modes are filtered (also at zero
and negative distance). Power is conserved only in the retained band in
the absence of absorbing boundaries. The transverse eigenproblem uses the
same dispersion and reference index in the propagating Fourier subspace,
with the local index potential projected into that subspace.

The split-step propagator applies the LC response with its established
Strang ordering. Optical substeps refine a
fixed physical propagation increment; they do not change material-z sampling
or the optical/material refresh cadence.

Current LC propagation uses one diffraction and material-response wavelength.
All enabled channels must therefore declare exactly the same wavelength.
Per-channel-wavelength LC propagation is not implemented.

This is exact scalar diffraction in the reference medium, combined with a
local split phase response. It is not exact vectorial anisotropic Maxwell
propagation, nor does it include back-reflection. Optical step refinement
remains necessary for a spatially varying director. No director equation,
material normalization, finite-difference stencil, or CN/Picard step changes.

The December 2026 migration replaces Fresnel diffraction in static/TD and
longitudinal solitons; older soliton references used mean effective indices.
Old and new stationary solutions therefore need not be identical. Results
record the dispersion, carrier convention and reference index. Checkpoints
record `lc_optical_model`; an absent or different marker prevents continuation
under the new model, while saved results and checkpoints remain readable.

## Coherence and director-driving intensity

Fields sharing an explicit coherence group are summed before intensity is
formed. Intensities from different groups are then added. The same grouped
intensity convention drives the LC director and is used for power and result
products. Legacy request-level coherence is migrated to explicit groups.

## Transverse optical boundaries

Propagation workflows support the shared material-neutral boundary policies:

- `periodic`: exact no-op on the FFT cell;
- `sponge`: a smooth field-amplitude absorption rate
  `exp(-gamma(x,y)*abs(delta_z))`, accumulated with physical distance and
  invariant to optical-substep subdivision;
- `tukey`: a discrete separable square-root Tukey window, applied as an
  apodization rather than interpreted as an absorption rate.

These boundaries reduce optical wraparound. They do not replace aperture,
grid, `dz`, or optical-substep convergence studies. Director x boundaries
remain Dirichlet and director y boundaries remain periodic regardless of the
optical boundary selection.

Stationary LC soliton and existence-curve workflows have a periodic-only
transverse optical contract. Headless nonperiodic stationary requests are
rejected, and the GUI fixes and labels the stationary selection as Periodic.
No nonperiodic stationary eigenproblem is implied.

## Static workflows and convergence

`fixed_theta` propagates through a prepared dark/bias director and performs no
self-consistent material solve.

`local_self_consistent` marches in z. At each slice it seeds from the last
accepted director plane, alternates CN/Picard director relaxation with a
refreshed optical midpoint calculation, and carries only the accepted optical
field into the next slice. The selected optical boundary is applied to every
actual midpoint propagation.

By default the refreshed residual must pass two tests. Its RMS and
maximum absolute value must each be at most 0.0001 times the corresponding
norm of `bi I_mid sin(2 theta_dark)`. The absolute ceilings remain in force. To avoid dividing by zero,
each relative target has a floor of
`max(1e-11, 32 eps64 (du^-2 + dv^-2))`. Single precision can fail this
test. Use double precision for weak signals. Setting `static_relative_tol`
to `None` explicitly selects absolute-only checks. The default budget is
600 iterations per optical pass and three passes per slice. Optional director-update thresholds do not
replace residual acceptance. Execution may finish while one or more slices
remain nonconverged; the result retains `all_slices_converged=False`,
per-slice termination reasons, and residual diagnostics, and the GUI reports
the run as scientifically nonconverged rather than as a successful solve.

## Stationary solitons and existence curves

The stationary solver alternates the existing director relaxation and
periodic optical fixed-point map, with optional transverse eigenpair
polishing. It reports propagation constant/eigenvalue, residuals, director
maximum, optical profile, and convergence. Existence curves sweep physical
power and may reuse the preceding accepted member as a continuation seed.

These workflows do not provide a spectral stability calculation. TD
propagation from a retained stationary result is a separate finite-time
evolution, not an eigenvalue-stability proof.

## Backend and precision

LC production workflows currently execute with NumPy. They do not dispatch
scientific work through CuPy or an automatic backend. GPU Slurm profiles are
therefore not applicable to LC production requests.

Headless local static and TD workflows support NumPy `float64/complex128` and
`float32/complex64`; focused Product regressions compare both paths. The LC
GUI represents the conservative `float64` choice. Users remain responsible
for problem-specific grid, timestep, and precision convergence before
publication use.

## Persistence, continuation, and remote scope

Experiment files support static and TD requests. They preserve beam/coherence
intent, boundary selection, precision, solver controls, and compatible
LaunchPane presentation state. Soliton and existence requests are not
experiment-file workflows.

Static and TD checkpoints contain accepted continuation state. Compatibility
validation rejects changes to scientific request fields, including the
optical boundary; TD may change only the number of additional requested
steps. Experiment files describe a request and are not continuation
checkpoints.

All displayed workflows execute locally. Slurm transport is currently limited
to canonical static propagation and remains NumPy-based. LC has no Fast/Full
retention selector, CuPy production path, TD/soliton Slurm path, input-screen
launch-element request, runtime estimator, or spectral stability solver.

## Implementation sources

The executable contracts are owned by:

- `src/lcprop/lc/requests.py`, `normalization.py`, `bias.py`, and
  `coupling.py`;
- `src/lcprop/lc/theta_cn.py`, `theta_picard.py`, and
  `theta_cn_zcoupled.py`;
- `src/lcprop/lc/optical_response.py`, `propagation.py`, and `source.py`;
- `src/lcprop/lc/workflows/`;
- the LC-owned persistence, transport, products, and GUI modules.

Historical derivations, validation campaigns, performance studies, and
rejected approaches are Research records, not dependencies of this Product
contract.


## Continuing older LC work

New grid summaries identify `cell_centres_reflected_dirichlet_v1`.
Resume older checkpoints in their original solver. A stored array from
the former mesh cannot seed continuation or static-to-TD transfer on
the new mesh. Older schema-3 static experiments keep their saved
iteration budgets and receive the new relative tolerance by default.
Check reported convergence when reusing a small budget.
