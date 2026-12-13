# Linear Solvers & Sparsity

In nonlinear least squares, the normal equations at each iteration have the form:

```math
(J^T W J + \lambda D) \Delta \mathbf{x} = -J^T W \mathbf{r}
```

## Automatic Dense vs Sparse Block Selection

`NLLSModel.jl` automatically inspects the variable-cost bipartite graph (`getvarcostmap(problem)`):
- For small or dense problems, it assembles the Hessian into a `BlockDenseMatrix`.
- For larger sparse problems ($\ge 40$ total degrees of freedom with sufficient block sparsity), it assembles the Hessian into a `BlockSparseMatrix` and symmetrifies into a `SparseMatrixCSC`.

## Selecting the Linear Solver Backend

Set the `linsolver` keyword in `OptimizationOptions` (or `NLLSOptions`):

- `:auto` (default): Uses dense Cholesky for `BlockDenseMatrix` and static systems, and sparse Cholesky (CHOLMOD) for `BlockSparseMatrix` from DampedLinearSolve 0.2.1 (sparse $LDL^T$ from `LDLFactorizations.jl` before it, and still for a `Float32` system where CHOLMOD is `Float64` only).
- `:ldl`: Uses `LDLFactorizations.jl` for sparse systems and Bunch-Kaufman symmetric indefinite factorization for dense/static systems.
- `:cholesky`: Uses Cholesky factorization for both dense and sparse systems; if the matrix is not positive definite the solve reports `NotPositiveDefinite`, with no fallback, and the iterator handles it (LM raises the damping).
- `:qr`: Uses QR factorization for maximum numerical stability on ill-conditioned systems.

```julia
using NLLSModel

options = OptimizationOptions(
    iterator = :levenbergmarquardt_dtd,
    linsolver = :ldl
)
res = optimize!(problem, options)
```

## Eliminating Variables: `reduction` and `storage`

Whether eliminable variables (`iseliminable`, for example bundle-adjustment landmarks) are eliminated by a Schur complement is a
choice about the layout of the linear system, so it is made where the system is built: by keywords of
`optimize!(model, options; reduction, storage)` and of [`optimvars`](@ref), not in `OptimizationOptions`. The optimizer
eliminates exactly when the Hessian prototype it is given is a `SchurBlockHessian`. `linsolver` names only the solver for
the system that is left (the reduced system, after elimination).

- `reduction = :auto` (default) eliminates when the model has eliminable variables and the structure fits (each eliminable
  variable coupled only to retained variables; a variable of any size BlockLinearSystems takes as a block), and falls back to no elimination otherwise.
  `:eliminate` eliminates or throws an `ArgumentError`. `:none` never eliminates. Other values are an `ArgumentError`.
- `eliminate = nothing` (default) leaves the choice of variables to the `iseliminable` trait. Give it a variable type, a
  Boolean mask, an index or a list of indices to choose the eliminated variables for this call instead, for example
  `optimize!(model, options; eliminate = Point3D)` for a type whose trait is not set, or to eliminate different
  variables of one model in different calls. The same selection is used by `reduction = :project`.
- `storage = :auto` (default) stores the reduced system dense or sparse from the predicted fill of its Cholesky factor;
  `:dense` and `:sparse` force it. With nothing eliminated it chooses the storage of the Hessian itself in the same way:
  `:auto` decides from its block sparsity, `:dense` and `:sparse` force it.
- `max_dense_bytes` (default 256 MiB) caps a dense matrix: `:auto` stores a larger one sparse, and `:dense` throws an
  `ArgumentError` giving its size.

```julia
optimize!(problem, options; reduction = :eliminate, storage = :sparse)
```

The same keywords, with the same rule, apply to `formulation = :jacobian` (the residual and the Jacobian). There the
eliminated variables are eliminated by QR of their rows of the Jacobian, so `JᵀJ` is not formed for them: the prototype
handed to the optimizer is a `SchurBlockJacobian`, and `storage` chooses the storage of the reduced system the same way.
The Jacobian path also needs each eliminated variable to be in at least one cost.

### Variable projection: `reduction = :project`

`reduction = :project` eliminates the same variables another way. The optimizer is handed a problem in the retained
variables only. At each point it evaluates, every eliminated variable is re-solved to convergence with the retained
variables held ([`optimizesingles!`](@ref), threaded over the eliminated variables, starting from where they were at the
last accepted step, with the same `OptimizationOptions`), and the cost is the least cost over the eliminated variables.
The linearization is reduced to the retained variables with the eliminated blocks undamped, so the optimizer's damping
acts on the retained variables only. It is reduced as it is formed: the costs are taken eliminated variable by
eliminated variable, and each one's Hessian block, coupling and gradient are folded into the reduced system as soon as
they are assembled, so no block is kept per eliminated variable. The memory of the linearization is the reduced system
(one per thread when it is threaded) and one eliminated variable's blocks, whatever the number of eliminated variables;
`:eliminate` stores every eliminated variable's blocks. The reduced system is stored dense or sparse as under
`:eliminate`: `storage = :auto` applies the same rule to the same pattern, and `:dense` or `:sparse` forces the choice. A
sparse one is handed to the optimizer as a `SparseMatrixCSC`, and its threads share one pattern, each with values of
its own.

An eliminated variable's Hessian block may be singular at a re-solved point: a variable that the residuals there determine
only in some directions (a distant point seen with little parallax, say). It is then inverted by its pseudo-inverse,
which gives the reduced system in the limit of zero damping on that block. Only a block with negative curvature (from a
robust kernel's second-derivative term), or one that is not finite, cannot be reduced: that is an `ArgumentError`, which
suggests `:eliminate`.

```julia
optimize!(problem, options; reduction = :project)
```

With `formulation = :jacobian` each eliminated variable's rows of the Jacobian are reduced by QR as soon as they are
assembled, and the rows left are folded into a running triangular factor of the reduced Jacobian. The optimizer is handed
that factor: the same least-squares problem, with no normal equations formed. The memory is again independent of the number
of eliminated variables: a few matrices of the reduced system's size per thread, and the rows of one eliminated variable.
The factor is always dense: `storage = :sparse` is an `ArgumentError` with `formulation = :jacobian`.
It takes `linsolver = :auto`, `:qr` or `:lsmr`. The folding calls LAPACK from each thread, so with several Julia threads set
`BLAS.set_num_threads(1)`. An eliminated variable whose Jacobian is rank deficient at a re-solved point is reduced by
its pseudo-inverse, as on the Hessian path, the directions it does not determine dropped; only a Jacobian that is not
finite cannot be reduced.

Its costs: a re-solve of every eliminated variable at each trial point, so an iteration costs more than under
`:eliminate`; in return it can take fewer iterations when the eliminated variables are far from their optimum, and on a
problem linear in the eliminated variables its iterates do not depend on their starting values. It needs
`SecondOrderOptimization` loaded, more than one unfixed variable, eliminated
variables each with at least as many residual rows as dimensions; otherwise it is an `ArgumentError`, raised before any
work. `:auto` never chooses it.

## Choosing a Configuration Automatically

[`recommendoptimizer`](@ref) chooses the formulation, `reduction`, `storage`, linear solver and iterator for a model by
hand-written rules, from the model's structure and from one linearization and factorization of its Hessian at
the model's current values. That probe measures the spread of the Hessian's diagonal, a lower bound on the condition
number of the Jacobi-scaled Hessian, and how long a cost evaluation, a linearization and a solve take. When the Hessian is
ill-conditioned, or cannot be factorized undamped, it also evaluates the Jacobian once and tests its rank along the
Hessian's weakest direction: a rank-deficient Jacobian (a gauge freedom, say) keeps the Hessian path, where damping
handles it, and a full-rank one goes to the Jacobian path, which does not square its conditioning. `reduction` and
`storage` are what `:auto` builds; the other three choices follow the rules in its docstring. Every threshold in them is
a starting value, not yet measured.

The result, an [`OptimizationRecommendation`](@ref), explains itself when displayed. For a 2D pose chain of 30 poses with
40 eliminable landmarks, at its starting values:

```
julia> rec = recommendoptimizer(model)
OptimizationRecommendation for 70 unfixed variables of total dimension 170, 130
costs and 290 residual rows, at the model's current values:
  formulation = :hessian
      Every cost is a residual, and the condition estimate of the Jacobi-scaled
      Hessian, 118000.0, is below 1.0e12: the normal equations are accurate
      enough.
  reduction   = :eliminate
      What reduction = :auto builds on the Hessian path: 80 of the 170
      dimensions are eliminated (the Schur complement), leaving a reduced system
      of 90.
  storage     = :sparse
      What storage = :auto builds: the 90×90 reduced system is stored sparse,
      from the predicted fill of its Cholesky factor.
  linsolver   = :cholesky
      Cholesky of the reduced system, which linsolver = :auto uses for the Schur
      complement.
  iterator    = :dogleg
      Dogleg: a trust-region method that starts from the Gauss-Newton step and
      controls its length.
Measured once each, after a warm-up call: a cost evaluation 3.71 μs, a
linearization 12.8 μs, an undamped solve 43.4 μs. The thresholds are starting
values, not measured.

The same choices, by hand (with SecondOrderOptimization loaded):
  optimize!(model,
      OptimizationOptions(iterator = :dogleg,
          linsolver = :cholesky);
      formulation = :hessian, reduction = :eliminate, storage = :sparse)
```

There are two ways to use it, with `using SecondOrderOptimization`:

- `optimize!(model, rec)` runs the recommendation. Other keywords (`maxiters`, `maxtime`, the tolerances) go to
  `OptimizationOptions`; a keyword the recommendation sets is an `ArgumentError`.
- Copy the printed call and change it as needed. The options are then fixed in the code, which also saves the one
  dynamic dispatch of building them from the recommendation's values.

A recommendation holds for the model and the values it was made from: it is not checked again when it is used.

## Single Precision

`precision = Float32` (a keyword of `optimize!(model, options; ...)`, [`optimvars`](@ref) and [`optimvars_nls`](@ref);
default `Float64`) builds the linear system in single precision: the Hessian (with `formulation = :jacobian`, the
Jacobian), its Schur or QR reduction and its factorization. Everything else stays in double precision: the
variables, the residuals, each cost's derivatives (computed in `Float64` and narrowed as they are added into the
system), the cost, the gradient, the step and every test the optimizer makes. Because the gradient is exact, the
optimizer converges to the double-precision answer, in the same or a few more iterations; inside the linear solve
the system is conditioned by powers of two, so the single-precision factorization works on a well-scaled matrix.

```julia
julia> o = OptimizationOptions(iterator = :levenbergmarquardt);

julia> for T in (Float64, Float32)
           r = optimize!(deepcopy(model), o; reduction = :eliminate, storage = :dense, precision = T)
           println("precision = $T: ", r.niterations, " iterations, cost ", r.bestcost, ", converged ", isconverged(r))
       end
precision = Float64: 5 iterations, cost 2.0947539345256057, converged true
precision = Float32: 5 iterations, cost 2.094753934525606, converged true
```

(a bundle adjustment of 30 cameras and 1500 eliminated landmarks with noisy measurements.)

**When it pays.** Measured on one thread of an Apple-silicon machine, against `Float64` on the same problem:

- The system holds half the memory: bundle adjustment of 60 cameras and 5000 landmarks, 51 → 28 MB on the Hessian
  path with elimination, and 2.6 GB → 1.3 GB on the Jacobian path (dense reduced), 945 → 482 MB (sparse reduced).
- A solve is faster where it is dominated by the factorization of a large dense matrix: 1.7× on the Jacobian path
  with a dense reduced system (3.8 s → 2.3 s per solve), 1.2× on the Hessian path (85 → 72 ms); elsewhere it is about
  the same, and on small problems nothing changes.
- The iterations are the same on the Hessian path, and one or two more on the Jacobian path.

So single precision is worth it for a large problem whose linear system is the memory or the time: elimination with a
large reduced system, or the Jacobian path's tables. On the Jacobian path, check the time on the whole run, not per
solve (below).

**When it does not.** On an ill-conditioned problem (a monomial polynomial fit of degree 10 or more) the Hessian path
in single precision does not converge: the Jacobian path, whose QR works at the condition number of `J` rather than
of `JᵀJ`, is the remedy. A sparse Jacobian without elimination offers only `:lsmr` in single precision (sparse QR is
double only), whose inexact steps may not converge. Some large sparse problems without elimination converged in double
and not in single on the Hessian path too. Check the result's `isconverged`.

On the Jacobian path the single-precision QR loses accuracy where the residual at the solution is large against the
gradient (its error grows with the residual; it is not refined), and the optimizer then takes rejected steps near the
optimum. On bundle adjustments of 10 × 300 to 60 × 5000 cameras and landmarks with elimination and a dense reduced
system (Levenberg–Marquardt, one thread, no time limit), `Float32` took one to three more iterations and 1.6 to 2.0
linear solves per iteration (`Float64`: 1.0 to 1.1), stopped on lack of progress 6e-5 to 1e-4 from the `Float64`
solution, and spent 1.4 to 2.3 times as long in the linear solver, although each solve was 22 % to 36 % faster. There
single precision saves memory, not time.

**Which solvers offer it.** Dense systems: every solver. Sparse systems: `:ldl` (and `:cg`, `:minres`, `:lsmr` with
Krylov.jl), `:cholesky` where SparseArrays' CHOLMOD factorizes single precision (checked: Julia 1.13, not 1.10); sparse QR (`:qr`, and `:auto` where it means QR) is
double only. A solver that does not offer single precision for the system is an `ArgumentError` when the system is
built, naming those that do, so with sparse storage name the solver (`linsolver = :ldl`, or `:cholesky`).
