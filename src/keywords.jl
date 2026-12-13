# The keywords shared by every way of building or optimizing a model: `optimvars`, `optimvars_nls`, `flat_optimvars_nls`,
# `optimize!(model, options; ...)`, `NLPLSModel` and `NLLSNLSModel` take the same set, with the same names, meanings and
# defaults. Their checks and their description live here, once.

const MAX_DENSE_BYTES = 256 * 1024^2
const REDUCTION_VALUES = (:auto, :none, :eliminate, :project)
const STORAGE_VALUES = (:auto, :dense, :sparse, :blocksparse)

function check_reduction(reduction::Symbol)
    reduction in REDUCTION_VALUES || throw(ArgumentError("Unknown reduction $(repr(reduction)); expected :auto, :none, :eliminate or :project."))
    return reduction
end
# The wrappers that hand a plain Jacobian to external solvers (`flat_optimvars_nls`, `nls_callbacks`, `NLLSNLSModel`) cannot
# eliminate: `:auto` does not eliminate there, and `:eliminate` is refused up front. Returns the reduction to build with.
function check_plain_reduction(reduction::Symbol, name)
    check_reduction(reduction)
    reduction in (:eliminate, :project) && throw(ArgumentError("$name hands a plain Jacobian to external solvers, which cannot eliminate variables: reduction = $(repr(reduction)) is not supported; use :auto or :none (neither eliminates here)."))
    return :none
end
# Nor do they take `eliminate`: a selection is refused up front
check_plain_eliminate(eliminate, name) = isnothing(eliminate) ||
    throw(ArgumentError("$name hands a plain Jacobian to external solvers, which cannot eliminate variables: eliminate is not supported; leave it as nothing."))
# A single unfixed variable is never eliminated: `:eliminate` is refused for it up front, on both paths (rules.md 3)
function check_single_reduction(reduction::Symbol)
    reduction in (:eliminate, :project) && throw(ArgumentError("reduction = $(repr(reduction)) needs more than one unfixed variable; use :auto or :none."))
    return nothing
end
function check_storage(storage::Symbol)
    storage in STORAGE_VALUES || throw(ArgumentError("Unknown storage $(repr(storage)); expected :auto, :dense, :sparse or :blocksparse."))
    return storage
end
# A block-sparse Jacobian (`storage = :blocksparse`) is built by `optimvars_nls` only, with `reduction = :none`: every other
# entry point that takes `storage` refuses it up front (rules.md 3)
function check_no_blocksparse(storage::Symbol, name)
    storage === :blocksparse && throw(ArgumentError("$name does not take storage = :blocksparse: a block-sparse Jacobian is built by optimvars_nls only, with reduction = :none; use :auto, :dense or :sparse."))
    return nothing
end
# The element type of the linear system (single-precision.md, decision 6): Float64 or Float32. Returned as a constant
# (inferred as `Type{Float64}` or `Type{Float32}`, where the keyword arrives as a `DataType`), so that the code it
# selects is inferred
function check_precision(precision)
    precision === Float64 && return Float64
    precision === Float32 && return Float32
    throw(ArgumentError("Unknown precision $(repr(precision)); expected Float64 or Float32."))
end
# The wrappers that hand a plain system to external solvers take Float64 only, as they take no elimination
function check_plain_precision(precision, name)
    check_precision(precision)
    precision === Float64 || throw(ArgumentError("$name hands a plain system to external solvers, which is Float64: precision = $precision is not supported; use Float64."))
    return Float64
end

# A dense `rows`-by-`cols` matrix of element type `T` fits under the cap
densefits(rows::Integer, cols::Integer, max_dense_bytes::Integer, ::Type{T}=Float64) where T = sizeof(T) * Int(rows) * Int(cols) <= max_dense_bytes
function check_densefits(what, rows::Integer, cols::Integer, max_dense_bytes::Integer, remedy="raise max_dense_bytes or use storage = :sparse", ::Type{T}=Float64) where T
    densefits(rows, cols, max_dense_bytes, T) && return nothing
    throw(ArgumentError("A dense $(rows)×$(cols) $what needs $(sizeof(T) * Int(rows) * Int(cols)) bytes, which exceeds max_dense_bytes = $max_dense_bytes; $remedy."))
end

# What `formulation = :jacobian` supports, interpolated into the docstrings of the front door (`optimize!(model, options)`) and
# of `optimvars_nls`. The README and docs/src/index.md hold the same table, by hand.
const JACOBIAN_FORMULATION_DOC = """
| `reduction` | `storage` | Jacobian prototype | `linsolver` |
|:---|:---|:---|:---|
| no elimination | dense | `Matrix{Float64}` | `:auto`, `:qr`; `:cholesky`, `:ldl` (the normal equations, formed from `J`); `:lsmr` (with Krylov.jl) |
| no elimination | sparse | `SparseMatrixCSC{Float64, Int}` | `:auto`, `:qr`; `:lsmr` (with Krylov.jl) |
| elimination | dense | `SchurBlockJacobian{Float64, Matrix{Float64}}` | `:auto`, `:qr`, `:cholesky`, `:ldl`; `:lsmr` (with Krylov.jl) |
| elimination | sparse | `SchurBlockJacobian{Float64, SparseMatrixCSC{Float64, Int}}` | `:auto`, `:qr`, `:cholesky`, `:ldl`; `:lsmr` (with Krylov.jl) |
| `:project` | dense | `Matrix{Float64}`: the triangular factor of the reduced Jacobian (`optimize!` only) | `:auto`, `:qr`; `:lsmr` (with Krylov.jl) |

`storage = :blocksparse` is not a row of this table: `optimize!` refuses it, since no solver here takes a block-sparse
Jacobian; it is for [`optimvars_nls`](@ref) only, with `reduction = :none`.

`reduction` and `storage` are as for the Hessian path, `:auto` included: elimination when the model has eliminable
variables and the structure fits (on the Jacobian path also: each eliminated variable is in a cost), the reduced system
stored by the Hessian path's rule, and without elimination the Jacobian's storage from its fill, never dense above
`max_dense_bytes`. The `linsolver` values are those SecondOrderOptimization accepts for each prototype: its rules,
the linear system of each row and the iterators it takes are in the "Supported combinations" table of its
`JacobianObjective` docstring. Any other combination is an `ArgumentError` before anything is evaluated.
"""

# The description of the set, interpolated into the docstring of each entry point
const KEYWORDS_DOC = """
# Keywords

The same for [`optimvars`](@ref), [`optimvars_nls`](@ref), [`flat_optimvars_nls`](@ref), `optimize!(model, options)`,
[`NLPLSModel`](@ref) and [`NLLSNLSModel`](@ref).

- `unfixed = nothing`: which variables to optimize: a variable index, a variable type, a Boolean mask or a list of
  indices. `nothing` optimizes all of them; the others are left untouched.
- `numthreads = StaticInt(Threads.nthreads())`: the most threads an evaluation uses (`StaticInt` or `Integer`).
- `reduction = :auto`: whether eliminable variables are eliminated (the Schur complement). `:auto` eliminates when the
  model has `iseliminable` variables and the structure fits, and otherwise does not; `:eliminate` eliminates or throws an
  `ArgumentError`; `:none` never eliminates. The rule is the same on the Jacobian path (the residual and Jacobian, where the
  eliminated variables are eliminated by QR), which also needs every eliminated variable to be in a cost. The wrappers
  that hand a plain Jacobian to external solvers (`flat_optimvars_nls`, `NLLSNLSModel`) never eliminate: there `:auto`
  does not eliminate and `:eliminate` is an `ArgumentError`. A single unfixed variable is never eliminated under `:auto`, and `:eliminate` is an `ArgumentError` there.
  `:project` (variable projection) eliminates the same variables in another way: the optimizer sees a problem in the
  retained variables only, and at each point it evaluates, the eliminated variables are re-solved to convergence with
  the retained ones held ([`optimizesingles!`](@ref), on `numthreads` threads, from where they were at the last accepted
  step, with the caller's `OptimizationOptions`), so the cost is the least cost over the eliminated variables. It costs a
  re-solve of every eliminated variable per trial point, and the eliminated variables are not damped (the reduced system
  is formed with their blocks undamped; the optimizer damps the retained ones). The reduced system is formed by immediate
  reduction: each eliminated variable's blocks are folded into it as soon as they are assembled, and none is kept, so
  its memory does not grow with the number of eliminated variables. It takes fewer outer iterations where
  the eliminated variables are far from their optimum or nonlinear. It needs `SecondOrderOptimization` loaded (the
  re-solves are its), more than one unfixed variable, eliminated variables each with at least as many
  residual rows as dimensions (an `ArgumentError` otherwise, raised before any work). The reduced system is stored
  dense or sparse by `storage`, as under `:eliminate` (`:auto` by the same rule, on the same pattern); a sparse one is
  handed to the optimizer as a `SparseMatrixCSC` with both triangles. `:auto` never chooses `:project`. The wrappers above
  and `optimvars_nls` refuse it with an `ArgumentError`. With `formulation = :jacobian` each eliminated variable's rows of
  the Jacobian are reduced by QR and folded into a running triangular factor of the reduced Jacobian, which is what the
  optimizer is handed; no normal equations are formed, and the memory is as above. That factor is always dense
  (`storage = :sparse` is an `ArgumentError` there).
- `eliminate = nothing`: which variables are eliminated when the model is reduced (`reduction` other than `:none`), in
  place of the `iseliminable` trait: a variable index, a variable type, a Boolean mask or a list of indices, as for
  `unfixed`. `nothing` leaves the choice to the trait. It selects the same variables for `:auto`, `:eliminate` and
  `:project`, so one model can be reduced over different variables in different calls without declaring a type
  eliminable everywhere it is used. Only unfixed variables are eliminated. The wrappers that hand a plain system to
  external solvers (`flat_optimvars_nls`, `NLPLSModel`, `NLLSNLSModel`) never eliminate: there anything but `nothing` is
  an `ArgumentError`.
- `storage = :auto`: storage of the matrix the solver receives: the Hessian, the reduced system under elimination (on
  either path), or the Jacobian. `:auto` chooses from the structure (the sparsity of the Hessian, the predicted fill of the reduced
  system's Cholesky factor, or the fill of the Jacobian); `:dense` and `:sparse` force the choice. On the Jacobian path the
  Jacobian is a `Matrix{Float64}` or a `SparseMatrixCSC{Float64, Int}`, and `optimize!(...; formulation = :jacobian)` hands
  either to the optimizer. On the Hessian path a single unfixed variable's Hessian is always dense, so `:sparse` is an
  `ArgumentError` there.
  `:blocksparse` (a BlockLinearSystems `SparseBlockLinearSystem` Jacobian) is taken by [`optimvars_nls`](@ref) only, and
  requires `reduction = :none` (with `:auto`, the default, or `:eliminate` it is an `ArgumentError`); `:auto` never
  chooses it, and every other entry point here (`optimize!` included) refuses it with an `ArgumentError`.
- `max_dense_bytes = $MAX_DENSE_BYTES` (256 MiB): under `storage = :auto` a dense matrix larger than this is not chosen (it is
  stored sparse instead); under `:dense` a larger one is an `ArgumentError` saying how large it would be, raised before it
  is allocated. A single variable's Hessian has no sparse alternative, so above the cap it is an `ArgumentError` either way.
- `min_work`: per-thread floor of the fill, in the work estimate of the formulation: on the Hessian path (the Hessian fill,
  forming `JᵀJ` and `Jᵀr`; default $MIN_WORK_PER_THREAD_HESSIAN) one number written, per cost `m * n * (n + 1)`; on the Jacobian path (the
  Jacobian fill, writing `r` and `J`; default $MIN_WORK_PER_THREAD_JACOBIAN) one entry of `r` or `J` written, per cost `m * (n + 1)`.
- `min_work_cost = $MIN_WORK_PER_THREAD_COST`: per-thread floor of a cost evaluation, one residual entry, per cost `m`.
- `precision = Float64`: the element type of the linear system, `Float64` or `Float32` (anything else is an
  `ArgumentError`). With `Float32` the Hessian (on the Jacobian path the Jacobian), its reduction and its factorization
  are single precision; the variables, the residuals, the cost, the gradient and the step stay `Float64`, each cost's
  derivatives are computed in `Float64` and narrowed as they are added into the system. The byte counts of
  `max_dense_bytes` and of the dense-or-sparse decisions are of the system in this precision. Which solvers offer
  `Float32` is DampedLinearSolve's table (its "Precision"); one that does not is an `ArgumentError` when the system is
  built. The wrappers that hand a plain system to external solvers (`flat_optimvars_nls`, `NLPLSModel`, `NLLSNLSModel`,
  `nls_callbacks`) take `Float64` only.

Each kind of work is split over `clamp(work ÷ floor, 1, numthreads)` threads: one thread when its estimate is below
twice the floor, and every thread at a floor of 0. The costs of each type are split into one chunk per thread, so the
count is also never more than the largest number of costs of one type: a thread beyond that would have nothing to do. The Hessian fill uses at most $MAX_THREADS_HESSIAN threads: each thread fills its own
copy of the linear system, which costs work in proportion to the size of the system, so on large systems more threads
were measured to be slower (the number of copies is also capped by memory). The defaults were measured on cheap residuals,
on one machine; a costly residual could thread earlier than they let it.

Here `m` is a cost's residual length (1 for a general [`AbstractCost`](@ref)) and `n` the total dimension of its
unfixed variables; each estimate is summed over all costs and computed once, at setup. The work of the residual
functions themselves is not estimated.
"""
