module SecondOrderOptimizationExt

using NLLSModel
using SecondOrderOptimization
using OptimizationVariableInterface
using Static
using PrecompileTools: @setup_workload, @compile_workload
import NLLSModel: MIN_WORK_PER_THREAD_HESSIAN, MIN_WORK_PER_THREAD_COST, MIN_WORK_PER_THREAD_JACOBIAN, MAX_DENSE_BYTES, KEYWORDS_DOC, JACOBIAN_FORMULATION_DOC,
    OptimizationRecommendation, precompile_cases

# Hands `resjac!` to the optimizer with `prezeroed = true`: the structural zeros of `J` are already in place (the optimizer
# allocates `J` as zeros and, from SecondOrderOptimization's Z1, neither re-zeroes it nor writes anything but this evaluator's
# entries), and the evaluator writes every entry that can be non-zero on every call, so it need not fill `J` first.
# A struct rather than a closure, so the objective's type is concrete.
struct JacobianResJac{RJ}
    resjac!::RJ
end
(w::JacobianResJac)(r, J, x) = w.resjac!(r, J, x; prezeroed=true)

# What a solve of a model is built from: the objective, the cost functor (which knows the unfixed variables), the start
# point and the functor that writes a solution back. A `ModelWorkspace` keeps one between calls.
struct ModelSetup{O, F, X, S}
    obj::O
    f::F
    x0::X
    sync::S
end

# The Hessian formulation: `optimvars`, wrapped in a `HessianObjective`. For a static single-variable system the
# linearization is handed over as values (`ValueLinearization` over the fold), so that the fold's values reach the
# optimizer without the write into `g` and `H`; every other system is filled in place by `fdf!`.
# `withhessiansetup` hands the setup to `consumer` (see `NLLSModel.withoptimvars`), so that a solve built and run in one call is
# inferred; `hessiansetup` returns it, for a `ModelWorkspace` to keep.
withhessiansetup(consumer, model::Model, keywords::NamedTuple) = NLLSModel.withoptimvars(HessianSetupThen(consumer), model; keywords...)
hessiansetup(model::Model, keywords::NamedTuple) = withhessiansetup(identity, model, keywords)
struct HessianSetupThen{K}
    consumer::K
end
(h::HessianSetupThen)(f, fdf!, x0, H) =
    NLLSModel.withstatic(constant -> h.consumer(ModelSetup(modelobjective(f, fdf!, H, constant), f, x0, fdf!)), NLLSModel.constanthessian(fdf!))
# `constant`: whether the Hessian is the same at every point (NLLSModel's src/constanthessian.jl), a `StaticBool`
modelobjective(f, fdf!, H, constant) = HessianObjective(hessiancost(f, fdf!), hessianlinearization(fdf!); H, constanthessian = constant)
hessianlinearization(fdf!) = fdf!
# The cost paired with a value linearization does not store the point in the model either (NLLSModel's src/optimize.jl)
hessiancost(f, fdf!) = f
hessiancost(f::NLLSModel.SingleVarCostFunc, fdf!::NLLSModel.SingleVarCostGradHess{<:NLLSModel.UniVariateLSstatic}) = NLLSModel.SingleVarValueCost(f)

# A solve in value form leaves the model's variable at its start point until the solution is written back. A caller's
# callback may read the model, so the trial point is written there before each call of it; with no callback nothing is.
struct ModelPointCallback{CB, V}
    callback::CB
    variables::V
    unfixed::Int
end
@inline function (c::ModelPointCallback)(cost, x, data, iteratedata)
    @inbounds c.variables[c.unfixed] = x
    return c.callback(cost, x, data, iteratedata)
end
modelcallback(callback, model::Model, f) = callback
modelcallback(callback::typeof(nullcallback), model::Model, f::NLLSModel.SingleVarCostFunc) = callback
modelcallback(callback, model::Model, f::NLLSModel.SingleVarCostFunc) = ModelPointCallback(callback, model.variables, Int(f.unfixed))
hessianlinearization(fdf!::NLLSModel.SingleVarCostGradHess{<:NLLSModel.UniVariateLSstatic}) = ValueLinearization(NLLSModel.SingleVarValueFold(fdf!))

# The Jacobian formulation: the residual vector and the Jacobian, solved by the optimizer from the Jacobian prototype that
# `optimvars_nls` returns (its type decides the linear system; the optimizer validates it against `linsolver`). A dense
# Jacobian forced above `max_dense_bytes` is refused by `optimvars_nls` before it is allocated.
# `withjacobiansetup` hands the setup to `consumer`, as `withhessiansetup` does. An `ArgumentError` raised while the setup
# is built is prefixed; one raised by `consumer` (by the optimizer) is not, so `JacobianSetupThen` records that `consumer`
# was reached.
function withjacobiansetup(consumer, model::Model, keywords::NamedTuple)
    then = JacobianSetupThen(consumer, Ref(false))
    try
        # Projection evaluates its reduced system through the projected problem, not `optimvars_nls`'s functors
        keywords.reduction === :project && return NLLSModel.withprojectnls(ProjectJacobianThen(then), model; keywords...)
        return NLLSModel.withoptimvars_nls(then, model; keywords...)
    catch err
        err isa ArgumentError && !then.started[] ? throw(ArgumentError("formulation = :jacobian: " * err.msg)) : rethrow()
    end
end
jacobiansetup(model::Model, keywords::NamedTuple) = withjacobiansetup(identity, model, keywords)
struct JacobianSetupThen{K}
    consumer::K
    started::Base.RefValue{Bool}
end
function (j::JacobianSetupThen)(f, _, resjac!, x0, J)
    j.started[] = true
    return j.consumer(ModelSetup(JacobianObjective(f, JacobianResJac(resjac!), J), f, x0, resjac!))
end

struct ProjectJacobianThen{K}
    then::K
end
function (j::ProjectJacobianThen)(p, _, x0, J)
    j.then.started[] = true
    return j.then.consumer(ModelSetup(JacobianObjective(p, p, J), p, x0, p))
end

# The start point of a stored setup, read from the model's variables as they are now: a single variable is the model's
# own; several are copied into the setup's vector, unless it is the model's variable vector itself
startpoint!(x0, f::NLLSModel.SingleVarCostFunc, model::Model) = @inbounds model.variables[f.unfixed]::typeof(x0)
function startpoint!(x0, f::NLLSModel.MultiVarCostFunc, model::Model)
    inds = f.unfixed_inds
    isnothing(inds) && return x0
    @inbounds for k in eachindex(inds)
        x0[k] = model.variables[inds[k]]
    end
    return x0
end

# Solves from a setup and writes the solution back with `syncvars!`, which knows the block order and the Schur partition.
# A single variable of static size is immutable, so it goes through `optimize` (which returns the solution); everything
# else is updated in place by `optimize!`. `callback` is a type parameter here and in the callers below, so that these
# methods are specialized on it (a function passed through is otherwise not), and a cached call dispatches nothing.
function runsetup!(model::Model, s::ModelSetup, x0, options, callback::CB, workspace) where CB
    if ismutablevar(x0)
        result = SecondOrderOptimization.optimize!(x0, s.obj, options; callback = projectcallback(callback, s.f, options), workspace)
        syncvars!(model, s.sync, x0)
    else
        x, result = SecondOrderOptimization.optimize(x0, s.obj, options; callback = modelcallback(callback, model, s.f), workspace)
        syncvars!(model, s.sync, x)
    end
    return result::OptimizationResult
end
runsetup!(model::Model, s::ModelSetup, options, callback::CB, workspace) where CB = runsetup!(model, s, s.x0, options, callback, workspace)

function checkkeywords(formulation::Symbol, reduction::Symbol, storage::Symbol, precision::Type)
    formulation in (:hessian, :jacobian) || throw(ArgumentError("Unknown formulation $(repr(formulation)); expected :hessian or :jacobian."))
    NLLSModel.check_reduction(reduction)
    NLLSModel.check_storage(storage)
    NLLSModel.check_no_blocksparse(storage, "optimize!")
    NLLSModel.check_precision(precision)
    return nothing
end

# `:project` on the Jacobian path: the solvers that work on the reduced Jacobian. `:cholesky` and `:ldl` would form its
# normal equations.
function checkprojectsolver(formulation::Symbol, reduction::Symbol, options::OptimizationOptions)
    formulation === :jacobian && reduction === :project || return nothing
    linsolver = dynamic(options.linsolver)
    linsolver in (:auto, :qr, :lsmr) || throw(ArgumentError("formulation = :jacobian: reduction = :project takes linsolver = :auto, :qr or :lsmr, which work on the reduced Jacobian (got $(repr(linsolver))); for :cholesky or :ldl use formulation = :hessian."))
    return nothing
end

# The keywords a setup is keyed on, with the numbers as Ints (a StaticInt and an Int of the same value are one key)
keykeywords(formulation::Symbol, k::NamedTuple) = (; formulation, k.unfixed, numthreads = Int(dynamic(k.numthreads)), k.reduction,
    k.eliminate, k.storage, max_dense_bytes = Int(k.max_dense_bytes), min_work = Int(k.min_work), min_work_cost = Int(k.min_work_cost), k.precision)

newsetup(model::Model, formulation::Symbol, keywords::NamedTuple) =
    formulation === :jacobian ? jacobiansetup(model, keywords) : hessiansetup(model, keywords)

# A solve with a ModelWorkspace: the stored setup when its key matches, otherwise a new one, stored in the workspace
function optimize_cached!(model::Model, options, formulation::Symbol, keywords::NamedTuple, callback::CB, ws::ModelWorkspace) where CB
    if NLLSModel.keymatches(ws.key, model, keykeywords(formulation, keywords))
        s = something(ws.setup)
        return runsetup!(model, s, startpoint!(s.x0, s.f, model), options, callback, ws.optimizer)
    end
    return optimize_newsetup!(model, options, formulation, keywords, callback, ws)
end
@noinline function optimize_newsetup!(model::Model, options, formulation::Symbol, keywords::NamedTuple, callback::CB, ws::ModelWorkspace) where CB
    s = newsetup(model, formulation, keywords)
    storesetup!(ws, NLLSModel.setupkey(model, keykeywords(formulation, keywords)), s)
    # Through a barrier: the new setup's type is not inferred, and a direct call was inferred for an abstract setup,
    # compiling the whole optimizer for abstract types (invalidated whenever a package adds a method to a function of Base)
    return NLLSModel.barrier(runsetup!, model, s, options, callback, ws.optimizer)::OptimizationResult
end

function storesetup!(ws::ModelWorkspace{K, S}, key, setup) where {K, S}
    if key isa K && setup isa S
        ws.key = key
        ws.setup = setup
    else
        @warn "ModelWorkspace{$K, $S} can't hold the setup for this call, so it was emptied and every call with it builds the setup. Use `ModelWorkspace()` for a workspace that adapts to any call." maxlog=1
        empty!(ws)
    end
    return ws
end

"""
    optimize!(model::Model, options = OptimizationOptions(); formulation=:hessian, callback=nullcallback, workspace=nothing, unfixed=nothing, numthreads=StaticInt(Threads.nthreads()), reduction=:auto, eliminate=nothing, storage=:auto, max_dense_bytes=$MAX_DENSE_BYTES, min_work, min_work_cost=$MIN_WORK_PER_THREAD_COST, precision=Float64) -> OptimizationResult

Solve `model` and write the solution back into `model.variables`. This is the normal way to solve a `Model`; it is defined when
`SecondOrderOptimization` is loaded (`using SecondOrderOptimization`).

The second method, `optimize!(model, rec)`, takes every choice from an `OptimizationRecommendation` made by
[`recommendoptimizer`](@ref); its docstring is below.

`formulation` chooses how the model is linearized:

- `:hessian` (default): the Hessian (for residuals, the normal equations). Calls [`optimvars`](@ref), wraps the result in a `HessianObjective`, runs
  `SecondOrderOptimization.optimize!` (or `optimize` when the variable to optimize is immutable, a single variable of static
  size) and writes the solution back with [`syncvars!`](@ref).
- `:jacobian`: the residual vector and the Jacobian (a `JacobianObjective`); the whole `JᵀJ` is never formed, unless
  `linsolver` is `:cholesky` or `:ldl` with a dense Jacobian and no elimination (the normal equations, formed from `J`).
  Calls [`optimvars_nls`](@ref) with the same keywords and hands its Jacobian prototype to the optimizer, which chooses the
  linear system from it; the table below. Each cost's kernel decides how its rows enter; there is no robust keyword. Every
  cost must be a non-adaptive `AbstractResidual`, with no unfixed adaptive kernel; errors from `optimvars_nls` are
  rethrown prefixed `formulation = :jacobian:`, and a dense Jacobian forced above `max_dense_bytes` is one of them, raised
  before it is allocated.

$JACOBIAN_FORMULATION_DOC

`formulation` is a keyword here only: it is not a field of `OptimizationOptions` and is not inferred from `options.linsolver`. Any
other value is an `ArgumentError`. `precision = Float32` builds the linear system (on either path, and its elimination) in
single precision, everything else in double; see the keywords below, and the "Single Precision" section of the
linear-solvers tutorial for when it pays. `callback` is passed to the optimizer. While a single variable of static size is being optimized on one thread, `model.variables` keeps its start value until the solution is written back at the end; a callback finds the trial point there, written before each call of it. The default of `min_work` is the
formulation's ($MIN_WORK_PER_THREAD_HESSIAN for `:hessian`, $MIN_WORK_PER_THREAD_JACOBIAN for `:jacobian`).

`workspace` is one of:

- `nothing` (default): everything is built for this call.
- an `OptimizationWorkspace`: passed to the optimizer, which reuses its own state (its linear system, factorization and
  iterator state) when it fits. The model's setup (what `optimvars` or `optimvars_nls` builds) is built for each call.
- a [`ModelWorkspace`](@ref): the model's setup is reused too, while the model's structure and the keywords are those it
  was built for, so a repeated call with a typed one allocates nothing.

$KEYWORDS_DOC"""
function SecondOrderOptimization.optimize!(model::Model, options::OptimizationOptions=OptimizationOptions();
        formulation::Symbol=:hessian, callback::CB=nullcallback, workspace=nothing,
        unfixed=nothing, numthreads=StaticInt(Threads.nthreads()), reduction::Symbol=:auto, eliminate=nothing,
        storage::Symbol=:auto, max_dense_bytes::Integer=MAX_DENSE_BYTES,
        min_work::Integer=(formulation === :jacobian ? MIN_WORK_PER_THREAD_JACOBIAN : MIN_WORK_PER_THREAD_HESSIAN),
        min_work_cost::Integer=MIN_WORK_PER_THREAD_COST, precision::Type=Float64) where CB
    # `callback` is a type parameter, and `precision` (Float64 or Float32 once checked) a `DataType` in `keywords`, which
    # `withoptimvars` turns into a constant: Julia does not specialize this body on a function or a `Type` it only passes
    # on, and the setup built below is inferred only when the types of both are known
    checkkeywords(formulation, reduction, storage, precision)
    checkprojectsolver(formulation, reduction, options)
    keywords = (; unfixed, numthreads, reduction, eliminate, storage, max_dense_bytes, min_work, min_work_cost, precision = precision::DataType)
    reduction === :project && (keywords = (; keywords..., projectoptions = options)) # the re-solves' options (item 10, D11)
    workspace isa ModelWorkspace && return optimize_cached!(model, options, formulation, keywords, callback, workspace)
    run = RunSetup(model, options, callback, workspace)
    formulation === :jacobian && return NLLSModel.barrier(withjacobiansetup, run, model, keywords)::OptimizationResult
    return withhessiansetup(run, model, keywords)
end

# `runsetup!` on a setup yet to be built, for `withhessiansetup` and `withjacobiansetup`
struct RunSetup{M, O, CB, W}
    model::M
    options::O
    callback::CB
    workspace::W
end
# Called through a dynamic dispatch: `withhessiansetup` and `withjacobiansetup` call their continuation in every branch of
# the setup (partition, storage, precision, one variable or several), so an inferred call here would compile the whole
# solve for every branch, most of them never taken; behind the barrier only the branch taken is compiled, at run time
(r::RunSetup)(s::ModelSetup) = Base.inferencebarrier(runsetup!)(r.model, s, r.options, r.callback, r.workspace)::OptimizationResult

# The constructors of `ModelWorkspace` (its docstring is in NLLSModel): they need the optimizer's workspace
NLLSModel.ModelWorkspace() = ModelWorkspace{Any, Any, OptimizationWorkspace{Any, Any}}(nothing, nothing, OptimizationWorkspace())

function NLLSModel.ModelWorkspace(model::Model, options::OptimizationOptions=OptimizationOptions();
        formulation::Symbol=:hessian, unfixed=nothing, numthreads=StaticInt(Threads.nthreads()), reduction::Symbol=:auto,
        eliminate=nothing, storage::Symbol=:auto, max_dense_bytes::Integer=MAX_DENSE_BYTES,
        min_work::Integer=(formulation === :jacobian ? MIN_WORK_PER_THREAD_JACOBIAN : MIN_WORK_PER_THREAD_HESSIAN),
        min_work_cost::Integer=MIN_WORK_PER_THREAD_COST, precision::Type=Float64)
    checkkeywords(formulation, reduction, storage, precision)
    checkprojectsolver(formulation, reduction, options)
    keywords = (; unfixed, numthreads, reduction, eliminate, storage, max_dense_bytes, min_work, min_work_cost, precision)
    reduction === :project && (keywords = (; keywords..., projectoptions = options))
    return typedworkspace(model, newsetup(model, formulation, keywords), options, NLLSModel.setupkey(model, keykeywords(formulation, keywords)))
end
function typedworkspace(model::Model, s::ModelSetup, options, key)
    optimizer = OptimizationWorkspace(s.x0, s.obj, options)
    return ModelWorkspace{typeof(key), typeof(s), typeof(optimizer)}(key, s, optimizer)
end

"""
    optimize(model::Model, options = OptimizationOptions(); kwargs...) -> (model_copy, result)

Like `optimize!(model, options; kwargs...)` (including `formulation`), but runs on a `deepcopy` of `model` and leaves `model` unchanged.
"""
function SecondOrderOptimization.optimize(model::Model, options::OptimizationOptions=OptimizationOptions(); kwargs...)
    copied = deepcopy(model)
    result = SecondOrderOptimization.optimize!(copied, options; kwargs...)
    return copied, result
end

# The keywords a recommendation sets: the options' iterator and linear solver, the formulation, and the keywords of the
# model's linearization that it was made with
const RECOMMENDATION_KEYWORDS = (:iterator, :linsolver, :formulation, :reduction, :storage, :unfixed, :numthreads, :max_dense_bytes)

"""
    optimize!(model::Model, rec::OptimizationRecommendation; callback=nullcallback, workspace=nothing, min_work, min_work_cost=$MIN_WORK_PER_THREAD_COST, precision=Float64, options...) -> OptimizationResult

Solve `model` as the recommendation `rec` (from [`recommendoptimizer`](@ref)) says, and write the solution back into
`model.variables`. It builds `OptimizationOptions(; iterator = rec.iterator, linsolver = rec.linsolver, options...)` and
calls `optimize!(model, options; formulation, reduction, storage, unfixed, numthreads, max_dense_bytes)` with the
recommendation's values: exactly the call that displaying `rec` prints.

The remaining keywords are passed to the `OptimizationOptions` constructor (`maxiters`, `maxtime`, the tolerances, ...),
so an unknown one is an error there. A keyword the recommendation sets (`iterator`, `linsolver`, `formulation`,
`reduction`, `storage`, `unfixed`, `numthreads`, `max_dense_bytes`) is an `ArgumentError`, raised before anything is
built: to change one, use `optimize!(model, options; ...)`, starting from the call that `show` prints. `callback`,
`workspace`, `min_work` (default the formulation's), `min_work_cost` and `precision` are as for `optimize!(model, options)`:
the recommendation is made in `Float64` and recommends no precision, so `precision` is the caller's.

The options are built from the recommendation's values at run time, so the call dispatches once on their type. Setting
the options by hand, from the call that `show` prints, avoids it.
"""
function SecondOrderOptimization.optimize!(model::Model, rec::OptimizationRecommendation;
        callback=nullcallback, workspace=nothing,
        min_work::Integer=(rec.formulation === :jacobian ? MIN_WORK_PER_THREAD_JACOBIAN : MIN_WORK_PER_THREAD_HESSIAN),
        min_work_cost::Integer=MIN_WORK_PER_THREAD_COST, precision::Type=Float64, options...)
    # The one slurped keyword list in an entry point (rules.md 19): every keyword in it goes to the `OptimizationOptions`
    # constructor, whose keywords are spelled out, so a misspelt or stale keyword is still an error
    for name in keys(options)
        name in RECOMMENDATION_KEYWORDS && throw(ArgumentError("$name is set by the recommendation; to set it by hand, use optimize!(model, options; ...), starting from the call that displaying the recommendation prints."))
    end
    opts = OptimizationOptions(; iterator=rec.iterator, linsolver=rec.linsolver, options...)
    # Through a barrier: the recommendation's values are not inferred, and a direct call was inferred for abstract
    # keywords, compiling the whole optimizer for abstract types (invalidated whenever a package adds a method to a
    # function of Base). The call dispatched at run time either way.
    return Base.inferencebarrier(SecondOrderOptimization.optimize!)(model, opts; formulation=rec.formulation,
        reduction=rec.reduction, storage=rec.storage, unfixed=rec.unfixed, numthreads=rec.numthreads,
        max_dense_bytes=rec.max_dense_bytes, callback, workspace, min_work, min_work_cost, precision)::OptimizationResult
end

"""
    optimize(model::Model, rec::OptimizationRecommendation; kwargs...) -> (model_copy, result)

Like `optimize!(model, rec; kwargs...)`, but runs on a `deepcopy` of `model` and leaves `model` unchanged.
"""
function SecondOrderOptimization.optimize(model::Model, rec::OptimizationRecommendation; kwargs...)
    copied = deepcopy(model)
    result = SecondOrderOptimization.optimize!(copied, rec; kwargs...)
    return copied, result
end

# reduction = :project (variable projection, improvements.md item 10). The optimizer sees a problem in the retained
# variables only. At each point it evaluates, the eliminated variables are re-solved to convergence with the retained ones
# held (`optimizesingles!`, threaded where it is), starting from the base set (where they were at the last accepted step);
# the result is the working set, tagged with the point it was solved at. `f` always re-solves; `fdf!` re-solves only if
# it is not called at the tagged point. The linearization is that of every unfixed variable at the tagged point, reduced
# to the retained variables with the eliminated blocks undamped, each eliminated variable as soon as its costs are
# assembled (immediate reduction, NLLSModel's src/immediatereduction.jl, and src/immediatejacobian.jl on the Jacobian path,
# where `fdf!` is `resjac!` and gives a triangular factor of the reduced Jacobian): no block is kept per eliminated variable. The
# optimizer damps the reduced system, so the retained variables only. The
# callback the optimizer calls after each accepted step copies the working set to the base set (a rejected trial leaves
# the base set as it was); `syncvars!` writes the retained solution and its eliminated values into the model.
mutable struct ProjectedProblem{M, FF, SY, X}
    model::M
    retained::Vector{Int}
    eliminated::Vector{Int}
    ffull::FF                  # the cost of every unfixed variable
    systems::SY                # the immediate reduction's systems, one per thread (NLLSModel's src/immediatereduction.jl)
    plan::NLLSModel.ImmediatePlan
    eranges::Vector{UnitRange{Int}} # each thread's eliminated blocks
    xfull::X                   # every unfixed variable: the retained ones, then the eliminated ones
    base::X                    # the eliminated variables at the last accepted step (the first length(eliminated) entries)
    work::X                    # the eliminated variables re-solved at `tag`
    tag::X                     # the retained variables `work` was solved at
    tagvalid::Bool
    options::OptimizationOptions # the re-solves' options
    numthreads::Int
    innersolves::Int           # linear solves and iterations of the re-solves, summed (for measurement)
    inneriterations::Int
end

# The re-solves' options: the caller's. On the Jacobian path its linear solver is one for the reduced Jacobian, and the
# re-solves, each a small Hessian system, choose their own.
resolveoptions(::Vector{<:NLLSModel.ImmediateSchurSystem}, o::OptimizationOptions) = o
resolveoptions(::Vector{<:NLLSModel.ImmediateQRSystem}, o::OptimizationOptions) = OptimizationOptions(o.reldcost, o.absdcost,
    o.dstep, o.gtol, o.maxstall, o.stalltol, o.maxiters, o.maxtime, o.iterator, static(:auto), o.callbackchangesstate, o.collectstats)

copyvar(x) = ismutablevar(x) ? copy(x) : x
# A copy of a vector of variables, of the same element type
copyvars(v::AbstractVector) = (w = similar(v); for i in eachindex(v); w[i] = copyvar(v[i]); end; w)

function NLLSModel.projectsetup(consumer, model::Model, unfixed, numthreads::StaticInt, storage::Symbol, max_dense_bytes::Int, min_work::Integer,
        min_work_cost::Integer, ::Type{T}, projectoptions, formulation::StaticSymbol{FM}; elim = nothing) where {T, FM}
    partition = NLLSModel.partition_schur_problem(model, unfixed, true, elim)
    # The block order of :eliminate's Schur layout (BlockLinearSystems' `blockorder`), so that both see the retained
    # variables in the same order, and on the Hessian path its storage rule and pattern
    structure = NLLSModel.BlockLinearSystems.SchurStructure(partition.blocksizes, partition.rowblocks;
        eliminated = partition.eliminated)
    order = partition.unfixed_raw[NLLSModel.BlockLinearSystems.blockorder(structure)]
    nrb = count(.!partition.eliminated)
    retained = order[1:nrb]
    eliminated = order[nrb + 1:end]
    neb = length(eliminated)
    rdims = [Int(dynamic(nvars(model.variables[i]))) for i in retained]
    edims = [Int(dynamic(nvars(model.variables[i]))) for i in eliminated]
    nr = sum(rdims)
    jacobian = FM === :jacobian
    if jacobian
        NLLSModel.check_densefits("reduced Jacobian factor", nr + 1, nr, max_dense_bytes, "raise max_dense_bytes, or use reduction = :eliminate", T)
        dense, pattern = true, nothing
    else
        dense, pattern, _ = NLLSModel.reduced_storage(structure, storage, max_dense_bytes, "reduced Hessian", T; needpattern = true)
    end
    structure = nothing
    blockindices = zeros(UInt, length(model.variables))
    for (b, v) in enumerate(order)
        blockindices[v] = b
    end
    plan = NLLSModel.ImmediatePlan(model, blockindices, nrb, neb)  # sorts the model's cost vectors
    work = NLLSModel.workestimates(model, order)
    n = NLLSModel.threadcount(jacobian ? work.jacobianfill : work.hessianfill, min_work, dynamic(numthreads), neb)
    dmax = maximum(edims; init = 1)
    sys, H = if jacobian
        NLLSModel.ImmediateQRSystem{T}(model, plan, rdims, dmax), zeros(T, nr + 1, nr)
    elseif dense
        NLLSModel.ImmediateSchurSystem{T}(blockindices, rdims, dmax, length(values(model.costs))), zeros(T, nr, nr)
    else
        # Sparse: each thread accumulates the upper triangle of :eliminate's pattern; the optimizer's Hessian has both
        Hs, outmap = NLLSModel.fullhessian(pattern.S_sparse)
        NLLSModel.ImmediateSchurSystem{T}(blockindices, rdims, dmax, length(values(model.costs)), pattern.S_sparse, outmap), Hs
    end
    systems = [sys; [NLLSModel.immediatecopy(sys) for _ in 2:n]]
    ffull = NLLSModel.MultiVarCostFunc(model, order, numthreads, min_work_cost)
    xr = model.variables[retained]
    xe = model.variables[eliminated]
    p = ProjectedProblem(model, retained, eliminated, ffull, systems, plan, NLLSModel.immediate_ranges(model, plan, n),
        model.variables[order], copyvars(xe), copyvars(xe), copyvars(xr), false,
        resolveoptions(systems, something(projectoptions, OptimizationOptions())), Int(dynamic(numthreads)), 0, 0)
    return consumer(p, p, xr, H)
end

# The eliminated variables re-solved at the retained ones `x`, from the base set: the working set, tagged `x`
function resolve!(p::ProjectedProblem, x)
    vars = p.model.variables
    @inbounds for k in eachindex(p.retained)
        vars[p.retained[k]] = copyvar(x[k])
    end
    @inbounds for k in eachindex(p.eliminated)
        vars[p.eliminated[k]] = copyvar(p.base[k])
    end
    r = NLLSModel.optimizesingles!(p.model, p.options, p.eliminated; precision = eltype(p.systems[1].E), numthreads = p.numthreads)
    p.innersolves += r.linearsolves
    p.inneriterations += r.niterations
    @inbounds for k in eachindex(p.eliminated)
        p.work[k] = copyvar(vars[p.eliminated[k]])
    end
    @inbounds for k in eachindex(p.retained)
        p.tag[k] = copyvar(x[k])
    end
    p.tagvalid = true
    return p
end
iscurrent(p::ProjectedProblem, x) = p.tagvalid && all(k -> @inbounds(p.tag[k] == x[k]), eachindex(p.tag))
# Every unfixed variable at the tagged point, in the layout order
function fillfull!(p::ProjectedProblem)
    nrb = length(p.retained)
    @inbounds for k in eachindex(p.retained)
        p.xfull[k] = copyvar(p.tag[k])
    end
    @inbounds for k in eachindex(p.eliminated)
        p.xfull[nrb + k] = copyvar(p.work[k])
    end
    return p.xfull
end

# The cost at `x`: the least over the eliminated variables, found by re-solving them
(p::ProjectedProblem)(x) = (resolve!(p, x); p.ffull(fillfull!(p)))
# The gradient and Hessian of the problem in the retained variables at `x` (on the Jacobian path the residual and
# Jacobian, as a triangular factor): the reduction of the full ones, at the working set (re-solved first if `x` is not
# where it was solved), by immediate reduction
function (p::ProjectedProblem)(g, H, x)
    iscurrent(p, x) || resolve!(p, x)
    writepoint!(p)
    c = NLLSModel.immediate_linearize!(p.systems, p.plan, p.model.variables, p.model.costs, p.eranges)
    isnan(c) && throw(ArgumentError("reduction = :project: $(projectfailure(p.systems)) at the re-solved point, so the problem in the retained variables has no Hessian there; use reduction = :eliminate."))
    NLLSModel.immediate_output!(g, H, p.systems[1])
    return c
end

# Why an eliminated block cannot be reduced. On the Hessian path a singular, positive semi-definite block is inverted by its
# pseudo-inverse (BlockLinearSystems' fallback, improvements.md item 42), so only an indefinite one fails (one with
# negative curvature, from a kernel's second-derivative term), or one that is not finite. The QR elimination of the
# Jacobian path reduces a rank-deficient block the same way, so only a Jacobian that is not finite fails there.
projectfailure(::Vector{<:NLLSModel.ImmediateSchurSystem}) = "an eliminated variable's Hessian block is indefinite or not finite"
projectfailure(::Vector{<:NLLSModel.ImmediateQRSystem}) = "an eliminated variable's Jacobian is not finite"

# After an accepted step (the optimizer calls its callback once per iteration, at the point it moves to): the working set
# becomes the base set, and the model holds the point, for a caller's callback that reads it
struct ProjectCallback{CB, P}
    callback::CB
    p::P
end
function (c::ProjectCallback)(cost, x, data, iteratedata)
    p = c.p
    iscurrent(p, x) || resolve!(p, x)
    @inbounds for k in eachindex(p.eliminated)
        p.base[k] = copyvar(p.work[k])
    end
    writepoint!(p)
    return c.callback(cost, x, data, iteratedata)
end
function writepoint!(p::ProjectedProblem)
    vars = p.model.variables
    @inbounds for k in eachindex(p.retained)
        vars[p.retained[k]] = copyvar(p.tag[k])
    end
    @inbounds for k in eachindex(p.eliminated)
        vars[p.eliminated[k]] = copyvar(p.work[k])
    end
    return p
end
# The callback a solve passes to the optimizer: the caller's, wrapped for a projected problem, whose re-solves take the
# call's options
projectcallback(callback, f, options) = callback
function projectcallback(callback, p::ProjectedProblem, options)
    p.options = resolveoptions(p.systems, options)
    return ProjectCallback(callback, p)
end

function OptimizationVariableInterface.syncvars!(model::Model, p::ProjectedProblem, x)
    iscurrent(p, x) || resolve!(p, x)
    writepoint!(p)
    return model
end
# The start point of a stored setup: the retained variables and the base set from the model as it is now
function startpoint!(x0, p::ProjectedProblem, model::Model)
    @inbounds for k in eachindex(p.retained)
        x0[k] = copyvar(model.variables[p.retained[k]])
    end
    @inbounds for k in eachindex(p.eliminated)
        p.base[k] = copyvar(model.variables[p.eliminated[k]])
    end
    p.tagvalid = false
    return x0
end

# optimizesingles! (NLLSsolver D6): each named variable optimized on its own, the others fixed. The variables are taken in
# runs of one type and size; a run's setup (its linear system and the optimizer's workspace) is built for its first
# variable and retargeted to each of the others, so a run builds one system, whatever its length. On several threads
# (improvements.md item 35) a run is split into contiguous chunks, each with a setup of its own (NLLSModel's
# src/singlesthreading.jl), unless some cost depends on two of the named variables: then the whole call is serial.
function NLLSModel.optimizesingles!(model::Model{VT, CT}, options::OptimizationOptions, variables::Union{Type, AbstractVector{<:Integer}};
        precision::Type=Float64, max_dense_bytes::Integer=MAX_DENSE_BYTES, numthreads=StaticInt(Threads.nthreads())) where {VT, CT}
    NLLSModel.check_precision(precision)
    indices = NLLSModel.singlesindices(model, variables)
    isempty(indices) && return emptyresult(options)
    return NLLSModel.withstatic(constant -> solvesingles!(model, options, indices, precision, Int(max_dense_bytes), Int(dynamic(numthreads)), constant),
                                NLLSModel.constanthessian(model.costs))
end
# `constant`: whether the model's Hessian is, and so each variable's, a `StaticBool`
function solvesingles!(model::Model{VT, CT}, options, indices, precision, max_dense_bytes::Int, nthreads::Int, constant) where {VT, CT}
    result = emptyresult(options)
    costsof = NLLSModel.costsbyvariable(model)
    nthreads > 1 && NLLSModel.singlesshared(model, indices) && (nthreads = 1)
    sub = Model{VT, CT}(model.variables) # Shares the variables with the model; the costs of one variable at a time
    for run in NLLSModel.singlesruns(model, indices)
        ntasks = nthreads > 1 ? NLLSModel.singlestasks(NLLSModel.singleswork(model, run, costsof), nthreads, length(run)) : 1
        if ntasks <= 1
            result = optimizerun!(sub, model, options, run, costsof, precision, max_dense_bytes, result, constant)
        else
            result += threadedrun!(model, options, run, costsof, precision, max_dense_bytes, ntasks, constant)
        end
    end
    return result
end

# One task's chunk of a threaded run: a sub-model, linear system and workspace of its own
struct SinglesChunk{M, O, C, P, H}
    model::M
    options::O
    costsof::C
    precision::P
    max_dense_bytes::Int
    constant::H
end
SinglesChunk(model, options, costsof, precision, max_dense_bytes) = SinglesChunk(model, options, costsof, precision, max_dense_bytes, static(false))
function (s::SinglesChunk)(chunk)
    sub = submodel(s.model)
    return optimizerun!(sub, s.model, s.options, chunk, s.costsof, s.precision, s.max_dense_bytes, emptyresult(s.options), s.constant)
end
submodel(model::Model{VT, CT}) where {VT, CT} = Model{VT, CT}(model.variables)

# A threaded run: the tasks' results summed in task order, the run's total time its elapsed (wall-clock) time; the other
# times stay summed over the variables
function threadedrun!(model::Model, options, run, costsof, precision, max_dense_bytes::Int, ntasks::Int, constant = static(false))
    t0 = time_ns()
    results = Vector{OptimizationResult}(undef, ntasks)
    NLLSModel.singles_threaded!(SinglesChunk(model, options, costsof, precision, max_dense_bytes, constant), run, results)
    r = results[1]
    for t in 2:ntasks
        r += results[t]
    end
    return withtimetotal(r, time_ns() - t0)
end
withtimetotal(r::OptimizationResult, t::Integer) = OptimizationResult(r.startcost, r.bestcost, UInt64(t), r.timeinit, r.timecost,
    r.timegradient, r.timesolver, r.niterations, r.costcomputations, r.gradientcomputations, r.linearsolves, r.termination,
    r.iterator, r.initallocations, r.initallocated, r.optimizeallocations, r.optimizeallocated)

# The identity of `+` on results: what a call that optimizes no variable returns
emptyresult(options::OptimizationOptions) = OptimizationResult(0.0, 0.0, UInt64(0), UInt64(0), UInt64(0), UInt64(0), UInt64(0),
    0, 0, 0, 0, 0, dynamic(options.iterator), 0, 0, 0, 0)

# One run: the setup is built for the run's first variable, on its costs (selected again in the loop, so that the loop
# holds for any run)
function optimizerun!(sub::Model, model::Model, options, run, costsof, precision, max_dense_bytes, result, constant = static(false))
    first_ = first(run)
    subproblem!(sub, model, NLLSModel.costsof(costsof, first_))
    f, fdf!, x0, H = optimvars(sub; unfixed=first_, numthreads=StaticInt(1), max_dense_bytes, precision)
    constant_ = NLLSModel.constanthessian(fdf!, constant)
    workspace = OptimizationWorkspace(x0, modelobjective(f, fdf!, H, constant_), options)
    return optimizerun!(sub, model, options, run, costsof, f, fdf!, x0, H, workspace, result, constant_)
end
function optimizerun!(sub::Model, model::Model, options, run, costsof, f, fdf!, x0::X, H, workspace, result, constant = static(false)) where X
    for i in run
        subproblem!(sub, model, NLLSModel.costsof(costsof, i))
        fi, fdfi! = NLLSModel.retarget(f, sub, i), NLLSModel.retarget(fdf!, i)
        obj = modelobjective(fi, fdfi!, H, constant)
        xi = @inbounds(sub.variables[i])::X
        if ismutablevar(xi)
            r = SecondOrderOptimization.optimize!(xi, obj, options; workspace)
            syncvars!(sub, fdfi!, xi)
        else
            x, r = SecondOrderOptimization.optimize(xi, obj, options; workspace)
            syncvars!(sub, fdfi!, x)
        end
        result += r
    end
    return result
end

# The precompile workload, last (improvements.md item 3)
include("SecondOrderOptimizationExtPrecompile.jl")

end
