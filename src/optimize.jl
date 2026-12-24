# Conversions for unfixed
convertunfixed(::Nothing, problem) = trues(length(problem.variables))
convertunfixed(unfixed::Type, problem) = BitVector(isa(v, unfixed) for v in problem.variables)
convertunfixed(unfixed::Integer, problem) = unfixed
convertunfixed(unfixed::AbstractVector{Bool}, problem) = BitVector(unfixed)
function convertunfixed(unfixed::AbstractVector{<:Integer}, problem)
    mask = falses(length(problem.variables))
    mask[unfixed] .= true
    return mask
end

# Conversion for eliminate: `nothing` (the `iseliminable` trait decides) or a mask over the model's variables
converteliminate(::Nothing, problem) = nothing
function converteliminate(eliminate, problem)
    eliminate isa AbstractVector{Bool} && length(eliminate) != length(problem.variables) &&
        throw(ArgumentError("eliminate: a Boolean mask must have one entry per variable ($(length(problem.variables))), but has $(length(eliminate))."))
    mask = convertunfixed(eliminate, problem)
    mask isa Integer || return mask
    return convertunfixed([mask], problem)
end
# Whether variable `i` is eliminated when the problem is reduced
iseliminated(problem, ::Nothing, i) = dynamic(OptimizationVariableInterface.iseliminable(typeof(problem.variables[i])))
iseliminated(problem, elim::AbstractVector{Bool}, i) = elim[i]

# Single-variable objective and gradient/Hessian functors
struct SingleVarCostFunc{P, U}
    problem::P
    unfixed::U
    work::Int     # Cost-evaluation estimate (see `workestimates`), computed at setup
    min_work::Int # Per-thread floor
    nthreads::Int # Threads the cost is evaluated on, `threadcount(work, min_work, numthreads, costsplit)`
end
SingleVarCostFunc(problem, unfixed, numthreads, min_work::Integer=MIN_WORK_PER_THREAD_COST) =
    SingleVarCostFunc(problem, unfixed, costestimate(problem.costs), Int(min_work), threadcount(costestimate(problem.costs), min_work, dynamic(numthreads), costsplit(problem.costs)))
@inline function (f::SingleVarCostFunc)(x)
    @inbounds f.problem.variables[f.unfixed] = x
    return cost_multithreaded(f.problem.variables, f.problem.costs, f.nthreads)
end

struct SingleVarCostGradHess{LS, P, U}
    linsystem::LS
    problem::P
    unfixed::U
end
@inline makels(::UniVariateLSstatic_ls, H, g) = UniVariateLSstatic_ls(H, g)
@inline makels(::UniVariateLSdynamic_ls, H, g) = UniVariateLSdynamic_ls(H, g)

@inline function (f::SingleVarCostGradHess)(g, H, x)
    @inbounds f.problem.variables[f.unfixed] = x
    if f.linsystem isa LinearSystemShared
        if H isa typeof(f.linsystem.ls[1].A) && g isa typeof(f.linsystem.ls[1].b)
            ls1 = makels(f.linsystem.ls[1], H, g)
            target = replace_first_ls(f.linsystem, ls1)
            return costgradhess!(target, f.problem.variables, f.problem.costs)
        else
            c = costgradhess!(f.linsystem, f.problem.variables, f.problem.costs)
            copyto!(g, getb(f.linsystem))
            copyto!(H, getA(f.linsystem))
            return c
        end
    else
        if H isa typeof(f.linsystem.ls.A) && g isa typeof(f.linsystem.ls.b)
            target_ls = LinearSystem(f.linsystem.x, makels(f.linsystem.ls, H, g))
            zero!(target_ls)
            return costgradhess_nozero!(target_ls, f.problem.variables, f.problem.costs)
        else
            c = costgradhess!(f.linsystem, f.problem.variables, f.problem.costs)
            copyto!(g, getb(f.linsystem))
            copyto!(H, getA(f.linsystem))
            return c
        end
    end
end

# A static system: the costs folded in values and written once into g and H (src/staticfold.jl)
@inline function (f::SingleVarCostGradHess{<:UniVariateLSstatic})(g, H, x)
    @inbounds f.problem.variables[f.unfixed] = x
    return staticfold!(g, H, f.linsystem, f.problem.variables, f.problem.costs)
end

# The gradient alone, for a constant Hessian (`HessianObjective`'s `constanthessian`): a dynamic system's by
# src/constanthessian.jl, a static one's by its fold
@inline function (f::SingleVarCostGradHess{<:UniVariateLSdynamic})(g, ::Nothing, x)
    @inbounds f.problem.variables[f.unfixed] = x
    return costgrad!(g, f.linsystem, f.problem.variables, f.problem.costs)
end
@inline function (f::SingleVarCostGradHess{<:UniVariateLSstatic})(g, ::Nothing, x)
    @inbounds f.problem.variables[f.unfixed] = x
    c, g_ = staticgradfold(f.linsystem, f.problem.variables, f.problem.costs)
    copyto!(g, g_)
    return c
end

# The static system's linearization as values, `(cost, g, H) = f(x)`, from the functor `optimvars` returns: the
# SecondOrderOptimization extension wraps it in a ValueLinearization, so that the fold's values reach the optimizer
# without being written into `g` and `H` (improvements.md item 19, stage 3)
struct SingleVarValueFold{G <: SingleVarCostGradHess}
    fdf!::G
end
# On one thread the point is not stored in the model: it is held beside the variable vector, and each cost takes it
# from there (improvements.md item 34). On several threads it is stored, as on the in-place path.
@inline function (v::SingleVarValueFold{<:SingleVarCostGradHess{<:LinearSystem}})(x)
    f = v.fdf!
    return staticfold(f.linsystem, HeldVars(f.problem.variables, x, Int(f.unfixed)), f.problem.costs)
end
@inline function (v::SingleVarValueFold)(x)
    f = v.fdf!
    @inbounds f.problem.variables[f.unfixed] = x
    return staticfold(f.linsystem, f.problem.variables, f.problem.costs)
end
# The cost and the gradient alone, for a constant Hessian
@inline function (v::SingleVarValueFold{<:SingleVarCostGradHess{<:LinearSystem}})(x, ::Nothing)
    f = v.fdf!
    return staticgradfold(f.linsystem, HeldVars(f.problem.variables, x, Int(f.unfixed)), f.problem.costs)
end
@inline function (v::SingleVarValueFold)(x, ::Nothing)
    f = v.fdf!
    @inbounds f.problem.variables[f.unfixed] = x
    return staticgradfold(f.linsystem, f.problem.variables, f.problem.costs)
end
# The cost that goes with it: the same sum as `SingleVarCostFunc`, the point held out on one thread
struct SingleVarValueCost{F <: SingleVarCostFunc}
    f::F
end
@inline function (c::SingleVarValueCost)(x)
    f = c.f
    if f.nthreads <= 1
        return sum(bindleadingargs(computecost, HeldVars(f.problem.variables, x, Int(f.unfixed))), f.problem.costs; init=0.0)
    end
    @inbounds f.problem.variables[f.unfixed] = x
    return cost_multithreaded(f.problem.variables, f.problem.costs, f.nthreads)
end

# Multi-variable objective and gradient/Hessian functors
@inline sync_unfixed_vars!(::Model, ::Nothing, vars) = vars
@inline function sync_unfixed_vars!(problem::Model, unfixed_inds::Vector{Int}, vars)
    @inbounds for (k, idx) in enumerate(unfixed_inds)
        problem.variables[idx] = vars[k]
    end
    return problem.variables
end

struct MultiVarCostFunc{P, U}
    problem::P
    unfixed_inds::U
    work::Int     # Cost-evaluation estimate (see `workestimates`), computed at setup
    min_work::Int # Per-thread floor
    nthreads::Int # Threads the cost is evaluated on, `threadcount(work, min_work, numthreads, costsplit)`
end
MultiVarCostFunc(problem, unfixed_inds, numthreads, min_work::Integer=MIN_WORK_PER_THREAD_COST) =
    MultiVarCostFunc(problem, unfixed_inds, costestimate(problem.costs), Int(min_work), threadcount(costestimate(problem.costs), min_work, dynamic(numthreads), costsplit(problem.costs)))
@inline function (f::MultiVarCostFunc)(vars)
    full_vars = sync_unfixed_vars!(f.problem, f.unfixed_inds, vars)
    return cost_multithreaded(full_vars, f.problem.costs, f.nthreads)
end

# On several threads `linsystem` is a `LinearSystemShared`: one copy of the system per thread, summed afterwards, so each
# cost is linearized once, by one thread
struct MultiVarDenseFDF{LS, P, U}
    linsystem::LS
    problem::P
    unfixed_inds::U
end
@inline function (f::MultiVarDenseFDF)(g::Vector{Float64}, H_mat::Matrix{<:Union{Float64, Float32}}, vars)
    full_vars = sync_unfixed_vars!(f.problem, f.unfixed_inds, vars)
    # The optimizer's matrix, with the system's layout, which it shares: this allocates nothing
    bdm = DenseBlockLinearSystem(H_mat, getA(f.linsystem))
    if f.linsystem isa LinearSystemShared
        target = replace_first_ls(f.linsystem, MultiVariateLSdense_ls(bdm, g))
        c = costgradhess!(target, full_vars, f.problem.costs)
    else
        target_ls = LinearSystem(f.linsystem.x, MultiVariateLSdense_ls(bdm, g))
        zero!(target_ls)
        c = costgradhess_nozero!(target_ls, full_vars, f.problem.costs)
    end
    symmetrifyfull!(bdm)
    return c
end

struct MultiVarSparseFDF{LS, P, U}
    linsystem::LS
    problem::P
    unfixed_inds::U
end
@inline function (f::MultiVarSparseFDF)(g::Vector{Float64}, H_csc::SparseMatrixCSC{<:Union{Float64, Float32}, Int}, vars)
    full_vars = sync_unfixed_vars!(f.problem, f.unfixed_inds, vars)
    if f.linsystem isa LinearSystemShared
        target = replace_first_ls(f.linsystem, MultiVariateLSsparse_ls(f.linsystem.ls[1].A, g))
        c = costgradhess!(target, full_vars, f.problem.costs)
    else
        target_ls = LinearSystem(f.linsystem.x, MultiVariateLSsparse_ls(f.linsystem.ls.A, g))
        zero!(target_ls)
        c = costgradhess_nozero!(target_ls, full_vars, f.problem.costs)
    end
    copyto!(H_csc, getA(f.linsystem), f.linsystem.x.sparseindices)
    return c
end

struct MultiVarSchurFDF{LS, P, U, PL}
    linsystem::LS
    problem::P
    unfixed_inds::U
    plan::PL # SchurThreadPlan when linearizing on several threads, otherwise nothing
end
@inline function (f::MultiVarSchurFDF)(g::Vector{Float64}, H_schur::SchurBlockHessian, vars)
    full_vars = sync_unfixed_vars!(f.problem, f.unfixed_inds, vars)
    if f.linsystem isa LinearSystemShared
        c = schur_threaded!(f.linsystem, f.plan, H_schur, g, full_vars, f.problem.costs)
    else
        target_ls = LinearSystem(f.linsystem.x, MultiVariateLSSchur_ls(H_schur, g))
        zero!(target_ls)
        c = costgradhess_nozero!(target_ls, full_vars, f.problem.costs)
    end
    return c
end

# The gradient alone, for a constant Hessian
@inline (f::Union{MultiVarDenseFDF, MultiVarSparseFDF})(g::AbstractVector, ::Nothing, vars) =
    costgrad!(g, f.linsystem, sync_unfixed_vars!(f.problem, f.unfixed_inds, vars), f.problem.costs)

# A gradient that is not a Vector{Float64} (a view, another element type) cannot be the system's own gradient: the costs
# accumulate into a vector of Float64, copied into it at the end
(f::MultiVarDenseFDF)(g::AbstractVector, H::Matrix{<:Union{Float64, Float32}}, vars) = gradviacopy(f, g, H, vars)
(f::MultiVarSparseFDF)(g::AbstractVector, H::SparseMatrixCSC{<:Union{Float64, Float32}, Int}, vars) = gradviacopy(f, g, H, vars)
(f::MultiVarSchurFDF)(g::AbstractVector, H::SchurBlockHessian, vars) = gradviacopy(f, g, H, vars)
function gradviacopy(f, g, H, vars)
    gv = Vector{Float64}(undef, length(g))
    c = f(gv, H, vars)
    copyto!(g, gv)
    return c
end

"""
    syncvars!(problem::Model, fdf!, x_opt) -> Model

Write the solution `x_opt` found for the functors returned by [`optimvars`](@ref) back into `problem.variables`.
`fdf!` (or `f`) knows which problem variables `x_opt` holds, and in what order (variables are sorted by dimension
into blocks when they are not already grouped), so this is the supported way to set the final solution. After
`optimize` the problem otherwise holds the last point *evaluated*, which may be a rejected step.
"""
function OptimizationVariableInterface.syncvars!(problem::Model, f::Union{SingleVarCostFunc, SingleVarCostGradHess}, x)
    @inbounds problem.variables[f.unfixed] = x
    return problem
end
function OptimizationVariableInterface.syncvars!(problem::Model, f::Union{MultiVarCostFunc, MultiVarDenseFDF, MultiVarSparseFDF, MultiVarSchurFDF}, x)
    if isnothing(f.unfixed_inds)
        problem.variables === x || copyto!(problem.variables, x)
    else
        sync_unfixed_vars!(problem, f.unfixed_inds, x)
    end
    return problem
end

# Number of non-zeros in the Cholesky factor predicted by CHOLMOD's symbolic analysis of an `n`-by-`n` matrix.
# Reads CHOLMOD's internal struct, so it validates what it finds and returns `nothing` if anything looks wrong.
function cholmod_symbolic_nnz(fac::SparseArrays.CHOLMOD.Factor, n::Integer)
    try
        fac.ptr == C_NULL && return nothing
        s = unsafe_load(fac.ptr)
        (s.ColCount == C_NULL || Int(s.n) != n) && return nothing
        colcount = unsafe_wrap(Array, Ptr{Int64}(s.ColCount), n)
        all(c -> 1 <= c <= n, colcount) || return nothing
        return Int(sum(colcount))
    catch
        return nothing # COV_EXCL_LINE: a defensive guard; a valid Factor cannot make the try body throw
    end
end

# Dense or sparse storage of the reduced system, the one rule of the Hessian and the Jacobian path. `storage` forces it (a dense
# one above `max_dense_bytes` is an `ArgumentError` naming `what`); `:auto` chooses dense for a reduced system of at most
# 2 000 that fits under the cap and whose Cholesky factor CHOLMOD predicts to be at least 40% full. Returns
# `(is_dense, pattern, analysed)`: the reduced system's pattern, when it was built (for the decision, or because the caller
# `needpattern`), and CHOLMOD's symbolic analysis of it, when that was run. The pattern holds every pair of retained
# variables that share a cost: BlockLinearSystems keeps them in the structure.
function reduced_storage(structure::SchurStructure, storage::Symbol, max_dense_bytes::Int, what::String, ::Type{T}=Float64; needpattern::Bool) where T
    nr = sum(view(BlockLinearSystems.blocksizes(structure), 1:nretained(structure)))
    if storage === :dense
        check_densefits(what, nr, nr, max_dense_bytes, "raise max_dense_bytes or use storage = :sparse", T)
        return true, nothing, nothing
    end
    pattern = (needpattern || storage === :auto) ? build_schur_pattern(structure, T) : nothing
    if storage === :auto && nr <= 2000 && densefits(nr, nr, max_dense_bytes, T)
        chol_fac = SparseArrays.CHOLMOD.analyze(SparseArrays.CHOLMOD.Sparse(Symmetric(pattern.S_sparse, :U)))
        # Fall back to the pattern's own size if CHOLMOD's prediction is unavailable
        factor_nnz = something(cholmod_symbolic_nnz(chol_fac, nr), nnz(pattern.S_sparse))
        return factor_nnz >= 0.40 * 0.5 * nr^2, pattern, chol_fac
    end
    return false, pattern, nothing
end

optimvars(problem::Model; unfixed=nothing, numthreads=StaticInt(Threads.nthreads()), reduction::Symbol=:auto, eliminate=nothing,
        storage::Symbol=:auto, max_dense_bytes::Integer=MAX_DENSE_BYTES, min_work::Integer=MIN_WORK_PER_THREAD_HESSIAN,
        min_work_cost::Integer=MIN_WORK_PER_THREAD_COST, precision::Type=Float64) =
    withoptimvars(tuple, problem; unfixed, numthreads, reduction, eliminate, storage, max_dense_bytes, min_work, min_work_cost, precision)

# `optimvars`, its results handed to `consumer`: returns `consumer(f, fdf!, x0, H)`. What the functors are depends on the
# model's values (one variable or several, the storage, the threads), so `optimvars` cannot be inferred; here `consumer`
# is called where each is built, specialized on its types, so that a caller that uses them at once (`optimize!`) makes
# direct calls, not calls dispatched at run time, and allocates no boxes
function withoptimvars(consumer, problem::Model; unfixed=nothing, numthreads=StaticInt(Threads.nthreads()), reduction::Symbol=:auto,
        eliminate=nothing, storage::Symbol=:auto, max_dense_bytes::Integer=MAX_DENSE_BYTES, min_work::Integer=MIN_WORK_PER_THREAD_HESSIAN,
        min_work_cost::Integer=MIN_WORK_PER_THREAD_COST, precision::Type=Float64, projectoptions=nothing)
    check_reduction(reduction)
    check_storage(storage)
    check_no_blocksparse(storage, "optimvars")
    T = check_precision(precision)
    elim = converteliminate(eliminate, problem)
    cu = convertunfixed(unfixed, problem)
    reduction === :project && return barrier(projectoptimvars_at, consumer, problem, cu, static(numthreads), storage,
        Int(max_dense_bytes), min_work, min_work_cost, T, projectoptions, elim)
    # The setup of one variable or of several, at the precision chosen: Float64 called directly, as the common case (a
    # call at run time is a measurable part of one variable's solve), another precision behind a barrier, so that a solve
    # compiles only the precision it uses
    i = singleindex(cu)
    i > 0 && T === Float64 && return optimvars_dispatch(consumer, problem, i, static(numthreads), reduction, storage, Int(max_dense_bytes), min_work, min_work_cost, Float64; elim)
    i > 0 && return barrier(optimvars_at, consumer, problem, i, static(numthreads), reduction, storage, Int(max_dense_bytes), min_work, min_work_cost, T, elim)
    T === Float64 && return optimvars_dispatch(consumer, problem, cu, static(numthreads), reduction, storage, Int(max_dense_bytes), min_work, min_work_cost, Float64; elim)
    return barrier(optimvars_at, consumer, problem, cu, static(numthreads), reduction, storage, Int(max_dense_bytes), min_work, min_work_cost, T, elim)
end
optimvars_at(consumer, problem, unfixed, numthreads, reduction, storage, max_dense_bytes, min_work, min_work_cost, ::Type{T}, elim) where T =
    optimvars_dispatch(consumer, problem, unfixed, numthreads, reduction, storage, max_dense_bytes, min_work, min_work_cost, T; elim)
singleindex(i::Integer) = Int(i)
singleindex(u::AbstractVector{Bool}) = count(u) == 1 ? findfirst(u)::Int : 0
singleindex(u) = 0
projectoptimvars_at(consumer, problem, unfixed, numthreads, storage, max_dense_bytes, min_work, min_work_cost, ::Type{T}, projectoptions, elim) where T =
    projectoptimvars(consumer, problem, unfixed, numthreads, storage, max_dense_bytes, min_work, min_work_cost, T, projectoptions; elim)

# A call compiled only when it is made: each branch of the setup (one variable or several, the partition, the storage, the
# formulation) is reached through one, so that a solve compiles the branch it takes, not every branch for its model type
barrier(f, args...) = Base.inferencebarrier(f)(args...)

# The static rule for one variable's system: static (stack-allocated `StaticArrays`) when the variable's size is static and
# at most MAX_STATIC_SYSTEM, dense otherwise. A static system is accumulated in values (src/staticfold.jl).
# 12 was measured (2026-11-24, Apple M1 Pro, Julia 1.13 and 1.10, one thread; one and eight residual rows per cost): at
# n <= 12 the static system with the fold was faster than the dense one in every case measured but one (up to 3.4x;
# eight rows at n = 8 on 1.10 was 1.09x slower); at n = 16
# it was slower with eight rows (about 1.1x), and from n = 16 its compilation grows quickly (about 7 to 9 s for a first
# optimize at n = 16 against under 5 s dense, on 1.13). Above 12 single-row problems give up some speed for the shorter
# compilation (dense was 1.1x to 1.6x slower than static at n = 16).
# SecondOrderOptimization has a twin (its `usesstaticsystem` and `MAX_STATIC_SYSTEM`), deliberately not shared: neither
# package depends on the other except weakly (decided 2026-11-16, rules.md 4). The two may differ. Through `optimvars`
# they do not meet: the prototype `H` decides the optimizer's system. Only when the optimizer builds its own system
# (`H = nothing`) can `fdf!` be handed buffers of another type, which it fills through a copy.
const MAX_STATIC_SYSTEM = 12
usesstaticsystem(x0) = isstaticsize(nvars(x0))
isstaticsize(n) = dynamic(is_static(n)) && n <= MAX_STATIC_SYSTEM

function optimvars_dispatch(consumer, problem::Model, unfixed::Integer, numthreads::StaticInt, reduction::Symbol, storage::Symbol, max_dense_bytes::Int, min_work::Integer, min_work_cost::Integer, ::Type{T}=Float64; elim=nothing) where T
    check_single_reduction(reduction)
    # One variable's system is always dense (or static)
    storage === :sparse && throw(ArgumentError("storage = :sparse is not available for a single unfixed variable: its Hessian is always dense; use :auto or :dense."))
    x0 = problem.variables[unfixed]
    varlen = nvars(x0)
    check_densefits("Hessian of a single variable", dynamic(varlen), dynamic(varlen), max_dense_bytes, "raise max_dense_bytes", T)
    if usesstaticsystem(x0)
        ls = LinearSystem{UniVariateLSstatic_x{dynamic(varlen)}, UniVariateLSstatic_ls{dynamic(varlen), dynamic(varlen * varlen), T}}((unfixed,), ())
    else
        ls = LinearSystem{UniVariateLSdynamic_x, UniVariateLSdynamic_ls{T}}((unfixed, dynamic(varlen)), (dynamic(varlen),))
    end
    ls_shared = sharedlinearsystem(ls, workestimates(problem, unfixed).hessianfill, numthreads, costsplit(problem.costs), min_work)
    f = SingleVarCostFunc(problem, unfixed, numthreads, min_work_cost)
    fdf! = SingleVarCostGradHess(ls_shared, problem, unfixed)
    # The Hessian prototype has the type of the system's own storage (an MMatrix or a Matrix), so buffers built from it
    # take fdf!'s direct-write branch
    H = fill!(copy_structure(ls.ls).A, zero(T))
    return consumer(f, fdf!, x0, H)
end

function optimvars_dispatch(consumer, problem::Model, unfixed::AbstractVector, numthreads::StaticInt, reduction::Symbol, storage::Symbol, max_dense_bytes::Int, min_work::Integer, min_work_cost::Integer, ::Type{T}=Float64; elim=nothing) where T
    isempty(problem.variables) && throw(ArgumentError("The model has no variables"))
    nblocks = sum(unfixed)
    if nblocks == 1
        return barrier(optimvars_dispatch, consumer, problem, findfirst(unfixed), numthreads, reduction, storage, max_dense_bytes, min_work, min_work_cost, T)
    end

    partition = schur_partition(problem, unfixed, reduction, elim)
    !isnothing(partition) && return barrier(schur_optimvars, consumer, problem, partition, numthreads, storage, max_dense_bytes, min_work, min_work_cost, T)
    return plain_optimvars(consumer, problem, unfixed, numthreads, storage, max_dense_bytes, min_work, min_work_cost, T)
end
function schur_optimvars(consumer, problem::Model, partition, numthreads::StaticInt, storage::Symbol, max_dense_bytes::Int, min_work::Integer, min_work_cost::Integer, ::Type{T}) where T
    # BlockLinearSystems lays out the elimination from the description: the block order, the couplings, the pairs of
    # retained variables that share a cost
    structure = SchurStructure(partition.blocksizes, partition.rowblocks; eliminated=partition.eliminated, nchunks=dynamic(numthreads))
    unfixed_inds = partition.unfixed_raw[blockorder(structure)]
    nrb = nretained(structure)
    neb = count(partition.eliminated)

    # Dense or sparse. The pattern includes retained-retained pairs sharing a cost, not only those sharing an
    # eliminated variable. When the symbolic analysis is run for the decision, it is kept and handed on with the
    # pattern, so the linear system does not analyse the same pattern again.
    is_dense, pattern, analysed = reduced_storage(structure, storage, max_dense_bytes, "reduced Hessian", T; needpattern=true)

    # BlockLinearSystems allocates the system; a sparse one on the pattern built for the decision
    H = if is_dense
        SchurBlockHessian{T, Matrix{T}}(structure)
    else
        # The pattern (and analysed factor, if any) travel with the matrix to the linear system
        carried = isnothing(analysed) ? pattern : merge(pattern, (S_factor = analysed,))
        SchurBlockHessian{T, SparseBlockLinearSystem{T}}(structure; pattern=carried)
    end

    blockindices = zeros(UInt, length(problem.variables))
    for (b, var_idx) in enumerate(unfixed_inds)
        blockindices[var_idx] = b
    end

    # The full vector is in layout order: block b starts at boffsets[b]
    sizes = BlockLinearSystems.blocksizes(structure)
    tot_len = sum(sizes; init=0)
    boffsets = push!(computestartindices(sizes), tot_len + 1)
    x_vec = zeros(Float64, tot_len)
    b_vec = zeros(Float64, tot_len)

    ls_x = MultiVariateLSSchur_x(x_vec, blockindices, boffsets, structure, unfixed_inds)
    ls_val = MultiVariateLSSchur_ls(H, b_vec)
    lsschur = LinearSystem(ls_x, ls_val)
    ls_shared = sharedschurlinearsystem(lsschur, workestimates(problem, unfixed_inds).hessianfill, numthreads, costsplit(problem.costs), min_work)
    plan = ls_shared isa LinearSystemShared ? build_schur_thread_plan!(problem, blockindices, nrb, neb, length(ls_shared.ls)) : nothing

    f = MultiVarCostFunc(problem, unfixed_inds, numthreads, min_work_cost)
    fdf! = MultiVarSchurFDF(ls_shared, problem, unfixed_inds, plan)
    x0 = problem.variables[unfixed_inds]
    return consumer(f, fdf!, x0, H)
end
function plain_optimvars(consumer, problem::Model, unfixed::AbstractVector, numthreads::StaticInt, storage::Symbol, max_dense_bytes::Int, min_work::Integer, min_work_cost::Integer, ::Type{T}) where T
    blocksizes, blockindices, unfixed_inds, is_natural = block_sizes_indices(problem.variables, unfixed)
    len = Int(sum(blocksizes))
    if all(unfixed) && is_natural
        unfixed_sync = nothing
        x0 = problem.variables
    else
        unfixed_sync = unfixed_inds
        x0 = problem.variables[unfixed_inds]
    end
    f = MultiVarCostFunc(problem, unfixed_sync, numthreads, min_work_cost)

    # storage forces the choice; :auto takes the structure's, but never a dense Hessian above max_dense_bytes
    storage === :dense && check_densefits("Hessian", len, len, max_dense_bytes, "raise max_dense_bytes or use storage = :sparse", T)
    sparsity = block_sparsity(problem, unfixed_inds)
    issparse = storage === :sparse ||
        (storage === :auto && (!densefits(len, len, max_dense_bytes, T) || (len >= 40 && sparse_dense_decision(len, sparsity, blocksizes))))
    # The dense system called directly, the sparse one behind a barrier: the common case pays no call at run time
    issparse && return barrier(sparse_optimvars, consumer, problem, f, x0, unfixed, unfixed_sync, blocksizes, blockindices, sparsity, len, numthreads, min_work, T)
    return dense_optimvars(consumer, problem, f, x0, unfixed, unfixed_sync, blocksizes, blockindices, sparsity, len, numthreads, min_work, T)
end
function sparse_optimvars(consumer, problem::Model, f, x0, unfixed, unfixed_sync, blocksizes, blockindices, sparsity, len, numthreads::StaticInt, min_work::Integer, ::Type{T}) where T
    bsm = SparseBlockLinearSystem{T}(TransposedPattern(sparsity), blocksizes, blocksizes)
    lssparse = MultiVariateLSsparse(bsm, blockindices, true)
    ls_shared = sharedlinearsystem(lssparse, workestimates(problem, unfixed).hessianfill, numthreads, costsplit(problem.costs), min_work)
    fdf! = MultiVarSparseFDF(ls_shared, problem, unfixed_sync)
    return consumer(f, fdf!, x0, lssparse.x.hessian)
end
function dense_optimvars(consumer, problem::Model, f, x0, unfixed, unfixed_sync, blocksizes, blockindices, sparsity, len, numthreads::StaticInt, min_work::Integer, ::Type{T}) where T
    lsdense = MultiVariateLSdense(blocksizes, blockindices, T)
    ls_shared = sharedlinearsystem(lsdense, workestimates(problem, unfixed).hessianfill, numthreads, costsplit(problem.costs), min_work)
    fdf! = MultiVarDenseFDF(ls_shared, problem, unfixed_sync)
    # A Float64 dense Hessian needs no prototype (the optimizer allocates its own); another precision is carried by one
    return consumer(f, fdf!, x0, T === Float64 ? nothing : zeros(T, len, len))
end

# reduction = :project (variable projection, improvements.md item 10): the checks and the partition are here; the problem
# in the retained variables, which re-solves the eliminated ones, is built by the SecondOrderOptimization extension
# (`projectsetup`), whose optimizer does the re-solves. `projectoptions` are the `OptimizationOptions` of the re-solves:
# the caller's, from `optimize!`; `nothing` (from `optimvars`) means the default ones.
function projectsetup end
function projectoptimvars(consumer, problem::Model, unfixed, numthreads::StaticInt, storage::Symbol, max_dense_bytes::Int,
        min_work::Integer, min_work_cost::Integer, ::Type{T}, projectoptions, formulation::StaticSymbol=static(:hessian); elim=nothing) where T
    isempty(problem.variables) && throw(ArgumentError("The model has no variables"))
    (unfixed isa Integer || count(unfixed) == 1) && check_single_reduction(:project)
    storage === :sparse && formulation === static(:jacobian) && throw(ArgumentError("formulation = :jacobian: reduction = :project folds into a dense triangular factor of the reduced Jacobian: storage = :sparse is not available with it; use :auto or :dense, or formulation = :hessian."))
    isempty(methods(projectsetup)) && throw(ArgumentError("reduction = :project re-solves the eliminated variables with SecondOrderOptimization's optimizer: load it first (using SecondOrderOptimization)."))
    partition = partition_schur_problem(problem, unfixed, true, elim)
    check_determined(problem, partition)
    return projectsetup(consumer, problem, unfixed, numthreads, storage, max_dense_bytes, min_work, min_work_cost, T, projectoptions, formulation; elim)
end

# Under :project every eliminated variable is solved on its own, so each must be determined by its costs: at least as many
# residual rows as dimensions (a cost that is not a residual is taken to determine it). Counted at setup.
function check_determined(problem::Model, partition)
    rows = zeros(Int, length(problem.variables))
    elim = falses(length(problem.variables))
    for (b, v) in enumerate(partition.unfixed_raw)
        elim[v] = partition.eliminated[b]
    end
    for costvec in values(problem.costs), cost in costvec
        for v in varindices(cost)
            elim[v] || continue
            rows[v] = cost isa AbstractResidual ? rows[v] + Int(dynamic(nres(cost))) : typemax(Int) ÷ 2
        end
    end
    for v in findall(elim)
        d = Int(dynamic(nvars(problem.variables[v])))
        rows[v] < d && throw(ArgumentError("reduction = :project: eliminated variable $v ($(typeof(problem.variables[v]))) has $(rows[v]) residual rows for its $d dimensions, so it cannot be solved on its own; add costs for it, fix it, or use reduction = :eliminate."))
    end
    return nothing
end

# optimizesingles!: its methods are in the SecondOrderOptimization extension, which runs the optimizer; what it needs of the
# model is here
function optimizesingles! end

# The variables optimizesingles! is given, as indices: every variable of a type, or the indices given, checked
singlesindices(model::Model, ::Type{T}) where T = findall(v -> v isa T, model.variables)
function singlesindices(model::Model, indices::AbstractVector{<:Integer})
    n = length(model.variables)
    all(i -> 1 <= i <= n, indices) || throw(ArgumentError("optimizesingles!: the variable indices must be between 1 and the number of variables, $n"))
    allunique(indices) || throw(ArgumentError("optimizesingles!: each variable can be named once"))
    return collect(Int, indices)
end

# The costs of each variable: column `v` of the transposed variable-cost map holds the indices of `v`'s costs, sorted, in
# the order of `subproblem!`
costsbyvariable(model::Model) = sparse(getvarcostmap(model)')
costsof(costsbyvar::SparseMatrixCSC, v::Integer) = view(rowvals(costsbyvar), nzrange(costsbyvar, v))

# `indices` in runs of one type and size, which can share a linear system: by size, then by the order in which each type
# first appears in `indices`; within a run, in the order given
function singlesruns(model::Model, indices::Vector{Int})
    keys = [(typeof(model.variables[i]), block_dimension(model.variables[i])) for i in indices]
    rank = Dict{eltype(keys), Int}()
    foreach(k -> get!(rank, k, length(rank) + 1), keys)
    perm = sortperm(keys; by=k -> (k[2], rank[k]), alg=Base.Sort.MergeSort)
    runs = Vector{Int}[]
    for (j, p) in enumerate(perm)
        (j == 1 || keys[p] != keys[perm[j - 1]]) && push!(runs, Int[])
        push!(last(runs), indices[p])
    end
    return runs
end

# The single-variable functors of `optimvars` on one thread, for another variable of the same type and size: the same
# linear system's storage, and the other variable's index (optimizesingles!)
retarget(f::SingleVarCostFunc, problem::Model, unfixed::Int) = SingleVarCostFunc(problem, unfixed, StaticInt(1), f.min_work)
retarget(f::SingleVarCostGradHess{<:LinearSystem}, unfixed::Int) = SingleVarCostGradHess(retarget(f.linsystem, unfixed), f.problem, unfixed)
retarget(ls::LinearSystem{F, V}, unfixed::Int) where {F, V} = LinearSystem{F, V}(retarget(ls.x, unfixed), ls.ls)
retarget(x::UniVariateLSstatic_x{N}, unfixed::Int) where N = UniVariateLSstatic_x{N}(unfixed, x.x)
retarget(x::UniVariateLSdynamic_x, unfixed::Int) = UniVariateLSdynamic_x(unfixed, x.x)

function NLPLSModel end

NLPLSModel(problem::Model, args...; kwargs...) =
    error("NLPLSModel requires the NLPModels package. Run `using NLPModels` first.")

function NLLSNLSModel end

NLLSNLSModel(problem::Model, args...; kwargs...) =
    error("NLLSNLSModel requires the NLPModels package. Run `using NLPModels` first.")
