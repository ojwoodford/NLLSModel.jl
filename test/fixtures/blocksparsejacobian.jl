using NLLSModel, Test, Static, StaticArrays, SparseArrays, Random, LinearAlgebra, Logging
using BlockLinearSystems: SparseBlockLinearSystem, TransposedPattern, copy_structure, blocksizes
import OptimizationVariableInterface: nvars, update

fixture("allocations", "frontdoor", "jacobianproblems", "jacobianalloc", "optimizeba", "jacobianelimination")

# A block-sparse Jacobian (`storage = :blocksparse`, `reduction = :none`), checked against the CSC fill of the same model.

# A cost on two static variables of different sizes, listed in the order `i`, `j` (descending when i > j): residual of 2
struct BsjPair <: NLLSModel.AbstractResidual
    i::Int
    j::Int
    t::Float64
end
NLLSModel.ndeps(::BsjPair) = static(2)
NLLSModel.nres(::BsjPair) = static(2)
NLLSModel.varindices(c::BsjPair) = SVector(c.i, c.j)
NLLSModel.getvars(c::BsjPair, vars::AbstractVector) = (vars[c.i]::SVector{3, Float64}, vars[c.j]::SVector{2, Float64})
NLLSModel.computeresidual(c::BsjPair, a, b) = SVector(a[1] * b[2] + a[2]^2 - c.t, a[3] * b[1] - b[2]^2 + 0.5 * a[1])
Base.eltype(::BsjPair) = Float64

# The same as a cost on (two-variable, three-variable) in that order, so either order can be had for one pair of variables
struct BsjPairRev <: NLLSModel.AbstractResidual
    j::Int
    i::Int
    t::Float64
end
NLLSModel.ndeps(::BsjPairRev) = static(2)
NLLSModel.nres(::BsjPairRev) = static(2)
NLLSModel.varindices(c::BsjPairRev) = SVector(c.j, c.i)
NLLSModel.getvars(c::BsjPairRev, vars::AbstractVector) = (vars[c.j]::SVector{2, Float64}, vars[c.i]::SVector{3, Float64})
NLLSModel.computeresidual(c::BsjPairRev, b, a) = SVector(a[1] * b[2] + a[2]^2 - c.t, a[3] * b[1] - b[2]^2 + 0.5 * a[1])
Base.eltype(::BsjPairRev) = Float64

# One residual on Vector variable `i`, of any length (for the size limit: the layout is built without evaluating)
struct BsjSum <: NLLSModel.AbstractResidual
    i::Int
end
NLLSModel.ndeps(::BsjSum) = static(1)
NLLSModel.nres(::BsjSum) = static(1)
NLLSModel.varindices(c::BsjSum) = c.i
NLLSModel.getvars(c::BsjSum, vars::AbstractVector) = (vars[c.i]::Vector{Float64},)
NLLSModel.computeresidual(::BsjSum, x) = SVector(sum(x) - 1.0)
Base.eltype(::BsjSum) = Float64

# Variables 1:n3 are SVector{3}, then n2 SVector{2}. `order`: :descending (every cost lists its SVector{2} first, at a
# higher index), :mixed (alternating), :ascending.
function pairmodel(; n3=4, n2=5, order=:descending, seed=21)
    rng = MersenneTwister(seed)
    m = Model(Union{SVector{3, Float64}, SVector{2, Float64}}, Union{BsjPair, BsjPairRev, Tgt{SVector{3, Float64}}})
    foreach(_ -> addvariable!(m, randn(rng, SVector{3, Float64})), 1:n3)
    foreach(_ -> addvariable!(m, randn(rng, SVector{2, Float64})), 1:n2)
    q = 0
    for a in 1:n3, b in n3+1:n3+n2
        (a + b) % 2 == 0 || continue
        q += 1
        rev = order === :descending || (order === :mixed && isodd(q))
        addcost!(m, rev ? BsjPairRev(b, a, randn(rng)) : BsjPair(a, b, randn(rng)))
    end
    foreach(a -> addcost!(m, Tgt(randn(rng, SVector{3, Float64}), a)), 1:n3)
    return m
end

# The Jacobian evaluators of `storage` (no elimination)
bsjnls(model, storage; kw...) = optimvars_nls(model; reduction=:none, storage, kw...)

# x0 moved by a step of `scale` in every unfixed variable. `x0` is one variable when `single`, else a vector of them.
function bsjperturb(x0, single::Bool, scale; seed=4)
    rng = MersenneTwister(seed)
    step(v) = update(v, scale .* randn(rng, Int(dynamic(nvars(v)))))
    single && return step(x0)
    x = copy(x0)
    for i in eachindex(x)
        x[i] = step(x[i])
    end
    return x
end

# The block-sparse fill against the CSC fill at x0 and at a second point (`scale`), into the same J each, the first call
# on `data` filled with a sentinel. Returns the number of points at which pattern, values, residual and cost were all
# `isequal`; throws if the two patterns differ (a finding, not a test failure to work round).
function fillmatch(model; scale=0.1, prezeroed=false, single=false, quiet=false, kw...)
    run() = begin
        _, _, rjb, x0, Jb = bsjnls(model, :blocksparse; kw...)
        _, _, rjc, _, Jc = bsjnls(model, :sparse; kw...)
        fill!(Jb.data, 123.0)
        M = size(Jc, 1)
        x1 = bsjperturb(x0, single, scale)
        xs = (deepcopy(x0), x1)
        nequal = 0
        for x in xs
            rb, rc = fill(-7.0, M), zeros(M)
            cb = rjb(rb, Jb, x; prezeroed)
            cc = rjc(rc, Jc, x)
            S = sparse(Jb)
            (S.colptr == Jc.colptr && S.rowval == Jc.rowval) || error("The block-sparse and CSC patterns differ")
            nequal += isequal(S.nzval, Jc.nzval) && isequal(rb, rc) && isequal(cb, cc) && size(S) == size(Jc)
        end
        nequal
    end
    return quiet ? with_logger(run, NullLogger()) : run()
end

# Under `unfixed = [3, 4]` (the SVector{2}s) the `Tgt` costs have every variable fixed (empty row blocks) and the pair
# costs some
partfixedmodel() = pairmodel(n3=2, n2=2, order=:mixed)

# Inference of a call, in a barrier
inferred_resjac(rj, r, J, x) = @inferred rj(r, J, x)
