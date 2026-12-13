# Immediate reduction for reduction = :project (improvements.md item 10, P-B): the linearization in the retained
# variables, formed without storing a block per eliminated variable. The costs are grouped by their eliminated variable
# (the threaded Schur plan's sort of `problem.costs`); each eliminated variable's Hessian block, coupling and gradient are
# assembled in a small scratch system and reduced into the reduced system `S`, `g_S` at once (BlockLinearSystems'
# `reduce_block!`), undamped. Costs without an eliminated variable go straight into `S`, `g_S`. The memory is the reduced
# system and one eliminated block's scratch (per thread), whatever the number of eliminated variables. `S` is dense, or
# sparse (improvements.md item 41): the upper triangle of the pattern `:eliminate` lays out (BlockLinearSystems'
# `build_schur_pattern`), each thread with values of its own on the one pattern.

# The layout: retained blocks 1:nrb (in `S` at `roffsets`), eliminated blocks nrb+1:nrb+neb
mutable struct ImmediateSchurSystem{T, M <: Union{Matrix{T}, SparseMatrixCSC{T, Int}}, WS}
    blockindices::Vector{UInt}   # each model variable's block, 0 if fixed
    nrb::Int
    roffsets::Vector{Int}        # first entry in S of each retained block, then nr + 1
    d::Int                       # the dimension of the eliminated block being assembled (set by its first cost)
    S::M                         # the reduced system. Dense: both triangles from the retained costs, the reductions in the
                                 # upper. Sparse: the upper triangle only
    outmap::Vector{Int}          # sparse: for each stored entry of the optimizer's (full) Hessian, its entry of S's values
    gS::Vector{Float64}
    e::Int                       # the eliminated block being assembled (1:neb), 0 for none
    E::Matrix{T}                 # its Hessian block, its coupling to every retained entry, its gradient
    C::Matrix{T}
    be::Vector{Float64}
    touched::Vector{Bool}        # the retained blocks it is coupled to
    tlist::Vector{Int}
    cols::Vector{Int}            # their entries of S, increasing, and the coupling compacted to them
    Cc::Matrix{T}
    cursors::Vector{Int}         # one per cost vector
    ws::WS
end

# `S` is a dense `nr × nr` matrix, or a sparse one whose pattern holds the upper triangle of the reduced system
function ImmediateSchurSystem{T}(blockindices::Vector{UInt}, rdims::Vector{Int}, dmax::Int, nvecs::Int,
        S::Union{Matrix{T}, SparseMatrixCSC{T, Int}} = zeros(T, sum(rdims; init=0), sum(rdims; init=0)), outmap::Vector{Int} = Int[]) where T
    nr = sum(rdims; init=0)
    roffsets = push!(computestartindices(rdims), nr + 1)
    ws = BlockLinearSystems.reduce_block_workspace(T, dmax, nr)
    return ImmediateSchurSystem{T, typeof(S), typeof(ws)}(blockindices, length(rdims), roffsets, 0, S, outmap, zeros(nr), 0,
        zeros(T, dmax, dmax), zeros(T, dmax, nr), zeros(dmax), zeros(Bool, length(rdims)), Int[], Int[], zeros(T, dmax, nr), zeros(Int, nvecs), ws)
end
# A copy with a reduced system and scratch of its own, for a thread: a sparse one has values of its own on the same pattern
immediatecopy(s::ImmediateSchurSystem{T}) where T =
    ImmediateSchurSystem{T}(s.blockindices, diff(s.roffsets), size(s.E, 1), length(s.cursors), similarvalues(s.S), s.outmap)
similarvalues(S::Matrix) = zero(S)
similarvalues(S::SparseMatrixCSC{T, Int}) where T = SparseMatrixCSC(size(S)..., S.colptr, S.rowval, zeros(T, nnz(S)))

# The optimizer's Hessian for a sparse reduced system: both triangles of `U`'s upper-triangle pattern, zero, and for each
# of its stored entries the entry of `U`'s values it is read from
function fullhessian(U::SparseMatrixCSC{T, Int}) where T
    n = size(U, 1)
    upper = triu(SparseMatrixCSC(n, n, U.colptr, U.rowval, collect(1:nnz(U))))
    full = upper + copy(transpose(triu(upper, 1)))
    return SparseMatrixCSC(n, n, full.colptr, full.rowval, zeros(T, nnz(full))), full.nzval
end

getoffsets(block, sys::ImmediateSchurSystem) = @inbounds(sys.blockindices[varindices(block)])

function begin_eliminated!(sys::ImmediateSchurSystem{T}, e::Int) where T
    sys.e = e
    d = sys.d
    sys.d = 0
    @inbounds for j in 1:d
        sys.be[j] = 0.0
        for i in 1:d
            sys.E[i, j] = zero(T)
        end
    end
    @inbounds for b in sys.tlist
        sys.touched[b] = false
        for c in sys.roffsets[b]:sys.roffsets[b + 1] - 1, i in 1:d
            sys.C[i, c] = zero(T)
        end
    end
    empty!(sys.tlist)
    return sys
end

# The current eliminated block reduced into S and g_S; false if its Hessian block is indefinite or not finite (a
# singular, positive semi-definite one is inverted by its pseudo-inverse in BlockLinearSystems)
function reduce_eliminated!(sys::ImmediateSchurSystem)
    d = sys.d
    d == 0 && return false # no cost: undetermined
    sort!(sys.tlist)
    empty!(sys.cols)
    @inbounds for b in sys.tlist, c in sys.roffsets[b]:sys.roffsets[b + 1] - 1
        push!(sys.cols, c)
    end
    m = length(sys.cols)
    @inbounds for (j, c) in enumerate(sys.cols), i in 1:d
        sys.Cc[i, j] = sys.C[i, c]
    end
    return BlockLinearSystems.reduce_block!(sys.S, sys.gS, view(sys.E, 1:d, 1:d), view(sys.Cc, 1:d, 1:m),
        view(sys.be, 1:d), sys.cols, sys.ws)
end

# One cost's gradient and Hessian: its retained blocks into S and g_S, its eliminated block (the current one) into the
# scratch system
function updatesymlinearsystem!(sys::ImmediateSchurSystem, g::AbstractVector, H::AbstractArray, vars, varflags, blockindices)
    sizes = map(nvars, vars)
    loffi = 0
    @unroll for i in 1:MAX_ARGS # COV_EXCL_LINE
        if i <= length(sizes) && bitiset(varflags, i)
            bi = Int(blockindices[i])
            di = Int(dynamic(sizes[i]))
            immediate_grad!(sys, bi, g, loffi, di)
            immediate_block!(sys, bi, bi, H, loffi, loffi, di, di)
            loffj = 0
            @unroll for j in 1:i-1 # COV_EXCL_LINE
                if bitiset(varflags, j)
                    bj = Int(blockindices[j])
                    dj = Int(dynamic(sizes[j]))
                    immediate_block!(sys, bi, bj, H, loffi, loffj, di, dj)
                    loffj += dj
                end
            end # COV_EXCL_LINE
            loffi += di
        end
    end # COV_EXCL_LINE
    return nothing
end

@inline function immediate_grad!(sys::ImmediateSchurSystem, b::Int, g, off::Int, d::Int)
    if b <= sys.nrb
        o = sys.roffsets[b] - 1
        @inbounds for k in 1:d
            sys.gS[o + k] += g[off + k]
        end
    else
        sys.d = d
        @inbounds for k in 1:d
            sys.be[k] += g[off + k]
        end
    end
    return nothing
end

# The block of H for the pair (bi, bj), rows from bi's offset `oi`, columns from bj's `oj`
@inline function immediate_block!(sys::ImmediateSchurSystem, bi::Int, bj::Int, H, oi::Int, oj::Int, di::Int, dj::Int)
    nrb = sys.nrb
    if bi <= nrb && bj <= nrb
        add_retained!(sys.S, sys.roffsets[bi] - 1, sys.roffsets[bj] - 1, bi == bj, H, oi, oj, di, dj)
    elseif bi > nrb && bj > nrb
        @inbounds for b in 1:dj, a in 1:di
            sys.E[a, b] += H[oi + a, oj + b]
        end
    else
        # The coupling: rows of the eliminated block, columns of the retained one
        r, oe, or_, dr, de = bi <= nrb ? (bi, oj, oi, di, dj) : (bj, oi, oj, dj, di)
        @inbounds if !sys.touched[r]
            sys.touched[r] = true
            push!(sys.tlist, r)
        end
        c0 = sys.roffsets[r] - 1
        @inbounds for a in 1:dr, k in 1:de
            sys.C[k, c0 + a] += H[oe + k, or_ + a]
        end
    end
    return nothing
end

# The block of H for a pair of retained blocks, at rows `ri` and columns `rj` of S
@inline function add_retained!(S::Matrix, ri::Int, rj::Int, diagonal::Bool, H, oi::Int, oj::Int, di::Int, dj::Int)
    if diagonal
        @inbounds for b in 1:dj, a in 1:di
            S[ri + a, rj + b] += H[oi + a, oj + b]
        end
    else
        @inbounds for b in 1:dj, a in 1:di
            h = H[oi + a, oj + b]
            S[ri + a, rj + b] += h
            S[rj + b, ri + a] += h
        end
    end
    return nothing
end
# Sparse: the upper triangle, each column's rows of the other block a run of stored values
@inline function add_retained!(S::SparseMatrixCSC, ri::Int, rj::Int, diagonal::Bool, H, oi::Int, oj::Int, di::Int, dj::Int)
    nz = nonzeros(S)
    if diagonal
        @inbounds for b in 1:dj
            k = storedrun(S, ri + 1, rj + b) - 1
            for a in 1:b
                nz[k + a] += H[oi + a, oj + b]
            end
        end
    elseif ri < rj
        @inbounds for b in 1:dj
            k = storedrun(S, ri + 1, rj + b) - 1
            for a in 1:di
                nz[k + a] += H[oi + a, oj + b]
            end
        end
    else
        @inbounds for a in 1:di
            k = storedrun(S, rj + 1, ri + a) - 1
            for b in 1:dj
                nz[k + b] += H[oi + a, oj + b]
            end
        end
    end
    return nothing
end
# The position in S's values of row `row` of column `col`, the first of a run of rows the pattern stores (it holds every
# pair of retained blocks that share a cost)
@inline function storedrun(S::SparseMatrixCSC, row::Int, col::Int)
    rv = rowvals(S)
    lo, hi = Int(S.colptr[col]), Int(S.colptr[col + 1])
    @inbounds while lo < hi
        mid = (lo + hi) >>> 1
        rv[mid] < row ? (lo = mid + 1) : (hi = mid)
    end
    return lo
end

# One cost assembled into the system, and the system zeroed (the Jacobian form's methods: src/immediatejacobian.jl)
@inline immediate_cost!(sys::ImmediateSchurSystem, vars, cost) = costgradhess!(sys, vars, cost)
function immediate_zero!(sys::ImmediateSchurSystem)
    fill!(values_of(sys.S), 0)
    fill!(sys.gS, 0)
    return sys
end
values_of(S::Matrix) = S
values_of(S::SparseMatrixCSC) = nonzeros(S)
# The threads' systems joined into the first, and a dense reduced system completed: the upper triangle copied to the lower
function immediate_join!(systems::Vector{<:ImmediateSchurSystem})
    sys = systems[1]
    for t in 2:length(systems)
        values_of(sys.S) .+= values_of(systems[t].S)
        sys.gS .+= systems[t].gS
    end
    mirror!(sys.S)
    return sys
end
function mirror!(S::Matrix)
    @inbounds for j in axes(S, 2), i in 1:j - 1
        S[j, i] = S[i, j]
    end
    return S
end
mirror!(S::SparseMatrixCSC) = S
immediate_check!(::Vector{<:ImmediateSchurSystem}) = nothing
# The reduced gradient and Hessian into the optimizer's: a sparse one (the prototype or a copy of its structure) has both
# triangles, read from the upper
function immediate_output!(g, H, sys::ImmediateSchurSystem)
    copyto!(g, sys.gS)
    output_hessian!(H, sys.S, sys.outmap)
    return nothing
end
output_hessian!(H, S::Matrix, _) = copyto!(H, S)
function output_hessian!(H::SparseMatrixCSC, S::SparseMatrixCSC, outmap::Vector{Int})
    nzH, nzS = nonzeros(H), nonzeros(S)
    @inbounds for i in eachindex(outmap)
        nzH[i] = nzS[outmap[i]]
    end
    return H
end

# The plan: the model's cost vectors sorted by eliminated variable, those without one last (the threaded Schur plan's
# sort), and each thread's range of eliminated blocks. Nothing is stored per eliminated variable: a thread finds the
# start of its range in each cost vector by bisection and walks on with one cursor per cost vector.
struct ImmediatePlan
    blockindices::Vector{UInt}
    nrb::Int
    neb::Int
end
function ImmediatePlan(problem::Model, blockindices, nrb::Integer, neb::Integer)
    build_schur_thread_plan!(problem, blockindices, nrb, neb, 1) # sorts the cost vectors by eliminated variable
    return ImmediatePlan(blockindices, nrb, neb)
end
@inline function plankey(plan::ImmediatePlan, cost)
    k = eliminatedkey(cost, plan.blockindices, plan.nrb)
    return k == 0 ? plan.neb + 1 : k
end
# The first cost of `vec` whose key is at least e
function firstcost(plan::ImmediatePlan, vec, e::Int)
    lo, hi = 1, length(vec) + 1
    @inbounds while lo < hi
        mid = (lo + hi) >>> 1
        plankey(plan, vec[mid]) < e ? (lo = mid + 1) : (hi = mid)
    end
    return lo
end

setcursors!(cursors, plan, ::Tuple{}, k::Int, e::Int) = nothing
function setcursors!(cursors, plan, vecs::Tuple, k::Int, e::Int)
    @inbounds cursors[k] = firstcost(plan, first(vecs), e)
    return setcursors!(cursors, plan, Base.tail(vecs), k + 1, e)
end
# The costs of eliminated block e of every cost vector, from the cursors, which are moved past them
groupcosts!(sys, vars, ::Tuple{}, plan, cursors, k::Int, e::Int) = 0.0
function groupcosts!(sys, vars, vecs::Tuple, plan, cursors, k::Int, e::Int)
    v = first(vecs)
    c = 0.0
    @inbounds i = cursors[k]
    @inbounds while i <= length(v) && plankey(plan, v[i]) == e
        c += immediate_cost!(sys, vars, v[i])
        i += 1
    end
    @inbounds cursors[k] = i
    return c + groupcosts!(sys, vars, Base.tail(vecs), plan, cursors, k + 1, e)
end
# The tail (costs without an eliminated variable) split into `n` chunks, chunk `t`
tailcosts!(sys, vars, ::Tuple{}, plan, k::Int, t::Int, n::Int) = 0.0
function tailcosts!(sys, vars, vecs::Tuple, plan, k::Int, t::Int, n::Int)
    v = first(vecs)
    lo = firstcost(plan, v, plan.neb + 1)
    c = 0.0
    @inbounds for i in (lo - 1) .+ chunk_indices(length(v) - lo + 1, n, t)
        c += immediate_cost!(sys, vars, v[i])
    end
    return c + tailcosts!(sys, vars, Base.tail(vecs), plan, k + 1, t, n)
end

# The eliminated blocks `erange` and the tail's chunk t of n into `sys` (zeroed first). Returns the cost, NaN if an
# eliminated block's Hessian is not positive definite.
function immediate_fill!(sys, plan::ImmediatePlan, vars, costs::CostStruct, erange, t::Int, n::Int)
    immediate_zero!(sys)
    vecs = values(costs)
    c = 0.0
    if !isempty(erange)
        setcursors!(sys.cursors, plan, vecs, 1, first(erange))
        for e in erange
            begin_eliminated!(sys, e)
            c += groupcosts!(sys, vars, vecs, plan, sys.cursors, 1, e)
            reduce_eliminated!(sys) || return NaN
        end
    end
    sys.e = 0
    return c + tailcosts!(sys, vars, vecs, plan, 1, t, n)
end

# The reduced system of the whole problem: on one thread, or on `length(copies) + 1` threads, each with a reduced system
# of its own (D12's per-thread copies), joined into the first at the end. NaN, and nothing joined, if a block cannot be
# reduced.
struct ImmediateArgs{S, P, V, C, R}
    systems::S
    plan::P
    vars::V
    costs::C
    ranges::R
    results::Vector{Float64}
end
function immediate_task!(a::ImmediateArgs, t::Int)
    @inbounds a.results[t] = immediate_fill!(a.systems[t], a.plan, a.vars, a.costs, a.ranges[t], t, length(a.systems))
    return nothing
end
function immediate_linearize!(systems::Vector, plan::ImmediatePlan, vars, costs::CostStruct, eranges)
    n = length(systems)
    sys = systems[1]
    if n == 1
        c = immediate_fill!(sys, plan, vars, costs, eranges[1], 1, 1)
    else
        args = ImmediateArgs(systems, plan, vars, costs, eranges, zeros(n))
        targs = threadargs(args)
        GC.@preserve args begin
            @batch for t in 1:n
                immediate_task!(fromthreadargs(targs), t)
            end # COV_EXCL_LINE
        end
        c = 0.0
        for t in 1:n
            c += args.results[t]
        end
    end
    immediate_check!(systems)
    isnan(c) || immediate_join!(systems)
    return c
end

# The eliminated blocks split into n contiguous ranges of about equal numbers of costs (setup only)
function immediate_ranges(problem::Model, plan::ImmediatePlan, n::Int)
    neb = plan.neb
    counts = zeros(Int, neb)
    for vec in values(problem.costs), c in vec
        k = plankey(plan, c)
        k <= neb && (counts[k] += 1)
    end
    cum = cumsum(counts)
    total = isempty(cum) ? 0 : cum[end]
    bound = zeros(Int, n + 1)
    for t in 1:n - 1
        bound[t + 1] = clamp(searchsortedfirst(cum, cld(total * t, n)), bound[t], neb)
    end
    bound[n + 1] = neb
    return [bound[t] + 1:bound[t + 1] for t in 1:n]
end
