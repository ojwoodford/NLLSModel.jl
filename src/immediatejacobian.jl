# Immediate reduction on the Jacobian path (improvements.md item 10, P-C): `reduction = :project` with
# `formulation = :jacobian`. As src/immediatereduction.jl, whose plan and traversal it uses, but each eliminated
# variable's rows of the Jacobian are assembled in a small table, reduced by QR and folded into a running triangular
# factor R of the reduced Jacobian J̃ (BlockLinearSystems' `reduce_block_qr!`). The optimizer is handed [R; 0] and
# [Qᵀr̃; the norm of the rest]: the least-squares problem of J̃ and r̃. J̃ itself, which has rows for every eliminated
# variable, is not kept, and no normal equations are formed.

# What the per-cost evaluation (`eval_single_resjac!`) asks of a layout, with nothing stored per cost
struct ImmediateLayout
    blockindices::Vector{UInt}   # each model variable's block, 0 if fixed
    all_linear::Bool
end
@inline layoutrows(::ImmediateLayout, cost, k::Int) = costrows(cost)
@inline layoutweight(::ImmediateLayout, kernel, k::Int) = sqrt(linearweight(kernel))

mutable struct ImmediateQRSystem{T, WS}
    layout::ImmediateLayout
    nrb::Int
    roffsets::Vector{Int}        # first entry of each retained block, then nr + 1
    e::Int                       # the eliminated block being assembled (1:neb), 0 for the costs without one
    d::Int                       # its dimension (set by its first cost)
    rows::Int                    # its rows so far, the last `m` of them the current cost's
    m::Int
    E::Matrix{T}                 # its rows in its own columns, in those of the retained entries `cols`, and their residuals
    C::Matrix{T}
    r::Vector{Float64}
    cols::Vector{Int}
    colof::Vector{Int}           # each retained block's first column of C, less one; -1 if it has none
    tlist::Vector{Int}           # the retained blocks that have
    cursors::Vector{Int}         # one per cost vector
    ws::WS
    status::NLSRobustStatus      # the clamped kernel derivatives of this fill, and its first error
    clamped::Int
    err_code::Int
    err_val::Float64
    R::Matrix{T}                 # with several threads, a copy's factor and Qᵀr̃, read out to be joined to the first's
    q::Vector{Float64}
end

# The system for a model: the tables hold the rows of the eliminated variable (or the cost without one) that has the most
function ImmediateQRSystem{T}(problem::Model, plan, rdims::Vector{Int}, dmax::Int) where T
    check_fixed_adaptive(problem, plan.blockindices)
    rows = zeros(Int, plan.neb)
    mmax = 1
    all_linear = true
    for vec in values(problem.costs), c in vec
        k = plankey(plan, c)
        k <= plan.neb ? (rows[k] += costrows(c)) : (mmax = max(mmax, costrows(c)))
        all_linear &= !(c isa AbstractAdaptiveResidual) && islinearkernel(robustkernel(c))
    end
    mmax = max(mmax, maximum(rows; init=0))
    return ImmediateQRSystem{T}(ImmediateLayout(plan.blockindices, all_linear), rdims, mmax, dmax, length(values(problem.costs)))
end
function ImmediateQRSystem{T}(layout::ImmediateLayout, rdims::Vector{Int}, mmax::Int, dmax::Int, nvecs::Int, joined::Bool=false) where T
    nr = sum(rdims; init=0)
    ws = BlockLinearSystems.reduce_block_qr_workspace(T, nr)
    return ImmediateQRSystem{T, typeof(ws)}(layout, length(rdims), push!(computestartindices(rdims), nr + 1), 0, 0, 0, 0,
        zeros(T, mmax, dmax), zeros(T, mmax, nr), zeros(mmax), Int[], fill(-1, length(rdims)), Int[], zeros(Int, nvecs), ws,
        NLSRobustStatus(), 0, 0, 0.0, zeros(T, joined ? nr + 1 : 0, joined ? nr : 0), zeros(joined ? nr + 1 : 0))
end
immediatecopy(s::ImmediateQRSystem{T}) where T =
    ImmediateQRSystem{T}(s.layout, diff(s.roffsets), size(s.E, 1), size(s.E, 2), length(s.cursors), true)

function immediate_zero!(sys::ImmediateQRSystem)
    BlockLinearSystems.zero!(sys.ws)
    sys.clamped = sys.err_code = 0
    sys.err_val = 0.0
    return begin_eliminated!(sys, 0)
end
function begin_eliminated!(sys::ImmediateQRSystem, e::Int)
    sys.e = e
    sys.d = sys.rows = 0
    @inbounds for b in sys.tlist
        sys.colof[b] = -1
    end
    empty!(sys.tlist)
    empty!(sys.cols)
    return sys
end
# The assembled rows reduced and folded into the running factor (a rank-deficient eliminated block by its
# pseudo-inverse); false if the block is not finite
function reduce_eliminated!(sys::ImmediateQRSystem)
    sys.e > 0 && sys.d == 0 && return false # no cost: undetermined
    M = sys.rows
    return BlockLinearSystems.reduce_block_qr!(sys.ws, view(sys.E, 1:M, 1:sys.d), view(sys.C, 1:M, 1:length(sys.cols)), view(sys.r, 1:M), sys.cols)
end

# One cost: its weighted residual and Jacobian rows under those of the current eliminated block; a cost without an
# eliminated variable is a table of its own, folded at once
function immediate_cost!(sys::ImmediateQRSystem{T}, vars, cost) where T
    sys.e == 0 && begin_eliminated!(sys, 0)
    r0 = sys.rows
    sys.m = costrows(cost)
    sys.rows = r0 + sys.m
    @inbounds for j in eachindex(sys.cols), i in r0 + 1:sys.rows # the retained blocks of earlier costs, not in this one
        sys.C[i, j] = zero(T)
    end
    sys.e > 0 && (sys.d = eliminateddim(sys, vars, cost))
    c, clamped, err, val = eval_single_resjac!(nothing, sys, vars, cost, 0, sys.layout, sys.status)
    sys.clamped += clamped
    if err != 0 && sys.err_code == 0
        sys.err_code = err
        sys.err_val = val
    end
    sys.e == 0 && reduce_eliminated!(sys)
    return c
end

# The dimension of the cost's eliminated variable
@inline function eliminateddim(sys::ImmediateQRSystem, vars, cost)
    sizes = map(v -> Int(dynamic(nvars(v))), costvars(cost, vars))
    vinds = varindices(cost)
    for dep in eachindex(sizes)
        @inbounds(sys.layout.blockindices[vinds[dep]]) > sys.nrb && return sizes[dep]
    end
    return 0 # COV_EXCL_LINE (called only for a cost with one)
end
@inline residual_rows(r, sys::ImmediateQRSystem, k::Int, layout::ImmediateLayout) = view(sys.r, sys.rows - sys.m + 1:sys.rows)

# The columns of retained block b in C, opened (zero in the rows of earlier costs) at its first use
@inline function retained_columns!(sys::ImmediateQRSystem{T}, b::Int, r0::Int) where T
    @inbounds begin
        c0 = sys.colof[b]
        c0 >= 0 && return c0
        c0 = length(sys.cols)
        sys.colof[b] = c0
        push!(sys.tlist, b)
        for c in sys.roffsets[b]:sys.roffsets[b + 1] - 1
            push!(sys.cols, c)
            j = length(sys.cols)
            for i in 1:r0
                sys.C[i, j] = zero(T)
            end
        end
        return c0
    end
end
function write_cost_jacobian!(sys::ImmediateQRSystem, src, k::Int, layout::ImmediateLayout, cost)
    m = sys.m
    r0 = sys.rows - m
    vinds = varindices(cost)
    loffset = 0
    for dep in 1:Int(dynamic(ndeps(cost)))
        b = Int(@inbounds(layout.blockindices[vinds isa Integer ? vinds : vinds[dep]]))
        b == 0 && continue
        if b <= sys.nrb
            nb = @inbounds(sys.roffsets[b + 1] - sys.roffsets[b])
            write_rows!(sys.C, src, r0, retained_columns!(sys, b, r0), loffset, m, nb)
        else
            nb = sys.d
            write_rows!(sys.E, src, r0, 0, loffset, m, nb)
        end
        loffset += nb
    end
    return nothing
end
@inline function write_rows!(A, src, r0::Int, c0::Int, loffset::Int, m::Int, nb::Int)
    @inbounds for c in 1:nb, i in 1:m
        A[r0 + i, c0 + c] = jacobian_entry(src, i, loffset + c)
    end
    return nothing
end

# The threads' factors joined into the first: a factor's rows are rows that touch no eliminated variable
function immediate_join!(systems::Vector{<:ImmediateQRSystem})
    sys = systems[1]
    nr = sys.roffsets[end] - 1
    for t in 2:length(systems)
        s = systems[t]
        BlockLinearSystems.reduced_factor!(s.R, s.q, s.ws)
        BlockLinearSystems.reduce_block_qr!(sys.ws, view(s.R, :, 1:0), s.R, s.q, 1:nr)
    end
    return sys
end
# The kernels' errors and clamped derivatives, as `resjac!` reports them
function immediate_check!(systems::Vector{<:ImmediateQRSystem})
    sys = systems[1]
    for t in 2:length(systems)
        s = systems[t]
        sys.clamped += s.clamped
        sys.err_code == 0 && ((sys.err_code, sys.err_val) = (s.err_code, s.err_val))
    end
    return check_jacobian_status!(sys.status, sys.clamped, sys.err_code, sys.err_val, "resjac!")
end
# [R; 0] and [Qᵀr̃; the norm of the rest] into the optimizer's Jacobian and residual
immediate_output!(r, J, sys::ImmediateQRSystem) = (BlockLinearSystems.reduced_factor!(J, r, sys.ws); nothing)

# `projectoptimvars` for the Jacobian path: calls `consumer(p, p, x0, J)`, `J` a zero prototype of nr + 1 rows
function withprojectnls(consumer, problem::Model; unfixed, numthreads, reduction::Symbol, eliminate=nothing, storage::Symbol,
        max_dense_bytes::Integer, min_work::Integer, min_work_cost::Integer, precision::Type, projectoptions=nothing)
    T = check_precision(precision)
    check_jacobian_costs(problem)
    return projectoptimvars(consumer, problem, convertunfixed(unfixed, problem), static(numthreads), storage, Int(max_dense_bytes),
        min_work, min_work_cost, T, projectoptions, static(:jacobian); elim = converteliminate(eliminate, problem))
end
