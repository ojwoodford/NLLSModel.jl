# Precompile workload (improvements.md items 3 and 37): what a user calls before any optimizer, on small fixed models, one
# thread. The residuals and the eliminable variable are this file's own, so what is compiled for a user's types is only
# the part not specialized on them. The SecondOrderOptimization extension runs `optimize!` on the same models
# (`precompile_cases`), so that it reuses what is cached here and compiles only its own code.

# ---- Static residuals and an eliminable variable (moved from the extension's workload)
struct PrecompilePrior <: AbstractResidual
    target::SVector{3, Float64}
    v::Int
end
ndeps(::PrecompilePrior) = static(1)
nres(::PrecompilePrior) = static(3)
varindices(r::PrecompilePrior) = SVector(r.v)
getvars(r::PrecompilePrior, vars::Vector) = (vars[r.v]::SVector{3, Float64},)
computeresidual(r::PrecompilePrior, x) = x - r.target
Base.eltype(::PrecompilePrior) = Float64

struct PrecompileLink <: AbstractResidual
    d::Float64
    a::Int
    b::Int
end
ndeps(::PrecompileLink) = static(2)
nres(::PrecompileLink) = static(1)
varindices(r::PrecompileLink) = SVector(r.a, r.b)
getvars(r::PrecompileLink, vars::Vector) = (vars[r.a]::SVector{3, Float64}, vars[r.b]::SVector{3, Float64})
computeresidual(r::PrecompileLink, x, y) = SVector(sqrt(sum(abs2, x - y)) - r.d)
Base.eltype(::PrecompileLink) = Float64

struct PrecompilePoint{T}
    p::SVector{3, T}
end
nvars(::PrecompilePoint) = static(3)
update(v::PrecompilePoint, step, offset = 1) = PrecompilePoint(v.p + SVector(step[offset], step[offset + 1], step[offset + 2]))
OptimizationVariableInterface.iseliminable(::Type{<:PrecompilePoint}) = static(true)

struct PrecompileObs <: AbstractResidual
    z::SVector{2, Float64}
    c::Int
    p::Int
end
ndeps(::PrecompileObs) = static(2)
nres(::PrecompileObs) = static(2)
varindices(r::PrecompileObs) = SVector(r.c, r.p)
getvars(r::PrecompileObs, vars::Vector) = (vars[r.c]::SVector{6, Float64}, vars[r.p]::PrecompilePoint{Float64})
function computeresidual(r::PrecompileObs, c, p)
    q = p.p + SVector(c[4], c[5], c[6]) + SVector(c[2] * p.p[3] - c[3] * p.p[2], c[3] * p.p[1] - c[1] * p.p[3], c[1] * p.p[2] - c[2] * p.p[1])
    return SVector(q[1] / q[3], q[2] / q[3]) - r.z
end
Base.eltype(::PrecompileObs) = Float64

# ---- Run-time-sized residuals, on Vector{Float64} variables: each owns its buffers
# One row: a number, and the adjoint of a Vector
struct PrecompileRow <: AbstractResidual
    p::Vector{Float64}
    d::Float64
    v::Int
    u::Vector{Float64}
end
PrecompileRow(p, d, v) = PrecompileRow(p, d, v, zeros(length(p)))
ndeps(::PrecompileRow) = static(1)
nres(::PrecompileRow) = 1
varindices(r::PrecompileRow) = r.v
getvars(r::PrecompileRow, vars::Vector) = (vars[r.v]::Vector{Float64},)
computeresidual(r::PrecompileRow, x) = 0.5 * sum(abs2, x .- r.p) - r.d
function computeresjac(::StaticInt{1}, r::PrecompileRow, x)
    r.u .= x .- r.p
    return 0.5 * sum(abs2, r.u) - r.d, r.u'
end
Base.eltype(::PrecompileRow) = Float64

# m rows: a Vector, and a Matrix; a kernel of its own
struct PrecompileRows{K} <: AbstractResidual
    P::Matrix{Float64} # m × n
    d::Vector{Float64}
    v::Int
    kernel::K
    r::Vector{Float64}
    J::Matrix{Float64}
end
PrecompileRows(P, d, v, kernel) = PrecompileRows(P, d, v, kernel, zeros(size(P, 1)), zeros(size(P)))
ndeps(::PrecompileRows) = static(1)
nres(r::PrecompileRows) = size(r.P, 1)
varindices(r::PrecompileRows) = r.v
getvars(r::PrecompileRows, vars::Vector) = (vars[r.v]::Vector{Float64},)
robustkernel(r::PrecompileRows) = r.kernel
computeresidual(r::PrecompileRows, x) = [0.5 * sum(j -> abs2(x[j] - r.P[k, j]), eachindex(x)) - r.d[k] for k in eachindex(r.d)]
function computeresjac(::StaticInt{1}, r::PrecompileRows, x)
    for k in eachindex(r.d)
        s = 0.0
        for j in eachindex(x)
            u = x[j] - r.P[k, j]
            r.J[k, j] = u
            s += u * u
        end
        r.r[k] = 0.5 * s - r.d[k]
    end
    return r.r, r.J
end
Base.eltype(::PrecompileRows) = Float64

# As PrecompileRows{NoRobust}, differentiated at run time: one row returns a number, several a Vector
struct PrecompileRowsAD <: AbstractResidual
    P::Matrix{Float64}
    d::Vector{Float64}
    v::Int
end
ndeps(::PrecompileRowsAD) = static(1)
nres(r::PrecompileRowsAD) = size(r.P, 1)
varindices(r::PrecompileRowsAD) = r.v
getvars(r::PrecompileRowsAD, vars::Vector) = (vars[r.v]::Vector{Float64},)
precompile_row(r, x, k) = 0.5 * sum(j -> abs2(x[j] - r.P[k, j]), eachindex(x)) - r.d[k]
computeresidual(r::PrecompileRowsAD, x) = size(r.P, 1) == 1 ? precompile_row(r, x, 1) : [precompile_row(r, x, k) for k in eachindex(r.d)]
Base.eltype(::PrecompileRowsAD) = Float64

# Two variables, two rows: a Vector, and a Matrix
struct PrecompilePair <: AbstractResidual
    p::Vector{Float64}
    q::Vector{Float64}
    y::SVector{2, Float64}
    a::Int
    b::Int
    r::Vector{Float64}
    J::Matrix{Float64}
end
PrecompilePair(p, q, y, a, b) = PrecompilePair(p, q, y, a, b, zeros(2), zeros(2, length(p) + length(q)))
ndeps(::PrecompilePair) = static(2)
nres(::PrecompilePair) = 2
varindices(r::PrecompilePair) = SVector(r.a, r.b)
getvars(r::PrecompilePair, vars::Vector) = (vars[r.a]::Vector{Float64}, vars[r.b]::Vector{Float64})
computeresidual(r::PrecompilePair, a, b) = [sum(a .* r.p) + 0.1 * a[1] * b[1] - r.y[1], sum(b .* r.q) - r.y[2]]
function computeresjac(varflags, r::PrecompilePair, a, b)
    # The workload unfixes both variables
    na = length(a)
    r.r[1] = sum(a .* r.p) + 0.1 * a[1] * b[1] - r.y[1]
    r.r[2] = sum(b .* r.q) - r.y[2]
    fill!(r.J, 0.0)
    for j in 1:na
        r.J[1, j] = r.p[j]
    end
    r.J[1, 1] += 0.1 * b[1]
    r.J[1, na + 1] = 0.1 * a[1]
    for j in eachindex(b)
        r.J[2, na + j] = r.q[j]
    end
    return r.r, r.J
end
Base.eltype(::PrecompilePair) = Float64

# An adaptive residual: the kernel, then a Vector of 3; an SVector residual and a Matrix Jacobian
struct PrecompileAdaptive{K} <: AbstractAdaptiveResidual
    data::SVector{2, Float64}
    jac::Matrix{Float64}
end
PrecompileAdaptive{K}(data) where K = PrecompileAdaptive{K}(data, zeros(2, 3))
ndeps(::PrecompileAdaptive) = static(2)
nres(::PrecompileAdaptive) = static(2)
varindices(::PrecompileAdaptive) = SVector(1, 2)
getvars(::PrecompileAdaptive{K}, vars::Vector) where K = (vars[1]::K, vars[2]::Vector{Float64})
computeresidual(r::PrecompileAdaptive, x) = SVector(x[1] * x[2], x[3]) - r.data
function computeresjac(varflags, r::PrecompileAdaptive, x)
    r.jac[1, 1] = x[2]; r.jac[1, 2] = x[1]; r.jac[1, 3] = 0.0
    r.jac[2, 1] = 0.0;  r.jac[2, 2] = 0.0;  r.jac[2, 3] = 1.0
    return computeresidual(r, x), r.jac
end
Base.eltype(::PrecompileAdaptive) = Float64

const PrecompileHuber = typeof(Huber2oKernel(1.0))

# ---- The models: fixed data from closed-form expressions
precompile_truth(i) = SVector(cos(0.8i), sin(1.1i), 0.3i)
function precompile_chain(n)
    m = Model(SVector{3, Float64}, Union{PrecompilePrior, PrecompileLink})
    for i in 1:n
        addvariable!(m, precompile_truth(i) + SVector(0.05, -0.03, 0.04))
    end
    addcost!(m, PrecompilePrior(precompile_truth(1), 1))
    for i in 1:n-1
        addcost!(m, PrecompileLink(sqrt(sum(abs2, precompile_truth(i) - precompile_truth(i + 1))), i, i + 1))
        addcost!(m, PrecompilePrior(precompile_truth(i + 1), i + 1))
    end
    return m
end
function precompile_ba()
    m = Model(Union{SVector{6, Float64}, PrecompilePoint{Float64}}, PrecompileObs)
    for i in 1:2
        addvariable!(m, SVector(0.0, 0.0, 0.0, 0.3 * i, 0.0, 0.0))
    end
    for j in 1:6
        addvariable!(m, PrecompilePoint{Float64}(SVector(sin(j), cos(j), 5.0 + 0.1j)))
    end
    for i in 1:2, j in 1:6
        p = SVector(sin(j), cos(j), 5.0 + 0.1j) + SVector(0.3 * i, 0.0, 0.0)
        addcost!(m, PrecompileObs(SVector(p[1] / p[3], p[2] / p[3]) .+ 0.001, i, 2 + j))
    end
    return m
end
precompile_mat(m, n, s) = [sin(s + 0.7k + 1.3j) for k in 1:m, j in 1:n]
precompile_vec(n, s) = [cos(s + 0.9j) for j in 1:n]
# One Vector{Float64} of 5: one row; m = 1 and 3 rows without and with a second-order Huber kernel, one cost of each
# beyond the kernel's width; one and two rows by autodiff
function precompile_runtime_single()
    m = Model(Vector{Float64}, Union{PrecompileRow, PrecompileRows{NoRobust}, PrecompileRows{PrecompileHuber}, PrecompileRowsAD})
    addvariable!(m, precompile_vec(5, 0.0))
    for s in 1:2
        addcost!(m, PrecompileRow(precompile_vec(5, s), 0.1s, 1))
        for rows in (1, 3)
            addcost!(m, PrecompileRows(precompile_mat(rows, 5, s), fill(0.1s, rows), 1, NoRobust()))
            addcost!(m, PrecompileRows(precompile_mat(rows, 5, s + 2), fill(s == 1 ? -4.0 : 0.1, rows), 1, Huber2oKernel(1.0)))
        end
        for rows in (1, 2)
            addcost!(m, PrecompileRowsAD(precompile_mat(rows, 5, s + 4), fill(0.2s, rows), 1))
        end
    end
    return m
end
# Two Vector{Float64}, of 3 and 4: pairs on both, and rows on each
function precompile_runtime_pair()
    m = Model(Vector{Float64}, Union{PrecompilePair, PrecompileRows{NoRobust}})
    addvariable!(m, precompile_vec(3, 0.0))
    addvariable!(m, precompile_vec(4, 1.0))
    for s in 1:4
        addcost!(m, PrecompilePair(precompile_vec(3, s), precompile_vec(4, s + 1), SVector(0.1s, -0.1s), 1, 2))
    end
    addcost!(m, PrecompileRows(precompile_mat(2, 3, 5.0), [0.1, 0.2], 1, NoRobust()))
    addcost!(m, PrecompileRows(precompile_mat(2, 4, 6.0), [0.1, 0.2], 2, NoRobust()))
    return m
end
# The kernel, and a Vector{Float64} of 3
function precompile_runtime_adaptive(kernel::K) where K
    m = Model(Union{K, Vector{Float64}}, PrecompileAdaptive{K})
    addvariable!(m, kernel)
    addvariable!(m, [0.4, 0.6, 0.2])
    for i in 1:6
        addcost!(m, PrecompileAdaptive{K}(SVector(0.3 * sin(i), 0.2 * cos(i))))
    end
    return m
end
precompile_gpu() = GaussianPlusUniform(1.0, 0.9, static(2); volume = 100.0)
precompile_cg() = ContaminatedGaussian(1.0, 10.0, 0.8, static(2))

# The models, with the keywords and whether the Jacobian path takes them: (builder, keywords, jacobian). The extension's
# workload runs optimize! on the same entries.
precompile_cases() = (
    (() -> precompile_chain(1), (;), true),
    (() -> precompile_chain(4), (; storage = :dense), true),
    (() -> precompile_chain(4), (; storage = :sparse), true),
    (precompile_ba, (; reduction = :auto, storage = :dense), true),
    (precompile_ba, (; reduction = :auto, storage = :sparse), true),
    (precompile_runtime_single, (;), true),
    (precompile_runtime_pair, (; storage = :dense), true),
    (precompile_runtime_pair, (; storage = :sparse), true),
    (() -> precompile_runtime_adaptive(precompile_gpu()), (;), false),
    (() -> precompile_runtime_adaptive(precompile_gpu()), (; unfixed = 2), false),
    (() -> precompile_runtime_adaptive(precompile_cg()), (;), false),
    (() -> precompile_runtime_adaptive(precompile_cg()), (; unfixed = 2), false),
)

# ---- The workload: each function a user calls before an optimizer, once per case, one thread, a fresh model per call.
# fdf! and resjac! are called with plain buffers, and with the static buffers SecondOrderOptimization hands them for a
# single variable of static size (an MVector, and an MMatrix for the Jacobian).
function precompile_case(builder, keywords, jacobian::Bool)
    cost(builder())
    model = builder()
    f, fdf!, x0, H = optimvars(model; numthreads = static(1), keywords...)
    n = Int(dynamic(nvars(x0)))
    g = zeros(n)
    Hb = H === nothing ? zeros(n, n) : H
    f(x0)
    fdf!(g, Hb, x0)
    x0 isa StaticVector && fdf!(MVector{length(x0)}(g), Hb, x0)
    syncvars!(model, fdf!, x0)
    jacobian || return nothing
    model = builder()
    f, res!, resjac!, x0, J = optimvars_nls(model; numthreads = static(1), keywords...)
    r = zeros(res!.layout.M) # the whole residual (an eliminated Jacobian keeps its own, J.r)
    res!(r, x0)
    resjac!(r, J, x0)
    resjac!(r, J, x0; prezeroed = true)
    x0 isa StaticVector && resjac!(MVector{size(J, 1)}(r), MMatrix{size(J, 1), size(J, 2)}(J), x0; prezeroed = true)
    syncvars!(model, resjac!, x0)
    return nothing
end
# flat_optimvars_nls and each function it returns, once
function precompile_flat(model)
    nls = flat_optimvars_nls(model; numthreads = static(1))
    x, J = nls.x0, nls.J_proto
    r = zeros(size(J, 1))
    nls.f(x)
    nls.res!(r, x)
    nls.resjac!(r, J, x)
    nls.jac!(J, x)
    return nothing
end
function precompile_workload()
    for (builder, keywords, jacobian) in precompile_cases()
        builder() # on its own as well, as the extension's workload calls it (a dynamic call: compiled standalone)
        precompile_case(builder, keywords, jacobian)
    end
    for builder in (() -> precompile_chain(4), precompile_ba)
        show(IOBuffer(), MIME("text/plain"), recommendoptimizer(builder(); numthreads = static(1)))
    end
    precompile_flat(precompile_chain(4))
    precompile_flat(precompile_runtime_single())
    return nothing
end

@setup_workload begin
    @compile_workload precompile_workload()
end
