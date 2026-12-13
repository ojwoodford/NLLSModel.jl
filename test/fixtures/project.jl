using NLLSModel, Test, Static, StaticArrays, Random, LinearAlgebra
using SecondOrderOptimization, OptimizationVariableInterface

const ProjectExt = Base.get_extension(NLLSModel, :SecondOrderOptimizationExt)

# An eliminable amplitude pair, and a sum of two decaying exponentials: linear in the amplitudes, nonlinear in the rates
struct Amp{T}
    a::SVector{2, T}
end
OptimizationVariableInterface.nvars(::Amp) = static(2)
OptimizationVariableInterface.update(p::Amp, step, offset=1) = Amp(p.a + SVector(step[offset], step[offset + 1]))
OptimizationVariableInterface.iseliminable(::Type{<:Amp}) = static(true)

struct ExpRows{N} <: NLLSModel.AbstractResidual
    t::SVector{N, Float64}
    y::SVector{N, Float64}
    varind::SVector{2, Int}
end
NLLSModel.nres(::ExpRows{N}) where N = static(N)
NLLSModel.ndeps(::ExpRows) = static(2)
NLLSModel.varindices(r::ExpRows) = r.varind
Base.eltype(::ExpRows) = Float64
NLLSModel.vartypes(::Type{<:ExpRows}) = Tuple{SVector{2, Float64}, Amp{Float64}}
NLLSModel.computeresidual(r::ExpRows, θ, a) = a.a[1] .* exp.(-θ[1] .* r.t) .+ a.a[2] .* exp.(-θ[2] .* r.t) .- r.y

# Two amplitudes tied together: a cost between two eliminable variables
struct AmpTie <: NLLSModel.AbstractResidual
    varind::SVector{2, Int}
end
NLLSModel.nres(::AmpTie) = static(2)
NLLSModel.ndeps(::AmpTie) = static(2)
NLLSModel.varindices(r::AmpTie) = r.varind
Base.eltype(::AmpTie) = Float64
NLLSModel.vartypes(::Type{AmpTie}) = Tuple{Amp{Float64}, Amp{Float64}}
NLLSModel.computeresidual(::AmpTie, a, b) = a.a - b.a

# K groups of four samples of a[1] exp(-θ₁ t) + a[2] exp(-θ₂ t), θ = (0.5, 2), the rates (variable 1) started at (0.8, 1.4);
# the amplitudes (variables 2 to K + 1) started at zero or at random values far from their optimum
function expproblem(K; seed=1, ampstart=:zero, N=4)
    rng = MersenneTwister(seed)
    srng = MersenneTwister(seed + 1000)   # the starts, apart from the data
    θ = SVector(0.5, 2.0)
    model = Model(Union{SVector{2, Float64}, Amp{Float64}}, ExpRows{N})
    addvariable!(model, SVector(0.8, 1.4))
    for k in 1:K
        a = SVector(1.0 + rand(rng), 1.0 + rand(rng))
        t = SVector{N}(sort(3 .* rand(rng, N)))
        y = a[1] .* exp.(-θ[1] .* t) .+ a[2] .* exp.(-θ[2] .* t) .+ 0.01 .* SVector{N}(randn(rng, N))
        start = ampstart === :zero ? SVector(0.0, 0.0) : SVector(5 * randn(srng), 5 * randn(srng))
        addvariable!(model, Amp(start))
        addcost!(model, ExpRows{N}(t, y, SVector(1, k + 1)))
    end
    return model
end
# One row per amplitude pair: under-determined
underdetermined() = expproblem(3; N=1)
function coupledeliminated()
    model = Model(Union{SVector{2, Float64}, Amp{Float64}}, Union{ExpRows{4}, AmpTie})
    addvariable!(model, SVector(0.8, 1.4))
    addvariable!(model, Amp(SVector(1.0, 1.0)))
    addvariable!(model, Amp(SVector(1.0, 2.0)))
    t = SVector(0.0, 1.0, 2.0, 3.0)
    addcost!(model, ExpRows{4}(t, exp.(-t), SVector(1, 2)))
    addcost!(model, ExpRows{4}(t, exp.(-t), SVector(1, 3)))
    addcost!(model, AmpTie(SVector(2, 3)))
    return model
end

# A callback that records the cost at each accepted step
struct CostTrace
    costs::Vector{Float64}
end
CostTrace() = CostTrace(Float64[])
(t::CostTrace)(cost, x, data, iteratedata) = (push!(t.costs, cost); (cost, 0))

# The bytes an evaluation of the projected cost allocates, and those of its re-solve alone (after a warm-up)
projectallocs_f(f, x) = (f(x); @allocated f(x))
projectallocs_resolve(f, x) = (ProjectExt.resolve!(f, x); @allocated ProjectExt.resolve!(f, x))

# The setup of the Jacobian path's projection (or of another reduction), as `optimize!` builds it
projectjacobian(model; unfixed=nothing, numthreads=static(1), reduction=:project, precision=Float64, min_work=0) =
    ProjectExt.newsetup(model, :jacobian, (; unfixed, numthreads, reduction, storage=:auto, max_dense_bytes=2^28, min_work,
        min_work_cost=0, precision))
projectlinearize!(f) = NLLSModel.immediate_linearize!(f.systems, f.plan, f.model.variables, f.model.costs, f.eranges)
projectallocs_linearize(f) = (projectlinearize!(f); @allocated projectlinearize!(f))

# A retained variable seeing an eliminated one through a robust kernel
struct RobustSighting{K} <: NLLSModel.AbstractResidual
    z::SVector{3, Float64}
    kernel::K
    varind::SVector{2, Int}
end
NLLSModel.nres(::RobustSighting) = static(3)
NLLSModel.ndeps(::RobustSighting) = static(2)
NLLSModel.varindices(r::RobustSighting) = r.varind
NLLSModel.robustkernel(r::RobustSighting) = r.kernel
Base.eltype(::RobustSighting) = Float64
NLLSModel.vartypes(::Type{<:RobustSighting}) = Tuple{SVector{2, Float64}, Amp{Float64}}
NLLSModel.computeresidual(r::RobustSighting, p, a) = SVector(p[1] + a.a[1], p[2] * a.a[2], a.a[1] + sin(p[1])) - r.z
struct RobustPrior <: NLLSModel.AbstractResidual
    varind::Int
end
NLLSModel.nres(::RobustPrior) = static(2)
NLLSModel.ndeps(::RobustPrior) = static(1)
NLLSModel.varindices(r::RobustPrior) = r.varind
Base.eltype(::RobustPrior) = Float64
NLLSModel.vartypes(::Type{RobustPrior}) = Tuple{SVector{2, Float64}}
NLLSModel.computeresidual(::RobustPrior, p) = p - SVector(1.0, 2.0)
function robustproject(; nr=4, ne=12)
    rng = MersenneTwister(3)
    kernels = (HuberKernel(0.2), Huber2oKernel(0.2), NLLSModel.Scaled(NLLSModel.NoRobust(), 2.0))
    model = Model(Union{SVector{2, Float64}, Amp{Float64}}, Union{RobustPrior, map(k -> RobustSighting{typeof(k)}, kernels)...})
    foreach(_ -> addvariable!(model, SVector(1.0, 2.0) + 0.1 * randn(rng, SVector{2, Float64})), 1:nr)
    foreach(_ -> addvariable!(model, Amp(SVector(1.0, 1.0) + 0.1 * randn(rng, SVector{2, Float64}))), 1:ne)
    foreach(i -> addcost!(model, RobustPrior(i)), 1:nr)
    for e in 1:ne, i in 1:3
        addcost!(model, RobustSighting(SVector(2.0, 2.0, 1.8) + 0.3 * randn(rng, SVector{3, Float64}), kernels[mod1(e + i, 3)], SVector(mod1(e + i, nr), nr + e)))
    end
    return model
end
