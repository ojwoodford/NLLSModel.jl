using NLLSModel, SecondOrderOptimization, StaticArrays, Static, LinearAlgebra, Random
import NLLSModel: ndeps, nres, varindices, vartypes, computeresidual, computeresjac, computecost, computecostgradhess, robustkernel,
    hasconstantjacobian, hasconstanthessian

# Costs with a constant Hessian, each in two types with the same mathematics: `D` is whether the type declares it. The
# residuals are near J*x - y, with J handed over as the Jacobian (a fixed approximation, as an inverse-compositional
# alignment's), so that a solve takes several iterations; they are zero at `CH_TRUTH`.
const CH_V = SVector{3, Float64}
const CH_TRUTH = CH_V(0.7, -0.4, 1.1)
ch_bend(z) = z .+ 0.15 .* sin.(z)

# Static, with a kernel
struct CHStatic{D, K} <: AbstractResidual
    J::SMatrix{2, 3, Float64, 6}
    y::SVector{2, Float64}
    var::Int
    kernel::K
end
CHStatic{D}(J, var = 1, kernel::K = NoRobust()) where {D, K} = CHStatic{D, K}(J, ch_bend(J * CH_TRUTH), var, kernel)
ndeps(::CHStatic) = static(1)
nres(::CHStatic) = static(2)
varindices(r::CHStatic) = SVector(r.var)
vartypes(::Type{<:CHStatic}) = Tuple{CH_V}
robustkernel(r::CHStatic) = r.kernel
computeresidual(r::CHStatic, x) = ch_bend(r.J * x) - r.y
computeresjac(varflags, r::CHStatic, x) = computeresidual(r, x), r.J
hasconstantjacobian(::Type{<:CHStatic{D}}) where D = D
# Of a run-time length
struct CHDynamic{D} <: AbstractResidual
    J::Matrix{Float64}
    y::Vector{Float64}
end
CHDynamic{D}(J) where D = CHDynamic{D}(J, ch_bend(J * CH_TRUTH))
ndeps(::CHDynamic) = static(1)
nres(r::CHDynamic) = length(r.y)
varindices(::CHDynamic) = SVector(1)
vartypes(::Type{<:CHDynamic}) = Tuple{CH_V}
computeresidual(r::CHDynamic, x) = ch_bend(r.J * x) - r.y
computeresjac(varflags, r::CHDynamic, x) = computeresidual(r, x), r.J
hasconstantjacobian(::Type{<:CHDynamic{D}}) where D = D
# Of two variables, linear in both
struct CHPair{D} <: AbstractResidual
    J1::SMatrix{2, 3, Float64, 6}
    J2::SMatrix{2, 3, Float64, 6}
    y::SVector{2, Float64}
    vars::SVector{2, Int}
end
ndeps(::CHPair) = static(2)
nres(::CHPair) = static(2)
varindices(r::CHPair) = r.vars
vartypes(::Type{<:CHPair}) = Tuple{CH_V, CH_V}
computeresidual(r::CHPair, x1, x2) = ch_bend(r.J1 * x1 + r.J2 * x2) - r.y
computeresjac(::StaticInt{F}, r::CHPair, x1, x2) where F =
    computeresidual(r, x1, x2), F == 1 ? r.J1 : F == 2 ? r.J2 : hcat(r.J1, r.J2)
hasconstantjacobian(::Type{CHPair{D}}) where D = D
# An adaptive residual whose Jacobian is declared constant: its Hessian is not
struct CHAdaptive <: AbstractAdaptiveResidual end
hasconstantjacobian(::Type{CHAdaptive}) = true
# A general cost, quadratic
struct CHQuadratic{D} <: AbstractCost
    A::SMatrix{3, 3, Float64, 9}
end
ndeps(::CHQuadratic) = static(1)
varindices(::CHQuadratic) = SVector(1)
vartypes(::Type{<:CHQuadratic}) = Tuple{CH_V}
computecost(c::CHQuadratic, x) = (d = x - CH_TRUTH; 0.5 * dot(d, c.A * d))
computecostgradhess(varflags, c::CHQuadratic, x) = (d = x - CH_TRUTH; (0.5 * dot(d, c.A * d), c.A * d, c.A))
hasconstanthessian(::CHQuadratic{true}) = static(true)

# The models, by name: a function of whether the types declare the property (and of the costs' scale)
ch_jac(rng, m) = 0.6 * randn(rng, m, 3)
function ch_costs(D, n, kernel...; seed = 1)
    rng = MersenneTwister(seed)
    return [CHStatic{D}(SMatrix{2, 3}(ch_jac(rng, 2)), 1, kernel...) for _ in 1:n]
end
function ch_model(costvectors...; vars = [CH_V(3.0, -2.0, 4.0)])
    model = Model(CH_V, Union{map(eltype, costvectors)...})
    foreach(v -> addvariable!(model, v), vars)
    for costs in costvectors, c in costs
        addcost!(model, c)
    end
    return model
end
ch_spd = SMatrix{3, 3}([2.0 0.3 0.1; 0.3 1.5 -0.2; 0.1 -0.2 1.0])
const CH_MODELS = (
    ("one cost", D -> ch_model([CHDynamic{D}(ch_jac(MersenneTwister(4), 20))])),
    ("several costs", D -> ch_model(ch_costs(D, 40))),
    ("two cost types", D -> ch_model(ch_costs(D, 40), [CHDynamic{D}(ch_jac(MersenneTwister(5), 9))])),
    ("a general cost", D -> ch_model(ch_costs(D, 10), [CHQuadratic{D}(ch_spd)])),
    ("a scaled kernel", D -> ch_model(ch_costs(D, 40, Scaled(NoRobust(), 2.5)))),
)
ch_undeclared(D) = CHStatic{D, HuberKernel{Float64, False}}
# The type of the objective a model's solve is built from, and whether its Hessian is declared constant
const CHExt = Base.get_extension(NLLSModel, :SecondOrderOptimizationExt)
ch_keywords(; unfixed = 1, numthreads = static(1), precision = Float64) =
    CHExt.keykeywords(:hessian, (; unfixed, numthreads, reduction = :auto, eliminate = nothing, storage = :auto,
        max_dense_bytes = NLLSModel.MAX_DENSE_BYTES, min_work = NLLSModel.MIN_WORK_PER_THREAD_HESSIAN, min_work_cost = NLLSModel.MIN_WORK_PER_THREAD_COST, precision))
function ch_objective(model; kw...)
    f, fdf!, x0, H = optimvars(model; unfixed = 1, numthreads = static(1), kw...)
    return CHExt.HessianSetupThen(identity)(f, fdf!, x0, H).obj
end

# Of one variable whose length is known at run time, `n` long, with a Jacobian of a run-time number of rows
struct CHLong{D} <: AbstractResidual
    J::Matrix{Float64}
    y::Vector{Float64}
    var::Int
end
CHLong{D}(J, y) where D = CHLong{D}(J, y, 1)
ndeps(::CHLong) = static(1)
nres(r::CHLong) = length(r.y)
varindices(r::CHLong) = SVector(r.var)
vartypes(::Type{<:CHLong}) = Tuple{Vector{Float64}}
computeresidual(r::CHLong, x) = ch_bend(r.J * x) - r.y
computeresjac(varflags, r::CHLong, x) = computeresidual(r, x), r.J
hasconstantjacobian(::Type{CHLong{D}}) where D = D
Base.eltype(::CHLong) = Float64
ch_longtruth(n) = [sin(2.0i) for i in 1:n]
function ch_long(D; n = 20, ncosts = 12, seed = 1)
    rng = MersenneTwister(seed)
    model = Model(Vector{Float64}, CHLong{D})
    addvariable!(model, ch_longtruth(n) .+ 2 .* randn(MersenneTwister(2), n))
    for k in 1:ncosts
        J = 0.3 * randn(rng, 4 + k % 3, n)
        addcost!(model, CHLong{D}(J, ch_bend(J * ch_longtruth(n))))
    end
    return model
end
# Of `nv` variables: a chain of `CHPair`s, each variable tied to the next and to the third after it, and a prior on each
ch_chaintruth(i) = CH_V(sin(i), cos(2i), sin(3i + 1))
function ch_chain(D; nv = 20, copies = 2, seed = 1)
    rng = MersenneTwister(seed)
    jac() = SMatrix{2, 3}(ch_jac(rng, 2))
    model = Model(CH_V, Union{CHPair{D}, CHStatic{D, NoRobust}})
    rngx = MersenneTwister(2)
    foreach(i -> addvariable!(model, ch_chaintruth(i) + randn(rngx, CH_V)), 1:nv)
    for _ in 1:copies, i in 1:nv, k in (1, 3)
        i + k <= nv || continue
        J1, J2 = jac(), jac()
        addcost!(model, CHPair{D}(J1, J2, ch_bend(J1 * ch_chaintruth(i) + J2 * ch_chaintruth(i + k)), SVector(i, i + k)))
    end
    for i in 1:nv, _ in 1:2
        J = jac()
        addcost!(model, CHStatic{D, NoRobust}(J, ch_bend(J * ch_chaintruth(i)), i, NoRobust()))
    end
    return model
end
# The systems that are not static, by name: the model, and the keywords that choose the system
const CH_SYSTEMS = (
    ("one long variable", ch_long, (;)),
    ("several variables, dense", ch_chain, (; storage = :dense, reduction = :none)),
    ("several variables, sparse", ch_chain, (; storage = :sparse, reduction = :none)),
    ("several variables, some fixed, dense", ch_chain, (; storage = :dense, reduction = :none, unfixed = [i % 5 != 2 for i in 1:20])),
    ("several variables, some fixed, sparse", ch_chain, (; storage = :sparse, reduction = :none, unfixed = [i % 5 != 2 for i in 1:20])),
)
ch_flat(vars) = reduce(vcat, vars)
# The same optimum, of two solves that round differently. At an optimum whose cost is not zero the last steps change the
# cost by its rounding alone, so where a solve stops varies with the processor and the threads: by up to 2 iterations over
# 150 starts that differ in the last digits, with the variables within 1e-9.
ch_sameoptimum(a, b, r, s) = isapprox(ch_flat(a.variables), ch_flat(b.variables); rtol = 1e-6) &&
    isapprox(r.bestcost, s.bestcost; rtol = 1e-9, atol = 1e-12) && abs(r.niterations - s.niterations) <= 3

# The numbers of a solve that must not depend on the declaration
ch_counts(r) = (r.niterations, r.costcomputations, r.gradientcomputations, r.linearsolves, r.termination)
