using NLLSModel, Test, Static, StaticArrays, Random

# r = A [x; y] - b, for an x of N1 and a y of N2 dimensions, M rows
struct WideLinear{M, N1, N2, L, ML} <: NLLSModel.AbstractResidual
    A::SMatrix{M, L, Float64, ML}
    b::SVector{M, Float64}
end
WideLinear{N1, N2}(A::SMatrix{M, L, Float64, ML}, b) where {M, N1, N2, L, ML} = (@assert L == N1 + N2; WideLinear{M, N1, N2, L, ML}(A, b))
NLLSModel.ndeps(::WideLinear) = static(2)
NLLSModel.nres(::WideLinear{M}) where M = static(M)
NLLSModel.varindices(::WideLinear) = SVector(1, 2)
NLLSModel.vartypes(::Type{<:WideLinear{M, N1, N2}}) where {M, N1, N2} = Tuple{SVector{N1, Float64}, SVector{N2, Float64}}
NLLSModel.computeresidual(r::WideLinear, x, y) = r.A * vcat(x, y) - r.b
Base.eltype(::WideLinear) = Float64

# The same residual without Base.eltype, and a cost without it (AN8)
struct NoEltype{M} <: NLLSModel.AbstractResidual
    m::M
end
NLLSModel.ndeps(::NoEltype) = static(1)
NLLSModel.nres(r::NoEltype) = r.m
NLLSModel.varindices(::NoEltype) = SVector(1)
NLLSModel.computeresidual(r::NoEltype, x) = x[1:NLLSModel.dynamic(r.m)]
struct NoEltypeCost <: NLLSModel.AbstractCost end
NLLSModel.ndeps(::NoEltypeCost) = static(1)
NLLSModel.varindices(::NoEltypeCost) = SVector(1)
NLLSModel.computecost(::NoEltypeCost, x) = sum(abs2, x)

# Run-time-sized autodiff (ForwardDiff with the chunk DYNAMIC_AD_CHUNK, the input padded up to it). On one `Vector`
# variable of run-time length: a residual of the same length, a scalar residual (a number), and a cost (the Hessian path)
struct RtRes <: NLLSModel.AbstractResidual
    len::Int
end
NLLSModel.ndeps(::RtRes) = static(1)
NLLSModel.nres(r::RtRes) = r.len
NLLSModel.varindices(::RtRes) = SVector(1)
NLLSModel.vartypes(::Type{RtRes}) = Tuple{Vector{Float64}}
NLLSModel.computeresidual(::RtRes, x) = [x[j]^2 * x[mod1(j + 1, length(x))] + x[j] for j in eachindex(x)]
Base.eltype(::RtRes) = Float64
struct RtScalar <: NLLSModel.AbstractResidual end
NLLSModel.ndeps(::RtScalar) = static(1)
NLLSModel.nres(::RtScalar) = static(1)
NLLSModel.varindices(::RtScalar) = SVector(1)
NLLSModel.vartypes(::Type{RtScalar}) = Tuple{Vector{Float64}}
NLLSModel.computeresidual(::RtScalar, x) = sum(abs2, x) * x[1]
Base.eltype(::RtScalar) = Float64
struct RtCost <: NLLSModel.AbstractCost end
NLLSModel.ndeps(::RtCost) = static(1)
NLLSModel.varindices(::RtCost) = SVector(1)
NLLSModel.vartypes(::Type{RtCost}) = Tuple{Vector{Float64}}
NLLSModel.computecost(::RtCost, x) = sum(j -> x[j]^3 * x[mod1(j + 1, length(x))], eachindex(x)) + sum(abs2, x)
Base.eltype(::RtCost) = Float64

# A residual of run-time length on two Float64 variables: the run-time-sized path with nothing that allocates in the
# residual or the variables' update, so the path itself must not allocate. Returning a vector, or (length 1) a number.
struct RtLen{S} <: NLLSModel.AbstractResidual end
NLLSModel.ndeps(::RtLen) = static(2)
NLLSModel.nres(::RtLen{S}) where S = S ? 1 : 2
NLLSModel.varindices(::RtLen) = SVector(1, 2)
NLLSModel.vartypes(::Type{<:RtLen}) = Tuple{Float64, Float64}
NLLSModel.computeresidual(::RtLen{false}, a, b) = SVector(a * b, a - b^2)
NLLSModel.computeresidual(::RtLen{true}, a, b) = a * b - b^2
Base.eltype(::RtLen) = Float64

# The calls in the optimized code of `f` for argument types `types` that are dispatched at run time: a `:call` of
# anything but a builtin (a statically resolved call is an `:invoke`), and splatting (`Core._apply_iterate`)
function dynamiccalls(f, types)
    ci = first(only(code_typed(f, types; optimize = true)))
    resolve(g) = g isa GlobalRef ? getglobal(g.mod, g.name) : g
    return count(ci.code) do st
        Meta.isexpr(st, :call) || return false
        g = resolve(st.args[1])
        return g === Core._apply_iterate || !(g isa Core.Builtin || g isa Core.IntrinsicFunction)
    end
end
