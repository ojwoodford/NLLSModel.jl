using NLLSModel, Test, Static, StaticArrays, SparseArrays, LinearAlgebra

struct DiffResidual <: NLLSModel.AbstractResidual
    i::Int
    j::Int
end
NLLSModel.ndeps(::DiffResidual) = static(2)
NLLSModel.nres(::DiffResidual) = static(1)
NLLSModel.varindices(res::DiffResidual) = SVector(res.i, res.j)
NLLSModel.vartypes(::Type{<:DiffResidual}) = Tuple{Float64, Float64}
NLLSModel.computeresidual(::DiffResidual, a, b) = a - b
Base.eltype(::DiffResidual) = Float64

# Measurements of three and four 2-vectors, for SimpleError3 and SimpleError4
const V2 = SVector{2, Float64}
NLLSModel.generatemeasurement(a::SVector{2}, b::SVector{2}, c::SVector{2}) = a + 2 * b - c
NLLSModel.generatemeasurement(a::SVector{2}, b::SVector{2}, c::SVector{2}, d::SVector{2}) = a + b + c + d

# A difference of two variables of either type
struct EitherDiff <: NLLSModel.AbstractResidual
    i::Int
    j::Int
end
NLLSModel.ndeps(::EitherDiff) = static(2)
NLLSModel.nres(::EitherDiff) = static(1)
NLLSModel.varindices(res::EitherDiff) = SVector(res.i, res.j)
NLLSModel.vartypes(::Type{<:EitherDiff}) = Tuple{Any, Any}
NLLSModel.computeresidual(::EitherDiff, a, b) = a - b
Base.eltype(::EitherDiff) = Float64

# Residuals that break one rule of addcost! each (AN8)
struct BadRes{K} <: NLLSModel.AbstractResidual end
NLLSModel.ndeps(::BadRes) = static(1)
NLLSModel.ndeps(::BadRes{:ndeps}) = 1 # not static
NLLSModel.nres(::BadRes) = static(1)
NLLSModel.nres(::BadRes{:nres}) = static(0)
NLLSModel.varindices(::BadRes) = SVector(1)
NLLSModel.varindices(::BadRes{:varindices}) = SVector(1, 2)
NLLSModel.vartypes(::Type{<:BadRes}) = Tuple{Float64}
NLLSModel.vartypes(::Type{BadRes{:vartypes}}) = Vector{Float64} # not a Tuple type
NLLSModel.computeresidual(::BadRes, a) = SVector(a)
Base.eltype(::BadRes) = Float64
struct BadAdaptive <: NLLSModel.AbstractAdaptiveResidual end
NLLSModel.ndeps(::BadAdaptive) = static(1)
NLLSModel.nres(::BadAdaptive) = static(1)
NLLSModel.varindices(::BadAdaptive) = SVector(1)
NLLSModel.vartypes(::Type{<:BadAdaptive}) = Tuple{Float64} # not an adaptive robustifier
Base.eltype(::BadAdaptive) = Float64

module UnrollCheck
using NLLSModel
vars = () # A module-level global with the same name as the local in `count_unrolled`
function count_unrolled(vars)
    n = 0
    NLLSModel.@unroll for i in 1:3
        if i <= length(vars)
            n += 1
        end
    end
    return n
end
# Conditions on the loop variable alone are folded at expansion: the taken branch is kept, the other is dropped, and
# an `if` without `else` whose condition is false becomes `nothing`
function unrolled_branches()
    out = Int[]
    NLLSModel.@unroll for i in 1:3
        if i <= 2
            push!(out, i)
        else
            push!(out, -i)
        end
        if i == 3
            push!(out, 0)
        end
    end
    return out
end
end

# A cost with no vartypes method, and one that declares its variable as Any (test/costvars.jl)
struct NoTypes <: NLLSModel.AbstractResidual end
NLLSModel.ndeps(::NoTypes) = static(1)
NLLSModel.nres(::NoTypes) = static(1)
NLLSModel.varindices(::NoTypes) = SVector(2)
NLLSModel.computeresidual(::NoTypes, a) = SVector(a)
Base.eltype(::NoTypes) = Float64
struct AnyTyped <: NLLSModel.AbstractResidual end
NLLSModel.ndeps(::AnyTyped) = static(1)
NLLSModel.nres(::AnyTyped) = static(1)
NLLSModel.varindices(::AnyTyped) = SVector(2)
NLLSModel.vartypes(::Type{AnyTyped}) = Tuple{Any}
NLLSModel.computeresidual(::AnyTyped, a) = SVector(a)
Base.eltype(::AnyTyped) = Float64
