using NLLSModel, SecondOrderOptimization, StaticArrays, Static, Test
import NLLSModel as NM

# The setup compiles the branch a solve takes (improvements.md item 44): the branches it does not take (the Jacobian
# formulation, variable projection, Schur elimination, sparse storage, another precision) are reached through barriers,
# so a solve of a model type never seen before compiles none of them for that type.
struct BranchResidual <: AbstractResidual
    target::SVector{3, Float64}
    v::Int
end
NM.ndeps(::BranchResidual) = static(1)
NM.nres(::BranchResidual) = static(3)
NM.varindices(r::BranchResidual) = SVector(r.v)
NM.vartypes(::Type{BranchResidual}) = Tuple{SVector{3, Float64}}
NM.computeresidual(r::BranchResidual, x) = x - r.target
Base.eltype(::BranchResidual) = Float64
struct BranchRange <: AbstractResidual
    d::Float64
    i::Int
    j::Int
end
NM.ndeps(::BranchRange) = static(2)
NM.nres(::BranchRange) = static(1)
NM.varindices(r::BranchRange) = SVector(r.i, r.j)
NM.vartypes(::Type{BranchRange}) = Tuple{SVector{3, Float64}, SVector{3, Float64}}
NM.computeresidual(r::BranchRange, x, y) = SVector(sqrt(sum(abs2, x - y)) - r.d)
Base.eltype(::BranchRange) = Float64

# The specializations of a function's methods whose signature names `T`
function specializedon(f, T)
    n = 0
    for m in methods(f), mi in Base.specializations(m)
        mi isa Core.MethodInstance && occursin(string(nameof(T)), string(mi.specTypes)) && (n += 1)
    end
    return n
end

@testset "compilebranches.jl" begin
    pts = [SVector(cos(i), sin(i), 0.1i) for i in 1:6]
    model = Model(SVector{3, Float64}, Union{BranchResidual, BranchRange})
    for p in pts
        addvariable!(model, p + SVector(0.05, -0.03, 0.02))
    end
    for (i, p) in enumerate(pts)
        addcost!(model, BranchResidual(p, i))
    end
    for i in 1:6, j in i+1:6
        addcost!(model, BranchRange(sqrt(sum(abs2, pts[i] - pts[j])), i, j))
    end
    start = copy(model.variables)
    # The default solve: the Hessian formulation, no elimination, a dense system, Float64
    r = optimize!(model, OptimizationOptions(; maxiters = 3); numthreads = static(1))
    @test r.bestcost < r.startcost
    @test specializedon(NM.build_jacobian_layout, BranchResidual) == 0
    @test specializedon(NM.nls_functors, BranchResidual) == 0
    @test specializedon(NM.projectsetup, BranchResidual) == 0
    @test specializedon(NM.schur_optimvars, BranchResidual) == 0
    @test specializedon(NM.sparse_optimvars, BranchResidual) == 0
    # The branch it took was compiled
    @test specializedon(NM.dense_optimvars, BranchResidual) > 0
    # Each branch, once taken, is compiled and solves, from the same start (the first solve can end at the minimum, which
    # leaves the second nothing to reduce)
    copyto!(model.variables, start)
    r = optimize!(model, OptimizationOptions(; maxiters = 3); numthreads = static(1), storage = :sparse)
    @test r.bestcost < r.startcost
    @test specializedon(NM.sparse_optimvars, BranchResidual) > 0
    @test specializedon(NM.build_jacobian_layout, BranchResidual) == 0
end
