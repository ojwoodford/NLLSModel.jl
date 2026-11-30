using NLLSModel, StaticArrays, Static, LinearAlgebra, Test
import OptimizationVariableInterface as OVI
include("fixtures/loader.jl")
fixture("allocations", "staticfold")

# The static single-variable system accumulated in values (src/staticfold.jl): against the in-place accumulation into a
# dynamic system of the same costs (the cost summed in the same order), the kinds of per-cost Hessian,
# inference, allocation.
@testset "staticfold.jl" begin
    @testset "$name" for (name, build, T, noalloc) in STATICFOLD_CASES
        model, unfixed = build()
        vars = model.variables
        f, fdf!, x0, H = optimvars(model; unfixed, numthreads=static(1), precision=T)
        ls = fdf!.linsystem
        @test ls isa NLLSModel.UniVariateLSstatic
        N = size(H, 1)
        g = zeros(MVector{N, Float64})
        c = fdf!(g, H, x0)
        # The in-place path into a dynamic system of the same costs: the cost summed in the same order (bit for bit on
        # Julia 1.13 here; within a few ulp on 1.10, where inlining fuses a residual's muladds differently), g and H to
        # rounding
        cr, gr, Hr = inplace_reference(model, unfixed, N, T)
        @test isapprox(c, cr; rtol=4 * eps())
        @test isapprox(g, gr; rtol=1e-12)
        @test isapprox(H, Hr; rtol=1e-12)
        @test eltype(H) === T && eltype(g) === Float64
        @test H == H' # Both triangles written
        # Inferred, and no allocation
        @test (@inferred NLLSModel.staticfold!(g, H, ls, vars, model.costs)) == c
        noalloc && @test allocs_warm(fdf!, g, H, x0) == 0
        # A Hessian not of the system's type: written from the values, the system's own storage untouched
        internal = NLLSModel.getA(ls)
        fill!(internal, 7)
        gf, Hf = zeros(N), zeros(T, N, N)
        @test fdf!(gf, Hf, x0) == c
        @test gf == g && Hf == H
        @test all(==(7), internal)
        # The value form (improvements.md item 19, stage 3): the same fold, its values returned and nothing written
        vf = NLLSModel.SingleVarValueFold(fdf!)
        cv, gv, Hv = vf(x0)
        # g and H to a few ulp, not bit for bit: since item 34 the value form holds the point out of the model, so it is
        # compiled to a different shape from the storing path, and a residual's muladds may be fused differently (on
        # Julia 1.10 one Hessian here differs in its last bits)
        @test cv === c && gv isa SVector{N, Float64} && isapprox(gv, g; rtol=1e-13)
        @test Hv isa SHermitianCompact{N, T} && isapprox(Hv, H; rtol=1e-13)
        @test (@inferred vf(x0)) === (cv, gv, Hv)
        noalloc && @test allocs_warm(vf, x0) == 0
        # The variable held out of the model (improvements.md item 34): at another point the value form and its cost
        # return what the storing path returns there, and write nothing to the model
        heldcheck(model, unfixed, T, noalloc)
    end

    @testset "held out: $K dependencies, variable $u unfixed, $T" for K in 2:6, u in 1:K, T in (Float64, Float32)
        # Variable u is at every position of the costs' tuples in turn; above five dependencies too
        heldcheck(depsmodel(K, 2K)[1], u, T, true)
    end
    @testset "held out: a cost that does not depend on the variable" begin
        model, unfixed = nounfixedmodel()
        @test_logs (:warn, r"all variables are fixed") match_mode=:any heldcheck(model, unfixed, Float64, false)
    end

    @testset "kinds of per-cost Hessian" begin
        # Each kind the static system can be handed reaches its own method of addhess (or the generic one)
        kinds = Dict(name => kindsof(build()...) for (name, build) in STATICFOLD_CASES)
        @test any(k -> any(t -> t <: NLLSModel.GramLazy{<:Any, <:Adjoint, <:Any, Nothing}, k), values(kinds))
        @test any(k -> any(t -> t <: NLLSModel.GramLazy{<:Any, <:Adjoint, <:Any, Float64}, k), values(kinds))
        @test any(k -> any(t -> t <: NLLSModel.GramLazy{<:Any, <:StaticMatrix, <:Any, Nothing}, k), values(kinds))
        @test any(k -> any(t -> t <: NLLSModel.GramLazy{<:Any, <:StaticMatrix, <:Any, Float64}, k), values(kinds))
        @test any(k -> any(t -> t <: SMatrix, k), values(kinds))
        # item 36: was `t <: Matrix` (the dynamic kernels' scratch buffer); a run-time-sized Jacobian's product is now lazy
        @test any(k -> any(t -> t <: NLLSModel.GramLazy{<:Any, <:Matrix, <:NLLSModel.LazyJtr}, k), values(kinds))
    end

    @testset "summation order" begin
        # More than one block of 1024 costs (the pairwise branch), and the cost summed as `sum` sums it
        model, unfixed = scalarmodel(3, 2500)
        f, fdf!, x0, H = optimvars(model; unfixed, numthreads=static(1))
        g = zero(H[:, 1])
        c = fdf!(g, H, x0)
        cr, gr, Hr = inplace_reference(model, unfixed, 3, Float64)
        @test isapprox(c, cr; rtol=4 * eps()) && isapprox(H, Hr; rtol=1e-12)
        # A single cost (a vector of one)
        model, unfixed = scalarmodel(3, 1)
        f, fdf!, x0, H = optimvars(model; unfixed, numthreads=static(1))
        g = zero(H[:, 1])
        c = fdf!(g, H, x0)
        cr, gr, Hr = inplace_reference(model, unfixed, 3, Float64)
        @test c == cr && g ≈ gr && H ≈ Hr
    end

    @testset "a cost with no unfixed variable" begin
        model, unfixed = nounfixedmodel()
        _, fdf!, x0, H = optimvars(model; unfixed, numthreads=static(1))
        g = zero(H[:, 1])
        c = @test_logs (:warn, r"all variables are fixed") match_mode=:any fdf!(g, H, x0)
        cr, gr, Hr = inplace_reference(model, unfixed, length(g), Float64)
        @test c == cr && g ≈ gr && H ≈ Hr
    end
end
