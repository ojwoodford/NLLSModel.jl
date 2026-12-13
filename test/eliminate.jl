using NLLSModel, Test, Static, StaticArrays, Random, LinearAlgebra
using SecondOrderOptimization, OptimizationVariableInterface, NLPModels
import BlockLinearSystems

include("fixtures/loader.jl")
fixture("project")

# The `eliminate` keyword: which variables are eliminated, chosen per call in place of the `iseliminable` trait. In
# `expproblem` the amplitudes (`Amp`) are eliminable by their trait and the rates (`SVector{2, Float64}`) are not.
@testset "eliminate.jl" begin
    K = 6
    n = 2 + 2K   # scalars
    nv = 1 + K   # variables
    model = expproblem(K)
    # The size of the system the optimizer solves: the reduced one under elimination
    systemsize(H) = size(H)
    function systemsize(H::BlockLinearSystems.SchurBlockHessian)
        d = sum(BlockLinearSystems.blocksizes(H.structure)[1:BlockLinearSystems.nretained(H.structure)])
        return (d, d)
    end
    hsize(m; kw...) = systemsize(optimvars(m; numthreads=static(1), kw...)[4])

    @testset "the selection, in each form" begin
        # nothing: the trait decides (the amplitudes); a type, a mask and a list of indices select the same variables
        amps = [false; trues(K)]
        for eliminate in (nothing, Amp{Float64}, amps, findall(amps))
            @test hsize(model; reduction=:eliminate, eliminate) == (2, 2)
            @test hsize(model; reduction=:project, eliminate) == (2, 2)
        end
        # A variable whose type is not eliminable: the rates eliminated, the amplitudes retained
        for eliminate in (SVector{2, Float64}, 1, .!amps)
            @test hsize(model; reduction=:eliminate, eliminate) == (2K, 2K)
            # Projected: the reduced gradient and Hessian are the Schur complement of the full ones onto the amplitudes,
            # at the point where the rates are re-solved. Near the optimum: far from it the rates can run off to where the
            # residuals no longer depend on them, and their block is singular
            m = expproblem(K)
            optimize!(m, OptimizationOptions(); reduction=:none, numthreads=static(1))
            m.variables[2] = Amp(m.variables[2].a .+ 0.1)
            f, fdf!, x0, H = optimvars(m; reduction=:project, eliminate, numthreads=static(1))
            @test size(H) == (2K, 2K)
            g = zeros(2K)
            fdf!(g, H, x0)
            _, fdfn!, _, _ = optimvars(deepcopy(m); reduction=:none, numthreads=static(1))
            gf, Hf = zeros(n), zeros(n, n)
            fdfn!(gf, Hf, m.variables) # the model holds the re-solved point
            Hf = Symmetric(Hf, :U)
            r, e = 3:n, 1:2
            @test H ≈ Hf[r, r] - Hf[r, e] * (Hf[e, e] \ Hf[e, r]) rtol=1e-8
            @test g ≈ gf[r] - Hf[r, e] * (Hf[e, e] \ gf[e]) rtol=1e-6 atol=1e-10
        end
        # Nothing selected: :auto does not eliminate, :eliminate and :project throw
        noschur(; kw...) = !(optimvars(model; numthreads=static(1), kw...)[4] isa BlockLinearSystems.SchurBlockHessian)
        @test noschur(; eliminate=falses(nv))
        @test_throws ArgumentError optimvars(model; reduction=:eliminate, eliminate=falses(nv))
        @test_throws ArgumentError optimvars(model; reduction=:project, eliminate=falses(nv))
        # :none ignores it
        @test noschur(; reduction=:none, eliminate=Amp{Float64})
        # A mask of the wrong length
        @test_throws ArgumentError optimvars(model; eliminate=trues(nv + 1))
    end

    @testset "only unfixed variables are eliminated" begin
        unfixed = [true; true; true; falses(K - 1)]
        @test hsize(model; unfixed, reduction=:eliminate, eliminate=Amp{Float64}) == (2, 2)
    end

    @testset "the Jacobian path" begin
        J(m; kw...) = optimvars_nls(m; numthreads=static(1), kw...)[5]
        @test J(model; eliminate=Amp{Float64}) isa BlockLinearSystems.SchurBlockJacobian
        @test J(model; eliminate=falses(nv)) isa Matrix
        @test J(model; reduction=:eliminate, eliminate=SVector{2, Float64}) isa BlockLinearSystems.SchurBlockJacobian
    end

    @testset "optimize!: the same optimum, whichever variables are eliminated" begin
        o = OptimizationOptions(maxiters=100)
        best = optimize!(expproblem(K), o; reduction=:none, numthreads=static(1)).bestcost
        for (reduction, eliminate) in ((:eliminate, SVector{2, Float64}), (:eliminate, Amp{Float64}), (:project, Amp{Float64}))
            for formulation in (:hessian, :jacobian)
                m = expproblem(K)
                result = optimize!(m, o; formulation, reduction, eliminate, numthreads=static(1))
                @test result.bestcost ≈ best rtol=1e-8
                @test NLLSModel.cost(m) ≈ best rtol=1e-8
            end
        end
    end

    @testset "a ModelWorkspace is keyed on it" begin
        o = OptimizationOptions(maxiters=100)
        m = expproblem(K)
        ws = ModelWorkspace()
        mask = [false; trues(K)]
        optimize!(m, o; reduction=:eliminate, eliminate=mask, numthreads=static(1), workspace=ws)
        key = ws.key
        @test key !== nothing
        mask[2] = false # a change to the caller's mask after the call is not a change to the key
        optimize!(m, o; reduction=:eliminate, eliminate=[false; trues(K)], numthreads=static(1), workspace=ws)
        @test ws.key === key
        optimize!(m, o; reduction=:eliminate, eliminate=SVector{2, Float64}, numthreads=static(1), workspace=ws)
        @test ws.key !== key
    end

    @testset "the wrappers that hand a plain system to external solvers refuse it" begin
        for entry in (flat_optimvars_nls, NLLSModel.nls_callbacks, NLPLSModel, NLLSNLSModel)
            @test_throws ArgumentError entry(model; eliminate=Amp{Float64})
        end
    end
end
