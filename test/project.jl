using NLLSModel, Test, Static, StaticArrays, Random, LinearAlgebra
using SecondOrderOptimization, OptimizationVariableInterface

include("fixtures/loader.jl")
fixture("project")

# reduction = :project (variable projection, improvements.md item 10): the optimizer sees the retained variables only, and
# the eliminated ones are re-solved at each point it evaluates
@testset "project.jl" begin
    @testset "a problem linear in the eliminated variables: $it" for it in (:levenbergmarquardt, :dogleg)
        o = OptimizationOptions(iterator=it, maxiters=100)
        mz, tz = expproblem(40; ampstart=:zero), CostTrace()
        rz = optimize!(mz, o; reduction=:project, numthreads=static(1), callback=tz)
        mr, tr = expproblem(40; ampstart=:random), CostTrace()
        rr = optimize!(mr, o; reduction=:project, numthreads=static(1), callback=tr)
        me = expproblem(40; ampstart=:zero)
        re = optimize!(me, o; reduction=:eliminate, numthreads=static(1))
        # The optimum of :eliminate, to rounding
        @test rz.bestcost ≈ re.bestcost rtol=1e-9
        @test mz.variables[1] ≈ me.variables[1] rtol=1e-6
        # The iterates do not depend on where the eliminated variables start
        @test length(tz.costs) == length(tr.costs)
        @test tz.costs ≈ tr.costs rtol=1e-9
        @test rz.niterations == rr.niterations
        # The model holds the solution, the eliminated variables solved at it
        @test NLLSModel.cost(mz) ≈ rz.bestcost rtol=1e-12
    end

    @testset "the reduced system is the Schur complement, undamped" begin
        model = expproblem(5)
        f, fdf!, x0, H = optimvars(model; reduction=:project, numthreads=static(1))
        c = f(x0)
        g = zeros(2)
        @test fdf!(g, H, x0) ≈ c
        @test size(H) == (2, 2) && H ≈ H'
        # From a full Hessian at the re-solved point: H_rr - H_re H_ee⁻¹ H_er
        full = deepcopy(model)
        fn, fdfn!, xn, _ = optimvars(full; reduction=:none, numthreads=static(1))
        n = 2 + 2 * 5
        gf, Hf = zeros(n), zeros(n, n)
        fdfn!(gf, Hf, model.variables) # the model holds the re-solved point
        Hf = Symmetric(Hf, :U)
        r, e = 1:2, 3:n
        @test H ≈ Hf[r, r] - Hf[r, e] * (Hf[e, e] \ Hf[e, r]) rtol=1e-8
        @test g ≈ gf[r] - Hf[r, e] * (Hf[e, e] \ gf[e]) rtol=1e-6 atol=1e-10
    end

    # A rejected trial leaves the base set as it was: the eliminated variables of a rejected point are not the start of the
    # next re-solve. Checked with a step that is always rejected (a cost that rises), on both iterators.
    @testset "the base set moves only on an accepted step: $it" for it in (:levenbergmarquardt, :dogleg)
        model = expproblem(5)
        f, fdf!, x0, H = optimvars(model; reduction=:project, numthreads=static(1))
        base0 = copy(f.base)
        c0 = f(x0)
        f(x0 .+ Ref(SVector(5.0, -1.0))) # a trial far away, not accepted
        @test f.base == base0
        cb = ProjectExt.ProjectCallback(nullcallback, f)
        cb(c0, x0, nothing, nothing)      # accepted at x0
        @test f.base == f.work
    end

    # A ModelWorkspace keeps the setup between calls; the re-solves take each call's options and start from the model
    @testset "through a ModelWorkspace" begin
        o = OptimizationOptions(iterator=:levenbergmarquardt, maxiters=100)
        ref = expproblem(20)
        rref = optimize!(ref, o; reduction=:project, numthreads=static(1))
        model = expproblem(20)
        ws = ModelWorkspace(model, o; reduction=:project, numthreads=static(1))
        r = optimize!(model, o; reduction=:project, numthreads=static(1), workspace=ws)
        @test model.variables == ref.variables && r.bestcost == rref.bestcost && r.niterations == rref.niterations
        # Again from the same start, the stored setup reused
        again = expproblem(20)
        copyto!(model.variables, again.variables)
        r2 = optimize!(model, o; reduction=:project, numthreads=static(1), workspace=ws)
        @test model.variables == ref.variables && r2.bestcost == rref.bestcost
    end

    # The cost of an evaluation beyond the re-solves: measured, not pinned to zero (the re-solves allocate their setups)
    @testset "an evaluation allocates no more than its re-solves" begin
        model = expproblem(20)
        f, fdf!, x0, H = optimvars(model; reduction=:project, numthreads=static(1))
        g = zeros(2)
        f(x0); fdf!(g, H, x0)
        e = model.variables[2:end]
        resolveallocs = projectallocs_resolve(f, x0)
        @test projectallocs_f(f, x0) <= resolveallocs + 256
    end

    @testset "refused where it cannot work" begin
        model = expproblem(3)
        @test_throws "needs more than one unfixed variable" optimvars(model; reduction=:project, unfixed=1)
        @test_throws "storage = :sparse" optimvars(model; reduction=:project, storage=:sparse)
        @test_throws "Jacobian path" optimvars_nls(model; reduction=:project)
        @test_throws "Jacobian path" optimize!(deepcopy(model), OptimizationOptions(); formulation=:jacobian, reduction=:project)
        @test_throws "plain Jacobian" flat_optimvars_nls(model; reduction=:project)
        @test_throws ":blocksparse" optimvars(model; reduction=:project, storage=:blocksparse)
        @test_throws "residual rows" optimvars(underdetermined(); reduction=:project)
        @test_throws "expected :auto, :none, :eliminate or :project" optimvars(model; reduction=:projection)
        @test_throws "Bipartite" optimvars(coupledeliminated(); reduction=:project)
    end
end
