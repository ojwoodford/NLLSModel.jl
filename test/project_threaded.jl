using NLLSModel, Test, Static, StaticArrays, Random, LinearAlgebra, SparseArrays
using SecondOrderOptimization, OptimizationVariableInterface

include("fixtures/loader.jl")
fixture("project")
fixture("eliminablesizes")

# reduction = :project on several threads (the `threaded` group, run on 1 and on 4 threads): the re-solves are threaded
# (optimizesingles!), each eliminated variable's solve unchanged, so the solution is that of one thread to rounding
@testset "project.jl, threaded" begin
    nt = Threads.nthreads()
    @testset "at $nt threads as at one: $it" for it in (:levenbergmarquardt, :dogleg)
        o = OptimizationOptions(iterator=it, maxiters=100)
        one = expproblem(400)
        many = deepcopy(one)
        r1 = optimize!(one, o; reduction=:project, numthreads=static(1))
        rn = optimize!(many, o; reduction=:project)
        @test rn.niterations == r1.niterations
        @test rn.bestcost ≈ r1.bestcost rtol=1e-12
        # The rates to rounding of the outer path; the eliminated variables to their re-solves' stopping tolerance, which
        # the threaded cost sum (equal to the last bits) can move them within: 3e-7 relative was seen on an ill-conditioned one
        @test many.variables[1] ≈ one.variables[1] rtol=1e-8
        @test all(i -> isapprox(many.variables[i].a, one.variables[i].a; rtol=1e-5), 2:length(one.variables))
    end
    # The immediate reduction on several threads (each with a reduced system of its own, summed) gives the reduced system
    # of one thread to rounding
    @testset "per-thread reduced systems as one, $storage" for storage in (:dense, :sparse)
        model = sizedmodel(3; nlms=2000)
        f, fdf!, x0, H = optimvars(model; reduction=:project, storage)
        @test length(f.systems) == nt
        g = zeros(size(H, 1))
        c = fdf!(g, H, x0)
        f.systems = f.systems[1:1]
        f.eranges = [1:length(f.eliminated)]
        g1, H1 = zeros(size(H, 1)), copy(H)
        c1 = fdf!(g1, H1, x0) # at the tagged point: no re-solve
        @test c ≈ c1 rtol=1e-12
        @test g ≈ g1 rtol=1e-10
        @test H ≈ H1 rtol=1e-12
    end
    # The Jacobian path: the threads' triangular factors joined give the least-squares problem of one thread
    @testset "Jacobian path, as at one thread" begin
        model = sizedmodel(3; nlms=2000)
        one, many = projectjacobian(deepcopy(model)), projectjacobian(deepcopy(model); numthreads=static(nt))
        @test length(many.f.systems) == nt
        J1, J = one.obj.J, many.obj.J
        r1, r = zeros(size(J, 1)), zeros(size(J, 1))
        c1, c = one.f(r1, J1, one.x0), many.f(r, J, many.x0)
        @test c ≈ c1 rtol=1e-12
        @test J' * J ≈ J1' * J1 rtol=1e-12
        @test J' * r ≈ J1' * r1 rtol=1e-10
        @test norm(r) ≈ norm(r1) rtol=1e-12
    end
end
