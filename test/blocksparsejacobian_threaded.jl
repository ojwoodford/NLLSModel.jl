using NLLSModel, Test, Static, StaticArrays, SparseArrays, Random, LinearAlgebra, Logging
using BlockLinearSystems: SparseBlockLinearSystem, TransposedPattern, copy_structure, blocksizes

include("fixtures/loader.jl")
fixture("blocksparsejacobian")

# The testsets of blocksparsejacobian.jl whose behaviour depends on the thread count (the `threaded` group, run on 1 and on 4
# threads)
@testset "blocksparsejacobian.jl, threaded" begin
    nt = Threads.nthreads()
    bamodel() = (Random.seed!(7); create_ba_problem(10, 200, 0.5))
    models = (("bundle adjustment", bamodel), ("a robust model", () -> staticrobust(Huber2oKernel(0.3); n=200)),
              ("Vector variables, robust", () -> handmodel(Huber2oKernel(0.3), HuberKernel(0.3))))

    @testset "the threaded fill equals the one-thread fill: $name" for (name, make) in models
        m = make()
        _, _, rj1, x0, J1 = bsjnls(m, :blocksparse; numthreads=static(1))
        _, _, rjt, _, Jt = bsjnls(m, :blocksparse; numthreads=static(nt), min_work=0)
        @test Jt.nchunks == nt
        name == "Vector variables, robust" || @test rjt.nthreads == nt # one thread per cost at most
        x = bsjperturb(x0, false, 0.01)
        r1, rt = zeros(size(J1, 1)), zeros(size(J1, 1))
        fill!(Jt.data, 123.0)
        # The fill is the same entry for entry; the cost is a sum over the chunks, so it differs in its rounding
        @test isapprox(rj1(r1, J1, x), rjt(rt, Jt, x); rtol=1e-12)
        @test isequal(J1.data, Jt.data) && isequal(r1, rt)
        # and the CSC fill, threaded
        @test fillmatch(m; numthreads=static(nt), min_work=0) == 2
    end

    @testset "a warm threaded resjac! allocates nothing: $name" for (name, make) in models
        a = warmallocs(make(); numthreads=static(nt), min_work=0, reduction=:none, storage=:blocksparse)
        @test a[1:2] == (0, 0)
    end

    @testset "products on the threaded prototype agree with the dense Jacobian's: $name" for (name, make) in models
        m = make()
        _, _, rjb, x0, Jb = bsjnls(m, :blocksparse; numthreads=static(nt), min_work=0)
        _, _, rjd, _, Jd = bsjnls(m, :dense; numthreads=static(nt), min_work=0)
        r = zeros(size(Jd, 1))
        rjb(r, Jb, x0); rjd(r, Jd, x0)
        v = randn(MersenneTwister(1), size(Jd, 2))
        @test isapprox(mul!(zeros(size(Jd, 1)), Jb, v), Jd * v; rtol=1e-12)
        @test isapprox(mul!(zeros(size(Jd, 2)), Jb', r), Jd' * r; rtol=1e-12)
        # warm products allocate nothing (BlockLinearSystems' own bound on Julia 1.10)
        y, g = zeros(size(Jd, 1)), zeros(size(Jd, 2))
        @test threaded_allocs_ok(allocs_warm(mul!, y, Jb, v))
        @test threaded_allocs_ok(allocs_warm(mul!, g, Jb', r))
    end
end
