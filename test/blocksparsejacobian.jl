using NLLSModel, Test, Static, StaticArrays, SparseArrays, Random, LinearAlgebra, Logging
using BlockLinearSystems: SparseBlockLinearSystem, TransposedPattern, copy_structure, blocksizes

include("fixtures/loader.jl")
fixture("blocksparsejacobian")

# A block-sparse Jacobian: `optimvars_nls(model; storage = :blocksparse, reduction = :none)` (item 17). Its fill is compared
# with the CSC fill of the same model (`storage = :sparse`), entry for entry.

@testset "blocksparsejacobian.jl" begin
    @testset "the fill equals the CSC fill: $name, prezeroed = $pz" for (name, make, single, quiet) in (
            ("no kernel, static and Vector variables", () -> posemodel(), false, false),
            ("no kernel, curve fit", () -> curvefit(), false, false),
            ("IRLS, static variables", () -> staticrobust(HuberKernel(0.3); n=6), false, false),
            ("Triggs, static variables", () -> staticrobust(Huber2oKernel(0.3); n=6), false, false),
            ("IRLS, Vector variables", () -> handmodel(HuberKernel(0.3), NoRobust()), false, false),
            ("Triggs, Vector variables", () -> handmodel(Huber2oKernel(0.3), GemanMcclure2oKernel(0.3)), false, false),
            ("IRLS and Triggs, autodiff of Vector variables", () -> posemodel(huber=:second), false, false),
            ("a zero linear weight", () -> handmodel(Scaled(NoRobust(), 0.0), NoRobust()), false, true),
            ("a non-finite cost", () -> (m = Model(Vector{Float64}, Union{TlExp, TlNan}); addvariable!(m, [2.0, 1.3, 0.5]);
                addvariable!(m, [6.0, 0.0]); foreach(t -> addcost!(m, TlExp(t, 2.0 * exp(-1.3 * t) + 0.5, 1)), range(0, 3; length=8));
                addcost!(m, TlNan(2)); m), false, false),
            ("a weight zero at one point and not at the next", () -> (rng = MersenneTwister(8); m = Model(Vector{Float64}, TlRob{TlExp, TlCutoff});
                addvariable!(m, [2.0, 1.3, 0.5]); foreach(t -> addcost!(m, TlRob(TlExp(t, 2.0 * exp(-1.3 * t) + 0.5 + 0.3 * randn(rng), 1), TlCutoff(0.01))),
                range(0, 3; length=20)); m), false, false)),
            pz in (false, true)
        @test fillmatch(make(); prezeroed=pz, quiet) == 2
    end

    @testset "the non-finite cost is NaN in its block, and the cutoff changes a weight" begin
        m = Model(Vector{Float64}, Union{TlExp, TlNan}); addvariable!(m, [2.0, 1.3, 0.5]); addvariable!(m, [6.0, 0.0])
        addcost!(m, TlExp(0.5, 1.0, 1)); addcost!(m, TlNan(2))
        _, _, rj, x0, J = bsjnls(m, :blocksparse)
        @test rj(zeros(3), J, x0) == Inf && count(isnan, J.data) == 4
        # TlCutoff: at x0 some costs have weight zero, at the second point (the solution) none
        rng = MersenneTwister(8); c = Model(Vector{Float64}, TlRob{TlExp, TlCutoff}); addvariable!(c, [2.0, 1.3, 0.5])
        foreach(t -> addcost!(c, TlRob(TlExp(t, 2.0 * exp(-1.3 * t) + 0.5 + 0.01 * randn(rng), 1), TlCutoff(0.01))), range(0, 3; length=20))
        _, _, rj, x0, J = bsjnls(c, :blocksparse)
        rj(zeros(20), J, [3.0, 0.3, 0.5]); far = count(iszero, J.data)
        rj(zeros(20), J, [2.0, 1.3, 0.5]); near = count(iszero, J.data)
        @test far >= near + 3 # at least one cost's whole row is zero at the first point and not at the second
    end

    @testset "unfixed: $name" for (name, make, unfixed, single) in (
            ("all", () -> pairmodel(), nothing, false),
            ("a list", () -> pairmodel(), [1, 3, 6, 8], false),
            ("a mask", () -> pairmodel(), Bool[1, 0, 1, 0, 1, 1, 0, 1, 0], false),
            ("a single variable", () -> pairmodel(), 6, true),
            ("a single variable, by mask", () -> pairmodel(), Bool[0, 1, 0, 0, 0, 0, 0, 0, 0], true),
            ("a cost with every variable fixed, another with some", () -> partfixedmodel(), [3, 4], false),
            ("a subset, Vector variables", () -> posemodel(huber=true), [1, 3], false))
        @test fillmatch(make(); unfixed, single) == 2
    end

    @testset "a cost with every variable fixed has an empty row block" begin
        m = partfixedmodel()
        _, _, rj, x0, J = bsjnls(m, :blocksparse; unfixed=[3, 4])
        it = J.indicestransposed
        @test size(it) == (2, 4) && it.colptr == [1, 2, 3, 3, 3] # costs 3 and 4 (the Tgt on variables 1 and 2) store nothing
        @test blocksizes(J)[2] == [2, 2]
    end

    @testset "varindices not ascending: $order" for order in (:descending, :mixed, :ascending)
        m = pairmodel(; order)
        @test fillmatch(m) == 2
        @test fillmatch(m; unfixed=[2, 3, 5, 7, 9]) == 2
        # Against the dense fill too
        _, _, rjb, x0, Jb = bsjnls(m, :blocksparse)
        _, _, rjd, _, Jd = bsjnls(m, :dense)
        x = bsjperturb(x0, false, 0.2)
        r1, r2 = zeros(size(Jd, 1)), zeros(size(Jd, 1))
        @test isequal(rjb(r1, Jb, x), rjd(r2, Jd, x)) && isequal(r1, r2)
        @test isequal(Matrix(Jb), Jd)
    end

    @testset "the prototype: $T" for T in (Float64, Float32)
        m = posemodel(huber=true)
        _, _, rj, x0, J = bsjnls(m, :blocksparse; precision=T, numthreads=static(3))
        _, _, _, _, Jc = bsjnls(m, :sparse; precision=T)
        @test J isa SparseBlockLinearSystem{T}
        @test size(J) == size(Jc)
        rows, cols = blocksizes(J)
        @test rows == [Int(dynamic(nres(c))) for c in costlist(m)]
        @test cols == [Int(dynamic(nvars(v))) for v in x0]
        @test all(iszero, J.data) && length(J.data) == nnz(Jc)
        @test J.nchunks == 3
        _, _, _, _, J1 = bsjnls(m, :blocksparse; numthreads=2)
        @test J1.nchunks == 2 # an Int numthreads too
        # A copy_structure copy is accepted and gives the same fill
        C = copy_structure(J)
        r1, r2 = zeros(size(J, 1)), zeros(size(J, 1))
        @test isequal(rj(r1, J, x0), rj(r2, C, x0)) && isequal(J.data, C.data) && isequal(r1, r2)
    end

    @testset "Float32: the fill equals the Float32 CSC fill, r is Float64" begin
        @test fillmatch(posemodel(huber=:second); precision=Float32) == 2
        @test fillmatch(pairmodel(); precision=Float32, unfixed=[1, 4, 7]) == 2
        _, _, rj, x0, J = bsjnls(pairmodel(), :blocksparse; precision=Float32)
        @test_throws MethodError rj(zeros(Float32, size(J, 1)), J, x0) # the residual stays Float64
        @test rj(zeros(size(J, 1)), J, x0) isa Float64
    end

    @testset "products on the fill agree with the dense Jacobian's" begin
        for m in (pairmodel(order=:mixed), posemodel(huber=:second))
            _, _, rjb, x0, Jb = bsjnls(m, :blocksparse)
            _, _, rjd, _, Jd = bsjnls(m, :dense)
            r = zeros(size(Jd, 1))
            rjb(r, Jb, x0); rjd(r, Jd, x0)
            v = randn(MersenneTwister(1), size(Jd, 2))
            @test isapprox(mul!(zeros(size(Jd, 1)), Jb, v), Jd * v; rtol=1e-12)
            @test isapprox(mul!(zeros(size(Jd, 2)), Jb', r), Jd' * r; rtol=1e-12)
        end
    end

    @testset "structure check" begin
        m = pairmodel()
        _, _, rj, x0, J = bsjnls(m, :blocksparse)
        r = zeros(size(J, 1))
        msg(f) = (e = try f(); nothing catch e e end; e isa ArgumentError ? e.msg : "")
        # The prototype of another model, and a system built afresh with the same pattern and sizes
        _, _, _, _, Jother = bsjnls(pairmodel(n2=4), :blocksparse)
        @test occursin("another structure", msg(() -> rj(r, Jother, x0)))
        _, _, _, _, Jsame = bsjnls(pairmodel(), :blocksparse)
        @test isequal(Jsame.indicestransposed, J.indicestransposed)
        @test occursin("another structure", msg(() -> rj(r, Jsame, x0)))
        rows, cols = blocksizes(J)
        fresh = SparseBlockLinearSystem{Float64}(TransposedPattern(SparseMatrixCSC{Bool, Int}(size(J.indicestransposed)...,
            copy(J.indicestransposed.colptr), copy(J.indicestransposed.rowval), fill(true, nnz(J.indicestransposed)))), rows, cols)
        @test occursin("another structure", msg(() -> rj(r, fresh, x0)))
        # A Matrix or a SparseMatrixCSC handed to the block-sparse evaluator
        _, _, rjd, _, Jd = bsjnls(m, :dense)
        _, _, rjs, _, Js = bsjnls(m, :sparse)
        @test occursin("writes a block-sparse Jacobian", msg(() -> rj(r, Jd, x0)))
        @test occursin("writes a block-sparse Jacobian", msg(() -> rj(r, Js, x0)))
        @test occursin("writes a block-sparse Jacobian", msg(() -> rj(r, Jd, x0; prezeroed=true)))
        # The block-sparse prototype handed to a dense and to a sparse evaluator
        @test occursin("another structure", msg(() -> rjd(r, J, x0)))
        @test occursin("another structure", msg(() -> rjs(r, J, x0)))
        # And to an eliminating evaluator
        ba = posechain(4, 6)
        _, _, rje, xe, Je = optimvars_nls(ba; reduction=:eliminate)
        _, _, rjba, xba, Jba = bsjnls(ba, :blocksparse)
        @test occursin("another structure", msg(() -> rje(zeros(size(Jba, 1)), Jba, xe)))
        @test occursin("another structure", msg(() -> rjba(zeros(size(Jba, 1)), Je, xba)))
    end

    @testset "size limit: $what" for (what, make, prefix) in (
            ("a cost with 65536 residuals", () -> (m = Model(Vector{Float64}, Tgt{Vector{Float64}}); addvariable!(m, zeros(65536));
                addcost!(m, Tgt(zeros(65536), 1)); m), "storage = :blocksparse: each cost's residual is one row block (block k is cost k). Block 1 has dimension 65536;"),
            ("a variable of 65536 dimensions", () -> (m = Model(Vector{Float64}, BsjSum); addvariable!(m, zeros(65536));
                addcost!(m, BsjSum(1)); m), "storage = :blocksparse: each unfixed variable is one column block (block b is the b-th unfixed variable, in x0's order). Block 1 has dimension 65536;"),
            ("a variable of 65535 dimensions and one of 65536", () -> (m = Model(Vector{Float64}, BsjSum); addvariable!(m, zeros(65535));
                addvariable!(m, zeros(65536)); addcost!(m, BsjSum(1)); addcost!(m, BsjSum(2)); m), "storage = :blocksparse: each unfixed variable is one column block (block b is the b-th unfixed variable, in x0's order). Block 2 has dimension 65536;"))
        e = try bsjnls(make(), :blocksparse; numthreads=static(1)); nothing catch e e end
        @test e isa ArgumentError && startswith(e.msg, prefix)
    end
    @testset "size limit: 65535 is allowed" begin
        m = Model(Vector{Float64}, BsjSum); addvariable!(m, zeros(65535)); addcost!(m, BsjSum(1))
        @test bsjnls(m, :blocksparse; numthreads=static(1))[5] isa SparseBlockLinearSystem{Float64}
    end

    @testset "a warm resjac! allocates nothing: $name" for (name, make, kw) in (
            ("static variables", () -> pairmodel(order=:mixed), (;)),
            ("Vector variables", () -> handmodel(Huber2oKernel(0.3), HuberKernel(0.3)), (;)),
            ("a subset unfixed", () -> pairmodel(order=:mixed), (; unfixed=[1, 2, 6, 8])),
            ("a single variable", () -> pairmodel(), (; unfixed=6)),
            ("a robust kernel", () -> staticrobust(Huber2oKernel(0.3); n=6), (;)),
            ("Float32", () -> pairmodel(order=:mixed), (; precision=Float32)))
        @test warmallocs(make(); numthreads=static(1), reduction=:none, storage=:blocksparse, kw...)[1:2] == (0, 0)
        _, _, rj, x0, J = bsjnls(make(), :blocksparse; numthreads=static(1), kw...)
        @test allocs_warm(prezeroedcall, rj, zeros(size(J, 1)), J, x0) == 0
    end

    @testset "inference" begin
        _, _, rj, x0, J = bsjnls(pairmodel(), :blocksparse)
        @test inferred_resjac(rj, zeros(size(J, 1)), J, x0) isa Float64
        _, _, rj, x0, J = bsjnls(handmodel(Huber2oKernel(0.3), NoRobust()), :blocksparse; precision=Float32)
        @test inferred_resjac(rj, zeros(size(J, 1)), J, x0) isa Float64
    end
end
