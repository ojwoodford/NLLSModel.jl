using NLLSModel, Test, Static, StaticArrays, LinearAlgebra, SparseArrays
using NLPModels, SecondOrderOptimization
import BlockLinearSystems

include("fixtures/loader.jl")
fixture("keywords", "jacobianformulation")

# One keyword set for every way of building or optimizing a model (K1).

@testset "keywords.jl" begin
    model = spymodel(400, 2)

    @testset "every keyword of the set: $name" for (name, entry, kw) in KW_ENTRY
        @test entry(model; kw...) !== nothing
        # Old names are gone, not deprecated
        for old in (:reduced, :matrix_type, :min_work_per_thread)
            @test_throws MethodError entry(model; NamedTuple{(old,)}((old === :min_work_per_thread ? 100 : :auto,))...)
        end
    end

    @testset "unfixed and numthreads are not positional" begin
        @test_throws MethodError optimvars(model, nothing)
        @test_throws MethodError optimvars(model, nothing, static(1))
        @test_throws MethodError optimvars(model, 1)
    end

    @testset "unknown values are an ArgumentError" begin
        for (name, entry, _) in KW_ENTRY
            @test_throws ArgumentError entry(model; reduction=:schur)
            @test_throws ArgumentError entry(model; storage=:banded)
            @test_throws ArgumentError entry(model; precision=Float16)   # SP-N1
            @test_throws ArgumentError entry(model; precision=BigFloat)
        end
    end

    # SP-N1: precision; the wrappers that hand a plain system to external solvers take Float64 only
    @testset "precision: the wrappers take Float64 only" begin
        for (name, entry) in (("flat_optimvars_nls", flat_optimvars_nls), ("NLPLSModel", NLPLSModel), ("NLLSNLSModel", NLLSNLSModel),
                              ("nls_callbacks", NLLSModel.nls_callbacks))
            err = try entry(model; precision=Float32); nothing catch e; e end
            @test err isa ArgumentError && occursin(name, err.msg) && occursin("Float64", err.msg)
            @test entry(model; precision=Float64) !== nothing
        end
        @test NLLSModel.densefits(10, 10, 400, Float32) && !NLLSModel.densefits(10, 10, 400, Float64)   # sizeof(precision)
        needs(T) = (e = try optimvars_nls(model; reduction=:none, storage=:dense, max_dense_bytes=100, precision=T); nothing catch e; e end;
                    parse(Int, match(r"needs (\d+) bytes", e.msg)[1]))
        @test 2 * needs(Float32) == needs(Float64)
    end

    # NTP2: the Hessian path's rule; with no eliminable variable :eliminate is the partition's ArgumentError (elimination on
    # the Jacobian path itself is tested in jacobianelimination.jl)
    @testset "reduction on the Jacobian path: no eliminable variable" begin
        err = try optimvars_nls(model; reduction=:eliminate); nothing catch e e end
        @test err isa ArgumentError && occursin("eliminable", err.msg)
        @test_throws ArgumentError flat_optimvars_nls(model; reduction=:eliminate)
        @test_throws ArgumentError NLLSNLSModel(model; reduction=:eliminate)
        x = [0.3, 0.1]
        r_auto, r_none = zeros(400), zeros(400)
        _, res_auto!, _, _, _ = optimvars_nls(model; reduction=:auto)
        _, res_none!, _, _, _ = optimvars_nls(model; reduction=:none)
        @test res_auto!(r_auto, x) == res_none!(r_none, x)
        @test r_auto == r_none
        # And from the front door, raised by optimvars_nls
        err = try optimize!(deepcopy(model), KW_OPTIONS; formulation=:jacobian, reduction=:eliminate); nothing catch e e end
        @test err isa ArgumentError && startswith(err.msg, "formulation = :jacobian:") && occursin("eliminable", err.msg)
    end

    # max_dense_bytes on the Jacobian path: :auto switches to a sparse Jacobian just above the cap, :dense throws there
    @testset "max_dense_bytes on the Jacobian path" begin
        Jof(; kw...) = optimvars_nls(model; numthreads=static(1), kw...)[5] # 400×2, 6400 bytes dense
        @test Jof(max_dense_bytes=6400) isa Matrix{Float64}
        @test Jof(max_dense_bytes=6399) isa SparseMatrixCSC
        @test Jof(storage=:dense, max_dense_bytes=6400) isa Matrix{Float64}
        err = try Jof(storage=:dense, max_dense_bytes=6399); nothing catch e e end
        @test err isa ArgumentError && occursin("400×2", err.msg)
        @test Jof(storage=:sparse) isa SparseMatrixCSC
        @test NLLSNLSModel(model; max_dense_bytes=6399).J_buf isa SparseMatrixCSC
        @test_throws ArgumentError NLLSNLSModel(model; storage=:dense, max_dense_bytes=6399)
    end

    # A2: :eliminate with a single unfixed variable is an ArgumentError on both paths, before any work; :auto and :none
    # are unchanged (they never eliminate one variable)
    @testset "reduction = :eliminate with a single unfixed variable" begin
        single = spymodel(50)
        entries = (("optimvars", (m; kw...) -> optimvars(m; kw...)),
                   ("optimvars_nls", (m; kw...) -> optimvars_nls(m; kw...)),
                   ("optimize!, Hessian", (m; kw...) -> optimize!(deepcopy(m), KW_OPTIONS; kw...)),
                   ("optimize!, Jacobian", (m; kw...) -> optimize!(deepcopy(m), KW_OPTIONS; formulation=:jacobian, kw...)))
        @testset "$what, $name" for (what, m, unf) in (("one variable", single, nothing), ("unfixed index", model, 1),
                                                      ("unfixed mask", model, [true, false])), (name, entry) in entries
            err = try entry(m; unfixed=unf, reduction=:eliminate); nothing catch e e end
            @test err isa ArgumentError && occursin("more than one unfixed variable", err.msg)
            if name == "optimvars"
                f_a, _, x_a, H_a = optimvars(m; unfixed=unf, reduction=:auto)
                f_n, _, x_n, H_n = optimvars(m; unfixed=unf, reduction=:none)
                @test x_a == x_n && typeof(H_a) == typeof(H_n) && f_a(x_a) == f_n(x_n)
            elseif name == "optimvars_nls"
                nr = m === single ? 50 : 400; r_a, r_n = zeros(nr), zeros(nr)
                _, res_a!, _, x_a, J_a = optimvars_nls(m; unfixed=unf, reduction=:auto)
                _, res_n!, _, x_n, J_n = optimvars_nls(m; unfixed=unf, reduction=:none)
                @test typeof(J_a) == typeof(J_n) && res_a!(r_a, x_a) == res_n!(r_n, x_n) && r_a == r_n
            else
                ma, mn = deepcopy(m), deepcopy(m)
                kw = name == "optimize!, Jacobian" ? (; formulation=:jacobian) : (;)
                optimize!(ma, KW_OPTIONS; unfixed=unf, reduction=:auto, kw...)
                optimize!(mn, KW_OPTIONS; unfixed=unf, reduction=:none, kw...)
                @test ma.variables == mn.variables
            end
        end
    end

    # Item 17: storage = :blocksparse is built by optimvars_nls only, with reduction = :none; every other entry point refuses it
    @testset "storage = :blocksparse" begin
        errof(f) = try f(); nothing catch e e end
        for red in (:auto, :eliminate)
            kw = red === :auto ? (; storage=:blocksparse) : (; storage=:blocksparse, reduction=red)
            e = errof(() -> optimvars_nls(model; kw...))
            @test e isa ArgumentError && occursin("reduction = :none", e.msg) && occursin(repr(red), e.msg)
        end
        @test optimvars_nls(model; storage=:blocksparse, reduction=:none)[5] isa BlockLinearSystems.SparseBlockLinearSystem{Float64}
        refusals = (("optimvars", (; kw...) -> optimvars(model; kw...)),
                    ("flat_optimvars_nls", (; kw...) -> flat_optimvars_nls(model; kw...)),
                    ("nls_callbacks", (; kw...) -> NLLSModel.nls_callbacks(model; kw...)),
                    ("NLPLSModel", (; kw...) -> NLPLSModel(model; kw...)),
                    ("NLLSNLSModel", (; kw...) -> NLLSNLSModel(model; kw...)),
                    ("optimize!", (; kw...) -> optimize!(model, KW_OPTIONS; kw...)),
                    ("optimize!", (; kw...) -> optimize!(model, KW_OPTIONS; formulation=:jacobian, kw...)),
                    ("optimize!", (; kw...) -> ModelWorkspace(model, KW_OPTIONS; kw...)),
                    ("optimize!", (; kw...) -> ModelWorkspace(model, KW_OPTIONS; formulation=:jacobian, kw...)))
        before = deepcopy(model.variables)
        @testset "$name, $(collect(keys(extra)))" for (name, entry) in refusals, extra in ((;), (; reduction=:none))
            e = errof(() -> entry(; storage=:blocksparse, extra...))
            @test e isa ArgumentError && startswith(e.msg, "$name does not take storage = :blocksparse")
        end
        @test model.variables == before # optimize! refused before changing anything
        e = errof(() -> optimvars_nls(model; storage=:banded))
        @test e isa ArgumentError && occursin(":auto, :dense, :sparse or :blocksparse", e.msg)
    end

    @testset "NLPLSModel works on the full system" begin
        @test_throws ArgumentError NLPLSModel(model; reduction=:eliminate)
        @test NLPLSModel(model; reduction=:auto).fdf! isa NLLSModel.MultiVarDenseFDF
    end
end
