using NLLSModel, Test, Static, StaticArrays, Random, LinearAlgebra, SparseArrays
using SecondOrderOptimization, OptimizationVariableInterface

include("fixtures/loader.jl")
fixture("project")
fixture("eliminablesizes")
fixture("jacobiancombinations")
fixture("nls_interface")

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

    # A singular eliminated block (improvements.md item 42): with the two rates equal the two exponentials are the same
    # function, so each amplitude pair is determined only in its sum, and its Hessian block has rank 1 at every point. The
    # Hessian path reduces it by the pseudo-inverse (the Schur complement in the limit of zero damping on the block); the
    # Jacobian path's QR elimination refuses it
    @testset "a singular eliminated block" begin
        model = expproblem(5)
        model.variables[1] = SVector(1.0, 1.0)
        f, fdf!, x0, H = optimvars(model; reduction=:project, numthreads=static(1))
        g = zeros(2)
        c = fdf!(g, H, x0)
        @test isfinite(c) && all(isfinite, H) && all(isfinite, g)
        full = deepcopy(model)
        _, fdfn!, _, _ = optimvars(full; reduction=:none, numthreads=static(1))
        n = 2 + 2 * 5
        gf, Hf = zeros(n), zeros(n, n)
        fdfn!(gf, Hf, model.variables) # the model holds the re-solved point
        Hf = Symmetric(Hf, :U)
        r, e = 1:2, 3:n
        @test rank(Hf[e, e]) == 5
        Ep = pinv(Hf[e, e]; rtol=1e-10)
        @test H ≈ Hf[r, r] - Hf[r, e] * Ep * Hf[e, r] rtol=1e-8
        @test g ≈ gf[r] - Hf[r, e] * Ep * gf[e] rtol=1e-6 atol=1e-10
        # An optimization from there runs, where it threw before. The problem is symmetric in the two rates, so from equal
        # rates the iterates keep them equal (every step's block is singular) and converge to the best fit of one
        # exponential, a saddle of the whole problem
        o = OptimizationOptions(iterator=:levenbergmarquardt, maxiters=100)
        mp = deepcopy(model)
        rp = optimize!(mp, o; reduction=:project, numthreads=static(1))
        @test isconverged(rp) && rp.bestcost < rp.startcost
        @test mp.variables[1][1] ≈ mp.variables[1][2] rtol=1e-4
        # The Jacobian path reduces the singular blocks by their pseudo-inverse too, and runs. Its QR keeps a block whose
        # rates differ by rounding (it refuses only a block singular to about eps, where the Hessian path's Cholesky
        # refuses one singular to about √eps), so rounding breaks the symmetry and it goes on to the lower minimum, that
        # of two exponentials (measured 2026-12-13: 0.000769, that of :eliminate, against 0.001987)
        mj = deepcopy(model)
        rj = optimize!(mj, o; formulation=:jacobian, reduction=:project, numthreads=static(1))
        @test isconverged(rj)
        @test rj.bestcost <= rp.bestcost
    end

    # Immediate reduction (item 10 P-B): each eliminated variable reduced into the reduced system as soon as its costs are
    # assembled, against the dense formula, on a model with costs of retained variables only (a prior, links) and
    # eliminated blocks of 1 and of 3 dimensions, each seen by two retained ones
    @testset "immediate reduction, eliminated blocks of $N" for N in (1, 3)
        model = sizedmodel(N)
        f, fdf!, x0, H = optimvars(model; reduction=:project, numthreads=static(1))
        g = zeros(size(H, 1))
        c = fdf!(g, H, x0)
        full = deepcopy(model)
        _, fdfn!, _, _ = optimvars(full; reduction=:none, numthreads=static(1))
        n = 18 + 10N
        gf, Hf = zeros(n), zeros(n, n)
        cf = fdfn!(gf, Hf, model.variables) # the model holds the re-solved point; the poses are its first six variables
        Hf = Symmetric(Hf, :U)
        r = reduce(vcat, [3(k - 1) .+ (1:3) for k in f.retained])
        e = setdiff(1:n, r)
        @test c ≈ cf rtol=1e-12
        @test H ≈ Hf[r, r] - Hf[r, e] * (Hf[e, e] \ Hf[e, r]) rtol=1e-10
        @test g ≈ gf[r] - Hf[r, e] * (Hf[e, e] \ gf[e]) rtol=1e-8 atol=1e-12
        @test H == H'
    end

    # A sparse reduced system (improvements.md item 41): the upper triangle of :eliminate's pattern, handed to the optimizer
    # with both triangles; the same values as the dense one, to rounding (1 ulp was seen in entries of the diagonal blocks,
    # where the reduction's runs are shortest; not traced further)
    @testset "sparse reduced system as dense, eliminated blocks of $N, $T" for N in (1, 3), T in (Float64, Float32)
        model = sizedmodel(N)
        # A link from a later pose to an earlier one: a cost whose retained blocks come in the opposite order to the layout
        addcost!(model, SizedLink(model.variables[2] - model.variables[5], 5, 2))
        fd, fdfd!, x0, Hd = optimvars(deepcopy(model); reduction=:project, storage=:dense, numthreads=static(1), precision=T)
        fs, fdfs!, _, Hs = optimvars(deepcopy(model); reduction=:project, storage=:sparse, numthreads=static(1), precision=T)
        @test Hd isa Matrix{T} && Hs isa SparseMatrixCSC{T, Int}
        gd, gs = zeros(size(Hd, 1)), zeros(size(Hd, 1))
        @test fdfd!(gd, Hd, x0) == fdfs!(gs, Hs, x0)
        @test gs == gd
        @test Matrix(Hs) ≈ Hd rtol=8eps(T)
        @test issymmetric(Hs)
        # Its pattern is that of :eliminate's reduced system: only the pairs of retained variables that share a cost or an
        # eliminated variable are stored
        @test nnz(Hs) < length(Hd)
        # The linearization at the point already solved allocates nothing, as the dense one
        linallocs(fdf!, g, H, x) = (fdf!(g, H, x); @allocated fdf!(g, H, x))
        @test linallocs(fdfs!, gs, Hs, x0) == linallocs(fdfd!, gd, Hd, x0) == 0
    end

    # storage = :auto chooses as under :eliminate: from the predicted fill of the factor, and never dense above max_dense_bytes
    @testset "storage = :auto, the rule of :eliminate, max_dense_bytes = $bytes" for bytes in (NLLSModel.MAX_DENSE_BYTES, 1024)
        for model in (sizedmodel(3), expproblem(5))
            H = optimvars(deepcopy(model); reduction=:project, max_dense_bytes=bytes, numthreads=static(1))[4]
            He = optimvars(deepcopy(model); reduction=:eliminate, max_dense_bytes=bytes, numthreads=static(1))[4]
            @test (H isa SparseMatrixCSC) == !(He isa NLLSModel.BlockLinearSystems.SchurBlockHessian{Float64, Matrix{Float64}})
        end
        bytes == 1024 && @test optimvars(sizedmodel(3); reduction=:project, max_dense_bytes=bytes, numthreads=static(1))[4] isa SparseMatrixCSC
        bytes == 1024 && @test_throws "max_dense_bytes" optimvars(sizedmodel(3); reduction=:project, storage=:dense, max_dense_bytes=bytes)
    end

    # The linearization's memory does not grow with the number of eliminated variables (beyond the index of each model
    # variable's block, which every path keeps)
    @testset "the linearization keeps nothing per eliminated variable, $storage" for storage in (:dense, :sparse)
        lin(f) = Base.summarysize((f.systems, f.plan, f.eranges)) - Base.summarysize(f.plan.blockindices)
        small = optimvars(sizedmodel(3; nlms=10); reduction=:project, storage, numthreads=static(1))[1]
        large = optimvars(sizedmodel(3; nlms=1000); reduction=:project, storage, numthreads=static(1))[1]
        @test lin(small) == lin(large)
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

    # Every valid (formulation, reduction, storage, linsolver) gives the same undamped step in the retained variables, from
    # a point where the eliminated variables are solved for the retained ones (there `:project`'s reduced system is the
    # Schur complement of the full one); `:project` then re-solves the eliminated variables, so only the retained ones are
    # compared. One Gauss-Newton iteration on a well-conditioned problem.
    @testset "one step, every valid combination" begin
        start = sizedmodel(3)
        f, _, x0, _ = optimvars(start; reduction=:project, numthreads=static(1))
        f(x0) # the model holds the retained variables and the eliminated ones re-solved at them
        step(; formulation=:hessian, reduction, storage=:auto, linsolver) = begin
            m = deepcopy(start)
            r = optimize!(m, OptimizationOptions(; iterator=:newton, linsolver, maxiters=1); formulation, reduction, storage, numthreads=static(1))
            @test r.niterations == 1
            reduce(vcat, m.variables[f.retained] .- start.variables[f.retained])
        end
        ref = step(reduction=:none, storage=:dense, linsolver=:cholesky)
        @test norm(ref) > 1e-3 # a step to compare
        for (reduction, storage) in ((:none, :dense), (:none, :sparse), (:eliminate, :dense), (:eliminate, :sparse), (:project, :auto),
                (:project, :dense), (:project, :sparse)),
                linsolver in (:auto, :cholesky, :ldl)
            @testset ":hessian, $reduction, $storage, $linsolver" begin
                @test step(; reduction, storage, linsolver) ≈ ref rtol=1e-8
            end
        end
        for ((reduction, storage), (_, linsolvers)) in [collect(JACOBIAN_TABLE); (:project, :auto) => (Matrix{Float64}, (:auto, :qr, :lsmr))], linsolver in linsolvers
            @testset ":jacobian, $reduction, $storage, $linsolver" begin
                @test step(; formulation=:jacobian, reduction, storage, linsolver) ≈ ref rtol=(linsolver === :lsmr ? 1e-5 : 1e-8)
            end
        end
    end

    # The Jacobian path (item 10 P-C): each eliminated variable's rows reduced by QR and folded into a running triangular
    # factor R, the optimizer's Jacobian
    @testset "Jacobian path: R is a factor of the Hessian path's reduced system, blocks of $N, $T" for N in (1, 3), T in (Float64, Float32)
        model = sizedmodel(N)
        f, fdf!, x0, H = optimvars(deepcopy(model); reduction=:project, numthreads=static(1))
        g = zeros(size(H, 1))
        c = fdf!(g, H, x0)
        s = projectjacobian(deepcopy(model); precision=T)
        J, r = s.obj.J, zeros(size(H, 1) + 1)
        @test J isa Matrix{T} && size(J) == (size(H, 1) + 1, size(H, 1))
        @test s.f(r, J, s.x0) ≈ c rtol=1e-10
        tol = T === Float64 ? 1e-10 : 1e-4
        @test istriu(J)
        @test Float64.(J)' * J ≈ H rtol=tol
        @test Float64.(J)' * r ≈ g rtol=tol
        @test projectallocs_linearize(s.f) == 0
    end

    # Robust kernels (the Triggs correction, IRLS, a constant scale), costs of retained variables only and a fixed variable
    @testset "Jacobian path: robust kernels" begin
        model = robustproject()
        jac = deepcopy(model)
        s = projectjacobian(jac; unfixed=2:length(model.variables))
        J, r = s.obj.J, zeros(size(s.obj.J, 1))
        c = s.f(r, J, s.x0)
        @test c ≈ NLLSModel.cost(jac) rtol=1e-12 # the model holds the re-solved point
        # Against the whole Jacobian at that point, its eliminated columns projected out
        _, _, resjac!, x, Jf = optimvars_nls(jac; unfixed=2:length(model.variables), reduction=:none, storage=:dense, numthreads=static(1))
        rf = zeros(size(Jf, 1))
        @test resjac!(rf, Jf, x) ≈ c rtol=1e-12
        nr = size(J, 2)
        A, B = Jf[:, 1:nr], Jf[:, nr+1:end]
        P = I - B * pinv(B)
        @test J' * J ≈ A' * P * A rtol=1e-9
        @test J' * r ≈ A' * P * rf atol=1e-9 * norm(A) * norm(rf)
        @test norm(r) ≈ norm(P * rf) rtol=1e-9
    end

    @testset "Jacobian path: the optimum of the others, $it, $linsolver" for it in (:levenbergmarquardt, :dogleg), linsolver in (:auto, :qr, :lsmr)
        o = OptimizationOptions(iterator=it, maxiters=100)
        mh, mj, me = expproblem(40), expproblem(40), expproblem(40)
        rh = optimize!(mh, o; reduction=:project, numthreads=static(1))
        re = optimize!(me, o; formulation=:jacobian, reduction=:eliminate, numthreads=static(1))
        rj = optimize!(mj, OptimizationOptions(iterator=it, maxiters=100, linsolver=linsolver); formulation=:jacobian, reduction=:project, numthreads=static(1))
        @test rj.bestcost ≈ rh.bestcost rtol=1e-9
        @test rj.bestcost ≈ re.bestcost rtol=1e-9
        @test mj.variables[1] ≈ mh.variables[1] rtol=1e-6
        @test NLLSModel.cost(mj) ≈ rj.bestcost rtol=1e-12
    end

    @testset "Jacobian path: nothing kept per eliminated variable, and a ModelWorkspace" begin
        lin(nlms) = (f = projectjacobian(sizedmodel(3; nlms)).f; Base.summarysize((f.systems, f.plan, f.eranges)) - Base.summarysize(f.plan.blockindices))
        # (multiples of the number of poses, so that each is seen alike)
        @test lin(12) == lin(1200)
        o = OptimizationOptions(maxiters=100)
        ref, model = expproblem(20), expproblem(20)
        rref = optimize!(ref, o; formulation=:jacobian, reduction=:project, numthreads=static(1))
        ws = ModelWorkspace(model, o; formulation=:jacobian, reduction=:project, numthreads=static(1))
        for _ in 1:2
            copyto!(model.variables, expproblem(20).variables)
            r = optimize!(model, o; formulation=:jacobian, reduction=:project, numthreads=static(1), workspace=ws)
            @test model.variables == ref.variables && r.bestcost == rref.bestcost
        end
    end

    @testset "refused where it cannot work" begin
        model = expproblem(3)
        @test_throws "needs more than one unfixed variable" optimvars(model; reduction=:project, unfixed=1)
        @test_throws "Jacobian path" optimvars_nls(model; reduction=:project)
        for linsolver in (:cholesky, :ldl) # they would form the normal equations
            o = OptimizationOptions(; linsolver)
            @test_throws "work on the reduced Jacobian" optimize!(deepcopy(model), o; formulation=:jacobian, reduction=:project)
            @test_throws "work on the reduced Jacobian" ModelWorkspace(model, o; formulation=:jacobian, reduction=:project)
        end
        @test_throws "storage = :sparse" optimize!(deepcopy(model); formulation=:jacobian, reduction=:project, storage=:sparse)
        @test_throws "residual rows" optimize!(underdetermined(); formulation=:jacobian, reduction=:project)
        @test_throws "plain Jacobian" flat_optimvars_nls(model; reduction=:project)
        @test_throws ":blocksparse" optimvars(model; reduction=:project, storage=:blocksparse)
        @test_throws "residual rows" optimvars(underdetermined(); reduction=:project)
        @test_throws "expected :auto, :none, :eliminate or :project" optimvars(model; reduction=:projection)
        @test_throws "Bipartite" optimvars(coupledeliminated(); reduction=:project)
    end

    # A linearization that fails at the re-solved point: a rate that is not finite makes every eliminated block not
    # finite, which neither path's pseudo-inverse fallback can reduce, and the error says why for each path
    @testset "a block that cannot be reduced" begin
        model = expproblem(3)
        model.variables[1] = SVector(NaN, 1.0)
        o = OptimizationOptions(maxiters=3)
        @test_throws "Hessian block is indefinite or not finite" optimize!(deepcopy(model), o; reduction=:project, numthreads=static(1))
        @test_throws "Jacobian is not finite" optimize!(deepcopy(model), o; formulation=:jacobian, reduction=:project, numthreads=static(1))
    end

    # As on the Jacobian path without projection (nls_interface.jl), with the first cost's derivative reported
    @testset "Jacobian path: a robust kernel with a negative derivative" begin
        plain = expproblem(3)
        model = Model(eltype(plain.variables), RobustWrapper{ExpRows{4}, MockClampingKernel})
        foreach(v -> addvariable!(model, v), plain.variables)
        for (r, dc) in zip(only(values(plain.costs)), (1.0, -0.1, -0.2))
            addcost!(model, RobustWrapper(r, MockClampingKernel(dc)))
        end
        err = try optimize!(model; formulation=:jacobian, reduction=:project, numthreads=static(1)); nothing catch e; e end
        @test err isa DomainError && err.val == -0.1
    end
end
