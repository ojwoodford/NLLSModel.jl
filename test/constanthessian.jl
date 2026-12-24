using NLLSModel, Test, Static, StaticArrays, LinearAlgebra
using SecondOrderOptimization
include("fixtures/loader.jl")
fixture("constanthessian")

# The traits `hasconstantjacobian` and `hasconstanthessian`, the model's property (src/constanthessian.jl), and solves
# whose Hessian is formed once: against the same solve of types that do not declare it.
ch_property(model) = NLLSModel.constanthessian(model.costs)
ch_solve_allocs(model, options, workspace, x0) = (model.variables[1] = x0; @allocated optimize!(model, options; unfixed = 1, numthreads = static(1), workspace))

@testset "constanthessian.jl" begin
    J = SMatrix{2, 3}(0.4, 0.1, -0.3, 1.0, 0.2, 0.5)
    @testset "the traits" begin
        r = CHStatic{true}(J)
        @test hasconstantjacobian(typeof(r)) && !hasconstantjacobian(CHStatic{false, NoRobust}) && !hasconstantjacobian(AbstractResidual)
        @test (@inferred hasconstanthessian(r)) === static(true)
        @test (@inferred hasconstanthessian(CHStatic{false}(J))) === static(false)
        # The kernel: one that weights every residual alike keeps it, a scaled one if its height is one `islinearkernel` takes
        scaled(h, k = NoRobust()) = CHStatic{true}(J, 1, Scaled(k, h))
        @test dynamic(hasconstanthessian(scaled(2.0))) && dynamic(hasconstanthessian(scaled(1.5, Scaled(NoRobust(), 2.0))))
        @test !dynamic(hasconstanthessian(scaled(Inf))) && !dynamic(hasconstanthessian(scaled(-1.0)))
        @test hasconstanthessian(CHStatic{true}(J, 1, HuberKernel(1.0))) === static(false)
        @test hasconstanthessian(scaled(2.0, HuberKernel(1.0))) === static(false)
        @test hasconstanthessian(CHAdaptive()) === static(false)
        @test hasconstanthessian(CHQuadratic{true}(ch_spd)) === static(true) && hasconstanthessian(CHQuadratic{false}(ch_spd)) === static(false)
    end

    @testset "the model's property" begin
        for (name, build) in CH_MODELS
            @test dynamic(ch_property(build(true))) && ch_property(build(false)) === static(false)
        end
        # Known at compile time, unless it depends on a height; one type that does not declare it turns it off, also when it
        # has no cost, or the others' depend on values
        declared, undeclared, huber = ch_costs(true, 3), ch_costs(false, 2), ch_costs(true, 2, HuberKernel(1.0))
        scaled = ch_costs(true, 3, Scaled(NoRobust(), 2.0))
        @test (@inferred ch_property(ch_model(declared))) === static(true)
        @test (@inferred ch_property(ch_model(scaled))) === true
        @test (@inferred ch_property(ch_model(declared, scaled))) === true
        for others in ((undeclared,), (huber,), (undeclared[1:0],), (scaled, undeclared))
            @test (@inferred ch_property(ch_model(declared, others...))) === static(false)
        end
        # An empty vector of a declared type does not count against it; a model of no cost type has nothing to declare
        @test ch_property(ch_model(declared, scaled[1:0])) === true && ch_property(ch_model(declared[1:0])) === static(true)
        @test ch_property(Model(CH_V, Union{})) === static(false)
        # The objective: declared, undeclared, and undeclared again where the system is not a static single-variable one
        @test ch_objective(ch_model(declared)).constanthessian === static(true)
        @test ch_objective(ch_model(undeclared)).constanthessian === static(false)
        for costs in (declared, undeclared)
            setup = optimvars(ch_model(costs); unfixed = 1, numthreads = static(1))
            @test (@inferred CHExt.HessianSetupThen(identity)(setup...)).obj isa HessianObjective
        end
        two = ch_model(declared; vars = [CH_TRUTH, CH_TRUTH])
        @test NLLSModel.constanthessian(optimvars(two)[2]) === static(false)
    end

    @testset "the gradient alone: $name, $T" for (name, build) in CH_MODELS, T in (Float64, Float32)
        model = build(true)
        f, fdf!, x0, H = optimvars(model; unfixed = 1, numthreads = static(1), precision = T)
        fold = NLLSModel.SingleVarValueFold(fdf!)
        c, g, _ = fold(x0)
        c1, g1 = @inferred fold(x0, nothing)
        # To rounding: a residual's muladds may be fused differently in the two (as in staticfold.jl)
        @test isapprox(c1, c; rtol = 1e-14) && g1 isa SVector{3, Float64} && isapprox(g1, g; rtol = 1e-13)
        g2 = zeros(MVector{3, Float64})
        @test isapprox(fdf!(g2, nothing, x0), c; rtol = 1e-14) && isapprox(g2, g; rtol = 1e-13)
    end

    @testset "a solve: $name, :$it, $T" for (name, build) in CH_MODELS, it in (:newton, :dogleg, :levenbergmarquardt), T in (Float64, Float32)
        options = OptimizationOptions(iterator = it)
        solved(D; workspace = nothing, model = build(D)) =
            (r = optimize!(model, options; unfixed = 1, numthreads = static(1), precision = T, workspace); (model.variables[1], r))
        x, r = solved(true)
        y, s = solved(false)
        @test isapprox(x, y; rtol = 1e-10) && isapprox(x, CH_TRUTH; rtol = 1e-5) && r.niterations > 2
        @test abs(r.niterations - s.niterations) <= 1
        # With a workspace: the same solve twice
        model = build(true)
        x0 = model.variables[1]
        ws = ModelWorkspace(model, options; unfixed = 1, numthreads = static(1), precision = T)
        for _ in 1:2
            model.variables[1] = x0
            xw, rw = solved(true; workspace = ws, model)
            @test xw == x && ch_counts(rw) == ch_counts(r)
        end
    end

    @testset "allocation" begin
        for (name, build) in CH_MODELS[[2, 4, 5]], it in (:dogleg, :levenbergmarquardt)
            model, options = build(true), OptimizationOptions(iterator = it)
            ws = ModelWorkspace(model, options; unfixed = 1, numthreads = static(1))
            x0 = model.variables[1]
            ch_solve_allocs(model, options, ws, x0)
            @test ch_solve_allocs(model, options, ws, x0) == 0
        end
    end

    @testset "another Hessian on the same workspace" begin
        options = OptimizationOptions(iterator = :dogleg)
        model = ch_model(ch_costs(true, 40))
        x0 = model.variables[1]
        ws = ModelWorkspace(model, options; unfixed = 1, numthreads = static(1))
        for seed in (1, 2, 1, 3)
            model.costs.data[1] .= ch_costs(true, 40; seed)
            model.variables[1] = x0
            r = optimize!(model, options; unfixed = 1, numthreads = static(1), workspace = ws)
            fresh = ch_model(ch_costs(true, 40; seed))
            s = optimize!(fresh, options; unfixed = 1, numthreads = static(1))
            @test model.variables[1] == fresh.variables[1] && ch_counts(r) == ch_counts(s)
        end
    end

    # The property can depend on a kernel's height, which a caller may change between two solves
    @testset "a height made non-finite is noticed" begin
        model = ch_model(ch_costs(true, 4, Scaled(NoRobust(), 2.0)))
        keywords = ch_keywords()
        key = NLLSModel.setupkey(model, keywords)
        @test NLLSModel.keymatches(key, model, keywords)
        costs = model.costs.data[1]
        costs[2] = CHStatic{true}(costs[2].J, 1, Scaled(NoRobust(), Inf))
        @test !NLLSModel.keymatches(key, model, keywords) && ch_property(model) === false
        # and through a solve: a workspace meeting the change builds the setup again
        options = OptimizationOptions(iterator = :dogleg)
        model = ch_model(ch_costs(true, 4, Scaled(NoRobust(), 2.0)))
        ws = ModelWorkspace()
        optimize!(model, options; unfixed = 1, numthreads = static(1), workspace = ws)
        @test ws.setup.obj.constanthessian === static(true)
        model.costs.data[1][2] = CHStatic{true}(costs[2].J, 1, Scaled(NoRobust(), Inf))
        optimize!(model, options; unfixed = 1, numthreads = static(1), workspace = ws)
        @test ws.setup.obj.constanthessian === static(false)
    end

    @testset "optimizesingles!, $threads thread(s)" for threads in (1, 2)
        function singles(D)
            rng = MersenneTwister(7)
            vars = [CH_TRUTH + 2 * randn(rng, CH_V) for _ in 1:8]
            costs = [CHStatic{D}(SMatrix{2, 3}(ch_jac(rng, 2)), i) for i in 1:8 for _ in 1:12]
            return ch_model(costs; vars)
        end
        for it in (:dogleg, :levenbergmarquardt)
            a, b = singles(true), singles(false)
            options = OptimizationOptions(iterator = it)
            r = optimizesingles!(a, options, 1:8; numthreads = static(threads))
            s = optimizesingles!(b, options, 1:8; numthreads = static(threads))
            @test all(isapprox.(a.variables, b.variables; rtol = 1e-10)) && all(isapprox.(a.variables, Ref(CH_TRUTH); rtol = 1e-5))
            @test abs(r.niterations - s.niterations) <= 1
        end
        # Two variables in a cost: with one held, the other's Hessian is constant too
        pairs(D) = (rng = MersenneTwister(9); ch_model([CHPair{D}(SMatrix{2, 3}(ch_jac(rng, 2)), SMatrix{2, 3}(ch_jac(rng, 2)), randn(rng, SVector{2}), SVector(1, 2)) for _ in 1:20];
            vars = [CH_V(1, 2, 3), CH_V(-1, 0, 1)]))
        a, b = pairs(true), pairs(false)
        optimizesingles!(a, OptimizationOptions(), [2, 1]; numthreads = static(threads))
        optimizesingles!(b, OptimizationOptions(), [2, 1]; numthreads = static(threads))
        @test all(isapprox.(a.variables, b.variables; rtol = 1e-6))
    end
end
