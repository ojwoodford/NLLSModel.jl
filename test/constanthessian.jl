using NLLSModel, Test, Static, StaticArrays, LinearAlgebra
using SecondOrderOptimization
include("fixtures/loader.jl")
fixture("constanthessian")

# The traits `hasconstantjacobian` and `hasconstanthessian`, the model's property (src/constanthessian.jl), and solves
# whose Hessian is formed once: against the same solve of types that do not declare it.
ch_property(model) = NLLSModel.constanthessian(model.costs)
ch_solve_allocs(model, options, workspace, x0) = (model.variables[1] = x0; @allocated optimize!(model, options; unfixed = 1, numthreads = static(1), workspace))

ch_gradient_allocs(fdf!, g, x) = @allocated fdf!(g, nothing, x)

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
        # Whatever the order of the types: a type that depends on a height leaves the answer to the values (called through
        # a barrier, as the compiler otherwise folds the call away)
        both(a, b) = Base.inferencebarrier(NLLSModel.bothconstant)(a, b)
        @test both(nothing, static(true)) === both(static(true), nothing) === both(nothing, nothing) === nothing
        @test both(nothing, static(false)) === both(static(false), nothing) === static(false)
        for others in ((undeclared,), (huber,), (undeclared[1:0],), (scaled, undeclared))
            @test (@inferred ch_property(ch_model(declared, others...))) === static(false)
        end
        # An empty vector of a declared type does not count against it; a model of no cost type has nothing to declare
        @test ch_property(ch_model(declared, scaled[1:0])) === true && ch_property(ch_model(declared[1:0])) === static(true)
        @test ch_property(Model(CH_V, Union{})) === static(false)
        # The objective: declared, undeclared, and declared too for several variables, dense or sparse, but not where
        # variables are eliminated
        @test ch_objective(ch_model(declared)).constanthessian === static(true)
        @test ch_objective(ch_model(undeclared)).constanthessian === static(false)
        for costs in (declared, undeclared)
            setup = optimvars(ch_model(costs); unfixed = 1, numthreads = static(1))
            @test (@inferred CHExt.HessianSetupThen(identity)(setup...)).obj isa HessianObjective
        end
        for (_, build, kw) in CH_SYSTEMS, D in (true, false)
            @test NLLSModel.constanthessian(optimvars(build(D); kw...)[2]) === static(D)
        end
        eliminated = ch_chain(true)
        reduced = optimvars(eliminated; reduction = :eliminate, eliminate = [i % 5 == 0 for i in 1:20])[2]
        @test NLLSModel.constanthessian(reduced) === static(false)
        # Nor where the model's property is handed over (`optimizesingles!`): it is used only for a system that can use it
        whole = optimvars(ch_chain(true); reduction = :none)[2]
        @test NLLSModel.constanthessian(reduced, static(true)) === static(false) && NLLSModel.constanthessian(whole, static(true)) === static(true)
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

    # The systems that are not static: a dynamic single variable's, and the dense and the sparse one of several variables
    @testset "the gradient alone: $name, $T" for (name, build, kw) in CH_SYSTEMS, T in (Float64, Float32)
        model = build(true)
        f, fdf!, x0, H = optimvars(model; numthreads = static(1), precision = T, kw...)
        n = isnothing(H) ? sum(length, x0) : size(H, 1)
        H = isnothing(H) ? zeros(n, n) : H
        g = zeros(n)
        c = fdf!(g, H, x0)
        kept = copy(H)
        g1 = fill(NaN, n)
        @test isapprox(fdf!(g1, nothing, x0), c; rtol = 1e-14) && isapprox(g1, g; rtol = 1e-13)
        g2 = view(fill(NaN, n + 1), 2:n+1)      # not the system's own type of gradient
        @test isapprox(fdf!(g2, nothing, x0), c; rtol = 1e-14) && isapprox(g2, g; rtol = 1e-13)
        @test isequal(H, kept)
    end

    @testset "a solve: $name, :$it, $T" for (name, build, kw) in CH_SYSTEMS, it in (:newton, :dogleg, :levenbergmarquardt), T in (Float64, Float32)
        options = OptimizationOptions(iterator = it)
        solve(model; workspace = nothing) = optimize!(model, options; numthreads = static(1), precision = T, workspace, kw...)
        a, b = build(true), build(false)
        x0 = deepcopy(a.variables)
        r, s = solve(a), solve(b)
        @test isapprox(ch_flat(a.variables), ch_flat(b.variables); rtol = 1e-6) && r.niterations > 2 && abs(r.niterations - s.niterations) <= 1
        # One workspace, and another Hessian between two solves
        ws = ModelWorkspace(a, options; numthreads = static(1), precision = T, kw...)
        @test ws.setup.obj.constanthessian === static(true)
        for seed in (1, 5, 1)
            other = build(true; seed)
            foreach((d, o) -> d .= o, values(a.costs), values(other.costs))
            a.variables .= deepcopy(x0)
            r = solve(a; workspace = ws)
            s = solve(other)
            @test isequal(a.variables, other.variables) && ch_counts(r) == ch_counts(s)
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
        # The gradient alone allocates nothing for the dense and sparse systems of several variables
        for (name, build, kw) in CH_SYSTEMS[2:5]
            f, fdf!, x0, H = optimvars(build(true); numthreads = static(1), kw...)
            g = zeros(sum(length, x0))
            ch_gradient_allocs(fdf!, g, x0)
            @test ch_gradient_allocs(fdf!, g, x0) == 0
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
        # Variables of a run-time length
        function longsingles(D)
            model = Model(Vector{Float64}, CHLong{D})
            for i in 1:6
                addvariable!(model, ch_longtruth(5) .+ i / 4)
            end
            rng = MersenneTwister(11)
            for i in 1:6, _ in 1:4
                J = randn(rng, 4, 5)
                addcost!(model, CHLong{D}(J, ch_bend(J * ch_longtruth(5)), i))
            end
            return model
        end
        a, b = longsingles(true), longsingles(false)
        r = optimizesingles!(a, OptimizationOptions(iterator = :dogleg), 1:6; numthreads = static(threads))
        s = optimizesingles!(b, OptimizationOptions(iterator = :dogleg), 1:6; numthreads = static(threads))
        @test all(isapprox.(a.variables, b.variables; rtol = 1e-6)) && abs(r.niterations - s.niterations) <= 1
        # Two variables in a cost: with one held, the other's Hessian is constant too
        pairs(D) = (rng = MersenneTwister(9); ch_model([CHPair{D}(SMatrix{2, 3}(ch_jac(rng, 2)), SMatrix{2, 3}(ch_jac(rng, 2)), randn(rng, SVector{2}), SVector(1, 2)) for _ in 1:20];
            vars = [CH_V(1, 2, 3), CH_V(-1, 0, 1)]))
        a, b = pairs(true), pairs(false)
        optimizesingles!(a, OptimizationOptions(), [2, 1]; numthreads = static(threads))
        optimizesingles!(b, OptimizationOptions(), [2, 1]; numthreads = static(threads))
        @test all(isapprox.(a.variables, b.variables; rtol = 1e-6))
    end
end
