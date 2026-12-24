using NLLSModel, Test, Static, StaticArrays, LinearAlgebra
using SecondOrderOptimization
include("fixtures/loader.jl")
fixture("constanthessian")

# The gradient alone on several threads (src/staticfold.jl): each task's copy holds a gradient, and only gradients are summed
@testset "constanthessian_threaded.jl, $T, $n tasks" for T in (Float64, Float32), n in (2, 3, 4)
    model = ch_model(ch_costs(true, 5000), [CHDynamic{true}(ch_jac(MersenneTwister(3), 9)) for _ in 1:50])
    x0 = model.variables[1]
    f, fdf!, _, H = optimvars(model; unfixed = 1, numthreads = static(n), min_work = 1, precision = T)
    @test (fdf!.linsystem isa NLLSModel.LinearSystemShared) == (Threads.nthreads() > 1)
    fold = NLLSModel.SingleVarValueFold(fdf!)
    c, g, H1 = fold(x0)
    systems = fdf!.linsystem isa NLLSModel.LinearSystemShared ? fdf!.linsystem.ls : [fdf!.linsystem.ls]
    before = [copy(ls.A) for ls in systems]
    c1, g1 = fold(x0, nothing)
    @test isapprox(c1, c; rtol = 1e-13) && isapprox(g1, g; rtol = 1e-12)
    @test all(isequal.(before, [ls.A for ls in systems]))   # no copy's Hessian is touched
    # A solve, against one on one thread
    options = OptimizationOptions(iterator = :dogleg)
    r = optimize!(model, options; unfixed = 1, numthreads = static(n), min_work = 1, precision = T)
    one = ch_model(ch_costs(false, 5000), [CHDynamic{false}(ch_jac(MersenneTwister(3), 9)) for _ in 1:50])
    s = optimize!(one, options; unfixed = 1, numthreads = static(1), precision = T)
    @test isapprox(model.variables[1], one.variables[1]; rtol = 1e-9) && abs(r.niterations - s.niterations) <= 1
end
