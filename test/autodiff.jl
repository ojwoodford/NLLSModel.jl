using NLLSModel, Test, Static, StaticArrays, Random, LinearAlgebra
import ForwardDiff

include("fixtures/loader.jl")
fixture("allocations", "autodiff")

# Autodiff of a cost whose sizes are all static but whose Jacobian is above MAX_STATIC_JAC (so not built as a static
# matrix): the Jacobian is exact and nothing allocates per call, with fewer and with more inputs than ForwardDiff's
# default chunk (12).

@testset "autodiff.jl" begin
    rng = MersenneTwister(4)
    # (rows, size of x, size of y): 12 inputs, 13 inputs, and the most a static evaluation takes (MAX_STATIC_VAR)
    @testset "static sizes, Jacobian above MAX_STATIC_JAC: $M × ($N1 + $N2)" for (M, N1, N2) in ((12, 3, 9), (10, 3, 10), (8, 32, 32))
        @test M * (N1 + N2) > NLLSModel.MAX_STATIC_JAC && N1 + N2 <= NLLSModel.MAX_STATIC_VAR
        cost = WideLinear{N1, N2}(randn(rng, SMatrix{M, N1 + N2, Float64}), randn(rng, SVector{M, Float64}))
        x, y = randn(rng, SVector{N1, Float64}), randn(rng, SVector{N2, Float64})
        res, jac = computeresjac(static(3), cost, x, y)
        @test jac == cost.A
        @test res ≈ cost.A * vcat(x, y) - cost.b
        # Only y unfixed
        res2, jac2 = computeresjac(static(2), cost, x, y)
        @test jac2 == cost.A[:, N1+1:end] && res2 ≈ res
        # Nothing allocates per call: the Jacobian, and the cost, gradient and Hessian built from it
        @test allocs_warm(computeresjac, static(3), cost, x, y) == 0
        @test allocs_warm(NLLSModel.computerescostgradhess, static(6), cost, NoRobust(), (x, y)) == 0
    end
    # A residual or cost without Base.eltype: an ArgumentError on each autodiff path (AN8)
    eltypemsg(f) = try f(); "no error" catch e; e isa ArgumentError ? e.msg : "not an ArgumentError: $(typeof(e))" end
    for (path, r, x) in (("static", NoEltype(static(2)), SVector(1.0, 2.0)),
                         ("wide", NoEltype(static(60)), randn(rng, SVector{60, Float64})),
                         ("dynamic", NoEltype(2), [1.0, 2.0]))
        @testset "computeresjac, $path" begin
            @test occursin("Define Base.eltype()", eltypemsg(() -> computeresjac(static(1), r, x)))
        end
    end
    @test occursin("Define Base.eltype()", eltypemsg(() -> NLLSModel.computecostgradhess(static(1), NoEltypeCost(), [1.0, 2.0])))
end

# Run-time sizes: ForwardDiff with a fixed chunk (DYNAMIC_AD_CHUNK) and the input padded to it, so the path is inferred,
# with no dispatch at run time. Exact for fewer, as many and more variables than the chunk, on the Jacobian and scalar
# residual (gradient) paths; and the Hessian of a general cost (ForwardDiff's own chunk, cached: one dispatch per call).
@testset "autodiff.jl, run-time sizes" begin
    rng = MersenneTwister(5)
    J(f, x) = ForwardDiff.jacobian(f, x)
    @testset "n = $n" for n in 1:2 * NLLSModel.DYNAMIC_AD_CHUNK + 1
        x = randn(rng, n)
        # Jacobian of a residual vector
        r = RtRes(n)
        res, jac = @inferred computeresjac(static(1), r, x)
        @test res isa Vector{Float64} && jac isa Matrix{Float64} && size(jac) == (n, n)
        @test res ≈ computeresidual(r, x)
        @test jac ≈ J(y -> computeresidual(r, y), x)
        # Gradient of a scalar residual
        v, g = @inferred computeresjac(static(1), RtScalar(), x)
        @test v ≈ computeresidual(RtScalar(), x)
        @test g isa Adjoint{Float64, Vector{Float64}} && size(g) == (1, n)
        @test vec(g) ≈ ForwardDiff.gradient(y -> computeresidual(RtScalar(), y), x)
        # Cost, gradient and Hessian of a general cost
        fc = y -> NLLSModel.computecost(RtCost(), y)
        c, gc, H = @inferred NLLSModel.computecostgradhess(static(1), RtCost(), x)
        @test gc isa Vector{Float64} && H isa Matrix{Float64} && size(H) == (n, n)
        @test c ≈ fc(x) && gc ≈ ForwardDiff.gradient(fc, x) && H ≈ ForwardDiff.hessian(fc, x)
        # A second call (the cached buffers) at another point
        x2 = randn(rng, n)
        _, jac2 = computeresjac(static(1), r, x2)
        @test jac2 ≈ J(y -> computeresidual(r, y), x2)
        _, g2 = computeresjac(static(1), RtScalar(), x2)
        @test vec(g2) ≈ ForwardDiff.gradient(y -> computeresidual(RtScalar(), y), x2)
        _, _, H2 = NLLSModel.computecostgradhess(static(1), RtCost(), x2)
        @test H2 ≈ ForwardDiff.hessian(fc, x2)
    end
    # No dispatch at run time: in the entry points and in the calls they make to differentiate
    x = randn(rng, 3)
    for (r, vars) in ((RtRes(3), (x,)), (RtScalar(), (x,)), (RtLen{false}(), (1.0, 2.0)), (RtLen{true}(), (1.0, 2.0)))
        flags = static((1 << length(vars)) - 1)
        @test dynamiccalls(NLLSModel.computeresjacdynamic, Tuple{typeof(flags), typeof(r), typeof(vars)}) == 0
        f = NLLSModel.bindleadingargs(NLLSModel.computeresjachelper, flags, r, vars)
        @test dynamiccalls(NLLSModel.dynamicjacobian!, Tuple{typeof(f), NLLSModel.bufferstype(NLLSModel.makejacbuffers, f, Float64)}) == 0
        @test dynamiccalls(NLLSModel.dynamicgradient!, Tuple{typeof(f), NLLSModel.bufferstype(NLLSModel.makegradbuffers, f, Float64)}) == 0
    end
    # The Hessian path dispatches once at run time, on the cached buffers' type; nothing inside
    fc = NLLSModel.bindleadingargs(NLLSModel.computegradhesshelper, static(1), RtCost(), (x,))
    @test dynamiccalls(NLLSModel.dynamichessian!, Tuple{typeof(fc), typeof(NLLSModel.makehessbuffers(fc, Float64, 3))}) == 0
    # Nothing allocates per call once the buffers exist, when the residual and the variables' update allocate nothing
    @test allocs_warm(computeresjac, static(3), RtLen{false}(), 1.0, 2.0) == 0
    @test allocs_warm(computeresjac, static(3), RtLen{true}(), 1.0, 2.0) == 0
    @test allocs_warm(computeresjac, static(2), RtLen{false}(), 1.0, 2.0) == 0
    res, jac = computeresjac(static(3), RtLen{false}(), 1.5, 2.0)
    @test res == [3.0, -2.5] && jac == [2.0 1.5; 1.0 -4.0]
    v, g = computeresjac(static(3), RtLen{true}(), 1.5, 2.0)
    @test v == -1.0 && g == [2.0 -2.5]
end
