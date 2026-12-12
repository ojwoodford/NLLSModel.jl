using NLLSModel, StaticArrays, Static, Test
include("fixtures/loader.jl")
fixture("staticfold", "robustfit", "problemapi")

# A cost's variables read from the model by its declaration (src/costvars.jl): the tuple, the held-out variable at each
# position, the adaptive kernel's hook, and what addcost! rejects. The held-out fold and cost are in staticfold.jl.
@testset "costvars.jl" begin
    @testset "the tuple, and one variable held out" begin
        V = SVector{3, Float64}
        model = depsmodel(4, 4)[1]
        vars = model.variables
        cost = SFDeps{4, V}(SVector(3, 1, 4, 2), 0.5)
        @test NLLSModel.vartypes(typeof(cost)) === NTuple{4, V}
        @test (@inferred NLLSModel.costvars(cost, vars)) === (vars[3], vars[1], vars[4], vars[2])
        x = V(7, 8, 9)
        for unfixed in 1:4
            held = NLLSModel.HeldVars(vars, x, unfixed)
            position = NLLSModel.heldposition(NLLSModel.varindices(cost), unfixed)
            @test position == findfirst(==(unfixed), cost.vi)
            expected = ntuple(i -> cost.vi[i] == unfixed ? x : vars[cost.vi[i]], 4)
            @test (@inferred NLLSModel.costvars(cost, held, static(position))) === expected
            @test NLLSModel.computecost(held, cost) === NLLSModel.computecost(cost, expected...)
        end
        @test NLLSModel.costvars(cost, NLLSModel.HeldVars(vars, x, 2), static(0)) === NLLSModel.costvars(cost, vars)
        # A cost that does not depend on the held variable, and a scalar index
        @test NLLSModel.heldposition(SVector(3, 1), 2) == 0
        @test NLLSModel.heldposition(5, 5) == 1 && NLLSModel.heldposition(5, 4) == 0
    end

    @testset "an adaptive residual's kernel passes through adaptivekernel" begin
        K = typeof(GaussianPlusUniform(1.0, 0.9, static(2); volume = 100.0))
        kernel = GaussianPlusUniform(1.0, 0.9, static(2); volume = 100.0)
        vars = Union{K, SVector{2, Float64}}[kernel, SVector(0.1, 0.2)]
        r = PairVolumeAdaptive{K}(SVector(0.0, 0.0), log(7.0), SVector(1, 2))
        @test NLLSModel.costvars(r, vars) === (withlogvolume(kernel, log(7.0)), vars[2])
        # Held out, the kernel still passes through it
        other = GaussianPlusUniform(2.0, 0.5, static(2); volume = 100.0)
        @test NLLSModel.costvars(r, NLLSModel.HeldVars(vars, other, 1), static(1)) === (withlogvolume(other, log(7.0)), vars[2])
        # The default returns the kernel
        @test NLLSModel.adaptivekernel(SFAdaptive(SVector(0.0, 0.0), 2), kernel) === kernel
    end

    @testset "what addcost! rejects" begin
        msg(f) = try f(); "no error" catch e; e isa ArgumentError ? e.msg : "not an ArgumentError: $(typeof(e))" end
        V = SVector{3, Float64}
        newmodel(C) = (m = Model(Union{V, Float64}, C); addvariable!(m, V(1, 2, 3)); addvariable!(m, 1.0); m)
        # No declaration
        @test occursin("vartypes", msg(() -> addcost!(newmodel(NoTypes), NoTypes())))
        # A declared type that is not the variable's
        m = msg(() -> addcost!(newmodel(SFDeps{2, V}), SFDeps{2, V}(SVector(1, 2), 0.0)))
        @test occursin("vartypes", m) && occursin("Float64", m)
        # An index the model does not have
        @test occursin("varindices", msg(() -> addcost!(newmodel(SFDeps{2, V}), SFDeps{2, V}(SVector(1, 3), 0.0))))
        # A variable declared as Any is accepted
        model = newmodel(AnyTyped)
        addcost!(model, AnyTyped())
        @test NLLSModel.cost(model) == 0.5
    end
end
