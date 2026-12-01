using NLLSModel, SecondOrderOptimization, Test

# The workloads run while the package and its extension are precompiled, which coverage does not see; this runs them
@testset "precompile workloads" begin
    @test isnothing(NLLSModel.precompile_workload())
    ext = Base.get_extension(NLLSModel, :SecondOrderOptimizationExt)
    @test isnothing(ext.precompile_optimize())
end
