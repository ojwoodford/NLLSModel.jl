using NLLSModel, Aqua, Test

@testset "Aqua" begin
    Aqua.test_all(NLLSModel)
end
