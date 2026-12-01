# Precompile workload (improvements.md items 3 and 37): optimize! on the models of NLLSModel's own workload
# (`precompile_cases`), on the Hessian and, where the case allows, the Jacobian path, one thread. NLLSModel's workload has
# already cached what those models need before an optimizer; what this compiles is the extension's own code and
# SecondOrderOptimization's code specialized on NLLSModel's objectives.
function precompile_optimize()
    options = OptimizationOptions(maxiters = 3)
    for (builder, keywords, jacobian) in precompile_cases()
        optimize!(builder(), options; formulation = :hessian, numthreads = static(1), keywords...)
        jacobian && optimize!(builder(), options; formulation = :jacobian, numthreads = static(1), keywords...)
    end
    return nothing
end

@setup_workload begin
    @compile_workload precompile_optimize()
end
