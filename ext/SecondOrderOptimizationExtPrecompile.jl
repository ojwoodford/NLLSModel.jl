# Precompile workload (improvements.md items 3 and 37): optimize! on the models of NLLSModel's own workload
# (`precompile_cases`), on the Hessian and, where the case allows, the Jacobian path, one thread. NLLSModel's workload has
# already cached what those models need before an optimizer; what this compiles is the extension's own code and
# SecondOrderOptimization's code specialized on NLLSModel's objectives.
# Each case is run through a barrier: the cases are of different types, so a call in the loop was inferred for abstract
# types, compiling the whole optimizer for them too (invalidated whenever a package adds a method to a function of Base);
# called at run time, each case compiles its own concrete instances, which is what the workload is for.
function precompile_optimize()
    options = OptimizationOptions(maxiters = 3)
    for (builder, keywords, jacobian) in precompile_cases()
        NLLSModel.barrier(precompile_case, builder(), options, keywords, :hessian)
        jacobian && NLLSModel.barrier(precompile_case, builder(), options, keywords, :jacobian)
    end
    return nothing
end
precompile_case(model, options, keywords, formulation) =
    (optimize!(model, options; formulation, numthreads = static(1), keywords...); nothing)

@setup_workload begin
    @compile_workload precompile_optimize()
end
