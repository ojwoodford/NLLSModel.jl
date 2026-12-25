# API Reference

```@docs
NLLSModel
```

## Problem Representation

```@docs
Model
addvariable!
addcost!
subproblem
subproblem!
cost
optimvars
optimvars_nls
flat_optimvars_nls
islinear
```

## Solving a Model

With `using SecondOrderOptimization`, a package extension adds methods to its functions:

- `optimize!(model::Model, options = OptimizationOptions(); formulation = :hessian, callback, workspace, unfixed, numthreads, reduction = :auto, storage = :auto, max_dense_bytes, min_work, min_work_cost) -> result` solves the model and writes the solution into `model.variables`. `formulation = :jacobian` solves from the residual and the Jacobian (see the home page).
- `optimize(model::Model, options = OptimizationOptions(); kwargs...) -> (model_copy, result)` does the same on a copy.
- `optimize!(model::Model, rec::OptimizationRecommendation; callback, workspace, min_work, min_work_cost, options...) -> result`
  solves the model as a recommendation from [`recommendoptimizer`](@ref) says; the other keywords go to
  `OptimizationOptions`. `optimize(model, rec; kwargs...)` does the same on a copy.

The keywords after `workspace` are the set every entry point takes, described under [`optimvars`](@ref) and in
[Linear Solvers & Sparsity](@ref). For custom outer loops use [`optimvars`](@ref) and `HessianObjective` directly.

`workspace` is `nothing`, a SecondOrderOptimization `OptimizationWorkspace` (the optimizer's state is reused, the model's
setup is built for each call) or a [`ModelWorkspace`](@ref) (both are reused):

```@docs
ModelWorkspace
```

For alternation, each of a set of variables optimized on its own:

```@docs
optimizesingles!
```

## Choosing How to Solve

See [Choosing a Configuration Automatically](@ref).

```@docs
recommendoptimizer
OptimizationRecommendation
```

## Cost & Residual Interface

```@docs
AbstractCost
AbstractResidual
AbstractAdaptiveResidual
ndeps
nres
varindices
vartypes
adaptivekernel
computeresidual
computeresjac
computecost
computecostgradhess
hasconstantjacobian
hasconstanthessian
SimpleError2
SimpleError3
SimpleError4
generatemeasurement
```

## Robust Cost Functions

```@docs
AbstractRobustifier
AbstractAdaptiveRobustifier
robustkernel
robustify
robustifydcost
robustifydkernel
NoRobust
Scaled
HuberKernel
Huber2oKernel
GemanMcclureKernel
GemanMcclure2oKernel
ContaminatedGaussian
GaussianPlusUniform
withlogvolume
optimizerobustifier
optimizerobustifier!
```

## NLPModels Integration

```@docs
NLPLSModel
NLLSNLSModel
syncvars!
```
