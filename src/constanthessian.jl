# A Hessian that does not depend on the variables: the traits a residual or a cost declares, and the model's property,
# which the optimizer acts on (SecondOrderOptimization's `HessianObjective`, `constanthessian`).
hasconstantjacobian(::Type{<:AbstractResidual}) = false

hasconstanthessian(::AbstractCost) = static(false)
@inline hasconstanthessian(residual::AbstractResidual) =
    dynamic(hasconstantjacobian(typeof(residual))) ? constantweight(robustkernel(residual)) : static(false)
# The weights of an adaptive kernel vary with the kernel, and so does the block of its own parameters
hasconstanthessian(::AbstractAdaptiveResidual) = static(false)

# Whether a kernel gives every residual the same weight (`islinearkernel`), known from its type but for a `Scaled` one's
# height
constantweight(::NoRobust) = static(true)
constantweight(::AbstractRobustifier) = static(false)
constantweight(kernel::Scaled) = constantweight(kernel, constantweight(kernel.robust))
constantweight(kernel::Scaled, ::False) = static(false)
constantweight(kernel::Scaled, ::Union{True, Bool}) = islinearkernel(kernel)

# The model's property: whether every cost's Hessian is constant. Decided from the cost types where they decide it, at
# compile time: `static(false)` if a type does not declare it (so a model that declares nothing pays nothing) or there
# are no costs' types, `static(true)` if every type always has it. Otherwise it depends on values (a `Scaled` kernel's
# height), and is a `Bool`, from a loop over the costs of the types it depends on; an empty vector of those does not count
# against it.
@inline constanthessian(costs::CostStruct{T}) where T = constanthessian(costs, typesconstant(fieldtypes(T)...))
@inline constanthessian(costs::CostStruct, known::StaticBool) = known
@inline constanthessian(costs::CostStruct, ::Nothing) = vectorsconstant(values(costs)...)
# Over the cost types: static(false), static(true), or `nothing` where it depends on values
@inline typesconstant() = static(false)
@inline typesconstant(::Type{C}) where C = typeconstant(Base.promote_op(hasconstanthessian, C))
@inline typesconstant(::Type{C}, rest...) where C = bothconstant(typesconstant(C), typesconstant(rest...))
@inline typeconstant(::Type{False}) = static(false)
@inline typeconstant(::Type{True}) = static(true)
@inline typeconstant(::Type) = nothing
@inline bothconstant(::False, _) = static(false)
@inline bothconstant(_, ::False) = static(false)
@inline bothconstant(::False, ::False) = static(false)
@inline bothconstant(::True, b::Union{True, Nothing}) = b
@inline bothconstant(::Nothing, ::Union{True, Nothing}) = nothing
@inline vectorsconstant() = true
@inline vectorsconstant(v::AbstractVector, rest...) = all(dynamicconstant, v) && vectorsconstant(rest...)
@inline dynamicconstant(cost)::Bool = dynamic(hasconstanthessian(cost))

# The property of an evaluator `fdf!` that `optimvars` returns: the model's, for the systems whose optimizer takes a
# constant Hessian (a static single-variable one), and static(false) for any other
@inline constanthessian(fdf!) = static(false)
@inline constanthessian(fdf!::SingleVarCostGradHess{<:UniVariateLSstatic}) = constanthessian(fdf!.problem.costs)
# The same with the model's property already known (`optimizesingles!`: the whole model's, for each variable's sub-model)
@inline constanthessian(fdf!, known::StaticBool) = static(false)
@inline constanthessian(fdf!::SingleVarCostGradHess{<:UniVariateLSstatic}, known::StaticBool) = known

# Calls `consumer(static(property))`: with a property known only at run time, one branch for each value, so that what is
# built from it is inferred in both
@inline withstatic(consumer, known::StaticBool) = consumer(known)
@inline withstatic(consumer, known::Bool) = known ? consumer(static(true)) : consumer(static(false))
