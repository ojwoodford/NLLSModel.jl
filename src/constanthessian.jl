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
# constant Hessian (every one but those that eliminate variables), and static(false) for any other
const ConstantHessianFDF = Union{SingleVarCostGradHess, MultiVarDenseFDF, MultiVarSparseFDF}
@inline constanthessian(fdf!) = static(false)
@inline constanthessian(fdf!::ConstantHessianFDF) = constanthessian(fdf!.problem.costs)
# The same with the model's property already known (`optimizesingles!`: the whole model's, for each variable's sub-model)
@inline constanthessian(fdf!, known::StaticBool) = static(false)
@inline constanthessian(fdf!::ConstantHessianFDF, known::StaticBool) = known

# Calls `consumer(static(property))`: with a property known only at run time, one branch for each value, so that what is
# built from it is inferred in both
@inline withstatic(consumer, known::StaticBool) = consumer(known)
@inline withstatic(consumer, known::Bool) = known ? consumer(static(true)) : consumer(static(false))

# ---- the gradient alone, for a system that is not static (a static one's is `staticgradfold`)

# Stands for a linear system whose Hessian is not wanted, in the accumulation of one cost (`costgradhess!`): the system's
# layout `x` and a gradient. Nothing reads a cost's Hessian (a residual's is lazy, so it is not computed).
struct GradientSystem{X}
    x::X
    b::Vector{Float64}
end
const UniVariateGradient = GradientSystem{UniVariateLSdynamic_x}
getoffsets(block, sys::UniVariateGradient) = univariateoffsets(varindices(block), sys.x.varindex)
getoffsets(block, sys::GradientSystem) = @inbounds(sys.x.blockindices[varindices(block)])
function updatesymlinearsystem!(sys::UniVariateGradient, g::AbstractVector, H, vars, varflags, blockindices)
    b = sys.b
    @inbounds @simd for i in 1:length(b)
        b[i] += g[i]
    end # COV_EXCL_LINE
    return nothing
end
updatesymlinearsystem!(sys::GradientSystem, g::AbstractVector, H, vars, varflags, blockindices) =
    updateb!(sys.b, g, map(nvars, vars), varflags, sys.x.boffsets, blockindices)

# The cost, and the gradient set in `g`. The costs are summed in the order of the full evaluation, one thread or several.
function costgrad!(g::Vector{Float64}, linsystem::LinearSystem, vars, costs::CostStruct)::Float64
    return sum(bindleadingargs(costgradhess!, GradientSystem(linsystem.x, fill!(g, 0.0)), vars), costs; init=0.0)
end
function costgrad!(g::AbstractVector, linsystem::LinearSystem, vars, costs::CostStruct)::Float64
    b = getb(linsystem)
    c = costgrad!(b, linsystem, vars, costs)
    copyto!(g, b)
    return c
end
# On several threads into the gradients of the threads' copies of the system, whose Hessians are left as they are
function costgrad!(g::AbstractVector, linsystem::LinearSystemShared{F, V, N}, vars, costs::CostStruct)::Float64 where {F, V, N}
    args = threadargs((linsystem, vars, costs))
    GC.@preserve linsystem vars costs begin
        @batch for taskid in 1:N
            linsystem_, vars_, costs_ = fromthreadargs(args)
            sys = GradientSystem(linsystem_.x, fill!(linsystem_.ls[taskid].b, 0.0))
            linsystem_.costs[taskid] = costgradhess_chunk!(sys, vars_, costs_, N, taskid)
        end # COV_EXCL_LINE
        # The tree reduction of the full evaluation, of the gradients alone
        n = N
        while n > 1
            n_ = (n + 1) >> 1
            m = n - n_
            @batch for taskid in 1:m
                linsystem_ = fromthreadargs(args)[1]
                linsystem_.ls[taskid].b .+= linsystem_.ls[taskid + n_].b
                linsystem_.costs[taskid] += linsystem_.costs[taskid + n_]
            end # COV_EXCL_LINE
            n = n_
        end
    end
    copyto!(g, linsystem.ls[1].b)
    return linsystem.costs[1]
end
