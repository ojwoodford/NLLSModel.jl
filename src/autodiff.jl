# Decisions on the autodiff path, compile-time decisions where possible.
# `staticduals`: every unfixed variable has a static size, totalling at most MAX_STATIC_VAR, and the residual a static
# length M. The Jacobian is then computed with duals of static width, with no ForwardDiff configuration.
# `usestatic` (the full static path: the Jacobian built as a static matrix, and the static multiply): also
# M * (total size) <= MAX_STATIC_JAC, which bounds the static Jacobian that is built and unrolled.
function staticduals(varflags::StaticInt, residual, vars)::Bool
    M = nres(residual)
    dynamic(is_static(M)) || return false
    N = length(vars)
    totalnumvars = static(0)
    @unroll for i in 1:MAX_ARGS # COV_EXCL_LINE
        if i <= N && bitiset(varflags, i)
            nvi = nvars(vars[i])
            if dynamic(!is_static(nvi))
                return false
            end
            totalnumvars += nvi
        end
    end # COV_EXCL_LINE
    return totalnumvars <= MAX_STATIC_VAR ? true : false
end
usestatic(varflags, residual, vars)::Bool =
    staticduals(varflags, residual, vars) && nres(residual) * computetotalnumvars(varflags, vars) <= MAX_STATIC_JAC ? true : false

# Count the number of variables across all unfixed variable blocks
function computetotalnumvars(varflags::StaticInt, vars)
    N = length(vars)
    totalnumvars = static(0)
    @unroll for i in 1:MAX_ARGS # COV_EXCL_LINE
        if i <= N && bitiset(varflags, i)
            totalnumvars += nvars(vars[i])
        end
    end # COV_EXCL_LINE
    return totalnumvars
end

# Construct a vector of duals with zero values and one partial derivative set to 1
@generated function singleseed(::Type{T}, ::Val{N}, ::Val{i}) where {T, N, i}
    return ForwardDiff.Partials{N, T}(tuple([T(i == j) for j in 1:N]...))
end
@generated function dualzeros(::Type{T}, ::Val{N}, ::Val{First}, ::Val{Last}) where {T, N, First, Last}
    TG = ForwardDiff.Tag(computeresidual, T)
    return SVector{Last-First+1, ForwardDiff.Dual{TG, T, N}}(tuple([ForwardDiff.Dual{TG, T, N}(zero(T), singleseed(T, Val(N), Val(i))) for i in First:Last]...))
end

# Generate the updated (dualized) variables
@generated function dualvars(vars::NTuple{N, Any}, ::StaticInt{varflags}, ::Type{T}) where {N, varflags, T}
    counts = Expr(:tuple, [@bitiset(varflags, i) ? :(nvars(vars[$i])) : 0 for i = 1:N]...)
    cumul = :(cumsum((0, $counts...)))
    return Expr(:tuple, [@bitiset(varflags, i) ? :(update(vars[$i], dualzeros($T, Val($cumul[$N+1]), Val($cumul[$i]+1), Val($cumul[$i+1])))) : :(vars[$i]) for i = 1:N]...)
end

@generated function updatevars(vars::NTuple{N, Any}, ::StaticInt{varflags}, dualvars) where {N, varflags}
    counts = Expr(:tuple, [@bitiset(varflags, i) ? :(nvars(vars[$i])) : 0 for i = 1:N]...)
    cumul = :(cumsum((1, $counts...)))
    return Expr(:tuple, [@bitiset(varflags, i) ? :(update(vars[$i], dualvars, $cumul[$i])) : :(vars[$i]) for i = 1:N]...)
end

# Extract the residual and jacobian from duals to static arrays
@generated function extractvaldual(dual::SVector{M, ForwardDiff.Dual{TG, T, N}}) where {TG, T, M, N}
    res = Expr(:tuple, [:(ForwardDiff.value(dual[$i])) for i in 1:M]...)
    jac = Expr(:tuple, [:(ForwardDiff.partials(dual[$i], $j)) for i in 1:M, j in 1:N]...)
    return :(SVector{$M, $T}($res), SMatrix{$M, $N, $T, $M*$N}($jac))
end
extractvaldual(dual::ForwardDiff.Dual{TG, T, N}) where {TG, T, N} = ForwardDiff.value(dual), SVector{N, T}(dual.partials.values...)'

# Automatic Jacobian computation: a static matrix (the full static path); a per-task Vector and Matrix filled from duals of
# static width (static sizes, the Jacobian above MAX_STATIC_JAC); or ForwardDiff with a cached configuration (run-time sizes)
# (`Vararg{Any, N}`: a vararg that is only passed on is not specialized otherwise)
function computeresjac(varflags, residual, vars::Vararg{Any, N}) where N
    usestatic(varflags, residual, vars) && return computeresjacstatic(varflags, residual, vars)
    staticduals(varflags, residual, vars) && return computeresjacwide(varflags, residual, vars)
    return computeresjacdynamic(varflags, residual, vars)
end

# The element type is needed for the duals: a compile-time check on each autodiff path, thrown out of line
@noinline noeltype(cost) = throw(ArgumentError("Define Base.eltype() for your residual type ($(typeof(cost)))"))

# Automatic statically-sized Jacobian computation
function computeresjacstatic(varflags::StaticInt, residual::AbstractResidual, vars)
    # Perform static (i.e. fixed size vector) auto-differentiation
    eltype(residual) != Any || noeltype(residual)

    # Construct ForwardDiff Dual arguments for the unfixed variables
    xdual = dualvars(vars, varflags, eltype(residual))
    
    # Compute the residual with ForwardDiff Duals
    ydual = computeresidual(residual, xdual...)

    # Return the residual and jacobian
    return extractvaldual(ydual)
end

# Statically-sized autodiff with a Jacobian too large to build as a static matrix: the same dual evaluation as
# `computeresjacstatic`, with the residual and Jacobian written into per-task buffers of concrete type (so the call is
# inferred, and nothing allocates once the buffers exist). The returned arrays are the buffers themselves: valid until
# the next call on the same task with the same residual type and sizes.
function computeresjacwide(varflags::StaticInt, residual::AbstractResidual, vars)
    eltype(residual) != Any || noeltype(residual)
    T = eltype(residual)
    ydual = computeresidual(residual, dualvars(vars, varflags, T)...)
    M = dynamic(nres(residual))
    n = dynamic(computetotalnumvars(varflags, vars))
    res, jac = widebuffers(residual, T, M, n)
    @inbounds for i in 1:M
        y = ydual[i]
        res[i] = ForwardDiff.value(y)
        for j in 1:n
            jac[i, j] = ForwardDiff.partials(y, j)
        end
    end
    return res, jac
end

function widebuffers(residual, ::Type{T}, M::Int, n::Int) where T
    cache = get!(() -> Dict{Any, Any}(), task_local_storage(), :nllsmodel_widecache)::Dict{Any, Any}
    return get!(() -> (zeros(T, M), zeros(T, M, n)), cache, (typeof(residual), M, n))::Tuple{Vector{T}, Matrix{T}}
end

# Buffers and ForwardDiff configuration for dynamically-sized autodiff, cached per task (so threads never share them).
# The residual and Jacobian returned from `computeresjacdynamic` are the buffers themselves (a `Vector` and a `Matrix`, or
# a number and the adjoint of a gradient vector for a scalar residual): valid until the next call on the same task with
# the same residual type, variable count and function.
struct DynamicADBuffers{T, R, C}
    scalar::Bool       # Whether computeresidual returns a number (rather than a vector)
    x::Vector{T}       # The evaluation point (always zero)
    res::Vector{T}     # Residual (vector case)
    jac::Matrix{T}     # Jacobian (vector case)
    result::R
    config::C
end

function adcache()
    return get!(() -> Dict{Any, Any}(), task_local_storage(), :nllsmodel_adcache)::Dict{Any, Any}
end

function makedynamicbuffers(f, residual, vars, totalnumvars, M)
    T = eltype(residual)
    x = zeros(T, totalnumvars)
    # Scalar residuals are differentiated as gradients, which needs computeresidual to return a number
    r0 = computeresidual(residual, vars...)
    if M == 1 && r0 isa Number
        result = DiffResults.GradientResult(x)
        return DynamicADBuffers(true, x, T[], Matrix{T}(undef, 0, 0), result, ForwardDiff.GradientConfig(f, x))
    end
    res = zeros(T, M)
    jac = zeros(T, M, totalnumvars)
    result = DiffResults.DiffResult(res, (jac,))
    return DynamicADBuffers(false, x, res, jac, result, ForwardDiff.JacobianConfig(f, x))
end

# Automatic dynamically-sized Jacobian computation
function computeresjacdynamic(varflags, residual::AbstractResidual, vars)
    # Perform dynamic (i.e. variable size vector) auto-differentiation
    eltype(residual) != Any || noeltype(residual)

    # Compute the number of free variables
    totalnumvars = dynamic(computetotalnumvars(varflags, vars))
    M = dynamic(nres(residual))

    f = bindleadingargs(computeresjachelper, varflags, residual, vars)
    key = (typeof(f), totalnumvars, M)
    T = eltype(residual)
    # The buffers' element type is known, so their residual and Jacobian are concrete; only the ForwardDiff result and
    # configuration are not (their chunk size is a run-time choice), and only ForwardDiff's call is made through a
    # barrier, on concrete types. So the result here is inferred, and ForwardDiff's code is never compiled for abstract
    # arrays.
    buffers = get!(() -> makedynamicbuffers(f, residual, vars, totalnumvars, M), adcache(), key)::DynamicADBuffers{T}
    return runDynamicAD(f, buffers, nres(residual))
end

# `M`, the residual's length: a static length other than 1 rules the scalar case out at compile time, so the result is
# one concrete type
function runDynamicAD(f, b::DynamicADBuffers{T}, M) where T
    if maybescalar(M) && b.scalar
        # The value is a number, so ForwardDiff returns a new result rather than filling this one
        result = barrier(dynamicgradient!, f, b)
        return DiffResults.value(result)::T, (DiffResults.gradient(result)::Vector{T})'
    end
    barrier(dynamicjacobian!, f, b)
    return b.res, b.jac
end
maybescalar(::StaticInt{M}) where M = M == 1
maybescalar(::Integer) = true
dynamicgradient!(f, b) = ForwardDiff.gradient!(b.result, f, b.x, b.config)
dynamicjacobian!(f, b) = (ForwardDiff.jacobian!(b.result, f, b.x, b.config); nothing)

computeresjachelper(varflags, residual, vars, x) = computeresidual(residual, updatevars(vars, varflags, x)...) 

# Hessian computation wrapper
function computehessian(f, x::AbstractArray)
    result = DiffResults.HessianResult(x)
    result = ForwardDiff.hessian!(result, f, x)
    return DiffResults.value(result), DiffResults.gradient(result), DiffResults.hessian(result)
end

computehessian(f, x::T) where T <: Number = map(first, computehessian(f ∘ first, SVector{1, T}(x)))

# Automatic computation of the cost, gradient and Hessian
function computecostgradhess(varflags, cost::AbstractCost, vars...)
    # Perform dynamic (i.e. variable size vector) auto-differentiation
    eltype(cost) != Any || noeltype(cost)

    # Compute the number of free variables
    totalnumvars = computetotalnumvars(varflags, vars)

    # Construct the cost function that updates the variables
    costfunc = bindleadingargs(computegradhesshelper, varflags, cost, vars)

    # Compute hessian with either static or dynamic array
    if dynamic(is_static(totalnumvars)) && totalnumvars <= MAX_STATIC_VAR
        return computehessian(costfunc, zeros(SVector{dynamic(totalnumvars), eltype(cost)}))
    end
    return computehessian(costfunc, zeros(eltype(cost), dynamic(totalnumvars)))
end

computegradhesshelper(varflags, residual, vars, x) = computecost(residual, updatevars(vars, varflags, x)...)

autorobustifydcost(kernel::AbstractRobustifier, cost) = computehessian(Base.Fix1(robustify, kernel), cost)
# The Hessian is returned symmetric, (H + H')/2: ForwardDiff's is symmetric only to rounding
function autorobustifydkernel(kernel::AbstractAdaptiveRobustifier, cost::T) where T
    c, g, H = computehessian(bindleadingargs(computerobustgradhesshelper, kernel, cost), zeros(SVector{nvars(kernel)+1, T}))
    return c, g, (H + H') / 2
end
computerobustgradhesshelper(kernel, cost, x) = robustify(update(kernel, x), cost+x[end])
