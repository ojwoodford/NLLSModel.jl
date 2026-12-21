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

# Run-time-sized autodiff: ForwardDiff with its configuration and buffers cached per task (so threads never share them),
# and the chunk size fixed at DYNAMIC_AD_CHUNK rather than chosen at run time from the number of variables. The types of
# the configuration and the buffers then depend only on the function differentiated and the element type, so the cache
# lookup is asserted to a concrete type and the whole path is inferred, with no dispatch at run time, and one method is
# compiled per function rather than one per chunk size. ForwardDiff (to 1.5 at least) refuses a chunk longer than its
# input, so an input of fewer than DYNAMIC_AD_CHUNK variables is padded with zeros to that length: `updatevars` reads only
# the first n entries (each variable its own slice), so the padding's derivatives are zero; they are computed, in the
# same single pass, and dropped. Above DYNAMIC_AD_CHUNK variables nothing is padded, and ForwardDiff takes chunks of that
# size. The value 8 is a starting value, not tuned: it keeps every input of up to 8 variables in one pass (ForwardDiff's
# own choice is the input's length up to 12, then a divisor-balanced chunk of at most 12). The Hessian of a general cost
# does not use this (see computehessiandynamic, below).
const DYNAMIC_AD_CHUNK = 8
dynamicadlength(n::Int) = max(n, DYNAMIC_AD_CHUNK)
dynamicadchunk() = ForwardDiff.Chunk{DYNAMIC_AD_CHUNK}()

# Jacobian of a residual vector. `jac` is the first n columns of `jacpad` (column-major, so its first entries), copied
# out of it, or the same array when nothing is padded.
struct DynamicJacBuffers{T, R, C}
    x::Vector{T}       # The evaluation point, padded (always zero)
    res::Vector{T}     # Residual
    jacpad::Matrix{T}  # Jacobian, with a column for each padded entry: ForwardDiff writes here
    jac::Matrix{T}     # Jacobian
    result::R
    config::C
end
function makejacbuffers(f, ::Type{T}, n::Int, M::Int) where T
    x = zeros(T, dynamicadlength(n))
    res = zeros(T, M)
    jacpad = zeros(T, M, length(x))
    jac = length(x) == n ? jacpad : zeros(T, M, n)
    return DynamicJacBuffers(x, res, jacpad, jac, DiffResults.DiffResult(res, (jacpad,)),
                             ForwardDiff.JacobianConfig(f, x, dynamicadchunk()))
end

# Gradient of a residual that is a number. `grad` is the first n entries of the result's gradient, copied out of it, or
# the result's own gradient when nothing is padded.
struct DynamicGradBuffers{T, R, C}
    x::Vector{T}       # The evaluation point, padded (always zero)
    grad::Vector{T}    # Gradient
    result::R
    config::C
end
function makegradbuffers(f, ::Type{T}, n::Int, ::Int) where T
    x = zeros(T, dynamicadlength(n))
    result = DiffResults.GradientResult(x)
    grad = length(x) == n ? DiffResults.gradient(result) : zeros(T, n)
    return DynamicGradBuffers(x, grad, result, ForwardDiff.GradientConfig(f, x, dynamicadchunk()))
end

# The concrete type of the buffers that `make` builds for `f` and element type `T`: with the chunk size a constant, it
# depends on nothing else. (Should inference ever fail to give a concrete type, the assertions below are only weaker.)
bufferstype(make::F, f, ::Type{T}) where {F, T} = Core.Compiler.return_type(make, Tuple{typeof(f), Type{T}, Int, Int})

# The per-task cache of buffers of type B (one buffers type per function, so a concrete dictionary), keyed by the number
# of variables and the residual length. The caches are found by the identity of B (an IdDict: hashing a type, or
# comparing two, is slow)
dynamiccache(::Type{B}) where B = get!(() -> Dict{NTuple{2, Int}, B}(), adcache(), B)::Dict{NTuple{2, Int}, B}
adcache() = get!(() -> IdDict{Any, Any}(), task_local_storage(), :nllsmodel_adcache)::IdDict{Any, Any}

# Automatic dynamically-sized Jacobian computation. The residual and Jacobian returned are the cached buffers themselves
# (a `Vector` and a `Matrix`, or for a scalar residual a number and the adjoint of a gradient `Vector`): valid until the
# next call on the same task with the same function, variable count and residual length.
function computeresjacdynamic(varflags, residual::AbstractResidual, vars)
    # Perform dynamic (i.e. variable size vector) auto-differentiation
    eltype(residual) != Any || noeltype(residual)
    T = eltype(residual)

    # Compute the number of free variables
    n = dynamic(computetotalnumvars(varflags, vars))
    M = dynamic(nres(residual))

    f = bindleadingargs(computeresjachelper, varflags, residual, vars)
    BJ = bufferstype(makejacbuffers, f, T)
    if maybescalar(nres(residual))
        # A residual of length 1 may return a number, differentiated as a gradient: decided on the first call, from the
        # value computeresidual returns, so the buffers are one of two concrete types (a union split here)
        BG = bufferstype(makegradbuffers, f, T)
        cache = dynamiccache(Union{BG, BJ})
        b = get(cache, (n, M), nothing)
        if b === nothing
            b = M == 1 && computeresidual(residual, vars...) isa Number ? makegradbuffers(f, T, n, M) : makejacbuffers(f, T, n, M)
            cache[(n, M)] = b
        end
        b isa BG && return dynamicgradient!(f, b)
        return dynamicjacobian!(f, b::BJ)
    end
    # A static length other than 1 rules the scalar case out at compile time
    cache = dynamiccache(BJ)
    b = get(cache, (n, M), nothing)
    if b === nothing
        b = makejacbuffers(f, T, n, M)
        cache[(n, M)] = b
    end
    return dynamicjacobian!(f, b)
end
maybescalar(::StaticInt{M}) where M = M == 1
maybescalar(::Integer) = true

function dynamicjacobian!(f, b::DynamicJacBuffers)
    ForwardDiff.jacobian!(b.result, f, b.x, b.config)
    b.jac === b.jacpad || copyto!(b.jac, 1, b.jacpad, 1, length(b.jac))
    return b.res, b.jac
end
function dynamicgradient!(f, b::DynamicGradBuffers{T}) where T
    # The value is a number, so ForwardDiff returns a new result rather than filling this one
    result = ForwardDiff.gradient!(b.result, f, b.x, b.config)
    g = DiffResults.gradient(result)
    b.grad === g || copyto!(b.grad, 1, g, 1, length(b.grad))
    return DiffResults.value(result)::T, b.grad'
end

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
    return computehessiandynamic(costfunc, eltype(cost), dynamic(totalnumvars))
end

# Run-time-sized Hessian of a general cost (a residual's comes from its Jacobian instead). Unlike the Jacobian path, the
# chunk is ForwardDiff's own choice for n, and the input is not padded: the Hessian's work grows with the square of the
# chunk (nested duals, (C+1)^2 numbers each), so padding to a fixed chunk was measured 1.8 to 5 times slower for n <= 6,
# and 1.6 times at n = 12. The configuration's type then depends on n, so each call makes one run-time dispatch, on the cached
# buffers' type: a deliberate exception to the rule that hot loops have none (measured at 20 to 40 ns, against 170 ns
# and more for the call), agreed for this path. The configuration and result are cached per task (so threads never
# share them), by function and n; the gradient and Hessian returned are the result's own arrays, valid until the next
# call on the same task with the same function and n. The result type is asserted, so callers are inferred.
struct DynamicHessBuffers{T, R, C}
    x::Vector{T}       # The evaluation point (always zero)
    result::R
    config::C
end
function makehessbuffers(f, ::Type{T}, n::Int) where T
    x = zeros(T, n)
    result = DiffResults.HessianResult(x)
    return DynamicHessBuffers(x, result, ForwardDiff.HessianConfig(f, result, x))
end
function computehessiandynamic(f::F, ::Type{T}, n::Int) where {F, T}
    # The buffers' types vary with n, so the cache holds them untyped, one per function and element type
    cache = get!(() -> Dict{Int, Any}(), adcache(), Tuple{typeof(computehessiandynamic), F, T})::Dict{Int, Any}
    b = get(cache, n, nothing)
    if b === nothing
        b = makehessbuffers(f, T, n)
        cache[n] = b
    end
    return dynamichessian!(f, b)::Tuple{T, Vector{T}, Matrix{T}} # The run-time dispatch
end
function dynamichessian!(f, b::DynamicHessBuffers{T}) where T
    result = ForwardDiff.hessian!(b.result, f, b.x, b.config)
    return T(DiffResults.value(result)), DiffResults.gradient(result)::Vector{T}, DiffResults.hessian(result)::Matrix{T}
end

computegradhesshelper(varflags, residual, vars, x) = computecost(residual, updatevars(vars, varflags, x)...)

autorobustifydcost(kernel::AbstractRobustifier, cost) = computehessian(Base.Fix1(robustify, kernel), cost)
# The Hessian is returned symmetric, (H + H')/2: ForwardDiff's is symmetric only to rounding
function autorobustifydkernel(kernel::AbstractAdaptiveRobustifier, cost::T) where T
    c, g, H = computehessian(bindleadingargs(computerobustgradhesshelper, kernel, cost), zeros(SVector{nvars(kernel)+1, T}))
    return c, g, (H + H') / 2
end
computerobustgradhesshelper(kernel, cost, x) = robustify(update(kernel, x), cost+x[end])
