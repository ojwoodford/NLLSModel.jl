# A cost's variables, read from the model's variable vector.
#
# A cost declares which variables it depends on (`varindices`) and their types (`vartypes`); the tuple handed to
# `computeresidual`, `computeresjac`, `computecost` and `computecostgradhess` is built here, each element asserted to
# its declared type. An adaptive residual's kernel (the first element) passes through `adaptivekernel`.
#
# During a single-variable solve in value form the variable being optimized is not in the vector: it is held beside it
# (`HeldVars`), and the tuple takes that element from the held value (improvements.md item 34).

vartypes(::Type{C}) where C <: AbstractCost =
    throw(ArgumentError("vartypes(::Type{<:$(nameof(C))}) is not defined: a cost declares the types of its variables, in the order of varindices, as a Tuple type (cost of type $C)"))

@inline adaptivekernel(::AbstractAdaptiveResidual, kernel) = kernel
@inline applykernel(cost::AbstractAdaptiveResidual, vars::Tuple) = (adaptivekernel(cost, first(vars)), Base.tail(vars)...)
@inline applykernel(cost, vars::Tuple) = vars

# The tuple, every element from the vector
@inline costvars(cost::AbstractCost, vars::AbstractVector) = applykernel(cost, indexvars(vars, varindices(cost), vartypes(typeof(cost))))
@generated function indexvars(vars::AbstractVector, inds, ::Type{TT}) where TT <: Tuple
    return Expr(:tuple, (:(@inbounds(vars[inds[$i]])::$(fieldtype(TT, i))) for i in 1:fieldcount(TT))...)
end

# The model's variable vector with one variable held out of it: `x` stands for `vars[unfixed]`, which is not read
struct HeldVars{V <: AbstractVector, X}
    vars::V
    x::X
    unfixed::Int
end
# The tuple, with the element at position P (a constant) taken from the held value; P = 0 takes every element from the vector
@inline costvars(cost::AbstractCost, held::HeldVars, ::StaticInt{0}) = costvars(cost, held.vars)
@inline costvars(cost::AbstractCost, held::HeldVars, position::StaticInt) =
    applykernel(cost, indexvars(held.vars, held.x, varindices(cost), vartypes(typeof(cost)), position))
@generated function indexvars(vars::AbstractVector, x, inds, ::Type{TT}, ::StaticInt{P}) where {TT <: Tuple, P}
    return Expr(:tuple, (i == P ? :(x::$(fieldtype(TT, i))) : :(@inbounds(vars[inds[$i]])::$(fieldtype(TT, i))) for i in 1:fieldcount(TT))...)
end

# The position of variable `unfixed` among a cost's variables, 0 if the cost does not depend on it (a cost's indices
# are unique: addcost!)
@inline heldposition(inds::Integer, unfixed::Int) = Int(inds == unfixed)
@inline function heldposition(inds, unfixed::Int)
    position = 0
    for i in 1:length(inds)
        position = ifelse(@inbounds(inds[i]) == unfixed, i, position)
    end
    return position
end
# `fun(position)` with the position a constant: one branch per position, 0 to the number of variables. A cost of one
# variable needs no search of branches.
@inline function dispatchposition(fun::F, cost, position::Int) where F
    nv = ndeps(cost)
    if nv === static(1)
        position == 1 || return fun(static(0))
        return fun(static(1))
    end
    return sirbsdispatch(static(0), nv, position, fun)
end
