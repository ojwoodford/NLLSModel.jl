# The gradient and Gauss-Newton Hessian of one residual, and the kernels of J'r.
#
# For a residual `r` (length M) with Jacobian `J` (M × n), robust weights `dc` (the kernel's first derivative) and `c2`
# (its positive semi-definite second-order weight, `c2 = d2c == 0 ? 0 : max(2 * d2c, -dc / (3 * sqres))`):
#
#     g = dc * (J' * r)
#     H = dc * (J' * J) + c2 * (J' * r) * (J' * r)'
#
# Neither is formed: `computerescostgradhess` returns them lazily (`GramLazy`, `LazyJtr`, `AdaptiveLazy`, below), static
# Jacobians and run-time-sized ones alike, and each system adds the entries as it computes them: one triangle of a
# single-variable system (`addsys!`), the blocks of a multi-variable one (`updatesymA!`), the values of a static fold
# (`addhess`). Everything done for one cost is single-threaded and allocates nothing: no BLAS, no threads.
#
# `jtr!(g, J, r)` (J'r into `g`, the Jacobian path's gradient) chooses its kernel by `jtr_kernel`, in this order:
# 1. static-column kernel: `J` is a `Matrix` of `Float32`/`Float64` and `r` an `SVector{M}` with `M <= MAX_STATIC_ROWS`;
#    `J` is viewed as `n` static columns and the dot products are unrolled.
# 2. plain loop when `J` has a single column (`n == 1`), whatever the types: a column of many rows is a single dot
#    product, which the plain loop does 2 to 4 times faster than `@turbo` (measured on an Apple M1 Pro, 100 to 1000 rows).
# 3. `@turbo` kernel: every array is a strided array of the same hardware float type (`Array`s and unit-range views of
#    them). `@turbo` needs arrays with a memory address.
# 4. plain loop (`@fastmath @inbounds @simd`) for anything else: an `Adjoint`, a non-contiguous view, another element
#    type, an `SVector` longer than `MAX_STATIC_ROWS` or an `MVector` with a `Matrix` Jacobian.
# `@fastmath` lets the compiler assume finite values, so the plain kernel is tested to still carry a `NaN` or `Inf` in `J`
# or `r` through to `g`.

const GramFloat = Union{Float32, Float64}
const _GramIdx = Union{Base.Slice{Base.OneTo{Int}}, UnitRange{Int}}
# Arrays `@turbo` can address: dense arrays and views of them with unit-range indices
const StridedGram{T, N} = Union{Array{T, N}, SubArray{T, N, <:Array{T}, <:Tuple{Vararg{_GramIdx}}}}

turbo_ok(::Type, ::Type, ::Type, ::Type) = false
turbo_ok(::Type{<:StridedGram{T, 2}}, ::Type{<:StridedGram{T, 1}}, ::Type{<:StridedGram{T, 2}}, ::Type{<:StridedGram{T, 1}}) where {T <: GramFloat} = true

staticcols_ok(::Type, ::Type) = false
staticcols_ok(::Type{Matrix{T}}, ::Type{<:SVector{M, T}}) where {T <: GramFloat, M} = M <= MAX_STATIC_ROWS



# Which kernel of J'r runs: :staticcols, :turbo or :plain (see the top); the predicate is written for a 2-D first argument
@inline function gram_kernel(H, g, J, r)
    staticcols_ok(typeof(J), typeof(r)) && return :staticcols
    size(J, 2) == 1 && return :plain
    turbo_ok(typeof(H), typeof(g), typeof(J), typeof(r)) && return :turbo
    return :plain
end
@inline jtr_kernel(g, J, r) = gram_kernel(J, g, J, r) # (`J` stands in for the 2-D `H` that the predicate wants)

# g = J' * r, unweighted
function jtr!(g, J, r)
    M, n = size(J)
    (length(r) == M && length(g) == n) || throw(DimensionMismatch("jtr!: J is $(M)x$n, r has length $(length(r)), g has length $(length(g))"))
    kernel = jtr_kernel(g, J, r)
    if kernel === :staticcols
        jtr_staticcols!(g, J, r)
    elseif kernel === :turbo
        jtr_turbo!(g, J, r)
    else
        jtr_plain!(g, J, r)
    end
    return g
end





# ---- Plain loops ----
function jtr_plain!(g, J, r)
    M, n = size(J)
    @inbounds for i in 1:n
        acc = zero(eltype(g))
        @fastmath @simd for k in 1:M
            acc += J[k, i] * r[k]
        end # COV_EXCL_LINE
        g[i] = acc
    end
end


# ---- @turbo ----
function jtr_turbo!(g, J, r)
    M, n = size(J)
    @turbo for i in 1:n
        acc = zero(eltype(g))
        for k in 1:M
            acc += J[k, i] * r[k]
        end
        g[i] = acc
    end
end


# ---- Static columns ----
@inline staticcols(J::Matrix{T}, ::SVector{M, T}) where {T, M} = reinterpret(reshape, SVector{M, T}, J)

function jtr_staticcols!(g, J, r)
    cols = staticcols(J, r)
    @inbounds for i in 1:size(J, 2)
        g[i] = dot(cols[i], r)
    end
end



# ---- The product returned lazily ----
# dc * J'J + c2 * gu gu' of one cost, not formed: an `AbstractMatrix` whose entries are computed where they are read, so
# every existing accumulation (broadcasts, BlockLinearSystems' `addblock!`) computes each entry as it adds it. A
# single-variable system has methods of its own that add one triangle with `muladd` (`addsys!`).
# `c2` is `nothing` when it is zero, and that kernel has no rank-1 term at all.
struct GramLazy{T, JT, GT, CT <: Union{T, Nothing}} <: AbstractMatrix{T}
    J::JT  # M × n: the adjoint of an SVector (one row), an SMatrix, or a Matrix
    gu::GT # J' r, unweighted
    dc::T
    c2::CT
end
# The rank-1 term: column j's weight, and entry i of column j added to `a`
@inline c2col(H::GramLazy{<:Any, <:Any, <:Any, Nothing}, j) = nothing
@inline c2col(H::GramLazy, j) = @inbounds H.c2 * H.gu[j]
@inline addc2(H, i, ::Nothing, a) = a
@inline addc2(H, i, gj, a) = @inbounds muladd(H.gu[i], gj, a)
Base.size(G::GramLazy) = (size(G.J, 2), size(G.J, 2))
@inline function Base.getindex(G::GramLazy{T}, i::Int, j::Int) where T
    J = G.J
    s = zero(T)
    @inbounds for k in 1:size(J, 1)
        s = muladd(J[k, i], J[k, j], s)
    end
    return addc2(G, i, c2col(G, j), G.dc * s)
end

# The lazy form for the Jacobians it covers, returned with the cost as (cost, g, H); any other Jacobian is formed as
# before. The kernel is chosen by c2's value: where the robust kernel returns a constant zero second derivative (no
# kernel, a first-order one), constant propagation folds `iszero(c2)` and only the kernel without the rank-1 term is
# compiled; otherwise the test is made per cost. Each arm returns its whole result, so a run-time choice is a small union
# of isbits tuples, returned unboxed and split at `gradhesshelper!`'s barrier (a union inside one tuple would be boxed).
@inline function gramcostgradhess_lazy(cost, J::Union{Adjoint{<:Any, <:StaticVector}, StaticMatrix}, r, dc, c2)
    T = eltype(J)
    gu = J' * r
    if iszero(c2)
        return cost, dc * gu, GramLazy{T, typeof(J), typeof(gu), Nothing}(J, gu, convert(T, dc), nothing)
    end
    return cost, dc * gu, GramLazy{T, typeof(J), typeof(gu), T}(J, gu, convert(T, dc), convert(T, c2))
end

# The Hessian of an adaptive residual whose kernel is optimized, not formed: kernel parameters first, then variables,
#     [ Hkk     w gu' ]      Hkk = ½ ∂²ρ/∂θ²,  w = ∂²ρ/∂θ∂s,  gu = J'r
#     [ gu w'   G     ]      G = dc J'J + c2 gu gu' (a GramLazy)
# Each entry is computed where it is read; a multi-variable system reads the diagonal blocks and one of the cross blocks.
struct AdaptiveLazy{T, NK, KT, WT, GT} <: AbstractMatrix{T}
    Hkk::KT
    w::WT
    G::GT
end
Base.size(H::AdaptiveLazy{T, NK}) where {T, NK} = (n = NK + size(H.G, 1); (n, n))
@inline function Base.getindex(H::AdaptiveLazy{T, NK}, i::Int, j::Int) where {T, NK}
    if i <= NK
        return j <= NK ? (@inbounds H.Hkk[i, j]) : (@inbounds H.w[i] * H.G.gu[j - NK])
    end
    return j <= NK ? (@inbounds H.G.gu[i - NK] * H.w[j]) : (@inbounds H.G[i - NK, j - NK])
end
@inline function adaptivelazy(Hkk, w, G)
    T = eltype(Hkk)
    return AdaptiveLazy{T, length(w), typeof(Hkk), typeof(w), typeof(G)}(Hkk, w, G)
end
# As gramcostgradhess_lazy, with the kernel blocks: the kernel without the rank-1 term chosen by c2's value
@inline function adaptivecostgradhess_lazy(cost, gk, Hkk, w, J::Union{Adjoint{<:Any, <:StaticVector}, StaticMatrix}, r, dc, c2)
    T = eltype(J)
    gu = J' * r
    g = vcat(gk, dc * gu)
    if iszero(c2)
        return cost, g, adaptivelazy(Hkk, w, GramLazy{T, typeof(J), typeof(gu), Nothing}(J, gu, convert(T, dc), nothing))
    end
    return cost, g, adaptivelazy(Hkk, w, GramLazy{T, typeof(J), typeof(gu), T}(J, gu, convert(T, dc), convert(T, c2)))
end

# ---- The lazy product of a run-time-sized Jacobian ----
# J'r scaled by `s`, not stored: entry j is computed where it is read. `J` is a `Matrix` (or any matrix) with `r` a vector,
# or the adjoint of a vector with `r` a number. It aliases the cost's `J` and `r`.
struct LazyJtr{T, JT, RT} <: AbstractVector{T}
    J::JT
    r::RT
    s::T
end
Base.size(v::LazyJtr) = (size(v.J, 2),)
# The number of rows: a constant when the residual is a static vector, so the loops over rows unroll
@inline jrows(J, r) = size(J, 1)
@inline jrows(J, ::StaticVector{M}) where M = M
@inline jrows(J, ::Number) = 1
@inline function jtrcol(J, r, j)
    a = zero(promote_type(eltype(J), eltype(r)))
    @inbounds @simd for k in 1:jrows(J, r)
        a = muladd(J[k, j], r[k], a)
    end # COV_EXCL_LINE
    return a
end
@inline jtrcol(J::Adjoint{<:Any, <:AbstractVector}, r::Number, j) = @inbounds parent(J)[j] * r
@inline Base.getindex(v::LazyJtr{T}, j::Int) where T = convert(T, v.s * jtrcol(v.J, v.r, j))

# The product dc J'J + c2 gu gu' of a run-time-sized Jacobian, with gu = J'r lazy and c2 always a T
@inline function dynamicgram(J, r, dc, c2)
    T = eltype(J)
    gu = LazyJtr(J, r, one(T))
    return GramLazy{T, typeof(J), typeof(gu), T}(J, gu, convert(T, dc), convert(T, c2))
end
# Read entry by entry (block storage, a static fold): the rank-1 term only where c2 is not zero
@inline function Base.getindex(G::GramLazy{T, <:Any, <:LazyJtr}, i::Int, j::Int) where T
    J, r = G.J, G.gu.r
    s = zero(T)
    @inbounds @simd for k in 1:jrows(J, r)
        s = muladd(J[k, i], J[k, j], s)
    end # COV_EXCL_LINE
    v = G.dc * s
    iszero(G.c2) && return v
    return @inbounds muladd(G.c2, G.gu[i] * G.gu[j], v) # gu[i] gu[j] commutes exactly, so H[i, j] == H[j, i]
end

# A block of it into a block of a multi-variable system (`updatesymA!`): read entry by entry in a plain loop
@inline function addlazyblock!(dest, a::GramLazy{T, <:Any, <:LazyJtr}, ri, rj) where T
    @inbounds for (jj, j) in enumerate(rj), (ii, i) in enumerate(ri)
        dest[ii, jj] += a[i, j]
    end
    return nothing
end

# Into a multi-variable system: the blocks `updatesymA!` (src/linearsystem.jl) adds, each read entry by entry in a plain loop
function updatesymA!(A, a::GramLazy{<:Any, <:Any, <:LazyJtr}, sizes::Tuple, varflags, blockindices)
    # Update the blocks in the problem
    loffseti = static(0)
    @unroll for i in 1:MAX_ARGS # COV_EXCL_LINE
        if i <= length(sizes) && bitiset(varflags, i)
            nvi = sizes[i]
            rangei = blockrange(loffseti + static(1), nvi)
            loffseti += nvi
            @inbounds addlazyblock!(block(A, blockindices[i], blockindices[i], nvi, nvi), a, rangei, rangei)

            loffsetj = static(0)
            @unroll for j in 1:i-1 # COV_EXCL_LINE
                if bitiset(varflags, j)
                    @inbounds nvj = sizes[j]
                    rangej = blockrange(loffsetj + static(1), nvj)
                    loffsetj += nvj
                    if @inbounds blockindices[i] >= blockindices[j] # Make sure the block matrix is lower triangular
                        @inbounds addlazyblock!(block(A, blockindices[i], blockindices[j], nvi, nvj), a, rangei, rangej)
                    else
                        @inbounds addlazyblock!(block(A, blockindices[j], blockindices[i], nvj, nvi), a, rangej, rangei)
                    end
                end
            end # COV_EXCL_LINE
        end
    end # COV_EXCL_LINE
end

# The gradient of an adaptive residual whose kernel is optimized: the kernel parameters', then the variables' (lazy)
struct AdaptiveGrad{T, NK, KT, GT} <: AbstractVector{T}
    gk::KT
    gv::GT
end
@inline adaptivegrad(gk, gv) = AdaptiveGrad{promote_type(eltype(gk), eltype(gv)), length(gk), typeof(gk), typeof(gv)}(gk, gv)
Base.size(g::AdaptiveGrad{T, NK}) where {T, NK} = (NK + length(g.gv),)
@inline Base.getindex(g::AdaptiveGrad{T, NK}, i::Int) where {T, NK} = i <= NK ? convert(T, @inbounds g.gk[i]) : convert(T, @inbounds g.gv[i - NK])

# A run-time-sized Jacobian into a dynamic single-variable system: the lower triangle, each entry computed as it is added,
# and J'r column by column as it is needed; mirrored once per evaluation (`finish!`). One row (a 1 × n `Matrix`, or the
# adjoint of a vector) is a rank-1 update, (dc + c2 r²) u u'; several rows are dot products of columns, with the rank-1
# term folded into the weights, Σₖ J[k, i] (dc J[k, j] + c2 gu[j] r[k]), only when c2 is not zero (tested once per cost).
@inline onerow(J::Matrix, r) = jrows(J, r) == 1
@inline onerow(J::Adjoint{<:Any, <:AbstractVector}, r) = true
@inline onerow(J, r) = false
@inline rowentry(J::Matrix, i) = @inbounds J[i]
@inline rowentry(J::Adjoint{<:Any, <:AbstractVector}, i) = @inbounds parent(J)[i]
@inline firstres(r::Number) = r
@inline firstres(r) = @inbounds r[1]
function addsys!(b, A, g::LazyJtr, H::GramLazy{T, <:Any, <:LazyJtr}) where T
    J, r = H.J, H.gu.r
    n = size(J, 2)
    dc, c2 = H.dc, H.c2
    # The arithmetic of each entry is that of the formed product (the kernels this replaced), rounding included:
    # one row of a Matrix dc (u[i] u[j]), the adjoint of a vector (s u[i]) u[j] with s = dc + c2 r², several rows
    # dc times a sequential sum; the gradient dc (J'r)[j]
    if J isa Adjoint{<:Any, <:AbstractVector}
        r1 = firstres(r)
        s, f = dc + c2 * r1 * r1, dc * r1
        @inbounds for j in 1:n
            uj = rowentry(J, j)
            b[j] += f * uj
            @simd for i in j:n
                A[i, j] += (s * rowentry(J, i)) * uj
            end # COV_EXCL_LINE
        end
        return nothing
    end
    if onerow(J, r) && iszero(c2)
        r1 = firstres(r)
        @inbounds for j in 1:n
            uj = rowentry(J, j)
            b[j] += dc * (uj * r1)
            @simd for i in j:n
                A[i, j] += dc * (rowentry(J, i) * uj)
            end # COV_EXCL_LINE
        end
        return nothing
    end
    M = jrows(J, r)
    # `@turbo` by column where every array is strided and of one float type (measured faster than the plain loop by more
    # than 1.3 times at 16 rows and 72 inputs on Julia 1.10), the plain loop otherwise
    turbo = turbo_ok(typeof(A), typeof(r), typeof(J), typeof(r))
    if turbo
        gradient_turbo!(b, J, r, n, M, dc)
    else
        @inbounds for j in 1:n
            b[j] += dc * jtrseq(J, r, j, M)
        end
    end
    if iszero(c2)
        @inbounds for j in 1:n
            turbo ? gramcolumn_turbo!(A, J, r, j, n, M, dc, zero(T), Val(false)) : gramcolumn!(A, J, r, j, n, M, dc, zero(T), Val(false))
        end
    else
        @inbounds for j in 1:n
            cj = c2 * jtrseq(J, r, j, M)
            turbo ? gramcolumn_turbo!(A, J, r, j, n, M, dc, cj, Val(true)) : gramcolumn!(A, J, r, j, n, M, dc, cj, Val(true))
        end
    end
    return nothing
end
# b += dc J'r with the loops of `jtr_turbo!`, so the sums are those of the formed gradient
function gradient_turbo!(b, J, r, n, M, dc)
    @turbo for i in 1:n
        acc = zero(eltype(J))
        for k in 1:M
            acc += J[k, i] * r[k]
        end
        b[i] += dc * acc
    end
    return nothing
end
# (J'r)[j] as a sequential sum, the order of the formed product's kernels
@inline function jtrseq(J, r, j, M)
    a = zero(promote_type(eltype(J), eltype(r)))
    @inbounds for k in 1:M
        a = muladd(J[k, j], r[k], a)
    end
    return a
end

# One row's lazy product into a dynamic single-variable system: the lower triangle, each entry computed as it is added
# (dc u[i] u[j] + c2 gu[i] gu[j]); the system is mirrored once per evaluation (`finish!`). A static one is folded in
# values by the counterparts of these (`addhess`, src/staticfold.jl). These are methods of
# `addsys!` rather than of `updatesymlinearsystem!`, so that the latter's method table is unchanged and a run-time

# The same with `@turbo`, which vectorizes over the entries of the column
function gramcolumn_turbo!(A, J, r, j, n, M, dc, cj, ::Val{C2}) where C2
    if C2
        @turbo for i in j:n
            acc = zero(eltype(A))
            for k in 1:M
                acc += J[k, i] * (cj * r[k] + dc * J[k, j])
            end
            A[i, j] += acc
        end
    else
        @turbo for i in j:n
            acc = zero(eltype(A))
            for k in 1:M
                acc += J[k, i] * J[k, j]
            end
            A[i, j] += dc * acc
        end
    end
    return nothing
end
# Column j of the lower triangle, four entries at a time (each column of J read once for four dot products): with C2,
# the weights dc J[k, j] + cj r[k] (cj = c2 gu[j]) and the sum added as it is; without, dc times the sum of J[k, i] J[k, j]
@inline function gramcolumn!(A, J, r, j, n, M, dc, cj, ::Val{C2}) where C2
    T = typeof(dc)
    i = j
    @inbounds while i + 3 <= n
        s1 = s2 = s3 = s4 = zero(T)
        @simd for k in 1:M
            w = C2 ? muladd(cj, r[k], dc * J[k, j]) : J[k, j]
            s1 = muladd(J[k, i], w, s1)
            s2 = muladd(J[k, i + 1], w, s2)
            s3 = muladd(J[k, i + 2], w, s3)
            s4 = muladd(J[k, i + 3], w, s4)
        end # COV_EXCL_LINE
        A[i, j] = C2 ? A[i, j] + s1 : muladd(dc, s1, A[i, j])
        A[i + 1, j] = C2 ? A[i + 1, j] + s2 : muladd(dc, s2, A[i + 1, j])
        A[i + 2, j] = C2 ? A[i + 2, j] + s3 : muladd(dc, s3, A[i + 2, j])
        A[i + 3, j] = C2 ? A[i + 3, j] + s4 : muladd(dc, s4, A[i + 3, j])
        i += 4
    end
    @inbounds while i <= n
        s = zero(T)
        @simd for k in 1:M
            w = C2 ? muladd(cj, r[k], dc * J[k, j]) : J[k, j]
            s = muladd(J[k, i], w, s)
        end # COV_EXCL_LINE
        A[i, j] = C2 ? A[i, j] + s : muladd(dc, s, A[i, j])
        i += 1
    end
    return nothing
end

# dispatch on it (the run-time-size autodiff path) stays fast.
# A static Jacobian's gu is static (J'r formed); a LazyJtr belongs to the run-time-sized method above, so the two never overlap
function addsys!(b, A, g, H::GramLazy{T, <:Adjoint{<:Any, <:StaticVector}, <:StaticVector}) where T
    u = parent(H.J)
    n = length(b)
    @inbounds @simd for i in 1:n
        b[i] += g[i]
    end # COV_EXCL_LINE
    @inbounds for j in 1:n
        uj = H.dc * u[j]
        gj = c2col(H, j)
        @simd for i in j:n
            A[i, j] = muladd(u[i], uj, addc2(H, i, gj, A[i, j]))
        end # COV_EXCL_LINE
    end
end

# Several rows into a single-variable system: the lower triangle, column j's weighted entries held while the column is added
function addsys!(b, A, g, H::GramLazy{T, <:StaticMatrix, <:StaticVector}) where T
    J = H.J
    M, n = size(J)
    @inbounds @simd for i in 1:n
        b[i] += g[i]
    end # COV_EXCL_LINE
    @inbounds for j in 1:n
        wj = ntuple(k -> H.dc * J[k, j], Val(M))
        gj = c2col(H, j)
        @simd for i in j:n
            s = addc2(H, i, gj, A[i, j])
            for k in 1:M
                s = muladd(J[k, i], wj[k], s)
            end
            A[i, j] = s
        end # COV_EXCL_LINE
    end
end
