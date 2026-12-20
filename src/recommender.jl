# The optimizer recommender: `recommendoptimizer(model)` chooses a formulation, reduction, storage, linear solver and iterator
# by hand-written rules, from the model's structure and from one linearization and factorization of its Hessian system at
# the model's current values (improvements.md item 25), and, when the Hessian is ill-conditioned or does not factorize
# undamped, from one evaluation of the Jacobian, to test its rank. The rules are pure functions of the features, below, so
# that they can be tested without a model and without timing noise.

# The thresholds of the rules. Every one is a starting value, not measured (rules.md 26); they are listed for measurement
# in improvements.md item 25. The iterator's rule has no threshold of its own.
const REC_JACOBIAN_CONDITION = 1e12       # F: the Jacobian path at or above this condition estimate. Starting value, not measured.
const REC_INVERSE_ITERATIONS = 2      # Steps of inverse iteration in the condition estimate, and for the rank test's
                                      # direction. Starting value, not measured.
const REC_RANK_TOLERANCE = 1e-12      # F: the column-scaled Jacobian is numerically rank-deficient when its norm along the
                                      # weakest direction of the scaled Hessian is below this. Starting value, not measured.
const REC_RANK_DAMPINGS = (1e-14, 1e-12, 1e-10) # F: the scaled dampings tried, in order, when the undamped Hessian does
                                      # not factorize, to find the rank test's direction. Starting values, not measured.
const REC_RANK_REFINEMENTS = 1        # F: refinement steps of that direction with products of the Jacobian. Starting
                                      # value, not measured.
const REC_HESSIAN_SCATTER = 2.5       # F: the cost of one load-add-store into the Hessian, in multiply-adds, in the
                                      # Hessian path's work estimate. Starting value, not measured.
const REC_NORMAL_MARGIN = 2.0         # F: the normal equations from the dense Jacobian only when the Hessian path's work
                                      # estimate is at least this many times theirs. Starting value, not measured.

# What the recommender measured: the structure, and the probe of the Hessian system at the model's current values.
# Times are in seconds.
struct RecommenderFeatures
    nvariables::Int           # Unfixed variables
    dimension::Int            # Their total dimension, n
    ncosts::Int               # Costs, of every kind
    nresiduals::Int           # Residual rows, m, of the residual costs
    allresiduals::Bool        # Every cost is an AbstractResidual
    hessiansystem::Symbol     # The Hessian path's system: :static, :dense, :sparse, :schur_dense or :schur_sparse
    retained::Int             # Under elimination on the Hessian path: the retained dimension (0 without)
    eliminated::Int           # ... and the eliminated dimension (0 without)
    diag_min::Float64         # Smallest entry of the Hessian's diagonal
    diag_max::Float64         # Largest
    diagspread::Float64       # diag_max / diag_min, Inf when diag_min is not positive
    status::SolveStatus       # Of the undamped solve
    condition::Float64        # Lower bound on the condition number of the Jacobi-scaled Hessian, Inf if not factorizable
    ranktest::Symbol          # The rank test of the Jacobian: :notneeded, :ran, or why it could not run: :nodiagonal (a
                              # non-positive diagonal entry), :nofactorization (no damping tried factorizes), :nojacobian
                              # (the Jacobian path cannot be built for the model)
    rank_damping::Float64     # The scaled damping of the factorization the test used (0 undamped); NaN if it did not run
    rank_t::Float64           # ‖J D^-½ w‖ along the weakest direction w of the scaled Hessian; NaN if it did not run
    work_hessian::Float64     # Multiply-adds to build the Hessian cost by cost, Σ n_c² (m_c + REC_HESSIAN_SCATTER); NaN
                              # when a cost is not a residual
    work_jacobian::Float64    # Multiply-adds of one product JᵀJ of the dense M×N Jacobian, M N² / 2; NaN likewise
    densejacobian::Symbol     # The dense Jacobian path for the normal equations: :notneeded (tests 1-5 of
                              # `normalequations_tests` do not all hold), :available, :toolarge (it does not fit
                              # max_dense_bytes) or :unavailable (optimvars_nls threw; its message is the fallback)
    t_cost::Float64           # One cost evaluation
    t_linearize::Float64      # One linearization (zero! and fdf!)
    t_solve::Float64          # One undamped solve
end

# The recommendation: the five choices, the keywords it was made with, the evidence, and the rule that fired for each
# choice. Documented in docstrings.jl.
struct OptimizationRecommendation{U, N}
    formulation::Symbol
    reduction::Symbol
    storage::Symbol
    linsolver::Symbol
    iterator::Symbol
    unfixed::U                # As given to recommendoptimizer
    numthreads::N             # As given
    max_dense_bytes::Int
    features::RecommenderFeatures
    rules::NamedTuple{(:formulation, :reduction, :storage, :linsolver, :iterator), NTuple{5, Symbol}} # The rule that fired for each
    fallback::String          # Why the Jacobian path could not be built, when F's fallback fired or the dense Jacobian
                              # of the normal equations is :unavailable; otherwise empty
end

# The Hessian path's system, from the prototype `optimvars` returned with `reduction = storage = :auto`
hessiansystemkind(::Nothing) = :dense # Several variables, dense: the optimizer builds the system from n
hessiansystemkind(::StaticMatrix) = :static
hessiansystemkind(::Matrix) = :dense
hessiansystemkind(::SparseMatrixCSC) = :sparse
hessiansystemkind(::SchurBlockHessian{T, <:Matrix}) where T = :schur_dense
hessiansystemkind(::SchurBlockHessian) = :schur_sparse

# The `reduction` and `storage` that build a system of each kind
reductionstorage(kind::Symbol) = kind === :schur_dense ? (:eliminate, :dense) : kind === :schur_sparse ? (:eliminate, :sparse) :
    kind === :sparse ? (:none, :sparse) : (:none, :dense)

# The same, read from the Jacobian prototype `optimvars_nls` returned with `:auto`
jacobianreductionstorage(::Matrix) = (:none, :dense)
jacobianreductionstorage(::SparseMatrixCSC) = (:none, :sparse)
jacobianreductionstorage(::SchurBlockJacobian{T, <:Matrix}) where T = (:eliminate, :dense)
jacobianreductionstorage(::SchurBlockJacobian) = (:eliminate, :sparse)

# Retained and eliminated dimensions under elimination on the Hessian path
function elimdims(H::SchurBlockHessian)
    sizes = BlockLinearSystems.blocksizes(H.structure)
    nr = nretained(H.structure)
    return (sum(view(sizes, 1:nr); init=0), sum(view(sizes, nr+1:length(sizes)); init=0))
end
elimdims(H) = (0, 0)

# Rule L, the linear solver of the Hessian formulation: Cholesky for every system when all costs are residuals (the
# damped Gauss-Newton matrix is positive semi-definite; CHOLMOD for a sparse one, many times faster than LDLFactorizations
# on a factor with much fill), but LDLᵀ for a sparse system of an element type CHOLMOD does not factorize (Float32 before
# SparseArrays 1.13), and `:ldl` whenever some cost is not a residual, since its Hessian can be indefinite. Only solvers
# that are always available: NLLSModel cannot see whether Krylov.jl or Pardiso.jl is loaded.
cholmod_offers(::Type{Float64}) = true
cholmod_offers(::Type{Float32}) = Float32 <: SparseArrays.CHOLMOD.VTypes
function rule_linsolver(allresiduals::Bool, hessiansystem::Symbol, ::Type{T}=Float64) where T
    allresiduals || return (:ldl, :L_nonresidual)
    hessiansystem === :sparse && return (cholmod_offers(T) ? :cholesky : :ldl, :L_sparse)
    hessiansystem === :static && return (:cholesky, :L_static)
    hessiansystem === :dense && return (:cholesky, :L_dense)
    return (:cholesky, :L_schur)
end

# Whether rule F needs the rank test of the Jacobian: every cost is a residual, and the Hessian is ill-conditioned or
# could not be factorized undamped. The one predicate says both when the test runs and when the rule reads it.
needsranktest(allresiduals::Bool, status::SolveStatus, condition::Real) =
    allresiduals && !(status == Success && condition < REC_JACOBIAN_CONDITION)
needsranktest(f::RecommenderFeatures) = needsranktest(f.allresiduals, f.status, f.condition)

# The work estimates of the normal-equations decision, in multiply-adds, summed over the costs with their unfixed
# dimensions: building the Hessian cost by cost, Σ n_c² (m_c + REC_HESSIAN_SCATTER) (each cost's static kernel forms its
# n_c × n_c block from m_c rows, then scatters it into the Hessian), and one product JᵀJ of the dense M×N Jacobian,
# M N² / 2 (one triangle). `m_c` is a cost's residual rows, `n_c` the total dimension of its unfixed variables, M and N the
# totals. Both NaN when a cost is not a residual. The arithmetic only: no threads, and no account of a cost whose Jacobian
# block is mostly zeros.
function normalequations_work(model::Model, unfixed)
    all(v -> eltype(v) <: AbstractResidual, values(model.costs)) || return (NaN, NaN)
    sizes = unfixedsizes(model, unfixed)
    work_hessian, M = 0.0, 0
    for vec in values(model.costs), c in vec
        m = costrows(c)
        vinds = varindices(c)
        n = 0
        for v in (vinds isa Integer ? (vinds,) : vinds)
            n += sizes[v]
        end
        work_hessian += Float64(n)^2 * (m + REC_HESSIAN_SCATTER)
        M += m
    end
    N = sum(sizes; init=0)
    return (work_hessian, Float64(M) * Float64(N)^2 / 2)
end

# The tests of the normal-equations decision (the Jacobian path with the normal equations formed from a dense J), each
# with whether it passed: every cost a residual; the Hessian well conditioned (the undamped solve succeeded and the
# condition estimate is below REC_JACOBIAN_CONDITION, so no rank test); the Hessian path's system dense (not static,
# sparse or eliminated); the dimension above the static system's; and the Hessian path's work at least REC_NORMAL_MARGIN
# times the product's. The one function says both when the dense Jacobian is probed and when rule F reads the probe.
normalequations_tests(allresiduals::Bool, status::SolveStatus, condition::Real, hessiansystem::Symbol, dimension::Integer,
        work_hessian::Real, work_jacobian::Real) = (
    residuals = allresiduals,
    wellconditioned = status == Success && condition < REC_JACOBIAN_CONDITION,
    densesystem = hessiansystem === :dense,
    dimension = dimension > MAX_STATIC_SYSTEM,
    work = work_hessian >= REC_NORMAL_MARGIN * work_jacobian,
)
normalequations_tests(f::RecommenderFeatures) = normalequations_tests(f.allresiduals, f.status, f.condition,
    f.hessiansystem, f.dimension, f.work_hessian, f.work_jacobian)

# Whether the dense Jacobian path can be built for the normal equations: it fits max_dense_bytes, and `optimvars_nls`
# builds it without elimination and with dense storage. Returns (densejacobian, why not or "").
function densejacobian_probe(model, m::Integer, n::Integer; unfixed, numthreads, max_dense_bytes)
    densefits(m, n, max_dense_bytes) || return (:toolarge, "")
    try
        optimvars_nls(model; unfixed, numthreads, max_dense_bytes, reduction=:none, storage=:dense)
    catch err
        err isa ArgumentError || rethrow()
        return (:unavailable, err.msg)
    end
    return (:available, "")
end

# Rule F, the formulation: the Hessian path when the scaled Hessian is well conditioned, unless the normal equations formed
# from the dense Jacobian are estimated to cost REC_NORMAL_MARGIN times less (`normalequations_tests`) and that path can be
# built: then the Jacobian path, with Cholesky of JᵀJ. Otherwise the rank test of the Jacobian decides: a numerically
# rank-deficient J (a gauge freedom) stays on the Hessian path, since factorizing J gains nothing and damping handles it;
# a full-rank one goes to the Jacobian path, since forming JᵀJ squares its conditioning. Where the test could not run, the
# Hessian path.
function rule_formulation(f::RecommenderFeatures)
    f.allresiduals || return (:hessian, :F_nonresidual)
    if !needsranktest(f)
        all(normalequations_tests(f)) && f.densejacobian === :available && return (:jacobian, :F_normalequations)
        return (:hessian, :F_wellconditioned)
    end
    f.ranktest === :nojacobian && return (:hessian, :F_jacobian_unavailable)
    f.ranktest === :ran || return (:hessian, :F_singular)
    f.rank_t < REC_RANK_TOLERANCE && return (:hessian, :F_rankdeficient)
    return (:jacobian, :F_illconditioned)
end

# Rule I, the iterator, from rule F's outcome: dogleg, a trust-region method whose step starts from the Gauss-Newton
# step, except when rule F finds the Jacobian numerically rank-deficient (a gauge freedom). There the undamped system is
# singular, so the Gauss-Newton step dogleg starts from is arbitrary, and Levenberg-Marquardt's damping makes the system
# solvable. Both control their steps; undamped Newton, which does not, is never recommended. Chosen 2026-11-28 from
# SmoothOptimizerBenchmark's pinned-against-best sweep (13 problems, 151 cases, one thread; NLLSModel b7219b1,
# SecondOrderOptimization 4721ac5), the other choices held at the recommendation, Float64. Against the best of all
# configurations measured (geometric mean over problems; a failure counts 10): 1.236 with no failures, against 1.495
# for the rule it replaces (undamped Newton below a condition estimate of 1e12) and 1.644 for Levenberg-Marquardt
# everywhere. Dogleg alone failed at one case (bundle adjustment, 256 cameras) and was 1.56x slower than the best on
# bundle adjustment, the one problem with F_rankdeficient in the sweep, so the Levenberg-Marquardt branch rests on that
# problem alone. D'D-scaled Levenberg-Marquardt tied with Levenberg-Marquardt at nearly every case, so no rule chooses it.
rule_iterator(rule_f::Symbol) = rule_f === :F_rankdeficient ? (:levenbergmarquardt, :I_rankdeficient) : (:dogleg, :I_dogleg)

# A fixed unit vector to start inverse iteration from: deterministic, and with no special direction a structured
# matrix is likely to share (alternating signs, decreasing magnitudes)
function inverse_iteration_start(n::Int)
    w = [(isodd(i) ? 1.0 : -1.0) / sqrt(i) for i in 1:n]
    return w ./ norm(w)
end

# Inverse iteration on the Jacobi-scaled matrix D^-½ (A + λD) D^-½ (D the diagonal of A, λ the damping set on the
# system), which needs only solves of the system: b = D^½ w, solve, y = D^½ x, ρ = ‖y‖ / ‖w‖, w = y / ‖y‖. Returns ρ and
# the last w, a unit vector that approaches the weakest direction; ρ is Inf (and w the start) if a solve fails. Undamped,
# ρ is the condition estimate: a lower bound on the condition number of D^-½ A D^-½, since that matrix has a unit
# diagonal, so its largest eigenvalue is at least 1, and ρ is at most the largest eigenvalue of its inverse. Overwrites
# the system's b and x. The system is changed through the contract's may-mutate forms; returns it first.
function scaled_inverse_iteration(ls, linsolver::Symbol, sqrtd::Vector{Float64})
    w = inverse_iteration_start(length(sqrtd))
    rho = Inf
    for _ in 1:REC_INVERSE_ITERATIONS
        ls = setb!!(ls, sqrtd .* w)
        ls, status = solve!!(ls, linsolver)
        status == Success || return (ls, Inf, w)
        y = sqrtd .* DampedLinearSolve.getx(ls)
        rho = norm(y) # ‖w‖ = 1; positive, since b is not zero
        w = y ./ rho
    end
    return (ls, rho, w)
end

# The system with its right-hand side set to `b`: written into its storage, or by value for a value system (the static
# system), whose matrix is kept
setb!!(ls, b) = setb!!(fillsbyvalue(ls), ls, b)
setb!!(::False, ls, b) = (DampedLinearSolve.getb(ls) .= b; ls)
setb!!(::True, ls, b) = setsystem(ls, b, DampedLinearSolve.getA(ls))

# The probe's linearization of the system, `(ls, cost)`: `fdf!` into its storage, or, for a value system, into static
# arrays of the storage's types whose values are then set
function probelinearize!!(ls, fdf!, x0)
    if dynamic(fillsbyvalue(ls))
        g = zero(MVector(DampedLinearSolve.getb(ls)))
        Hm = zero(MMatrix{length(g), length(g), DampedLinearSolve.systemeltype(ls)})
        c = fdf!(g, Hm, x0)
        return setsystem(ls, g, Hm), c
    end
    ls = DampedLinearSolve.zero!!(ls)
    return ls, fdf!(DampedLinearSolve.getb(ls), DampedLinearSolve.getA(ls), x0)
end

# The order of the unfixed variables in each path's system, as indices into `model.variables`: the Hessian path's from its
# `fdf!` (sorted by size, or the elimination's order), the Jacobian path's from its `resjac!` (without elimination, the
# model's order)
varorder(fdf!::SingleVarCostGradHess, model) = [Int(fdf!.unfixed)]
varorder(fdf!::Union{MultiVarDenseFDF, MultiVarSparseFDF, MultiVarSchurFDF}, model) = varorder(fdf!.unfixed_inds, model)
varorder(resjac!::NLSResJac, model) = varorder(resjac!.unfixed_inds, model)
varorder(::Nothing, model) = collect(1:length(model.variables))
varorder(inds::Integer, model) = [Int(inds)]
varorder(inds::AbstractVector{<:Integer}, model) = collect(Int, inds)

# The permutation p of scalar indices: entry i of the Hessian system is column p[i] of the Jacobian
function hessian_to_jacobian(hessorder::Vector{Int}, jacorder::Vector{Int}, model)
    dims = [block_dimension(model.variables[v]) for v in jacorder]
    start = Dict(v => o for (v, o) in zip(jacorder, cumsum([0; dims[1:end-1]])))
    return reduce(vcat, [start[v] .+ (1:block_dimension(model.variables[v])) for v in hessorder]; init=Int[])
end

# The readings ‖J D^-½ w‖ for a unit vector w in the Hessian system's order, before and after each of `refinements`
# refinements of w. A refinement is one step of inverse iteration on the exact JᵀJ, using the factorization held by `ls`
# (of H + λD, with H = JᵀJ up to rounding): g = D^-½ Jᵀ J D^-½ w, w ← w − D^½ (H + λD)⁻¹ D^½ g, then renormalized.
# `solve!` solves (H + λD) x = b, so b = D^½ g is JᵀJ D^-½ w in the Hessian's order, and the step subtracts D^½ x. Why:
# w comes from the rounded H, so it leaks out of J's null space by about (rounding of H) / (smallest non-zero scaled
# singular value of J), and the step removes the leak. On a J of full rank the step is zero but for rounding, so the
# refined w can be noise; but every reading, of a unit vector, is an upper bound on the smallest singular value of the
# column-scaled J, so the rank test reads the smallest. `w` is whatever vector a solve of the system gives (a static one
# for a static system). Overwrites the system's b and x; leaves `w` unchanged.
function rank_readings(J, p::Vector{Int}, sqrtd::Vector{Float64}, w::AbstractVector{Float64}, ls, linsolver::Symbol;
        refinements::Integer=REC_RANK_REFINEMENTS)
    v = zeros(size(J, 2))
    scaledproduct(w) = (v[p] .= w ./ sqrtd; J * v) # J D^-½ w, with w permuted into J's column order
    readings = [norm(scaledproduct(w))]
    for _ in 1:refinements
        ls = setb!!(ls, view((J' * scaledproduct(w))::AbstractVector{Float64}, p)) # typed: J's type is not inferred
        ls, _ = solve!!(ls, linsolver) # The factorization that gave w, so it succeeds
        w = w .- sqrtd .* DampedLinearSolve.getx(ls)
        w = w ./ norm(w)
        push!(readings, norm(scaledproduct(w)))
    end
    return readings
end

# The Jacobian for the rank test, evaluated once at the model's current values, as a plain matrix (`optimvars_nls` with no
# elimination), and the permutation from the Hessian system's order `hessorder` to its columns; with the prototype
# `optimvars_nls` builds with `:auto`. Without elimination the two prototypes are the same, so it is built once. An
# `ArgumentError` when the Jacobian path cannot be built for the model.
function rank_jacobian(model, hessorder::Vector{Int}; unfixed, numthreads, max_dense_bytes)
    _, _, resjac!, x0, J_auto = optimvars_nls(model; unfixed, numthreads, max_dense_bytes)
    J = J_auto
    J_auto isa SchurBlockJacobian &&
        ((_, _, resjac!, x0, J) = optimvars_nls(model; unfixed, numthreads, max_dense_bytes, reduction=:none))
    J = copy(J)
    resjac!(zeros(size(J, 1)), J, x0)
    return J_auto, J, hessian_to_jacobian(hessorder, varorder(resjac!, model), model)
end

# The rank test of the Jacobian (rule F), when the Hessian is ill-conditioned or could not be factorized undamped. The
# direction w is the weakest of the scaled Hessian, by inverse iteration on the undamped factorization (`w_undamped`,
# from the condition estimate, when `condition` is finite) or on the first scaled damping of `REC_RANK_DAMPINGS` that
# factorizes; then one evaluation of J, at the model's current values, read along w. Returns (ranktest, damping, t, the
# prototype `optimvars_nls` builds with `:auto` or nothing, why the Jacobian path cannot be built or "").
function jacobian_rank_test(model, ls, linsolver::Symbol, d::Vector{Float64}, condition::Float64, w_undamped, hessorder;
        unfixed, numthreads, max_dense_bytes)
    minimum(d) > 0 || return (:nodiagonal, NaN, NaN, nothing, "")
    sqrtd = sqrt.(d)
    damping, w = 0.0, w_undamped
    if !isfinite(condition) # The undamped solve did not succeed: the first damping that factorizes
        damping = NaN
        for λ in REC_RANK_DAMPINGS
            ls = dampen!!(ls, λ, d)
            ls, rho, w = scaled_inverse_iteration(ls, linsolver, sqrtd)
            isfinite(rho) && (damping = λ; break)
        end
        isnan(damping) && return (:nofactorization, NaN, NaN, nothing, "")
    end
    J_auto, J, p = try
        rank_jacobian(model, hessorder; unfixed, numthreads, max_dense_bytes)
    catch err
        err isa ArgumentError || rethrow()
        return (:nojacobian, NaN, NaN, nothing, err.msg)
    end
    return (:ran, damping, minimum(rank_readings(J, p, sqrtd, w, ls, linsolver)), J_auto, "")
end

# Seconds taken by the second of two calls of `fun`, so that compilation is excluded
function secondcall_seconds(fun)
    fun()
    t0 = time_ns()
    fun()
    return (time_ns() - t0) * 1e-9
end

# Documented in docstrings.jl
function recommendoptimizer(model::Model; unfixed=nothing, numthreads=StaticInt(Threads.nthreads()), max_dense_bytes::Integer=MAX_DENSE_BYTES)
    # Stage 1, structure: the Hessian path exactly as `:auto` builds it
    f, fdf!, x0, H = optimvars(model; unfixed, numthreads, max_dense_bytes)
    conv = convertunfixed(unfixed, model)
    nvariables = conv isa Integer ? 1 : count(conv)
    n = unfixeddims(model, conv)
    ncosts = Int(countcosts(costnum, model.costs))
    allresiduals = all(v -> eltype(v) <: AbstractResidual, values(model.costs))
    m = sum((Int(dynamic(resnum(v))) for v in values(model.costs) if eltype(v) <: AbstractResidual); init=0)
    kind = hessiansystemkind(H)
    reduction, storage = reductionstorage(kind)
    retained, eliminated = elimdims(H)

    # Stage 2, the probe: the system the optimizer would build, linearized at the current values, then factorized
    linsolver, rule_l = rule_linsolver(allresiduals, kind, isnothing(H) ? Float64 : eltype(H))
    # The system is held in a Ref while the timed closures use it: a value system (the static one) is rebound by each
    # may-mutate call
    lsref = Ref(isnothing(H) ? makehessiansystem(n, linsolver) : makehessiansystem(H, linsolver))
    linearize() = ((lsref[], c_) = probelinearize!!(lsref[], fdf!, x0); c_)
    t_cost = secondcall_seconds(() -> f(x0))
    c = 0.0
    t_linearize = secondcall_seconds(() -> (c = linearize()))
    ls = lsref[]
    (isfinite(c) && isfinitesystem(ls)) || throw(ArgumentError("The model cannot be linearized at its current values: " *
        (isfinite(c) ? "its Hessian or gradient is not finite." : "its cost is $c.")))
    d = getdiag!!(Vector{Float64}(undef, n), ls)
    d isa Vector{Float64} || (d = Vector{Float64}(d))
    diag_min, diag_max = extrema(d)
    diagspread = diag_min > 0 ? diag_max / diag_min : Inf
    status = Success
    t_solve = secondcall_seconds(() -> ((lsref[], status) = solve!!(lsref[], linsolver)))
    ls = lsref[]
    ls, condition, w = (status == Success && diag_min > 0) ? scaled_inverse_iteration(ls, linsolver, sqrt.(d)) : (ls, Inf, nothing)

    # The rank test of the Jacobian, exactly when rule F reads it
    ranktest, rank_damping, rank_t, J_auto, fallback = :notneeded, NaN, NaN, nothing, ""
    if needsranktest(allresiduals, status, condition)
        ranktest, rank_damping, rank_t, J_auto, fallback = jacobian_rank_test(model, ls, linsolver, d, condition, w,
            varorder(fdf!, model); unfixed, numthreads, max_dense_bytes)
    end

    # The dense Jacobian of the normal equations, exactly when rule F reads it
    work_hessian, work_jacobian = normalequations_work(model, conv)
    densejacobian = :notneeded
    if all(normalequations_tests(allresiduals, status, condition, kind, n, work_hessian, work_jacobian))
        densejacobian, fallback = densejacobian_probe(model, m, n; unfixed, numthreads, max_dense_bytes)
    end

    features = RecommenderFeatures(nvariables, n, ncosts, m, allresiduals, kind, retained, eliminated,
        diag_min, diag_max, diagspread, status, condition, ranktest, rank_damping, rank_t, work_hessian, work_jacobian,
        densejacobian, t_cost, t_linearize, t_solve)

    # The rules
    formulation, rule_f = rule_formulation(features)
    rule_rs = :RS_hessian
    if rule_f === :F_normalequations
        # The normal equations, formed from the dense Jacobian without elimination
        reduction, storage, rule_rs = :none, :dense, :RS_jacobian_dense
        linsolver, rule_l = :cholesky, :L_jacobian_normal
    elseif formulation === :jacobian
        # The Jacobian path as `:auto` builds it, from the prototype the rank test built
        reduction, storage = jacobianreductionstorage(J_auto)
        linsolver, rule_l = :qr, :L_jacobian
        rule_rs = :RS_jacobian
    end
    iterator, rule_i = rule_iterator(rule_f)
    rules = (formulation = rule_f, reduction = rule_rs, storage = rule_rs, linsolver = rule_l, iterator = rule_i)
    return OptimizationRecommendation(formulation, reduction, storage, linsolver, iterator, unfixed, numthreads,
        Int(max_dense_bytes), features, rules, fallback)
end

# Display

function Base.show(io::IO, rec::OptimizationRecommendation)
    print(io, "OptimizationRecommendation(formulation = ", repr(rec.formulation), ", reduction = ", repr(rec.reduction),
        ", storage = ", repr(rec.storage), ", linsolver = ", repr(rec.linsolver), ", iterator = ", repr(rec.iterator), ")")
end

# Numbers for reading: three significant digits
fmtnum(x::Real) = isfinite(x) ? string(round(Float64(x); sigdigits=3)) : string(x)
function fmttime(t::Real)
    t < 1e-6 && return string(round(t * 1e9; sigdigits=3), " ns")
    t < 1e-3 && return string(round(t * 1e6; sigdigits=3), " μs")
    t < 1 && return string(round(t * 1e3; sigdigits=3), " ms")
    return string(round(t; sigdigits=3), " s")
end

# Prints `text` word-wrapped to `width` columns, each line indented by `indent` spaces
function printwrapped(io::IO, text::AbstractString, indent::Int, width::Int=80)
    col = 0
    for word in split(text)
        if col > 0 && col + 1 + textwidth(word) > width
            println(io)
            col = 0
        end
        if col == 0
            print(io, " "^indent, word)
            col = indent + textwidth(word)
        else
            print(io, " ", word)
            col += 1 + textwidth(word)
        end
    end
    println(io)
end

condition_text(f::RecommenderFeatures) = "the condition estimate of the Jacobi-scaled Hessian, $(fmtnum(f.condition))"

# Why rule F needed the rank test: the Hessian is ill-conditioned, or could not be factorized undamped
function illconditioned_text(f::RecommenderFeatures)
    isfinite(f.condition) && return "$(condition_text(f)), is at least $(fmtnum(REC_JACOBIAN_CONDITION))"
    damped = f.ranktest === :ran ? " (the test used a scaled damping of $(fmtnum(f.rank_damping)))" : ""
    return "the undamped Hessian could not be factorized ($(f.status))$damped"
end

# What the rank test read
rank_text(f::RecommenderFeatures) = "along the Hessian's weakest direction the column-scaled Jacobian has norm " *
    "$(fmtnum(f.rank_t)), $(f.rank_t < REC_RANK_TOLERANCE ? "below" : "at least") $(fmtnum(REC_RANK_TOLERANCE))"

# The two work estimates of the normal-equations decision
work_text(f::RecommenderFeatures) = "building the dense Hessian cost by cost is estimated at $(fmtnum(f.work_hessian)) " *
    "multiply-adds against $(fmtnum(f.work_jacobian)) for one product JᵀJ of the $(f.nresiduals)×$(f.dimension) Jacobian"

# Why the normal equations from the dense Jacobian were not chosen although its tests passed; "" otherwise
function densejacobian_text(rec::OptimizationRecommendation)
    f = rec.features
    f.densejacobian === :toolarge && return " The normal equations formed from the Jacobian would cost less ($(work_text(f))), " *
        "but the dense Jacobian, $(8 * f.nresiduals * f.dimension) bytes, does not fit max_dense_bytes = $(rec.max_dense_bytes)."
    f.densejacobian === :unavailable && return " The normal equations formed from the Jacobian would cost less " *
        "($(work_text(f))), but the dense Jacobian path cannot be built for this model ($(rec.fallback))."
    return ""
end

function formulation_reason(rec::OptimizationRecommendation)
    f = rec.features
    rule = rec.rules.formulation
    rule === :F_nonresidual && return "Some costs are not residuals (AbstractResidual), so the model has no Jacobian: " *
        "the Hessian path is the only one."
    rule === :F_wellconditioned && return "Every cost is a residual, and $(condition_text(f)), is below " *
        "$(fmtnum(REC_JACOBIAN_CONDITION)): the normal equations are accurate enough." * densejacobian_text(rec)
    rule === :F_normalequations && return "Every cost is a residual, $(condition_text(f)), is below " *
        "$(fmtnum(REC_JACOBIAN_CONDITION)), the dimension, $(f.dimension), is above the static system's " *
        "$(MAX_STATIC_SYSTEM), and $(work_text(f)), at least $(fmtnum(REC_NORMAL_MARGIN)) times fewer: the Jacobian " *
        "path, forming the normal equations from J."
    rule === :F_rankdeficient && return "Every cost is a residual, and $(illconditioned_text(f)), so the rank of the " *
        "Jacobian decides: $(rank_text(f)), so J is numerically rank-deficient (a gauge freedom, or a J whose own " *
        "condition number is beyond what Float64 resolves). Factorizing J would gain nothing, and damping handles it: the " *
        "Hessian path."
    rule === :F_illconditioned && return "Every cost is a residual, and $(illconditioned_text(f)), so the rank of the " *
        "Jacobian decides: $(rank_text(f)), so J has full numerical rank, and the condition number of the column-scaled " *
        "J is at least $(fmtnum(1 / f.rank_t)). Forming JᵀJ squares the conditioning of J, so the Jacobian is factorized " *
        "instead."
    rule === :F_singular && return (f.ranktest === :nodiagonal ?
        "The Hessian has a diagonal entry that is not positive (the smallest is $(fmtnum(f.diag_min)); the undamped " *
        "solve returned $(f.status)): a direction no residual moves, or an indefinite Hessian. " :
        "The Hessian could not be factorized ($(f.status)), undamped or with any scaled damping up to " *
        "$(fmtnum(last(REC_RANK_DAMPINGS))): it is rank-deficient or indefinite. ") *
        "The rank test of the Jacobian cannot be run on it, and damping handles it: the Hessian path."
    return "Every cost is a residual, and $(illconditioned_text(f)), so the rank of the Jacobian would decide, but the " *
        "Jacobian path cannot be built for this model ($(rec.fallback)), so the Hessian path."
end

function reduction_reason(rec::OptimizationRecommendation)
    f = rec.features
    rec.rules.reduction === :RS_jacobian_dense && return "Nothing is eliminated, and the Jacobian is stored dense, which " *
        "the product JᵀJ needs."
    path = rec.rules.reduction === :RS_jacobian ? "Jacobian" : "Hessian"
    rec.reduction === :eliminate || return "What reduction = :auto builds on the $path path: no variables are eliminated " *
        (f.nvariables == 1 ? "(a single unfixed variable never is)." : "(no eliminable variables, or a structure that does not allow it).")
    rec.rules.reduction === :RS_jacobian && return "What reduction = :auto builds on the Jacobian path: the eliminable " *
        "variables are eliminated by QR."
    return "What reduction = :auto builds on the Hessian path: $(f.eliminated) of the $(f.dimension) dimensions are " *
        "eliminated (the Schur complement), leaving a reduced system of $(f.retained)."
end

function storage_reason(rec::OptimizationRecommendation)
    f = rec.features
    rec.rules.storage === :RS_jacobian_dense && return "The $(f.nresiduals)×$(f.dimension) Jacobian is stored dense, " *
        "with nothing eliminated, which the product JᵀJ needs."
    if rec.rules.storage === :RS_jacobian
        what = rec.reduction === :eliminate ? "the reduced system" : "the $(f.nresiduals)×$(f.dimension) Jacobian"
        return "What storage = :auto builds on the Jacobian path: $what is stored $(rec.storage)."
    end
    f.hessiansystem === :static && return "What storage = :auto builds: one variable of static size, so a static " *
        "(stack-allocated) $(f.dimension)×$(f.dimension) system."
    what = rec.reduction === :eliminate ? "the $(f.retained)×$(f.retained) reduced system" :
        "the $(f.dimension)×$(f.dimension) Hessian"
    how = rec.reduction === :eliminate ? ", from the predicted fill of its Cholesky factor." :
        f.nvariables == 1 ? ", as a single variable's always is." : ", from its sparsity and size."
    return "What storage = :auto builds: $what is stored $(rec.storage)$how"
end

function linsolver_reason(rec::OptimizationRecommendation)
    rule = rec.rules.linsolver
    rule === :L_jacobian && return "QR of the Jacobian, on the Jacobian path."
    rule === :L_jacobian_normal && return "Cholesky of JᵀJ, formed from the Jacobian in one product."
    rule === :L_nonresidual && return "LDLᵀ: some costs are not residuals, so the Hessian can be indefinite."
    rule === :L_sparse && return rec.linsolver === :cholesky ? "Cholesky (CHOLMOD) of the sparse Hessian: all costs are residuals." :
        "LDLᵀ: CHOLMOD does not factorize this element type in this SparseArrays."
    rule === :L_schur && return "Cholesky of the reduced system, which linsolver = :auto uses for the Schur complement."
    return "Cholesky, which linsolver = :auto uses for a $(rule === :L_static ? "static" : "dense") Hessian."
end

function iterator_reason(rec::OptimizationRecommendation)
    rec.rules.iterator === :I_rankdeficient && return "The Jacobian is numerically rank-deficient (above), so the " *
        "undamped system is singular: Levenberg-Marquardt, whose damping makes it solvable."
    return "Dogleg: a trust-region method that starts from the Gauss-Newton step and controls its length."
end

# The equivalent call to `optimize!(model, options; ...)`, as lines of code
function recommendation_call(rec::OptimizationRecommendation)
    lines = ["optimize!(model,", "    OptimizationOptions(iterator = $(repr(rec.iterator)),",
        "        linsolver = $(repr(rec.linsolver)));",
        "    formulation = $(repr(rec.formulation)), reduction = $(repr(rec.reduction)), storage = $(repr(rec.storage))"]
    extra = String[]
    if !isnothing(rec.unfixed)
        push!(extra, "unfixed = " * ((rec.unfixed isa Integer || rec.unfixed isa Type) ? string(rec.unfixed) : "unfixed"))
    end
    dynamic(rec.numthreads) == Threads.nthreads() || push!(extra, "numthreads = $(Int(dynamic(rec.numthreads)))")
    rec.max_dense_bytes == MAX_DENSE_BYTES || push!(extra, "max_dense_bytes = $(rec.max_dense_bytes)")
    if !isempty(extra)
        lines[end] *= ","
        push!(lines, "    " * join(extra, ", "))
    end
    lines[end] *= ")"
    return lines
end

function Base.show(io::IO, ::MIME"text/plain", rec::OptimizationRecommendation)
    f = rec.features
    printwrapped(io, "OptimizationRecommendation for $(f.nvariables) unfixed variable$(f.nvariables == 1 ? "" : "s") of " *
        "total dimension $(f.dimension), $(f.ncosts) cost$(f.ncosts == 1 ? "" : "s") and $(f.nresiduals) residual row" *
        "$(f.nresiduals == 1 ? "" : "s"), at the model's current values:", 0)
    for (name, reason) in ((:formulation, formulation_reason), (:reduction, reduction_reason), (:storage, storage_reason),
            (:linsolver, linsolver_reason), (:iterator, iterator_reason))
        println(io, "  ", rpad(name, 11), " = ", repr(getfield(rec, name)))
        printwrapped(io, reason(rec), 6)
    end
    printwrapped(io, "Measured once each, after a warm-up call: a cost evaluation $(fmttime(f.t_cost)), a linearization " *
        "$(fmttime(f.t_linearize)), an undamped solve $(fmttime(f.t_solve)). The thresholds are starting values, not " *
        "measured.", 0)
    println(io)
    println(io, "The same choices, by hand (with SecondOrderOptimization loaded):")
    (isnothing(rec.unfixed) || rec.unfixed isa Integer || rec.unfixed isa Type) ||
        println(io, "(`unfixed` stands for the value the recommendation was made with.)")
    lines = recommendation_call(rec)
    for (k, line) in enumerate(lines)
        k == length(lines) ? print(io, "  ", line) : println(io, "  ", line)
    end
end
