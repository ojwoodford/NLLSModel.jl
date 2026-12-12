# optimizesingles! on several threads (improvements.md item 35): what it needs of the model. The solves themselves are the
# SecondOrderOptimization extension's (`optimizerun!`); here are the independence check, the work estimate and the
# threaded driver.
#
# A run's variables are split into contiguous chunks, one task each. Each task builds its own sub-model, linear system and
# optimizer workspace for its chunk; the map from a variable to its costs (`costsbyvariable`) is shared and only read.
# Two tasks must not solve variables that share a cost (one would read the slot the other writes), so the call is
# threaded only if no cost depends on two of the named variables (`singlesshared`), checked once per call.

# Whether some cost depends on two or more of the variables `indices`: one pass over the variable-cost map
function singlesshared(model::Model, indices::AbstractVector{<:Integer})
    named = falses(length(model.variables))
    named[indices] .= true
    varcost = getvarcostmap(model)
    rows = rowvals(varcost)
    @inbounds for c in axes(varcost, 2)
        k = 0
        for p in nzrange(varcost, c)
            k += named[rows[p]]
            k > 1 && return true
        end
    end
    return false
end

# The work of a run, for the per-task floor: for each variable its number of costs times d(d + 1), d the variables'
# dimension (the Hessian fill's estimate per residual row, src/multithreading.jl, without the rows)
function singleswork(model::Model, run::AbstractVector{<:Integer}, costsbyvar::SparseMatrixCSC)
    d = Int(dynamic(nvars(model.variables[first(run)])))
    ncosts = 0
    for i in run
        ncosts += length(nzrange(costsbyvar, i))
    end
    return ncosts * d * (d + 1)
end

# The per-task floor of optimizesingles!'s work estimate. A starting value (rules.md 26), from one measurement, listed in
# improvements.md item 5: the smallest case measured (16 landmarks of 4 costs, work 768) was 1.7x faster on 4 threads,
# so it is set to give that case 4 tasks; nothing smaller was measured (item 35, T1, 2026-12-11).
const MIN_WORK_PER_TASK_SINGLES = 192

# The number of tasks for a run of `len` variables: the one threading rule (`threadcount`), never more tasks than variables
singlestasks(work::Integer, numthreads::Integer, len::Integer, floor::Integer=MIN_WORK_PER_TASK_SINGLES) =
    threadcount(work, floor, numthreads, len)

# The threaded run: `f(chunk)` returns the result of solving the variables of `chunk` (a contiguous view of `run`), on a
# setup of its own; `results[t]` receives task t's. The caller sums them in task order.
struct SinglesTaskArgs{F, R, RS}
    f::F
    run::R
    results::RS
end
function singles_task!(args::SinglesTaskArgs, t::Integer, ntasks::Integer)
    @inbounds args.results[t] = args.f(view(args.run, chunk_indices(length(args.run), ntasks, t)))
    return nothing
end
function singles_threaded!(f::F, run::AbstractVector{<:Integer}, results::AbstractVector) where F
    ntasks = length(results)
    args = SinglesTaskArgs(f, run, results)
    targs = threadargs(args)
    GC.@preserve args begin
        @batch for t in 1:ntasks
            singles_task!(fromthreadargs(targs), t, ntasks)
        end # COV_EXCL_LINE
    end
    return results
end
