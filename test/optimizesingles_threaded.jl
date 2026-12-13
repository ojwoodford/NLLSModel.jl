using NLLSModel, Test, Static, StaticArrays, SparseArrays, Random, LinearAlgebra
using SecondOrderOptimization

include("fixtures/loader.jl")
fixture("optimizesingles")

# The testsets of optimizesingles.jl whose behaviour depends on the thread count (the `threaded` group, run on 1 and on 4
# threads). On several threads a run of variables is split into contiguous chunks, one task each (improvements.md item 35);
# the solutions and the counts must be those of one thread, bit for bit.
@testset "optimizesingles.jl, threaded" begin
    nt = Threads.nthreads()
    counts(r) = (r.niterations, r.costcomputations, r.gradientcomputations, r.linearsolves, r.termination, r.iterator)
    landmarks(model) = findall(v -> v isa SVector{3, Float64}, model.variables)

    # Through the front door: large enough a run to be threaded at the per-task floor, and the cases that are not
    @testset "at $nt threads as at one: $name" for (name, make, variables) in (
            ("landmarks by type, a large run", bigbaproblem, SVector{3, Float64}),
            ("landmarks by index, in an order of their own", bigbaproblem, m -> shuffle(MersenneTwister(3), landmarks(m))),
            ("cameras by index", baproblem, [5, 1, 3]),
            ("several types and sizes, no shared cost", () -> mixedproblem()[1], [2, 5, 6, 1, 3]),
            ("one variable", baproblem, m -> landmarks(m)[1:1]),
            ("fewer variables than threads", baproblem, m -> landmarks(m)[1:max(1, nt - 1)]),
            ("an empty list", baproblem, Int[]))
        one = make()
        many = deepcopy(one)
        vars = variables isa Function ? variables(one) : variables
        r1 = optimizesingles!(one, SingleOptions, vars; numthreads=static(1))
        rn = optimizesingles!(many, SingleOptions, vars) # every thread, the default
        @test many.variables == one.variables
        @test counts(rn) == counts(r1)
        @test rn.startcost ≈ r1.startcost && rn.bestcost ≈ r1.bestcost
    end

    @testset "the large run is threaded" begin
        model = bigbaproblem()
        indices = landmarks(model)
        costsof = NLLSModel.costsbyvariable(model)
        work = NLLSModel.singleswork(model, indices, costsof)
        @test NLLSModel.singlestasks(work, nt, length(indices)) == min(nt, work ÷ max(1, NLLSModel.MIN_WORK_PER_TASK_SINGLES))
        @test NLLSModel.singlestasks(typemax(Int) ÷ 2, 4, 3) == 3 # never more tasks than variables
        @test NLLSModel.singlestasks(work, 1, length(indices)) == 1
    end

    # A shared cost: the whole call is serial, in the order given, and gives what one thread gives
    @testset "variables that share a cost: $name" for (name, make, variables) in (
            ("mixed types, two links", () -> mixedproblem()[1], 1:7),
            ("cameras with landmarks", baproblem, m -> vcat(1:3, landmarks(m))))
        one = make()
        many = deepcopy(one)
        ref = deepcopy(one)
        vars = variables isa Function ? variables(one) : variables
        @test NLLSModel.singlesshared(one, collect(vars))
        r1 = optimizesingles!(one, SingleOptions, vars; numthreads=static(1))
        rn = optimizesingles!(many, SingleOptions, vars; numthreads=4)
        @test many.variables == one.variables
        @test counts(rn) == counts(r1) && rn.startcost == r1.startcost && rn.bestcost == r1.bestcost
    end
    @test !NLLSModel.singlesshared(baproblem(), [5, 1, 3])
    @test !NLLSModel.singlesshared(mixedproblem()[1], [2, 5, 6, 1, 3])

    # The threaded run itself, with the number of tasks forced (the per-task floor bypassed): any split gives the solutions
    # and counts of one task
    @testset "a threaded run of $ntasks tasks" for ntasks in (2, 3, 4, 7)
        one = baproblem()
        many = deepcopy(one)
        run = landmarks(one)
        costsof = NLLSModel.costsbyvariable(one)
        sub = Model(one.variables, typeof(one).parameters[2])
        r1 = SinglesExt.optimizerun!(sub, one, SingleOptions, run, costsof, Float64, NLLSModel.MAX_DENSE_BYTES, SinglesExt.emptyresult(SingleOptions))
        rn = SinglesExt.threadedrun!(many, SingleOptions, run, costsof, Float64, NLLSModel.MAX_DENSE_BYTES, ntasks)
        @test many.variables == one.variables
        @test counts(rn) == counts(r1)
        @test rn.startcost ≈ r1.startcost && rn.bestcost ≈ r1.bestcost
    end

    # Each task builds one setup, at its first variable: after it, a variable costs no allocation. Measured on a chunk, the
    # task's work, ordered so its first variable has the most costs (the sub-model's storage then never grows)
    @testset "a task allocates nothing per variable" begin
        model = bigbaproblem()
        costsof = NLLSModel.costsbyvariable(model)
        run = sort(landmarks(model); by=i -> -length(nzrange(costsof, i)), alg=Base.Sort.MergeSort)
        chunk = SinglesExt.SinglesChunk(model, SingleOptions, costsof, Float64, NLLSModel.MAX_DENSE_BYTES)
        @test chunkallocs(chunk, view(run, 1:5)) == chunkallocs(chunk, view(run, 1:200))
    end
end
