# Winding step with N pseudofermions and an N-th root split of the determinant ratio, for the plain
# step (h1) and the relaxed vortex rotation (hopt) of pf-gauge-winding.jl. Writing
# det Q² = Π_j det(Q²)^{1/N}, each pseudofermion j sees (A†A)^{1/N}, with eigenvalues
# (1+μ_k)^{1/N} = 1+ν_k, so the pseudofermion term is X_N = Σ_k ν_k G_k, G_k = Σ_j e_jk ~ Gamma(N, 1),
# unbiased for any N (<e^{-X_N}> = Π_k (1+μ_k)^{-1} = e^{-ΔS_f}), with
# <X_N> = N Σ_k ν_k → ΔS_f and Var X_N = N Σ_k ν_k² → 0 for N → ∞.
#
# Same proposals and the same draws as pf-gauge-winding.jl (same seed and order), so the N = 1 rows
# reproduce its h1 and hopt values. For N > 1, G_k from a separate generator, with ne_root draws.
# Per proposal, h and N: Tr M_N = <X_N>, Var X_N, and the acceptance sampled plainly (Pp) and from
# the tilted density G_k ~ Gamma(N, 1+ν_k) (Pq = e^{-Δ}<min(1, e^{ΔS_g+X_N})>_q).
#
# Output in <outdir>: pf-nroot-Lw<Lw>.txt (every proposal, h, N) and pf-nroot-summary.txt (means
# per Lw, h and N, appended). One process per Lw.
#
# Usage (from the repo root): julia --project=. main/Winding/pf-gauge-nroot.jl <outdir> <Lw> [<Lw> ...]
using LFTSampling, LFTU1, LinearAlgebra, SparseArrays, Random, Printf, Logging
global_logger(NullLogger())
BLAS.set_num_threads(1)

include(joinpath(@__DIR__, "pf-gauge-common.jl"))
const nwind, ne, ne_root = 5, 10_000, 5_000
const Ns = (1, 2, 4, 8, 16)
outdir = ARGS[1]; Lws = parse.(Int, ARGS[2:end])
mkpath(outdir)

fb, model = read_cnfg_info(ensfile, U1Nf2); close(fb)
am0 = model.params.am0
L1, L2 = model.params.iL
tmp, rot = deepcopy(model), deepcopy(model)
labels = ("h1", "hopt")

for Lw in Lws
    Random.seed!(1000 + Lw)                 # proposals and N = 1 draws, as pf-gauge-winding.jl
    rng = Xoshiro(2000 + Lw)                # draws for N > 1
    raw = open(joinpath(outdir, "pf-nroot-Lw$Lw.txt"), "w")
    println(raw, "# config k h N dSg dSf TrM_N VarX_N Pexact Pp Pq")
    acc = Dict((l, N) => zeros(4) for l in labels, N in Ns); n = 0
    fb, model = read_cnfg_info(ensfile, U1Nf2)
    t0 = time()
    for ic in 1:maximum(use)
        read_next_cnfg(fb, model); ic in use || continue
        Q0d = Matrix(g5D_sparse(model, am0))
        F0 = fermion_logdet(model); Sg0 = gauge_action(model)
        for k in 1:nwind
            loc = (rand(1:L1), rand(1:L2)); s = rand((-1, 1))
            tmp.U .= model.U
            winding!(Lw, tmp, sign = s, loc = loc)
            dSg = gauge_action(tmp) - Sg0
            dSf = F0 - fermion_logdet(tmp)
            Delta = dSg + dSf
            w = tmp.U ./ model.U
            hO, hV, hP, nsw = gauge_rotations(w, Lw, loc, s)

            E = randexp(ne, size(Q0d, 1))
            G = Dict(N => sum(randexp(rng, ne_root, size(Q0d, 1)) for j in 1:N) for N in Ns if N > 1)
            for (l, h) in zip(labels, (ones(ComplexF64, L1, L2), hP))
                rotate!(rot.U, tmp.U, h)
                mu = svdvals(lu(g5D_sparse(rot, am0)) \ Q0d) .^ 2 .- 1
                for N in Ns
                    nu = (1 .+ mu) .^ (1/N) .- 1
                    GN = N == 1 ? E : G[N]
                    Xp = GN * nu; Xq = GN * (nu ./ (1 .+ nu))
                    Pp = sum(x -> min(1, exp(-dSg - x)), Xp) / length(Xp)
                    Pq = exp(-Delta) * sum(x -> min(1, exp(dSg + x)), Xq) / length(Xq)
                    TrMN = N * sum(nu); VarXN = N * sum(abs2, nu)
                    println(raw, ic, " ", k, " ", l, " ", N, " ", join((dSg, dSf, TrMN, VarXN,
                            min(1, exp(-Delta)), Pp, Pq), " "))
                    acc[(l, N)] .+= [TrMN, VarXN, Pp, Pq]
                end
            end
            n += 1
        end
        flush(raw)
    end
    close(raw); close(fb)
    open(joinpath(outdir, "pf-nroot-summary.txt"), "a") do io
        for out in (stdout, io)
            @printf(out, "\nLw = %d: %d proposals, %.0f s\n", Lw, n, time() - t0)
            @printf(out, "%-6s %4s %10s %10s %10s %10s\n", "h", "N", "<TrM_N>", "<VarX_N>", "P_pf(pl)", "P_pf(tilt)")
            for l in labels, N in Ns
                a = acc[(l, N)] ./ n
                @printf(out, "%-6s %4d %10.2f %10.2f %10.3e %10.3e\n", l, N, a[1], a[2], a[3], a[4])
            end
            flush(out)
        end
    end
end
