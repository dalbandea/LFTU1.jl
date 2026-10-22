# Distribution of the one-pseudofermion estimate of the fermion part of a winding, against the exact
# determinant ratio, on one configuration and one winding (h = 1, the plain step).
#
# For npf independent pseudofermions, drawn with the production code (generate_pseudofermions!:
# η complex Gaussian with <|η|²> = 1 per component, φ = γ₅D η), the two terms of the pseudofermion
# action, S0 = φ†Q(U)⁻²φ and S1 = φ†Q(U')⁻²φ (pfaction, CG), so that X = S1 - S0 is the fermion part of
# ΔS_pf. Since S0 = η†η exactly, the column |η|² checks the solver. The unbiasedness
# <e^{-X}> = e^{-ΔS_f} is what the data should show for large npf.
# Also, from a dense SVD of A = Q(U')⁻¹Q(U), the eigenvalues 1+μ_k of A†A, which give the exact
# distribution of X = Σ_k μ_k e_k (e_k standard exponential), Tr M = Σμ_k = <X> and Var X = Σμ_k².
#
# Output in <outdir>: pf-vs-exact.txt (header with the configuration, the winding, ΔS_g, ΔS_f, Tr M,
# Var X; one line per pseudofermion: i S0 S1 |η|²) and mu.txt (the μ_k).
#
# Usage (from the repo root):
#   julia --project=. main/Winding/pf-vs-exact.jl <outdir> [Lw = 20] [config = 2001] [npf = 10000] [seed = 1]
using LFTSampling, LFTU1, LinearAlgebra, SparseArrays, Random, Printf, Logging
global_logger(NullLogger())
BLAS.set_num_threads(1)

include(joinpath(@__DIR__, "pf-gauge-common.jl"))
outdir = ARGS[1]
Lw, config, npf, seed = (parse(Int, get(ARGS, i, d)) for (i, d) in ((2, "20"), (3, "2001"), (4, "10000"), (5, "1")))
mkpath(outdir)
Random.seed!(seed)

fb, model = read_cnfg_info(ensfile, U1Nf2)
for i in 1:config
    read_next_cnfg(fb, model)
end
close(fb)
am0 = model.params.am0
L1, L2 = model.params.iL

loc = (rand(1:L1), rand(1:L2)); s = rand((-1, 1))
wnd = deepcopy(model)
winding!(Lw, wnd, sign = s, loc = loc)
dSg = gauge_action(wnd) - gauge_action(model)
dSf = fermion_logdet(model) - fermion_logdet(wnd)

Q0d = Matrix(g5D_sparse(model, am0))
mu = svdvals(lu(g5D_sparse(wnd, am0)) \ Q0d) .^ 2 .- 1
@printf("config %d, Lw %d at %s, sign %d: dSg = %.4f, dSf = %.6f, sum log(1+mu) = %.6f, Tr M = %.2f, Var X = %.1f\n",
        config, Lw, loc, s, dSg, dSf, sum(log1p, mu), sum(mu), sum(abs2, mu))
open(joinpath(outdir, "mu.txt"), "w") do io
    println(io, "# mu_k, eigenvalues of A†A minus 1, A = Q(U')^{-1}Q(U)")
    foreach(m -> println(io, m), mu)
end

ws = LFTSampling.sampler(model, HMC(integrator = OMF4(1.0, 5)))
out = open(joinpath(outdir, "pf-vs-exact.txt"), "w")
println(out, "# config $config Lw $Lw loc $(loc[1]) $(loc[2]) sign $s seed $seed npf $npf")
println(out, "# dSg $dSg dSf $dSf TrM $(sum(mu)) VarX $(sum(abs2, mu))")
println(out, "# i S0=phi'Q^-2phi S1=phi'Q'^-2phi |eta|^2")
t0 = time()
for i in 1:npf
    generate_pseudofermions!(model, ws)           # ws.X = η, ws.F = φ = γ₅D η
    eta2 = sum(abs2, ws.X)
    S0 = LFTU1.pfaction(model, ws)                     # overwrites ws.X, keeps ws.F
    S1 = LFTU1.pfaction(wnd, ws)
    println(out, i, " ", S0, " ", S1, " ", eta2)
    i % 1000 == 0 && (flush(out); @printf("%d pseudofermions, %.0f s\n", i, time() - t0); flush(stdout))
end
close(out)
