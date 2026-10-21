# One-pseudofermion noise of the winding step when the pseudofermion is rotated by a gauge
# transformation h along with the move, (U, φ) -> (U', hφ). The pseudofermion then sees U'' = h⁻¹U'
# against U, with A = Q(U'')⁻¹Q(U), eigenvalues of A†A = 1 + μ_k, and ΔS_pf = ΔS_g + X,
# X = Σ μ_k e_k (e_k standard exponential). ΔS_f = Σ ln(1+μ_k) does not depend on h.
#
# Rotations, all on the same proposals (position, sign):
#   h1     h = 1 (the plain winding step)
#   hOmega h = Ω on the block, 1 outside
#   hvort  h = Ω Ω̃* on the block interior: U'' is the winding with the phase of Ω spread over the
#          block as the azimuthal angle around a plaquette near the centre (a vortex)
#   hopt   hvort relaxed to the minimum of D = Σ_links |1 - U''/U|² (gauge fixing of the change)
# The change U'/U = Ω(x)Ω*(x+μ) does not depend on U, so D and every h depend on the move only.
#
# Per proposal: ΔS_g, ΔS_f (sparse LU), Σ ln(1+μ) (check), Tr M = Σμ, Tr M² = Σμ², min/max μ, the
# exact acceptance min(1, e^{-Δ}) and the 1-pf acceptance <min(1, e^{-ΔS_g - X})>_e, sampled with
# ne draws plainly (Pp) and from the tilted density e_k ~ Exp(1+μ_k) (Pq = e^{-Δ}<min(1, e^{ΔS_g+X})>_q).
#
# Output in <outdir>: pf-gauge-Lw<Lw>.txt (every proposal and h) and pf-gauge-summary.txt (means per Lw
# and h, appended). One process per Lw; runs of 200 proposals took 25-30 min each on som6.
#
# Usage (from the repo root): julia --project=. main/Winding/pf-gauge-winding.jl <outdir> <Lw> [<Lw> ...]
using LFTSampling, LFTU1, LinearAlgebra, SparseArrays, Random, Printf, Logging
global_logger(NullLogger())
BLAS.set_num_threads(1)

include(joinpath(@__DIR__, "pf-gauge-common.jl"))
const nconf, nwind, ne = length(use), 5, 10_000
outdir = ARGS[1]; Lws = parse.(Int, ARGS[2:end])
mkpath(outdir)

fb, model = read_cnfg_info(ensfile, U1Nf2); close(fb)
am0 = model.params.am0
L1, L2 = model.params.iL
tmp, rot = deepcopy(model), deepcopy(model)
labels = ("h1", "hOmega", "hvort", "hopt")

for Lw in Lws
    Random.seed!(1000 + Lw)
    raw = open(joinpath(outdir, "pf-gauge-Lw$Lw.txt"), "w")
    println(raw, "# config k h dSg dSf sumlog1p TrM TrM2 mumin mumax D Pexact Pp Pq")
    acc = Dict(l => zeros(9) for l in labels); n = 0; sweeps = Int[]
    fb, model = read_cnfg_info(ensfile, U1Nf2)
    t0 = time()
    for ic in 1:maximum(use)
        read_next_cnfg(fb, model); ic in use || continue
        Q0 = g5D_sparse(model, am0); Q0d = Matrix(Q0)
        F0 = fermion_logdet(model); Sg0 = gauge_action(model)
        for k in 1:nwind
            loc = (rand(1:L1), rand(1:L2)); s = rand((-1, 1))
            tmp.U .= model.U
            winding!(Lw, tmp, sign = s, loc = loc)
            dSg = gauge_action(tmp) - Sg0
            dSf = F0 - fermion_logdet(tmp)
            Delta = dSg + dSf
            w = tmp.U ./ model.U

            hO, hV, hP, nsw = gauge_rotations(w, Lw, loc, s); push!(sweeps, nsw)

            E = randexp(ne, size(Q0d, 1))
            for (l, h) in zip(labels, (ones(ComplexF64, L1, L2), hO, hV, hP))
                rotate!(rot.U, tmp.U, h)
                D = dist(rot.U, model.U)
                B = lu(g5D_sparse(rot, am0)) \ Q0d
                mu = svdvals(B) .^ 2 .- 1
                Xp = E * mu; Xq = E * (mu ./ (1 .+ mu))
                Pp = sum(x -> min(1, exp(-dSg - x)), Xp) / ne
                Pq = exp(-Delta) * sum(x -> min(1, exp(dSg + x)), Xq) / ne
                vals = (dSg, dSf, sum(log1p, mu), sum(mu), sum(abs2, mu), minimum(mu), maximum(mu), D,
                        min(1, exp(-Delta)), Pp, Pq)
                println(raw, ic, " ", k, " ", l, " ", join(vals, " "))
                acc[l] .+= [abs(vals[3] - dSf), vals[4], vals[5], vals[6], vals[8], vals[9], Pp, Pq, dSf]
            end
            n += 1
        end
        flush(raw)
    end
    close(raw); close(fb)
    open(joinpath(outdir, "pf-gauge-summary.txt"), "a") do io
        for out in (stdout, io)
            @printf(out, "\nLw = %d: %d proposals, %.0f s, relaxation sweeps %d-%d\n", Lw, n, time() - t0,
                    minimum(sweeps), maximum(sweeps))
            @printf(out, "%-7s %10s %9s %9s %8s %8s %10s %10s %10s %8s\n", "h", "<|chk|>", "<TrM>", "<TrM2>",
                    "<mumin>", "D", "P_exact", "P_pf(pl)", "P_pf(tilt)", "<dSf>")
            for l in labels
                a = acc[l] ./ n
                @printf(out, "%-7s %10.1e %9.2f %9.2f %8.3f %8.2f %10.3e %10.3e %10.3e %8.3f\n", l, a[1], a[2], a[3],
                        a[4], a[5], a[6], a[7], a[8], a[9])
            end
            flush(out)
        end
    end
end
