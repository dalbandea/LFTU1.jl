# Where the extreme eigenvalues of A†A sit, A = Q(U'')⁻¹Q(U), for the plain winding step (h1) and
# the relaxed vortex rotation (hopt) of pf-gauge-winding.jl: at the vortex core (a local, UV
# effect of the link changes) or on the low modes of Q (an IR, gauge-invariant effect of the change
# of topology). With A = W Σ V† (SVD), the eigenvectors of A†A are the columns v_k of V, and
# A v_k = σ_k w_k. A large σ_k needs Q(U'')⁻¹ to amplify, so w_k is compared with the low modes of
# Q(U''); a small σ_k needs Q(U) v_k to be small, so v_k is compared with the low modes of Q(U).
#
# Per proposal, h and valence mass m (the sea mass is 0; a heavier m lifts the low modes):
# - Tr M, Tr M², max/min μ, number of μ > 5, 1-pf acceptance (tilted estimator, as pf-gauge-winding.jl),
#   lowest |λ| of Q(U) and Q(U'') with the participation ratio and distance from the core of their
#   eigenvectors;
# - for the 5 largest and the 5 smallest μ: participation ratio PR = 1/Σ_x ρ(x)² (ρ the density
#   summed over spin; 1 for one site, V for a uniform vector), mean distance <r> from the centre of
#   the block (the vortex core) and weight within r ≤ 3, of v_k and w_k; overlap of v_k with the
#   nlow lowest modes of Q(U) and of w_k with those of Q(U'') (random vector: nlow/(2V)).
#
# Output in <outdir>: pf-modes-Lw<Lw>.txt (one "P" line per proposal, h and m, followed by its "E"
# lines for the extreme modes) and pf-modes-summary.txt (means per Lw, h and m, appended).
#
# Usage (from the repo root): julia --project=. main/Winding/pf-gauge-modes.jl <outdir> <Lw> [<Lw> ...]
using LFTSampling, LFTU1, LinearAlgebra, SparseArrays, Random, Printf, Logging
global_logger(NullLogger())
BLAS.set_num_threads(1)

include(joinpath(@__DIR__, "pf-gauge-common.jl"))
const confs = use[[1, 11, 21, 31]]
const nwind, ne, nlow, next = 5, 10_000, 16, 5
const masses = (0.0, 0.1, 0.2)
outdir = ARGS[1]; Lws = parse.(Int, ARGS[2:end])
mkpath(outdir)

fb, model = read_cnfg_info(ensfile, U1Nf2); close(fb)
L1, L2 = model.params.iL
tmp, rot = deepcopy(model), deepcopy(model)
labels = ("h1", "hopt")

pdist(a, b, L) = (d = mod(a - b, L); min(d, L - d))

# Participation ratio, mean distance from c and weight within r ≤ 3 of a vector in (x, t, spin) order
function locality(v, c)
    rho = vec(sum(abs2, reshape(v, L1, L2, 2), dims = 3)); rho ./= sum(rho)
    r = vec([hypot(pdist(x1, c[1], L1), pdist(x2, c[2], L2)) for x1 in 1:L1, x2 in 1:L2])
    return 1/sum(abs2, rho), sum(rho .* r), sum(rho[r .<= 3])
end

# nlow eigenpairs of the hermitian Q with smallest |λ|
function lowmodes(Qd)
    e = eigen(Hermitian(Qd)); idx = sortperm(abs.(e.values))[1:nlow]
    return e.values[idx], e.vectors[:, idx]
end

overlap(u, v) = sum(abs2, u' * v) / sum(abs2, v)

for Lw in Lws
    Random.seed!(3000 + Lw)
    raw = open(joinpath(outdir, "pf-modes-Lw$Lw.txt"), "w")
    println(raw, "# P config k h m TrM TrM2 mumax mumin n(mu>5) Pq dSf lam1(Q) PR,<r> lam1(Q'') PR,<r>")
    println(raw, "# E big|small rank mu PR_v <r>_v f3_v PR_w <r>_w f3_w ovQ_v ovQ''_w")
    acc = Dict((l, m) => zeros(14) for l in labels, m in masses); n = 0
    fb, model = read_cnfg_info(ensfile, U1Nf2)
    t0 = time()
    for ic in 1:maximum(confs)
        read_next_cnfg(fb, model); ic in confs || continue
        Sg0 = gauge_action(model)
        for k in 1:nwind
            loc = (rand(1:L1), rand(1:L2)); s = rand((-1, 1))
            tmp.U .= model.U
            winding!(Lw, tmp, sign = s, loc = loc)
            dSg = gauge_action(tmp) - Sg0
            w = tmp.U ./ model.U
            hO, hV, hP, nsw = gauge_rotations(w, Lw, loc, s)
            c = (loc[1] - 1 + vortex_centre(Lw), loc[2] - 1 + vortex_centre(Lw))
            E = randexp(ne, 2*L1*L2)
            for (l, h) in zip(labels, (ones(ComplexF64, L1, L2), hP)), m in masses
                rotate!(rot.U, tmp.U, h)
                Q0d = Matrix(g5D_sparse(model, m)); Qpd = Matrix(g5D_sparse(rot, m))
                F = svd(Qpd \ Q0d)
                mu = F.S .^ 2 .- 1
                dSf = sum(log1p, mu)            # = exact ΔS_f at this mass (checked in pf-gauge-winding.jl)
                Pq = exp(-dSg - dSf) * sum(x -> min(1, exp(dSg + x)), E * (mu ./ (1 .+ mu))) / ne
                l0, u0 = lowmodes(Q0d); lp, up = lowmodes(Qpd)
                loc0, locp = locality(u0[:, 1], c), locality(up[:, 1], c)
                println(raw, "P ", ic, " ", k, " ", l, " ", m, " ", join((sum(mu), sum(abs2, mu), maximum(mu),
                        minimum(mu), count(>(5), mu), Pq, dSf, abs(l0[1]), loc0[1], loc0[2], abs(lp[1]),
                        locp[1], locp[2]), " "))
                a = zeros(14)
                for (kind, ks) in (("big", 1:next), ("small", length(mu):-1:length(mu)-next+1)), (rank, kk) in enumerate(ks)
                    lv = locality(F.V[:, kk], c); lw = locality(F.U[:, kk], c)
                    ov, ow = overlap(u0, F.V[:, kk]), overlap(up, F.U[:, kk])
                    println(raw, "E ", kind, " ", rank, " ", join((mu[kk], lv..., lw..., ov, ow), " "))
                    # big: w_k against Q(U''); small: v_k against Q(U)
                    kind == "big" ? (a[7:10] .+= [lw..., ow] ./ next) : (a[11:14] .+= [lv..., ov] ./ next)
                end
                a[1:6] .= (sum(mu), sum(abs2, mu), maximum(mu), Pq, abs(lp[1]), locp[2])
                acc[(l, m)] .+= a
            end
            n += 1
        end
        flush(raw)
    end
    close(raw); close(fb)
    open(joinpath(outdir, "pf-modes-summary.txt"), "a") do io
        for out in (stdout, io)
            @printf(out, "\nLw = %d: %d proposals, %.0f s; big: w_k of the 5 largest mu, small: v_k of the 5 smallest; random overlap %.3f\n",
                    Lw, n, time() - t0, nlow/(2*L1*L2))
            @printf(out, "%-5s %4s %8s %9s %7s %9s %8s %6s | %6s %6s %5s %6s | %6s %6s %5s %6s\n", "h", "m", "<TrM>",
                    "<TrM2>", "<mumax>", "P_pf", "lam1(Q'')", "<r>", "PRbig", "<r>big", "f3big", "ovbig",
                    "PRsm", "<r>sm", "f3sm", "ovsm")
            for l in labels, m in masses
                a = acc[(l, m)] ./ n
                @printf(out, "%-5s %4.1f %8.2f %9.1f %7.2f %9.2e %8.4f %6.2f | %6.1f %6.2f %5.2f %6.3f | %6.1f %6.2f %5.2f %6.3f\n",
                        l, m, a...)
            end
            flush(out)
        end
    end
end
