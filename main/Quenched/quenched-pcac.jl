# PCAC correlators with Wilson / clover valence quarks on quenched configurations, from the exact
# inverse of γ₅D and averaged over all source positions (as main/Nf2/nf2-compute-ex-corrs.jl at
# 13628c0). The links of each configuration are copied into U1Nf2 workspaces, one per csw.
#
# Two degenerate valence flavours, non-singlet operators P = ψ̄₁γ₅ψ₂, A₀ = ψ̄₁γ₀γ₅ψ₂ (time is
# direction 2, so γ₀ = γ₂ = σʸ). With S = D⁻¹ = Q⁻¹γ₅, Q = γ₅D, and S(y,x) = γ₅S(x,y)†γ₅:
#   f_P(t) =  Σ tr[S(x,y) S(x,y)†]          (> 0)
#   f_A(t) = -Σ tr[γ₀ S(x,y) S(x,y)†]  =  2 Σ Im (S S†)₁₂
# summed over x, y with t_x - t_y = t and normalized by the number of sources L·T. The γ₅ of the
# source spin cancels in both, so Q⁻¹ is used directly. PCAC: ∂₀f_A = 2 m f_P.
#
# Usage (from the repo root): julia main/Quenched/quenched-pcac.jl <infile>
import Pkg
Pkg.activate(".")
using TOML

length(ARGS) == 1 || error("Only one argument is expected! (Path to input file)")
isfile(ARGS[1]) || error("Path provided is not a file")
infile = ARGS[1]
pdata = TOML.parsefile(infile)

using LFTSampling
using LFTU1
using LinearAlgebra
using Logging
using Dates

ensfile = pdata["Ensemble"]["file"]
start = get(pdata["Ensemble"], "start", 1)
nconf = get(pdata["Ensemble"], "nconf", 0)            # 0: until the end
csws = Float64.(pdata["Valence"]["csw"])
masses = [Float64.(m) for m in pdata["Valence"]["masses"]]  # one list per csw
length(masses) == length(csws) || error("One list of masses per csw is needed")
outdir = get(pdata["Output"], "dir", joinpath(dirname(ensfile), "pcac"))
nthreads = get(pdata["Output"], "blas_threads", 1)
BLAS.set_num_threads(nthreads)

isfile(ensfile) || error("Ensemble file not found: $ensfile")
ncfgs = LFTSampling.count_configs(ensfile)
nconf == 0 && (nconf = ncfgs - start + 1)
finish = start + nconf - 1
finish <= ncfgs || error("Only $ncfgs configurations in $ensfile")

fb, qmodel = read_cnfg_info(ensfile, U1Quenched)
L, T = qmodel.params.iL
V = 2L*T
valence = [U1Nf2(Float64, iL = (L, T), beta = qmodel.params.beta, am0 = 0.0,
                 BC = PeriodicBC, csw = c) for c in csws]

mkpath(outdir)
cp(infile, joinpath(outdir, basename(infile)), force = true)
logio = open(joinpath(outdir, "log.txt"), "a+")
global_logger(SimpleLogger(logio))
@info "QUENCHED PCAC MEASUREMENT $(now())" ensfile qmodel.params start finish csws masses

# Dense Q = γ₅D at mass am0, column by column (column-major (x, t, spin) ordering)
function dense_g5D!(Q, e, o, u1ws, am0)
    for k in 1:size(Q, 2)
        e .= 0
        e[k] = 1
        gamm5Dw!(o, e, am0, u1ws)
        Q[:, k] .= vec(o)
    end
    return Q
end

# f_P(t), f_A(t) from Qi = Q⁻¹ reshaped as (x, t, s, y, t0, s')
function pcac_correlators!(fP, fA, Qi, L, T)
    fP .= 0
    fA .= 0
    for t0 in 1:T, dt in 0:T-1
        t = mod1(t0 + dt, T)
        B1 = view(Qi, :, t, 1, :, t0, :)
        B2 = view(Qi, :, t, 2, :, t0, :)
        fP[dt+1] += sum(abs2, B1) + sum(abs2, B2)
        fA[dt+1] += 2 * imag(sum(B1 .* conj.(B2)))
    end
    fP ./= L*T
    fA ./= L*T
    return nothing
end

fname(kind, c, m) = joinpath(outdir, "$(kind)_csw$(c)_m$(m).txt")
function write_line(file, i, v)
    open(file, "a") do io
        println(io, i, ",", join(v, ","))
    end
end

Q = zeros(ComplexF64, V, V)
e = zeros(ComplexF64, L, T, 2)
o = similar(e)
fP = zeros(T)
fA = zeros(T)

LFTSampling.read_cnfg_n(fb, start, qmodel)
for i in start:finish
    i > start && read_next_cnfg(fb, qmodel)
    write_line(joinpath(outdir, "topcharge.txt"), i, [top_charge(qmodel)])
    for (ic, c) in enumerate(csws)
        valence[ic].U .= qmodel.U
        for m in masses[ic]
            dense_g5D!(Q, e, o, valence[ic], m)
            Qi = reshape(Matrix(inv(Hermitian(Q))), L, T, 2, L, T, 2)
            pcac_correlators!(fP, fA, Qi, L, T)
            write_line(fname("fP", c, m), i, fP)
            write_line(fname("fA", c, m), i, fA)
        end
    end
    @info "CONFIG $i done $(now())"
    flush(logio)
end
close(fb)
@info "Measurement finished succesfully"
close(logio)
