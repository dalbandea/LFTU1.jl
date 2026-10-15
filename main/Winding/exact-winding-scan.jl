# Acceptance of the plain winding step when the Metropolis step uses the exact fermion weight
# (winding_step_exact!: sparse LU of γ5D, ΔS = ΔS_g - Δ ln det(D†D)) instead of a pseudofermion,
# as a function of the winding size Lw, on configurations of an existing Nf = 2 ensemble.
#
# Infile sections (each of Static and Chains is optional):
# - ["Static"]: on nconf configurations evenly spaced in [first, last], nwind random windings
#   (position and sign) per configuration and Lw; mean ΔS and acceptance <min(1, e^{-ΔS})>.
#   With "raw" (a file name) in the section, every (configuration, Lw, ΔS_g, ΔS_f) is also
#   written there, in the output directory.
# - ["Chains"]: for each Lw, a Markov chain of ntraj trajectories, HMC + one exact winding step
#   per trajectory, started from configuration start_config; acceptance rate and changes of Q.
#
# Usage (from the repo root): julia main/Winding/exact-winding-scan.jl <infile>
import Pkg
Pkg.activate(".")
using TOML

length(ARGS) == 1 || error("Only one argument is expected! (Path to input file)")
isfile(ARGS[1]) || error("Path provided is not a file")
pdata = TOML.parsefile(ARGS[1])

using LFTSampling, LFTU1, Statistics, Printf, Random, Logging
global_logger(NullLogger())      # sample! logs every step
Random.seed!(get(pdata["Ensemble"], "seed", 7))

ensfile = pdata["Ensemble"]["file"]
fb, model = read_cnfg_info(ensfile, U1Nf2)
ncfgs = LFTSampling.count_configs(ensfile)
@printf("Ensemble %s: %d configurations, %s\n", basename(ensfile), ncfgs, model.params)

if haskey(pdata, "Static")
    p = pdata["Static"]
    Lws = p["Lw"]; nwind = p["nwind"]
    use = round.(Int, range(p["first"], p["last"], length = p["nconf"]))
    stats = Dict(Lw => NamedTuple[] for Lw in Lws)
    tmp = deepcopy(model)
    rawio = haskey(p, "raw") ? open(joinpath(pdata["Output"]["dir"], p["raw"]), "w") : nothing
    rawio === nothing || println(rawio, "# config Lw dSg dSf")
    t0 = time()
    # read_cnfg_n(fb, n, ...) skips n configurations from the current position, so read sequentially
    for i in 1:maximum(use)
        read_next_cnfg(fb, model); i in use || continue
        Sg0 = gauge_action(model); F0 = fermion_logdet(model)
        for Lw in Lws, k in 1:nwind
            tmp.U .= model.U
            winding!(Lw, tmp, sign = rand((-1, 1)))
            dSg = gauge_action(tmp) - Sg0
            dSf = -(fermion_logdet(tmp) - F0)
            push!(stats[Lw], (; dSg, dSf, dS = dSg + dSf))
            rawio === nothing || println(rawio, i, " ", Lw, " ", dSg, " ", dSf)
        end
    end
    rawio === nothing || close(rawio)
    @printf("\nStatic: %d configurations x %d windings per Lw (%.0f s)\n", length(use), nwind, time() - t0)
    @printf("%4s %10s %10s %10s %14s %10s\n", "Lw", "<ΔS_g>", "<ΔS_f>", "<ΔS>", "<min(1,e^-ΔS)>", "P(ΔS<0)")
    for Lw in Lws
        s = stats[Lw]; dS = [x.dS for x in s]
        @printf("%4d %10.2f %10.2f %10.2f %14.3e %10.4f\n", Lw, mean(x.dSg for x in s),
                mean(x.dSf for x in s), mean(dS), mean(min.(1, exp.(-dS))), mean(dS .< 0))
    end
    flush(stdout)
end

if haskey(pdata, "Chains")
    p = pdata["Chains"]
    ntraj = p["ntraj"]
    close(fb)                    # reopen: read_cnfg_n counts from the current position
    fb, model = read_cnfg_info(ensfile, U1Nf2)
    LFTSampling.read_cnfg_n(fb, p["start_config"], model)
    start = deepcopy(model)
    @printf("\nChains: %d trajectories, HMC OMF4(%.1f, %d) + 1 exact winding per trajectory, from configuration %d\n",
            ntraj, p["tau"], p["nsteps"], p["start_config"])
    @printf("%4s %12s %10s %10s %10s %12s\n", "Lw", "wind. acc.", "Q changes", "min Q", "max Q", "s/traj")
    for Lw in p["Lw"]
        m = deepcopy(start)
        ws = LFTSampling.sampler(m, HMC(integrator = OMF4(p["tau"], p["nsteps"])))
        acc = 0.0; Qs = Int[]
        t = @elapsed for i in 1:ntraj
            acc += sample!(m, ws, N_windings = 1, Lw = Lw, exact_winding = true)
            push!(Qs, round(Int, top_charge(m)))
        end
        @printf("%4d %12.3f %10d %10d %10d %12.3f\n", Lw, acc/ntraj, count(!=(0), diff(Qs)),
                minimum(Qs), maximum(Qs), t/ntraj)
        flush(stdout)
    end
end
close(fb)
