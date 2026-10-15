# U(1) pure gauge (quenched) ensembles, in the style of main/Nf2/nf2-main.jl
import Pkg
Pkg.activate(".")
using TOML

length(ARGS) == 1 || error("Only one argument is expected! (Path to input file)")
isfile(ARGS[1]) || error("Path provided is not a file")

infile = ARGS[1]
pdata = TOML.parsefile(infile)
device = pdata["Model params"]["device"]
if device == "CUDA"
    import CUDA
    device = CUDA.device()
elseif device == "CPU"
    import KernelAbstractions
    device = KernelAbstractions.CPU()
else
    error("Only acceptable devices are CUDA or CPU")
end

using LFTSampling
using LFTU1
using Dates
using Logging

# Two layouts for the output, chosen by the infile:
# - with "savename": flat, configurations in wdir/savename.bdio, log in wdir/savename_log.txt;
# - without it: wdir/<run name>_D<date>/<replica>-r<replica>/<run name>-r<replica>.bdio, log next to
#   the configurations; replica > 0 adds a replica to an existing run directory wdir.
function create_simulation_directory(wdir::String, u1ws::U1Quenched; replica::Int64 = 0,
                                     savename = nothing)
    if savename !== nothing
        mkpath(wdir)
        return joinpath(wdir, savename*".bdio")
    end

    dt = Dates.now()
    L, T = u1ws.params.iL
    lstr = L == T ? "L$(L)" : "L$(L)-T$(T)"
    bcstr = u1ws.params.BC == OpenBC ? "-obc" : ""

    if replica == 0
        wdir_sufix = "_D"*Dates.format(dt, "yyyy-mm-dd-HH-MM-SS.ss")
        fname = "Qsim-b$(u1ws.params.beta)-$(lstr)$(bcstr)"*wdir_sufix
        fdir = joinpath(wdir, fname, "$(replica)-r$(replica)")
        configfile = joinpath(fdir, fname*"-r$(lpad(replica,3,'0')).bdio")
    elseif replica > 0
        isdir(joinpath(wdir, "0-r0")) || error("Replica 0 folder not found")
        isdir(joinpath(wdir, "$(replica)-r$(replica)")) && error("Replica $(replica) folder already exists!")
        fname = wdir
        fdir = joinpath(fname, "$(replica)-r$(replica)")
        configfile = joinpath(fdir, splitpath(wdir)[end]*"-r$(lpad(replica,3,'0')).bdio")
    else
        error("Replica number not valid")
    end

    mkpath(fdir)
    cp(infile, joinpath(fdir,splitpath(infile)[end]))
    return configfile
end

# Average plaquette <Re P>, from the action S = beta Σ (1 - Re P). For PBC in 2D the exact
# infinite-volume value is I₁(beta)/I₀(beta); a sanity check of the ensemble.
function plaquette(u1ws::U1Quenched)
    L, T = u1ws.params.iL
    nplaq = u1ws.params.BC == OpenBC ? (L-1)*(T-1) : L*T
    return 1 - gauge_action(u1ws) / (u1ws.params.beta * nplaq)
end

# Read model parameters

beta = pdata["Model params"]["beta"]
lsize = pdata["Model params"]["L"]
tsize = get(pdata["Model params"], "T", lsize)        # optional: square lattice by default
BC = eval(Meta.parse(pdata["Model params"]["BC"]))

# Read HMC parameters

tau = pdata["HMC params"]["tau"]
nsteps = pdata["HMC params"]["nsteps"]
ntherm = pdata["HMC params"]["ntherm"]
ntraj = pdata["HMC params"]["ntraj"]
discard = pdata["HMC params"]["discard"]
integrator = eval(Meta.parse(pdata["HMC params"]["integrator"]))
N_windings = get(pdata["HMC params"], "windings", 0)  # optional: no winding steps by default
Lw = get(pdata["HMC params"], "Lw", 0)

# Working directory

wdir = pdata["Working directory"]["wdir"]
replica = get(pdata["Working directory"], "replica", 0)
savename = get(pdata["Working directory"], "savename", nothing)
cntinue = pdata["Working directory"]["continue"]
cntfile = pdata["Working directory"]["cntfile"]


model = U1Quenched(
                   Float64,
                   beta = beta,
                   iL = (lsize, tsize),
                   BC = BC,
                   device = device,
                  )

randomize!(model)
smplr = HMC(integrator = integrator(tau, nsteps))
samplerws = LFTSampling.sampler(model, smplr)

if cntinue == true
    @info "Reading from old simulation"
    configfile = cntfile
    ncfgs = LFTSampling.count_configs(configfile)
    fb, model = read_cnfg_info(configfile, U1Quenched)
    LFTSampling.read_cnfg_n(fb, ncfgs, model)
    close(fb)
else
    @info "Creating simulation directory"
    ncfgs = 0
    configfile = create_simulation_directory(wdir, model, replica = replica, savename = savename)
end

logfile = savename === nothing ? joinpath(dirname(configfile), "log.txt") :
                                 joinpath(wdir, savename*"_log.txt")
logio = open(logfile, "a+")
logger = SimpleLogger(logio)
global_logger(logger)

@info "U(1) QUENCHED SIMULATION" model.params smplr
@info "Number of windings: $N_windings"
@info "Winding size: $Lw"

if cntinue == true
    @info "Skipping thermalization"
else
    @info "Starting thermalization"
    for i in 1:ntherm
        @info "THERM STEP $i"
        sample!(model, samplerws, N_windings = N_windings, Lw = Lw)
        flush(logio)
    end
end

if cntinue == true
    @info "Restarting simulation from trajectory $ncfgs"
else
    @info "Starting simulation"
end

@time for i in (ncfgs+1):(ncfgs+ntraj)
    @info "TRAJECTORY $i"
    for j in 1:discard
        sample!(model, samplerws, N_windings = N_windings, Lw = Lw)
    end
    sample!(model, samplerws, N_windings = N_windings, Lw = Lw)
    save_cnfg(configfile, model)
    @info "MEAS $i plaquette = $(plaquette(model)) Q = $(top_charge(model))"
    flush(logio)
end

@info "Simulation finished succesfully"
flush(logio)
close(logio)
