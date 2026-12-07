# Quantum Rotor
import Pkg
Pkg.activate(".")
# Pkg.add("Revise")
Pkg.add("KernelAbstractions")
using Revise
using TOML
using LFTSampling
using LFTU1
using Dates
using Logging

length(ARGS) == 1 || error("Only one argument is expected! (Path to input file)")

function create_simulation_directory(wdir::String, savename::String, u1ws::U1Nf2)
    fname = savename*".bdio"
    configfile = joinpath(wdir, fname)
    mkpath(wdir)
    return configfile
end

fb, model = read_cnfg_info("ensembles/ensemble$(parse(Int, ARGS[1])).bdio", U1Nf2)
configfile = create_simulation_directory("ensembles_new/", "ensemble$(parse(Int, ARGS[1])).bdio", model)

i = 0
while true
    LFTSampling.read_cnfg_n(fb, i, model)
    save_cnfg(configfile, model)
    i += 1
end
close(fb)

