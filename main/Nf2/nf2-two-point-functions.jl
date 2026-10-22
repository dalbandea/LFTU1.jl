# Two-point functions of local bilinears ψ̄₁Γψ₂ (sink) and ψ̄₂Γ'ψ₁ (source) with any Γ, Γ', and the
# disconnected loops Σ_{x₁} tr[Γ S(x,x)], from the exact inverse of γ₅D averaged over all source
# positions. Contractions, normalization and signs: src/U1twopt.jl. Γ names: Id, or products of
# G0, G1, G2, G5 (time is direction 2, so G0 = G2 and A₀ = G0G5). By default the i-th sink goes
# with the i-th source (pairs = "diagonal"); pairs = "all" gives every sink with every source.
# With continue = true in ["Output"], an interrupted measurement goes on from its last complete
# configuration, in the same files.
#
# Valence quarks: by default those of the sea (csw and am0 from the header of a U1Nf2 file); the
# infile may instead give lists of csw and masses, which is required for U1Quenched files. The
# links are copied into one U1Nf2 workspace per csw.
#
# Output in [Output] dir (default <ensemble dir>/2pt/c<start>-<end>), one line per configuration,
# `i,Re C(0..T-1),Im C(0..T-1)` with i the configuration's number in the file:
#   C_<snk>_<src>_csw<c>_m<m>.txt   connected C_{Γ,Γ'}(t), t = t_x - t_y = 0 … T-1
#   L_<Γ>_csw<c>_m<m>.txt           loop L_Γ(t), time slice t = 1 … T
#   topcharge.txt                   `i,Q`
#
# Usage (from the repo root): julia main/Nf2/nf2-two-point-functions.jl <infile>
# Example infile: main/Nf2/infile-2pt.in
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

# Ensemble and configuration range

ensfile = pdata["Ensemble"]["file"]
enstype = Dict("U1Nf2" => U1Nf2, "U1Quenched" => U1Quenched)[get(pdata["Ensemble"], "type", "U1Nf2")]
isfile(ensfile) || error("Ensemble file not found: $ensfile")
ncfgs = LFTSampling.count_configs(ensfile)

cfgs = get(pdata, "Configurations", Dict())
start = get(cfgs, "start", 1)
finish = get(cfgs, "end", -1)
stride = get(cfgs, "stride", 1)
finish == -1 && (finish = ncfgs)
1 <= start <= finish <= ncfgs || error("Configurations $start…$finish out of range (1…$ncfgs)")
stride >= 1 || error("stride must be ≥ 1")

fb, model = read_cnfg_info(ensfile, enstype)
model.params.BC == PeriodicBC || error("Only periodic boundary conditions are implemented")
L, T = model.params.iL

# Valence quarks: (csw, [masses]) pairs

if haskey(pdata, "Valence")
    csws = Float64.(pdata["Valence"]["csw"])
    masses = [Float64.(m) for m in pdata["Valence"]["masses"]]
    length(masses) == length(csws) || error("One list of masses per csw is needed")
else
    enstype == U1Nf2 || error("Valence masses are required for $enstype ensembles")
    csws = [model.params.csw]
    masses = [[model.params.am0]]
end
valence = [U1Nf2(Float64, iL = (L, T), beta = model.params.beta, am0 = 0.0,
                 BC = PeriodicBC, csw = c) for c in csws]

# Correlators

crs = pdata["Correlators"]
sources = get(crs, "source", String[])
sinks = get(crs, "sink", String[])
pairs = get(crs, "pairs", "diagonal")
if pairs == "all"
    pairlist = [(snk, src) for src in sources for snk in sinks]
elseif pairs == "diagonal"
    length(sinks) == length(sources) || error("pairs = \"diagonal\" needs as many sinks as sources")
    pairlist = collect(zip(sinks, sources))
else
    error("pairs must be \"all\" or \"diagonal\"")
end
loopnames = get(crs, "loops", String[])
Γ = Dict(g => gamma_matrix(g) for g in unique([sources; sinks; loopnames]))

# Output

outdir = get(get(pdata, "Output", Dict()), "dir",
             joinpath(dirname(ensfile), "2pt", "c$(lpad(start, 5, '0'))-$(lpad(finish, 5, '0'))"))
BLAS.set_num_threads(get(get(pdata, "Output", Dict()), "blas_threads", 1))

cfname(snk, src, c, m) = joinpath(outdir, "C_$(snk)_$(src)_csw$(c)_m$(m).txt")
lfname(g, c, m) = joinpath(outdir, "L_$(g)_csw$(c)_m$(m).txt")
qfname = joinpath(outdir, "topcharge.txt")
outfiles = [qfname]
for (ic, c) in enumerate(csws), m in masses[ic]
    append!(outfiles, [cfname(snk, src, c, m) for (snk, src) in pairlist])
    append!(outfiles, [lfname(g, c, m) for g in loopnames])
end
# Resume (["Output"] continue = true): the last "CONFIG <i> done" of log.txt is the last complete
# configuration. Every file is cut back to it, since a killed run may have written the next one to
# some files only, and the measurement goes on from the next configuration.
resume = get(get(pdata, "Output", Dict()), "continue", false)
existing = filter(isfile, outfiles)
resuming = resume && !isempty(existing)
first_cfg = start
if resuming
    length(existing) == length(outfiles) ||
        error("continue = true: only some of the output files exist in $outdir")
    logfile = joinpath(outdir, "log.txt")
    done = isfile(logfile) ?
        [parse(Int, m[1]) for m in eachmatch(r"CONFIG (\d+) done", read(logfile, String))] : Int[]
    last_done = isempty(done) ? start - stride : done[end]
    expected = collect(start:stride:last_done)
    for f in outfiles
        nfields = f == qfname ? 2 : 2T + 1
        keep = String[]
        for l in readlines(f)
            fields = split(l, ",")
            id = tryparse(Int, fields[1])
            if startswith(l, "#") || (length(fields) == nfields && id !== nothing && id <= last_done)
                push!(keep, l)
            end
        end
        ids = [parse(Int, split(l, ",")[1]) for l in keep if !startswith(l, "#")]
        ids == expected || error("continue = true: $f does not hold exactly configurations $start:$stride:$last_done")
        open(f * ".tmp", "w") do io
            foreach(l -> println(io, l), keep)
        end
        mv(f * ".tmp", f, force = true)
    end
    first_cfg = last_done + stride
else
    isempty(existing) || error("Output files exist already, e.g. $(existing[1]): remove them, choose another dir, or set continue = true in [\"Output\"]")
end

# Γ as text, e.g. [0 i; i 0]
fmt(z) = z == 0 ? "0" : z == 1 ? "1" : z == -1 ? "-1" : z == im ? "i" : z == -im ? "-i" : string(z)
mstr(M) = "[" * join([join(fmt.(M[i,:]), " ") for i in 1:2], "; ") * "]"
colstr = "columns: config, Re(0..$(T-1)), Im(0..$(T-1))"

mkpath(outdir)
cp(infile, joinpath(outdir, basename(infile)), force = true)
function write_headers()
    for (ic, c) in enumerate(csws), m in masses[ic]
        for (snk, src) in pairlist
            open(cfname(snk, src, c, m), "w") do io
                println(io, "# C(t) = (1/LT) Σ tr[Γsnk S(x,y) Γsrc S(y,x)], t = t_x - t_y; ",
                        "Γsnk = $snk = $(mstr(Γ[snk])), Γsrc = $src = $(mstr(Γ[src])); $colstr")
            end
        end
        for g in loopnames
            open(lfname(g, c, m), "w") do io
                println(io, "# L(t) = Σ_x1 tr[Γ S(x,x)], t = time slice 1..$T; Γ = $g = $(mstr(Γ[g])); $colstr")
            end
        end
    end
end
resuming || write_headers()

logio = open(joinpath(outdir, "log.txt"), "a+")
global_logger(SimpleLogger(logio))
@info "TWO-POINT FUNCTIONS $(now())" ensfile model.params start finish stride csws masses pairlist loopnames
resuming && @info "RESUMING from configuration $first_cfg"

function write_line(file, i, v)
    open(file, "a") do io
        println(io, i, ",", join(real.(v), ","), ",", join(imag.(v), ","))
    end
end

X = zeros(ComplexF64, T, 2, 2, 2, 2)

# read_cnfg_n counts from the current position: configuration `first_cfg`, then `stride` at a time
first_cfg <= finish && LFTSampling.read_cnfg_n(fb, first_cfg, model)
for i in first_cfg:stride:finish
    i > first_cfg && LFTSampling.read_cnfg_n(fb, stride, model)
    open(qfname, "a") do io
        println(io, i, ",", top_charge(model))
    end
    for (ic, c) in enumerate(csws)
        valence[ic].U .= model.U
        for m in masses[ic]
            Qi = g5D_inverse(valence[ic], m)
            spin_tensor!(X, Qi)
            for (snk, src) in pairlist
                write_line(cfname(snk, src, c, m), i, twopt(X, Γ[snk], Γ[src]))
            end
            for g in loopnames
                write_line(lfname(g, c, m), i, twopt_loop(Qi, Γ[g]))
            end
        end
    end
    @info "CONFIG $i done $(now())"
    flush(logio)
end
close(fb)
@info "Measurement finished succesfully"
close(logio)
