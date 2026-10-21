# Helpers shared by the pf-gauge-*.jl scripts: the gauge rotations h of the pseudofermion in the
# winding step (h = 1, Ω, vortex, relaxed vortex), see pf-gauge-winding.jl for the definitions.

const ensfile = "/home/dalbandea/11-Schwinger-clover/data/Nf2sim-b7.0-L24-m0.0_D2025-02-25-17-51-24.274-r000.bdio"
const use = round.(Int, range(2001, 25000, length = 40))    # as exact-winding-scan.jl and main/3

# Phases of Ω on the (Lw+1)² block, as in winding! (src/U1fields.jl); interior 0
function omega_phase(Lw)
    phase = zeros(Lw+1, Lw+1)
    for i in 1:Lw+1
        phase[1, i] = (i-1)*pi/(2*Lw)
        phase[Lw+1, i] = 3*pi/2 - (i-1)*pi/(2*Lw)
        phase[i, 1] = 2*pi - (i-1)*pi/(2*Lw)
        phase[i, Lw+1] = pi/2 + (i-1)*pi/(2*Lw)
    end
    phase[1, 1] = 2*pi
    return phase
end

# Centre of the vortex in block coordinates: a plaquette centre
vortex_centre(Lw) = (Lw+2)/2 + (iseven(Lw) ? 0.5 : 0.0)

# Azimuthal angle around a plaquette centre, with the orientation and corners of omega_phase
function vortex_phase(Lw)
    c = vortex_centre(Lw)
    return [mod(atan(j - c, -(i - c)) + pi/4, 2pi) for i in 1:Lw+1, j in 1:Lw+1]
end

wrap(a) = mod(a + pi, 2pi) - pi

# Maximize Σ Re[h*(x) w_μ(x) h(x+μ)] over h by overrelaxed local maximization
function relax!(h, w; omega = 1.5, tol = 1e-11, maxsweep = 50_000)
    L1, L2 = size(h)
    for sweep in 1:maxsweep
        maxd = 0.0
        for x2 in 1:L2, x1 in 1:L1
            xp1, xm1, xp2, xm2 = mod1(x1+1, L1), mod1(x1-1, L1), mod1(x2+1, L2), mod1(x2-1, L2)
            K = w[x1,x2,1]*h[xp1,x2] + w[x1,x2,2]*h[x1,xp2] +
                conj(w[xm1,x2,1])*h[xm1,x2] + conj(w[x1,xm2,2])*h[x1,xm2]
            abs(K) > 0 || continue
            d = angle(K * conj(h[x1,x2]))
            h[x1,x2] *= cis(omega*d)
            maxd = max(maxd, abs(d))
        end
        maxd < tol && return sweep
    end
    return -1
end

# U''_μ(x) = h*(x) U'_μ(x) h(x+μ)
function rotate!(Uout, Uin, h)
    L1, L2 = size(h)
    for x2 in 1:L2, x1 in 1:L1
        Uout[x1,x2,1] = conj(h[x1,x2]) * Uin[x1,x2,1] * h[mod1(x1+1,L1),x2]
        Uout[x1,x2,2] = conj(h[x1,x2]) * Uin[x1,x2,2] * h[x1,mod1(x2+1,L2)]
    end
end

dist(Upp, U) = sum(abs2, 1 .- Upp ./ U)

"""
    gauge_rotations(w, Lw, loc, s)

The rotations h = Ω, vortex and relaxed vortex for the winding of size Lw at loc with sign s, whose
change of the links is w = U'/U. Checks that w is Ω(x)Ω*(x+μ) on the block and 1 outside. Returns
(hO, hV, hP, sweeps of the relaxation).
"""
function gauge_rotations(w, Lw, loc, s)
    L1, L2 = size(w, 1), size(w, 2)
    ph, pv = omega_phase(Lw), vortex_phase(Lw)
    maximum(abs(wrap(pv[i,j] - ph[i,j])) for i in 1:Lw+1, j in 1:Lw+1 if i in (1,Lw+1) || j in (1,Lw+1)) < 0.8 ||   # odd Lw: < 0.06; even Lw: core off-centre, up to 0.4 (0.79 at Lw = 2)
        error("vortex phase does not match Ω on the boundary")
    hO = ones(ComplexF64, L1, L2); hV = ones(ComplexF64, L1, L2)
    for i in 1:Lw+1, j in 1:Lw+1
        x1, x2 = mod1(loc[1]-1+i, L1), mod1(loc[2]-1+j, L2)
        hO[x1,x2] = cis(s*ph[i,j])
        interior = 1 < i < Lw+1 && 1 < j < Lw+1
        interior && (hV[x1,x2] = cis(-s*pv[i,j]))
    end
    # h = Ω must undo the change on every link inside the block; outside nothing changed
    inblock(x1, x2) = mod(x1 - loc[1], L1) <= Lw && mod(x2 - loc[2], L2) <= Lw
    wO = similar(w); rotate!(wO, w, hO)
    for x2 in 1:L2, x1 in 1:L1, mu in 1:2
        y1, y2 = mu == 1 ? (mod1(x1+1, L1), x2) : (x1, mod1(x2+1, L2))
        inblock(x1, x2) && inblock(y1, y2) && abs(wO[x1,x2,mu] - 1) > 1e-12 && error("U'/U is not Ω(x)Ω*(x+μ)")
        !inblock(x1, x2) && !inblock(y1, y2) && abs(w[x1,x2,mu] - 1) > 1e-12 && error("link outside the block changed")
    end
    hP = copy(hV); sweeps = relax!(hP, w)
    return hO, hV, hP, sweeps
end
