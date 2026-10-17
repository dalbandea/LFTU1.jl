
# Conventions: γ₁ = σˣ, γ₂ = σʸ, γ₅ = σᶻ = -iγ₁γ₂ (read off the hopping terms below), and
#   D = (2+am0) - ½ Σ_μ [ U_μ(x)(1-γ_μ)ψ(x+μ) + U_μ(x-μ)†(1+γ_μ)ψ(x-μ) ].
#
# Sheikholeslami-Wohlert (clover) term. With U = exp(iaA), the tree-level improved operator is
# γ·D - (a/2)(γ·D)², and the Wilson term only gives the -(a/2)D² part of (γ·D)². The rest is
#   -(a/8) Σ_μν [γ_μ,γ_ν][D_μ,D_ν] = (a/2) γ₅ F₁₂     (2D, [D_μ,D_ν] = iF_μν),
# so D_sw = D + (csw/2) γ₅ F̂(x), and γ₅D_sw = γ₅D + (csw/2) F̂(x) on both spin components.
# F̂(x) = ¼ Im Σ (the four plaquettes with a corner at x), the clover average of a²F₁₂.

# Plaquette with lower-left corner (j1, j2), and (ju1, ju2) the next sites in each direction
@inline plaquette(U, j1, j2, ju1, ju2) =
    @inbounds U[j1,j2,1] * U[ju1,j2,2] * conj(U[j1,ju2,1] * U[j1,j2,2])

# F̂ at site (i1, i2): plaquettes at x, x-1̂, x-2̂ and x-1̂-2̂
@inline clover_field(U, i1, i2, iu1, iu2, id1, id2) =
    0.25 * imag( plaquette(U, i1,  i2,  iu1, iu2) + plaquette(U, id1, i2,  i1, iu2) +
                 plaquette(U, i1,  id2, iu1, i2 ) + plaquette(U, id1, id2, i1, i2 ) )

# (csw/2) F̂ at (i1, i2): from the links (cF = nothing), or read from the array cF filled by
# fill_clover_term! with this same expression, so that both give the same bits
@inline clover_term(::Nothing, U, csw, i1, i2, iu1, iu2, id1, id2) =
    0.5 * csw * clover_field(U, i1, i2, iu1, iu2, id1, id2)
@inline clover_term(cF, U, csw, i1, i2, iu1, iu2, id1, id2) = @inbounds cF[i1,i2]

# so = γ₅D si at site (i1, i2), given its neighbours (iu = up, id = down). Shared by the
# KernelAbstractions kernel (GPU) and the plain CPU loop, so both compute the same expressions.
@inline function g5D_site!(so, U, si, am0, csw, cF, i1, i2, iu1, iu2, id1, id2)
    @inbounds begin
        A = 0.5 * ( U[i1,i2,1] * (si[iu1,i2,1] - si[iu1,i2,2]) +
                    conj(U[id1,i2,1])*(si[id1,i2,1] + si[id1,i2,2]) )
        B = 0.5 * ( U[i1,i2,2] * (si[i1,iu2,1] +
                                  complex(-imag(si[i1,iu2,2]),real(si[i1,iu2,2]))) +
                    conj(U[i1,id2,2])*(si[i1,id2,1] +
                                        complex(imag(si[i1,id2,2]),-real(si[i1,id2,2]))) )
        A2 = 0.5 * ( U[i1,i2,1] * (si[iu1,i2,1] - si[iu1,i2,2]) -
                    conj(U[id1,i2,1])*(si[id1,i2,1] + si[id1,i2,2]) )
        B2 = 0.5 * ( U[i1,i2,2] * (-si[i1,iu2,2] +
                                  complex(-imag(si[i1,iu2,1]),real(si[i1,iu2,1]))) -
                    conj(U[i1,id2,2])*(si[i1,id2,2] +
                                        complex(-imag(si[i1,id2,1]),real(si[i1,id2,1]))) )

    
        so[i1,i2,1] =  (2.0+am0) * si[i1,i2,1] - A - B
        so[i1,i2,2] = -(2.0+am0) * si[i1,i2,2] - A2 - B2

        if !iszero(csw)
            c = clover_term(cF, U, csw, i1, i2, iu1, iu2, id1, id2)
            so[i1,i2,1] += c * si[i1,i2,1]
            so[i1,i2,2] += c * si[i1,i2,2]
        end
    end
    return nothing
end

# Returns so = γ₅D si in-place.
KernelAbstractions.@kernel function U1gamm5Dw!(so, U, si, am0, csw, cF, Nx, Ny)

    i1, i2 = @index(Global, NTuple)

    iu1 = mod(i1, Nx) + 1
    iu2 = mod(i2, Ny) + 1

    id1 = mod1(i1-1, Nx)
    id2 = mod1(i2-1, Ny)

    g5D_site!(so, U, si, am0, csw, cF, i1, i2, iu1, iu2, id1, id2)
end

# The same on the CPU as a plain loop: no index reconstruction from linear indices, no task
# launches, no allocations (on small lattices these dominated the cost of the kernel).
function U1gamm5Dw_cpu!(so, U, si, am0, csw, cF, Nx, Ny)
    for i2 in 1:Ny
        iu2 = ifelse(i2 == Ny, 1, i2 + 1)
        id2 = ifelse(i2 == 1, Ny, i2 - 1)
        for i1 in 1:Nx
            iu1 = ifelse(i1 == Nx, 1, i1 + 1)
            id1 = ifelse(i1 == 1, Nx, i1 - 1)
            g5D_site!(so, U, si, am0, csw, cF, i1, i2, iu1, iu2, id1, id2)
        end
    end
    return nothing
end

function U1gamm5Dw_dispatch!(so, U, si, am0, U1ws)
    lp = U1ws.params
    csw = clover_csw(lp)
    cF = clover_cache(U1ws)
    if U1ws.device isa KernelAbstractions.CPU
        U1gamm5Dw_cpu!(so, U, si, am0, csw, cF, lp.iL[1], lp.iL[2])
    else
        U1gamm5Dw!(U1ws.device)(so, U, si, am0, csw, cF, lp.iL[1], lp.iL[2],
                                ndrange=(lp.iL[1], lp.iL[2]), workgroupsize=U1ws.kprm.threads)
        synchronize(U1ws.device)
    end
    return nothing
end

# Clover term computed once per solve. F̂(x) costs about as much as the rest of γ₅D, and a CG
# applies γ₅D hundreds of times with the same links. invert_cached! fills U1ws.cF and switches
# it on for the length of the solve only, so every other application of γ₅D (after the links
# change: MD steps, windings, I/O, g5D_sparse) computes F̂ from the links as before.
clover_cache(U1ws) = nothing
clover_cache(U1ws::Union{U1Nf2workspace,U1Nfworkspace}) = U1ws.cF_on[] ? U1ws.cF : nothing

KernelAbstractions.@kernel function U1clover_term!(cF, U, csw, Nx, Ny)

    i1, i2 = @index(Global, NTuple)

    iu1 = mod(i1, Nx) + 1
    iu2 = mod(i2, Ny) + 1

    id1 = mod1(i1-1, Nx)
    id2 = mod1(i2-1, Ny)

    @inbounds cF[i1,i2] = clover_term(nothing, U, csw, i1, i2, iu1, iu2, id1, id2)
end

function fill_clover_term!(U1ws::Union{U1Nf2workspace,U1Nfworkspace})
    lp = U1ws.params
    U1clover_term!(U1ws.device)(U1ws.cF, U1ws.U, clover_csw(lp), lp.iL[1], lp.iL[2],
                                ndrange=(lp.iL[1], lp.iL[2]), workgroupsize=U1ws.kprm.threads)
    synchronize(U1ws.device)
    return nothing
end

# invert!(so, A, si, U1ws.sws, U1ws) with the clover term of U1ws.U cached during the solve
invert_cached!(so, A, si, U1ws) = invert!(so, A, si, U1ws.sws, U1ws)
function invert_cached!(so, A, si, U1ws::Union{U1Nf2workspace,U1Nfworkspace})
    iszero(clover_csw(U1ws.params)) && return invert!(so, A, si, U1ws.sws, U1ws)
    fill_clover_term!(U1ws)
    U1ws.cF_on[] = true
    try
        return invert!(so, A, si, U1ws.sws, U1ws)
    finally
        U1ws.cF_on[] = false
    end
end

# Sparse matrix of γ₅D at mass am0, with the (x, t, spin) column-major ordering of the fields. The
# column of a unit vector at site y is nonzero only at y and its four neighbours, so each column is
# filled by calling g5D_site! at those 5 sites: O(V), with the same expressions as the operator
# (clover term included).
function g5D_sparse(U1ws::Union{U1Nf,U1Quenched,U1Nf2}, am0)
    L, T = U1ws.params.iL
    V = 2L*T
    U = Array(U1ws.U)
    csw = clover_csw(U1ws.params)
    si = zeros(eltype(U), L, T, 2)
    so = similar(si)
    lin(x1, x2, s) = x1 + L*(x2-1) + L*T*(s-1)
    I, J, X = Int[], Int[], eltype(si)[]
    for sp in 1:2, y2 in 1:T, y1 in 1:L
        si[y1,y2,sp] = 1
        sites = unique(((y1, y2), (mod1(y1+1, L), y2), (mod1(y1-1, L), y2),
                        (y1, mod1(y2+1, T)), (y1, mod1(y2-1, T))))
        for (x1, x2) in sites
            g5D_site!(so, U, si, am0, csw, nothing, x1, x2, mod1(x1+1, L), mod1(x2+1, T),
                      mod1(x1-1, L), mod1(x2-1, T))
            for s in 1:2
                iszero(so[x1,x2,s]) && continue
                push!(I, lin(x1, x2, s)); push!(J, lin(y1, y2, sp)); push!(X, so[x1,x2,s])
            end
        end
        si[y1,y2,sp] = 0
    end
    return SparseArrays.sparse(I, J, X, V, V)
end
export g5D_sparse

# ln|det γ₅D| at mass am0, from a sparse LU (UMFPACK)
logabsdet_g5D(U1ws, am0) = LinearAlgebra.logabsdet(LinearAlgebra.lu(g5D_sparse(U1ws, am0)))[1]
export logabsdet_g5D

function gamm5Dw!(so, si, U1ws::U1Nf2)
    U1gamm5Dw_dispatch!(so, U1ws.U, si, U1ws.params.am0, U1ws)
    return nothing
end



function gamm5Dw_sqr_msq!(so, tmp, si, U1ws::U1Nf2)

    gamm5Dw!(so, si, U1ws)
    tmp .= so
    gamm5Dw!(so, tmp, U1ws)
    # so .= so .+ (am0^2)
    
    return nothing
end

function gamm5Dw!(so, si, am0, U1ws::Union{U1Nf,U1Quenched,U1Nf2})
    U1gamm5Dw_dispatch!(so, U1ws.U, si, am0, U1ws)
    return nothing
end

function gamm5Dw_sqr_msq!(so, tmp, si, am0, U1ws::Union{U1Nf,U1Quenched,U1Nf2})

    gamm5Dw!(so, si, am0, U1ws)
    tmp .= so
    gamm5Dw!(so, tmp, am0, U1ws)
    
    return nothing
end

function gamm5Dw_sqr_msq_am0!(am0)
    return (x1, x2, x3, x4) -> gamm5Dw_sqr_msq!(x1, x2, x3, am0, x4)
end


# Returns so = γ₅ si in-place.
KernelAbstractions.@kernel function U1gamm5!(so, si, Nx, Ny)

    i1, i2 = @index(Global, NTuple)

    iu1 = mod(i1, Nx) + 1
    iu2 = mod(i2, Ny) + 1

    id1 = mod1(i1-1, Nx)
    id2 = mod1(i2-1, Ny)

    so[i1,i2,1] =  si[i1,i2,1]
    so[i1,i2,2] =  -si[i1,i2,2]
    
end

function gamm5!(so, si, U1ws::Union{U1Nf,U1Quenched,U1Nf2})
    lp = U1ws.params
    event = U1gamm5!(U1ws.device)(so, si, lp.iL[1],
                                  lp.iL[2], ndrange=(lp.iL[1], lp.iL[2]),
                                  workgroupsize=U1ws.kprm.threads)
    synchronize(U1ws.device)
    return nothing
end

"""
   Dw!(so, si, am0, U1ws)

Apply γ₅(γ₅D) to a fermion field. `si` is the input fermion field, and `so` the
output.

# Examples
```jldoctest
julia> Dw!(si, so, am0, U1ws)
```
"""
function Dw!(so, si, am0, U1ws::Union{U1Nf,U1Quenched,U1Nf2})
    tmp = copy(so)
    Dw!(so, tmp, si, am0, U1ws)
    return nothing
end
function Dw!(so, tmp, si, am0, U1ws::Union{U1Nf,U1Quenched,U1Nf2})
    gamm5Dw!(tmp, si, am0, U1ws)
    gamm5!(so, tmp, U1ws)
    return nothing
end
export Dw!

function Dwdag!(so, si, am0, U1ws::Union{U1Nf,U1Quenched,U1Nf2})
    tmp = copy(so)
    Dwdag!(so, tmp, si, am0, U1ws)
    return nothing
end
function Dwdag!(so, tmp, si, am0, U1ws::Union{U1Nf,U1Quenched,U1Nf2})
    gamm5!(tmp, si, U1ws)
    gamm5Dw!(so, tmp, am0, U1ws)
    return nothing
end
export Dwdag!

# function gamm5Dw_sqr(so, U, si, am0::Float64, prm::LattParm, kprm::KernelParm)
#     tmp = similar(so)
#     CUDA.@sync begin
#         CUDA.@cuda threads=kprm.threads blocks=kprm.blocks gamm5Dw(so, U, si, am0, prm)
#     end
#     tmp .= so
#     CUDA.@sync begin
#         CUDA.@cuda threads=kprm.threads blocks=kprm.blocks gamm5Dw(so, U, tmp, am0, prm)
#     end
    
#     return nothing
# end

# function gamm5Dw_sqr_sqr(so, U, si, am0::Float64, prm::LattParm, kprm::KernelParm)
#     tmp = similar(so)
#     CUDA.@sync begin
#         CUDA.@cuda threads=kprm.threads blocks=kprm.blocks gamm5Dw(so, U, si, am0, prm)
#     end
#     tmp .= so
#     CUDA.@sync begin
#         CUDA.@cuda threads=kprm.threads blocks=kprm.blocks gamm5Dw(so, U, tmp, am0, prm)
#     end
#     tmp .= so
#     CUDA.@sync begin
#         CUDA.@cuda threads=kprm.threads blocks=kprm.blocks gamm5Dw(so, U, tmp, am0, prm)
#     end
#     tmp .= so
#     CUDA.@sync begin
#         CUDA.@cuda threads=kprm.threads blocks=kprm.blocks gamm5Dw(so, U, tmp, am0, prm)
#     end
    
#     return nothing
# end


# (gamma5 D)^2 + mu^2 at mass am0, as a callable struct rather than a closure, so that its
# mass can be read (e.g. to build the same operator at the order-0 mass of a Series)
struct ShiftedSqr{T, S} <: Function
    am0::T
    mu::S
end
(A::ShiftedSqr)(so, tmp, si, U1ws) = gamm5Dw_sqr_musq!(so, tmp, si, A.am0, A.mu, U1ws)
export ShiftedSqr

gamm5Dw_sqr_musq_am0_mu!(am0, mu) = ShiftedSqr(am0, mu)

function gamm5Dw_sqr_musq!(so, tmp, si, am0, mu_j, U1ws::U1)

    gamm5Dw!(so, si, am0, U1ws)
    tmp .= so
    gamm5Dw!(so, tmp, am0, U1ws)
    so .= so .+ (mu_j)^2 .* si   # fused: no temporary array
    
    return nothing
end

# function gamm5Dw_sqr_sqr_musq(so, tmp, U, si, am0::Float64, mu_j::Float64, prm::LattParm, kprm::KernelParm)

#     CUDA.@sync begin
#         CUDA.@cuda threads=kprm.threads blocks=kprm.blocks gamm5Dw(so, U, si, am0, prm)
#     end
#     tmp .= so
#     CUDA.@sync begin
#         CUDA.@cuda threads=kprm.threads blocks=kprm.blocks gamm5Dw(so, U, tmp, am0, prm)
#     end
#     tmp .= so
#     CUDA.@sync begin
#         CUDA.@cuda threads=kprm.threads blocks=kprm.blocks gamm5Dw(so, U, tmp, am0, prm)
#     end
#     tmp .= so
#     CUDA.@sync begin
#         CUDA.@cuda threads=kprm.threads blocks=kprm.blocks gamm5Dw(so, U, tmp, am0, prm)
#     end
#     so .= so .+ (mu_j)^2*si
    
#     return nothing
# end


# """
#    (kernel) gamm5(so, si, am0, prm::LattParm)

# Apply γ₅ to a fermion field. `si` is the input fermion field, and `so` the output.

# # Examples
# ```jldoctest
# julia> CUDA.@cuda threads=kprm.threads blocks=kprm.blocks gamm5(si, so, am0, prm)
# ```
# """
# function gamm5(so, si, am0, prm::LattParm)

#     i1 = (CUDA.blockIdx().x - 1) * CUDA.blockDim().x + CUDA.threadIdx().x
#     i2 = (CUDA.blockIdx().y - 1) * CUDA.blockDim().y + CUDA.threadIdx().y

#     iu1 = mod(i1, prm.iL[1]) + 1
#     iu2 = mod(i2, prm.iL[2]) + 1

#     id1 = mod1(i1-1, prm.iL[1])
#     id2 = mod1(i2-1, prm.iL[2])

#     so[i1,i2,1] =  si[i1,i2,1]
#     so[i1,i2,2] =  -si[i1,i2,2]
    

#     return nothing
# end


# """
# Dw(so, U, si, am0, prm, kprm)

# Applies γ₅(γ₅D) = D to a fermion field `si` and writes it to `so`.

# # Examples
# julia> Dw(so, U, si, am0, prm, kprm)
# """
# function Dw(so, U, si, am0::Float64, prm::LattParm, kprm::KernelParm)

#     tmp = similar(si)
#     CUDA.@sync begin
#         CUDA.@cuda threads=kprm.threads blocks=kprm.blocks gamm5Dw(so, U, si, am0, prm)
#     end
#     tmp .= so
#     CUDA.@sync begin
#         CUDA.@cuda threads=kprm.threads blocks=kprm.blocks gamm5(so, tmp, am0, prm)
#     end
    
#     return nothing
# end


# Re Σ_s X̄(y,s) Y(y,s) at site y: the clover term of Q = γ₅D is diagonal in spin
@inline spin_dot(X, Y, j1, j2) =
    @inbounds real(conj(X[j1,j2,1])*Y[j1,j2,1] + conj(X[j1,j2,2])*Y[j1,j2,2])

# Clover part of frc = -dS/dω for S = Re ⟨X, ...⟩, with -dS/dω_μ(z) = 2 Re[(QX)† ∂_ω Q X] and
# ∂_ω Q = (csw/2) ∂_ω F̂. Each plaquette p enters with weight w_p = Σ_(corners y) spin_dot(y),
# and ∂_ω Im P = ±Re P: + for U₁(p), U₂(p+1̂), - for U₁(p+2̂), U₂(p). Gathered per link, so
# every thread writes only its own site.
@inline function clover_force_site(U, X, Y, csw, i1, i2, iu1, iu2, id1, id2)
    @inbounds begin
        s00 = spin_dot(X, Y, i1,  i2 )
        s10 = spin_dot(X, Y, iu1, i2 )
        s01 = spin_dot(X, Y, i1,  iu2)
        w_z  = s00 + s10 + s01 + spin_dot(X, Y, iu1, iu2)                     # plaquette at z
        w_z2 = spin_dot(X, Y, i1, id2) + spin_dot(X, Y, iu1, id2) + s00 + s10  # at z-2̂
        w_z1 = spin_dot(X, Y, id1, i2) + s00 + spin_dot(X, Y, id1, iu2) + s01  # at z-1̂

        RP_z  = real(plaquette(U, i1,  i2,  iu1, iu2))
        RP_z2 = real(plaquette(U, i1,  id2, iu1, i2 ))
        RP_z1 = real(plaquette(U, id1, i2,  i1,  iu2))

        f1 = 0.25 * csw * (w_z * RP_z  - w_z2 * RP_z2)
        f2 = 0.25 * csw * (w_z1 * RP_z1 - w_z * RP_z )
    end
    return f1, f2
end

KernelAbstractions.@kernel function U1_tr_dQwdU!(frc, U, X, g5DwX, csw, Nx, Ny)

    i1, i2 = @index(Global, NTuple)

    iu1 = mod(i1, Nx) + 1
    iu2 = mod(i2, Ny) + 1

    z1 = conj(U[i1,i2,1])*( conj(X[iu1,i2,1])*(g5DwX[i1,i2,1] + g5DwX[i1,i2,2])  -
                           conj(X[iu1,i2,2])*(g5DwX[i1,i2,1] + g5DwX[i1,i2,2]) ) -
     U[i1,i2,1]*( conj(X[i1,i2,1])*(g5DwX[iu1,i2,1] - g5DwX[iu1,i2,2]) +
                   conj(X[i1,i2,2])*(g5DwX[iu1,i2,1] - g5DwX[iu1,i2,2]) )




    z2 = conj(U[i1,i2,2])*( conj(X[i1,iu2,1])*(g5DwX[i1,i2,1] - (1im)*g5DwX[i1,i2,2])  -
                           conj(X[i1,iu2,2])*((1im)*g5DwX[i1,i2,1] + g5DwX[i1,i2,2])) -
     U[i1,i2,2]*( conj(X[i1,i2,1])*(g5DwX[i1,iu2,1] + (1im)*g5DwX[i1,iu2,2]) +
                   conj(X[i1,i2,2])*((1im)*g5DwX[i1,iu2,1] - g5DwX[i1,iu2,2]) )
   
                   
    
    frc[i1,i2,1] = real((1im)*z1)
    frc[i1,i2,2] = real((1im)*z2)

    if !iszero(csw)
        id1 = mod1(i1-1, Nx)
        id2 = mod1(i2-1, Ny)
        f1, f2 = clover_force_site(U, X, g5DwX, csw, i1, i2, iu1, iu2, id1, id2)
        frc[i1,i2,1] += f1
        frc[i1,i2,2] += f2
    end

end
