# Two-point functions of local bilinears with any Γ, and disconnected loops, from the exact
# inverse of Q = γ₅D, averaged over all source positions. Driver: main/Nf2/nf2-two-point-functions.jl.
#
# Two degenerate valence flavours, ψ̄₁Γψ₂ at the sink x and ψ̄₂Γ'ψ₁ at the source y. With
# S = D⁻¹ = Q⁻¹γ₅ and G(x,y) the 2×2 spin block of Q⁻¹,
#   C_{Γ,Γ'}(t) = (1/LT) Σ tr[Γ S(x,y) Γ' S(y,x)] = -(1/LT) Σ ⟨ψ̄₁Γψ₂(x) ψ̄₂Γ'ψ₁(y)⟩,
# summed over x, y with t_x - t_y = t (mod T). γ₅-hermiticity (Q = Q†) gives S(y,x) = G(x,y)†γ₅, so
#   tr[Γ S Γ' S(y,x)] = tr[(γ₅Γ) G (γ₅Γ') G†] = Σ (γ₅Γ)_{βα} (γ₅Γ')_{ss'} X_t[α,β,s,s'],
# with the spin tensor X_t[α,β,s,s'] = (1/LT) Σ G_{αs} conj(G_{βs'}). X is computed once per
# configuration and mass; every pair (Γ, Γ') is then a contraction of 16 numbers per t.
# Γ = Γ' = γ₅ gives f_P = Σ tr[SS†], and Γ = γ₀γ₅ = γ₂γ₅ (time is direction 2), Γ' = γ₅ gives
# f_A = 2 Σ Im(SS†)₁₂ (main/Quenched/quenched-pcac.jl).
#
# Disconnected loops, for one flavour: L_Γ(t) = Σ_{x₁} tr[Γ S(x,x)] = Σ_{x₁} tr[(γ₅Γ) G(x,x)] at
# t_x = t, so that ⟨ψ̄Γψ(x)⟩ = -tr[Γ S(x,x)].

const PAULI = Dict('1' => ComplexF64[0 1; 1 0],
                   '2' => ComplexF64[0 -im; im 0],
                   '0' => ComplexF64[0 -im; im 0],     # time is direction 2: γ₀ = γ₂
                   '5' => ComplexF64[1 0; 0 -1])

# Spin matrix from its name: "Id", or a product of G0, G1, G2, G5 (γ₁ = σˣ, γ₂ = γ₀ = σʸ,
# γ₅ = σᶻ), e.g. "G0G5" = "G2G5" = γ₀γ₅ = A₀.
function gamma_matrix(name::AbstractString)
    M = ComplexF64[1 0; 0 1]
    name == "Id" && return M
    occursin(r"^(G[0125])+$", name) ||
        Base.error("Unknown gamma structure \"$name\": use Id or products of G0, G1, G2, G5 (e.g. G0G5)")
    for c in name[2:2:end]
        M = M * PAULI[c]
    end
    return M
end
export gamma_matrix

# Dense Q⁻¹ at mass am0, reshaped as (x₁, t, s, y₁, t₀, s') (the column-major ordering of the fields).
# From a sparse LU of Q (UMFPACK) solved against the identity: at L = 64 the factors have 0.83M
# nonzeros and the solve takes 10 s, against 59 s for the dense inverse of Hermitian(Q).
function g5D_inverse(U1ws::Union{U1Quenched,U1Nf2,U1Nf}, am0)
    L, T = U1ws.params.iL
    Q = g5D_sparse(U1ws, am0)
    Qi = LinearAlgebra.lu(Q) \ Matrix{eltype(Q)}(LinearAlgebra.I, size(Q)...)
    return reshape(Qi, L, T, 2, L, T, 2)
end
export g5D_inverse

# X[t+1, α, β, s, s'] = (1/LT) Σ G_{αs} conj(G_{βs'}), summed over x₁, y₁ and t₀ (t_x = t₀ + t)
function spin_tensor!(X, Qi)
    L, T = size(Qi, 1), size(Qi, 2)
    X .= 0
    for t0 in 1:T, dt in 0:T-1
        t = mod1(t0 + dt, T)
        for s2 in 1:2, s1 in 1:2, b in 1:2, a in 1:2
            X[dt+1, a, b, s1, s2] += dot(view(Qi, :, t, b, :, t0, s2), view(Qi, :, t, a, :, t0, s1))
        end
    end
    X ./= L*T
    return X
end
spin_tensor(Qi) = spin_tensor!(zeros(ComplexF64, size(Qi, 2), 2, 2, 2, 2), Qi)
export spin_tensor!, spin_tensor

# C_{Γsnk,Γsrc}(t), t = 0 … T-1, from the spin tensor
function twopt(X, Γsnk, Γsrc)
    B = PAULI['5'] * Γsnk
    A = PAULI['5'] * Γsrc
    C = zeros(ComplexF64, size(X, 1))
    for s2 in 1:2, s1 in 1:2, b in 1:2, a in 1:2
        c = B[b,a] * A[s1,s2]
        iszero(c) && continue
        C .+= c .* view(X, :, a, b, s1, s2)
    end
    return C
end
export twopt

# L_Γ(t), t = 1 … T (the time slice, not a separation)
function twopt_loop(Qi, Γ)
    L, T = size(Qi, 1), size(Qi, 2)
    B = PAULI['5'] * Γ
    Lp = zeros(ComplexF64, T)
    for t in 1:T, x in 1:L, s in 1:2, a in 1:2
        Lp[t] += B[s,a] * Qi[x,t,a,x,t,s]
    end
    return Lp
end
export twopt_loop
