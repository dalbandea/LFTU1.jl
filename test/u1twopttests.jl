using LinearAlgebra

# Two-point functions with any Γ and disconnected loops from the exact inverse (src/U1twopt.jl)

let
    names = ["Id", "G1", "G2", "G5"]

    # f_P, f_A as in main/Quenched/quenched-pcac.jl (validated there against CG point sources)
    function pcac_reference(Qi)
        L, T = size(Qi, 1), size(Qi, 2)
        fP = zeros(T)
        fA = zeros(T)
        for t0 in 1:T, dt in 0:T-1
            t = mod1(t0 + dt, T)
            B1 = view(Qi, :, t, 1, :, t0, :)
            B2 = view(Qi, :, t, 2, :, t0, :)
            fP[dt+1] += sum(abs2, B1) + sum(abs2, B2)
            fA[dt+1] += 2 * imag(sum(B1 .* conj.(B2)))
        end
        return fP ./ (L*T), fA ./ (L*T)
    end

    # Free Wilson propagator S(r), r = x - y, as an explicit momentum sum:
    # D(p) = i Σ γ_μ sin p_μ + m0 + Σ (1 - cos p_μ), periodic in both directions
    function free_propagator(L, T, m0)
        S = zeros(ComplexF64, L, T, 2, 2)
        for n1 in 0:L-1, n2 in 0:T-1
            p1, p2 = 2π*n1/L, 2π*n2/T
            Dp = im*(sin(p1)*gamma_matrix("G1") + sin(p2)*gamma_matrix("G2")) +
                 (m0 + 2 - cos(p1) - cos(p2))*I
            Sp = inv(Dp)
            for r1 in 0:L-1, r2 in 0:T-1
                S[r1+1, r2+1, :, :] .+= exp(im*(p1*r1 + p2*r2)) .* Sp
            end
        end
        return S ./ (L*T)
    end

    @testset "Gamma matrices" begin
        g1, g2, g5 = gamma_matrix("G1"), gamma_matrix("G2"), gamma_matrix("G5")
        @test gamma_matrix("Id") == I(2)
        @test gamma_matrix("G1G2") ≈ im*g5
        @test gamma_matrix("G2G5") ≈ im*g1
        @test gamma_matrix("G1G5") ≈ -im*g2
        @test gamma_matrix("G5G5") ≈ I(2)
        @test gamma_matrix("G0") == g2
        @test gamma_matrix("G0G5") == gamma_matrix("G2G5")
        @test_throws ErrorException gamma_matrix("G3")
        @test_throws ErrorException gamma_matrix("G0G")
    end

    @testset "Sparse-LU inverse against the dense inverse" begin
        for csw in (0.0, 1.0)
            L, T = 6, 8
            model = U1Nf2(Float64, iL = (L, T), beta = 2.0, am0 = 0.2, BC = PeriodicBC, csw = csw)
            LFTU1.randomize!(model)
            Qi = g5D_inverse(model, 0.2)
            Qd = inv(Hermitian(Matrix(g5D_sparse(model, 0.2))))
            @test maximum(abs, reshape(Qi, 2L*T, 2L*T) .- Qd) < 1e-13 * maximum(abs, Qd)
        end
    end

    @testset "f_P and f_A against the PCAC contractions" begin
        for csw in (0.0, 1.0)
            model = U1Nf2(Float64, iL = (6, 8), beta = 2.0, am0 = 0.2, BC = PeriodicBC, csw = csw)
            LFTU1.randomize!(model)
            Qi = g5D_inverse(model, 0.2)
            X = spin_tensor(Qi)
            fP, fA = pcac_reference(Qi)
            CP = twopt(X, gamma_matrix("G5"), gamma_matrix("G5"))
            CA = twopt(X, gamma_matrix("G2G5"), gamma_matrix("G5"))
            @test maximum(abs, CP .- fP) < 1e-14 * maximum(fP)
            @test maximum(abs, CA .- fA) < 1e-14 * maximum(fP)
        end
    end

    @testset "Free field: every pair and loop against the momentum sum" begin
        L, T, m0 = 6, 8, 0.2
        model = U1Nf2(Float64, iL = (L, T), beta = 2.0, am0 = m0, BC = PeriodicBC, csw = 1.0)
        model.U .= 1
        Qi = g5D_inverse(model, m0)
        X = spin_tensor(Qi)
        S = free_propagator(L, T, m0)
        Sr(r1, r2) = S[mod(r1, L)+1, mod(r2, T)+1, :, :]
        for snk in names, src in names
            Γ, Γp = gamma_matrix(snk), gamma_matrix(src)
            exact = [sum(tr(Γ*Sr(r1, t)*Γp*Sr(-r1, -t)) for r1 in 0:L-1) for t in 0:T-1]
            @test maximum(abs, twopt(X, Γ, Γp) .- exact) < 1e-13
        end
        for g in names
            Γ = gamma_matrix(g)
            @test maximum(abs, twopt_loop(Qi, Γ) .- L*tr(Γ*Sr(0, 0))) < 1e-13
        end
    end

    @testset "x ↔ y symmetry and loop traces on a random field" begin
        L, T = 6, 8
        model = U1Nf2(Float64, iL = (L, T), beta = 2.0, am0 = 0.2, BC = PeriodicBC, csw = 1.0)
        LFTU1.randomize!(model)
        Qi = g5D_inverse(model, 0.2)
        X = spin_tensor(Qi)
        # C_{Γ,Γ'}(t) = C_{Γ',Γ}(T-t) configuration by configuration
        for snk in names, src in names
            C1 = twopt(X, gamma_matrix(snk), gamma_matrix(src))
            C2 = twopt(X, gamma_matrix(src), gamma_matrix(snk))
            @test maximum(abs, C1 .- C2[mod.(-(0:T-1), T) .+ 1]) < 1e-13
        end
        # Σ_t L_Γ(t) = tr[Γ D⁻¹], from the dense D = γ₅Q built independently
        Q = Matrix(g5D_sparse(model, 0.2))
        G5 = kron(gamma_matrix("G5"), I(L*T))      # spin is the slowest index
        Dinv = inv(G5 * Q)
        for g in names
            ΓV = kron(gamma_matrix(g), I(L*T))
            @test abs(sum(twopt_loop(Qi, gamma_matrix(g))) - tr(ΓV * Dinv)) < 1e-12
        end
    end
end
