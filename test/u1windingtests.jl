using LinearAlgebra, Logging

# Winding step with the exact determinant: sparse γ₅D, ln|det γ₅D|, and the Metropolis step

let
    # Dense γ₅D column by column, as reference for the sparse assembly
    function dense_g5D(model, am0)
        L, T = model.params.iL
        M = zeros(ComplexF64, 2L*T, 2L*T)
        e = zeros(ComplexF64, L, T, 2)
        o = similar(e)
        for k in 1:2L*T
            e .= 0
            e[k] = 1
            gamm5Dw!(o, e, am0, model)
            M[:, k] .= vec(o)
        end
        return M
    end

    @testset "Sparse γ₅D and ln|det|" begin
        for (iL, csw) in (((6, 6), 0.0), ((6, 4), 1.3), ((5, 7), 1.0))
            model = U1Nf2(Float64, iL = iL, beta = 2.0, am0 = 0.1, BC = PeriodicBC, csw = csw)
            LFTU1.randomize!(model)
            Q = g5D_sparse(model, 0.1)
            M = dense_g5D(model, 0.1)
            @test norm(Matrix(Q) - M) < 1e-13
            @test isapprox(logabsdet_g5D(model, 0.1), logabsdet(M)[1], atol = 1e-10)
        end
        nf = U1Nf(Float64, iL = (6, 6), beta = 2.0, am0 = [0.1, 0.3], BC = PeriodicBC)
        LFTU1.randomize!(nf)
        @test isapprox(fermion_logdet(nf), sum(logabsdet(dense_g5D(nf, m))[1] for m in (0.1, 0.3)))
    end

    @testset "Exact winding step" begin
        with_logger(NullLogger()) do
            L = 12
            model = U1Nf2(Float64, iL = (L, L), beta = 5.0, am0 = 0.1, BC = PeriodicBC)
            hmcws = LFTU1.sampler(model, HMC(integrator = OMF4(1.0, 5)))
            LFTU1.randomize!(model)
            for i in 1:50
                sample!(model, hmcws)
            end
            nacc = 0
            for i in 1:20
                U0 = copy(model.U)
                q0 = top_charge(model)
                acc = winding_step_exact!(L-1, model, hmcws)
                @test acc in (0.0, 1.0)
                if acc == 0
                    @test model.U == U0
                else
                    nacc += 1
                    @test isapprox(abs(top_charge(model) - q0), 1, atol = 1e-8)
                end
            end
            @test nacc > 0
        end
    end
end
