# Partial observation, state-dependent mass, and both kinds of multiplicative noise.
function free_plant(order)
    d = plant_data(8;Tmin=.8,Tmax=3.,params=(;k=.1))
    f(x,u,t,p) = [x[2],u[1]-3x[1]-.5x[2]+t*p.k]
    G(x,u,t,p) = reshape([0*x[1],.1+.03p.tf+t/5+.02u[1]+.01x[2]],2,1)
    H(x,t,p) = fill(.3+.01x[1]+.01t,1,1)
    l(x,u,t,p) = ell_plant(x,u,t)+p.tf*x[1]^2+.1x[1]*u[1]+2.
    phi(x,t,p) = (1+t*p.tf)*phi_plant(x,t)
    SOFFCProblem(d,f,G,(x,t,p)->g_plant(x,t),H,l,phi;mass_matrix=(x,t,p)->M_plant(x,t),
                 cross_terms=true,formulation=:covariance,noise_order=order)
end

# Perturb the local clocks independently, as at an infeasible NLP iterate.
function check_free_gradient(a)
    mp = ContinuousTimeSOFFCExa.Midpoint
    rng = MersenneTwister(44)
    v = a.meta.x0 + .02randn(rng,length(a.meta.x0))
    g = a.cb.grad!(similar(v),v)
    for i in 1:a.e.M
        j = mp.clock(a.e,i)
        h = 2e-6
        δ = zeros(length(v))
        δ[j] = h
        fd = (a.cb.obj(v+δ)-a.cb.obj(v-δ))/(2h)
        @test g[j] ≈ fd rtol=2e-5 atol=1e-7
    end
    δ = normalize(randn(rng,length(v)))
    @test dot(g,δ) ≈ (a.cb.obj(v+1e-6δ)-a.cb.obj(v-1e-6δ))/2e-6 rtol=2e-5 atol=1e-7
end

@testset "Free covariance, order $order, $gain_policy" for order in 0:1, gain_policy in (:eliminated,:explicit)
    p = free_plant(order)
    a = ContinuousTimeSOFFCExa.Midpoint.problem(p;gain_policy,substeps=fill(2,7))
    check_free_gradient(a)
end
