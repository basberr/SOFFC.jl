# Positive SR1 correction for the reduced stochastic Hessian.
module RoundoffFilter
import MadNLP as MN
mutable struct Guard <: MN.AbstractUserCallback
    removed::Int
end
Guard() = Guard(0)
(::Guard)(s,phase) = true

function prune!(entries,phi,tol)
    isfinite(phi) || return 0
    before = length(entries)
    band = 64eps(Float64)*max(1.,abs(phi))
    filter!(entries) do (theta,f)
        !(theta <= tol && abs(f-phi) <= band)
    end
    before-length(entries)
end

# MadNLP 0.11 and MadNLPCore (MadNLP 0.12) call the regular callback
# after updating residuals. Use their barrier objective and only touch the
# known mutable filter representation. Never prune after convergence.
function (guard::Guard)(s,::MN.UserCallbackRegular)
    tol = MN.get_opt(s).tol
    if tol < MN.get_inf_total(s) <= sqrt(tol) && MN.get_inf_pr(s) <= tol && MN.get_mu(s) <= tol
        isdefined(MN,:get_filter) && isdefined(MN,:get_varphi) &&
            applicable(MN.get_filter,s) && applicable(MN.get_varphi,s) || return true
        entries = MN.get_filter(s)
        if entries isa Vector{Tuple{Float64,Float64}}
            guard.removed += prune!(entries,MN.get_varphi(s),tol)
        end
    end
    true
end
end

Base.@kwdef mutable struct Options <: MN.AbstractOptions
    sweep_layout::Union{Nothing,CT.SweepLayout} = nothing
    explicit_midpoint::Bool = false
    reduced_nvar::Int = 0
end

mutable struct Solver <: MN.AbstractLinearSolver{Float64}
    base::MN.AbstractLinearSolver{Float64}
    dim::Int
    U::Matrix{Float64}
    Z::Matrix{Float64}
    W::Matrix{Float64}
end
function Solver(csc;opt,logger=MN.MadNLPLogger())
    # Endpoint averaging without a lifted drift couples adjacent primal
    # variables. This exceeds the one-to-one pattern of BlockTridiagSolver.
    base = opt.explicit_midpoint ?
        CT._make_linear_solver(MN.MumpsSolver,csc;opt=MN.default_options(MN.MumpsSolver),logger) :
        CT.BlockTridiagSolver(csc;opt=CT.BlockTridiagOptions(sweep_layout=opt.sweep_layout),logger)
    Solver(base,size(csc,1),zeros(opt.reduced_nvar,0),zeros(size(csc,1),0),zeros(0,0))
end
if isdefined(MN,:create_linear_solver)
    MN.create_linear_solver(::Type{Solver},csc::SparseMatrixCSC;kwargs...) = Solver(csc;kwargs...)
end
MN.default_options(::Type{Solver}) = Options()
MN.input_type(::Type{Solver}) = :csc
MN.is_supported(::Type{Solver}, ::Type{Float64}) = true
MN.inertia(B::Solver) = MN.inertia(B.base)
MN.is_inertia(::Solver) = true
MN.improve!(::Solver) = false
MN.introduce(B::Solver) = MN.introduce(B.base)*" with positive SR1 correction"
function base_solve!(base,x)
    if !(base isa CT.BlockTridiagSolver) && !(x isa Vector)
        copyto!(x,MN.solve_linear_system!(base,Vector(x)))
    else
        MN.solve_linear_system!(base,x)
    end
end

function MN.factorize!(B::Solver)
    MN.factorize!(B.base)
    n,m = size(B.U)
    m == 0 && return
    # Positive updates preserve correct inertia of the regularized KKT.
    # Let MadNLP correct an indefinite base before applying Woodbury.
    MN.inertia(B.base) == (n,0,B.dim-n) || return
    Z = zeros(B.dim,m)
    Z[1:n,:] .= B.U
    for z in eachcol(Z)
        base_solve!(B.base,z)
    end
    B.Z = Z
    B.W = I + B.U'*view(Z,1:n,:)
    nothing
end
function MN.solve_linear_system!(B::Solver,x::AbstractVector{Float64})
    base_solve!(B.base,x)
    n,m = size(B.U)
    m == 0 || mul!(x,B.Z,B.W\(B.U'*view(x,1:n)),-1.,1.)
    x
end

if isdefined(MN,:LinearSolverBarrier)
    MN.create_kkt_system(::Type{MN.SparseKKTSystem},cb::MN.SparseCallback,
        ::Type{Solver};kwargs...) = CT._concrete_kkt(cb,Solver;kwargs...)
end

# The iterative refinement residual must include exactly the same update.
function MN.mul!(w::MN.AbstractKKTVector{T},
    kkt::MN.SparseKKTSystem{T,VT,MT,QN,Solver}, x::MN.AbstractKKTVector,
    α=one(T),β=zero(T)) where {T,VT,MT,QN<:MN.ExactHessian}
    invoke(MN.mul!,Tuple{typeof(w),MN.SparseKKTSystem{T,VT,MT,QN},
        typeof(x),typeof(α),typeof(β)},w,kkt,x,α,β)
    U = kkt.linear_solver.U
    mul!(MN.primal(w),U,U'*MN.primal(x),α,one(T))
    w
end

"""Run MadNLP with positive SR1 updates and roundoff-aware filter pruning."""
optimize(a;kwargs...) = MN.solve!(solver_model(a;kwargs...).solver)

function solver_model(a;memory=6,max_iter=400,linear_solver=:auto,opts...)
    get(opts,:fixed_variable_treatment,MN.RelaxBound) === MN.RelaxBound &&
        get(opts,:kkt_system,MN.SparseKKTSystem) === MN.SparseKKTSystem &&
        get(opts,:equality_treatment,MN.EnforceEquality) === MN.EnforceEquality ||
        throw(ArgumentError("reduced KKT requires the standard sparse system, RelaxBound and EnforceEquality"))
    memory >= 0 || throw(ArgumentError("memory must be nonnegative"))
    linear_solver in (:auto,:mumps,:blocktridiag) || throw(ArgumentError(
        "reduced KKT supports :auto, :mumps and :blocktridiag"))
    n = length(a.meta.x0)
    explicit = !local_midpoint(a.e) || n != a.e.nvar
    explicit && linear_solver === :blocktridiag && throw(ArgumentError(
        ":blocktridiag requires fixed-time lifted descriptor dynamics without explicit gains"))
    # Save the stochastic gradient. Only form secants at Hessian evaluations.
    e,cb,nominal = a.e,a.cb,a.nominal
    g,nom = zeros(n),zeros(n)
    lastg,lastx,at = similar(g),fill(NaN,n),fill(NaN,n)
    solver = Ref{Solver}()
    history = Tuple{Vector{Float64},Vector{Float64}}[]
    function grad!(out,x)
        cb.grad!(out,x)
        nominal.grad!(nom,x)
        g .= out .- nom
        copyto!(at,x)
        out
    end
    function objh!(out,x)
        x == at || grad!(similar(g),x)
        cb.objh!(out,x)
        if isfinite(lastx[1]) && lastx != x
            s,y = x-lastx,g-lastg
            o = cb.O
            for i in length(nominal.O.I)+1:length(out)
                r,c = o.I[i],o.J[i]
                y[r] -= out[i]*s[c]
                r == c || (y[c] -= out[i]*s[r])
            end
            push!(history,(s,y))
            length(history) > memory && popfirst!(history)
            U = zeros(n,0)
            for (p,q) in Iterators.reverse(history)
                r = q - U*(U'*p)
                b = dot(p,r)
                if b > max(0.1*abs(dot(p,q)),1e-6*norm(p)*norm(r))
                    U = hcat(U,r/sqrt(b))
                end
            end
            solver[].U = U
        end
        copyto!(lastx,x)
        copyto!(lastg,g)
        out
    end
    m = model(e,merge(cb,(;grad! = Callback(grad!),objh! = Callback(objh!))),a.meta)
    ips = MN.MadNLPSolver(m; linear_solver=Solver,sweep_layout=CT.sweep_layout(e),
        explicit_midpoint=(explicit || linear_solver === :mumps),reduced_nvar=n,
        intermediate_callback=RoundoffFilter.Guard(),
        nlp_scaling=false,fixed_variable_treatment=MN.RelaxBound,bound_relax_factor=1e-12,
        tol=1e-8,acceptable_tol=1e-10,max_iter,print_level=MN.ERROR,opts...)
    solver[] = ips.kkt.linear_solver
    function reset!()
        empty!(history)
        lastx[1] = at[1] = NaN
        solver[].U = zeros(n,0)
    end
    (;solver=ips,model=m,last=nothing,reset!,a)
end
