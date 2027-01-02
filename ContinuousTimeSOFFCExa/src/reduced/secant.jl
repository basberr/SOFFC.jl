# Configure the reduced MadNLP solver and manage SR1 curvature updates, iterative
# refinement and restarts.

module RoundoffFilter
import MadNLP as MN
struct Guard <: MN.AbstractUserCallback
    reset_sr1!::Union{Nothing,Function}
end
Guard() = Guard(nothing)
(::Guard)(s,phase) = true

function prune!(entries,phi,tol)
    isfinite(phi) || return 0
    before = length(entries)
    band = 64eps(typeof(phi))*max(1.,abs(phi))
    filter!(entries) do (theta,f)
        !(theta <= tol && abs(f-phi) <= band)
    end
    before-length(entries)
end

# Feasible trajectories can stall against roundoff-level filter entries
# just before the last barrier decrease. Keep the primal and KKT gates.
eligible(tol, total, primal, mu) =
    tol < total <= sqrt(tol) && primal <= tol && mu <= 2 * tol

# The callback precedes the Hessian evaluation. After severe backtracking,
# discard the tiny secant and rebuild from the local curvature at this point.
# Iteration zero has no accepted step, including on a warm restart.
function restart_if_stalled!(guard, iteration, alpha, tol)
    if !isnothing(guard.reset_sr1!) && iteration > 0 && 0 < alpha <= sqrt(tol)
        guard.reset_sr1!()
    end
    nothing
end

# MadNLP 0.11 and MadNLPCore (MadNLP 0.12) call the regular callback
# after updating residuals. Use their barrier objective and only touch the
# known mutable filter representation. Never prune after convergence.
function (guard::Guard)(s,::MN.UserCallbackRegular)
    tol = MN.get_opt(s).tol
    if eligible(tol, MN.get_inf_total(s), MN.get_inf_pr(s), MN.get_mu(s))
        restart_if_stalled!(guard,MN.get_cnt(s).k,MN.get_alpha(s),tol)
        isdefined(MN,:get_filter) && isdefined(MN,:get_varphi) &&
            applicable(MN.get_filter,s) && applicable(MN.get_varphi,s) || return true
        entries = MN.get_filter(s)
        if entries isa Vector{Tuple{typeof(tol),typeof(tol)}}
            prune!(entries,MN.get_varphi(s),tol)
        end
    end
    true
end
end

include("device.jl")

Base.@kwdef mutable struct Options <: MN.AbstractOptions
    sweep_layout::Union{Nothing,CT.SweepLayout} = nothing
    kkt_backend::Any = nothing
    general_chain::Bool = false
    reduced_nvar::Int = 0
    reduced_slacks::Int = 0
    sr1_memory::Int = 6
end

mutable struct Solver{T,UView} <: MN.AbstractLinearSolver{T}
    base::MN.AbstractLinearSolver{T}
    dim::Int
    nslack::Int
    U::UView
    active::Int  # Rank factored for the current base matrix.
    Z::Matrix{T}
    W::LU{T,Matrix{T},Vector{LinearAlgebra.BlasInt}}
    tmp::Vector{T}
    newton::Union{Nothing,NewtonKrylov{T}}
    reset_sr1!::Union{Nothing,Function}
end
Solver(base::MN.AbstractLinearSolver{T},dim,n,ns=0) where T = Solver(base,dim,ns,view(zeros(T,n,0),:,1:0),0,
    zeros(T,dim,0),lu_storage(0,T),T[],nothing,nothing)

function Solver(csc;opt,logger=MN.MadNLPLogger())
    base = if !isnothing(opt.kkt_backend)
        DeviceSolver(csc,opt.kkt_backend,opt.reduced_nvar,logger)
    elseif isnothing(opt.sweep_layout)
        CT._make_linear_solver(MN.MumpsSolver,csc;opt=MN.default_options(MN.MumpsSolver),logger)
    elseif opt.general_chain
        ChainSolver(csc,opt.sweep_layout,max(1,opt.sr1_memory))
    else
        CT.BlockTridiagSolver(csc;opt=CT.BlockTridiagOptions(sweep_layout=opt.sweep_layout),logger)
    end
    Solver(base,size(csc,1),opt.reduced_nvar,opt.reduced_slacks)
end
if isdefined(MN,:create_linear_solver)
    MN.create_linear_solver(::Type{Solver},csc::SparseMatrixCSC;kwargs...) = Solver(csc;kwargs...)
end
MN.default_options(::Type{Solver}) = Options()
MN.input_type(::Type{Solver}) = :csc
MN.is_supported(::Type{Solver}, ::Type{T}) where {T<:Union{Float32,Float64}} = true
MN.inertia(B::Solver) = MN.inertia(B.base)
MN.is_inertia(::Solver) = true
MN.improve!(::Solver) = false
MN.introduce(B::Solver) = MN.introduce(B.base)
function base_solve!(base,x)
    if !(base isa CT.AbstractBlockTridiagSolver) && !(x isa Vector)
        copyto!(x,MN.solve_linear_system!(base,Vector(x)))
    else
        MN.solve_linear_system!(base,x)
    end
end

function solve_updates!(B::ChainSolver,Z,U)
    if B.use_fallback || size(Z,2) == 1
        for z in eachcol(Z)
            MN.solve_linear_system!(B,z)
        end
        return
    end
    CT.solve_chain!(B,Z)
    n = size(U,1)
    for (j,z) in enumerate(eachcol(Z))
        copyto!(B.rhs_buf,view(U,:,j))
        fill!(view(B.rhs_buf,n+1:length(z)),0.)
        # Keep the scalar refinement and sparse retry for difficult columns.
        if B.use_fallback || CT._sym_csc_berr(B.csc,z,B.rhs_buf,B.res_buf,B.abs_buf) > max(1e-9,32eps(eltype(B.csc)))
            MN.solve_linear_system!(B,copyto!(z,B.rhs_buf))
        end
    end
end

function solve_updates!(base,Z,U)
    for z in eachcol(Z)
        base_solve!(base,z)
    end
end

function MN.factorize!(B::Solver{T}) where T
    B.active = 0
    MN.factorize!(B.base)
    n,m = size(B.U)
    nk = B.newton
    if nk !== nothing
        nk.active = nk.ready && MN.inertia(B.base) == (n+B.nslack,0,B.dim-n-B.nslack)
        nk.solved = false
        return
    end
    # Let MadNLP correct an indefinite base before applying Woodbury.
    m > 0 && MN.inertia(B.base) == (n+B.nslack,0,B.dim-n-B.nslack) || return
    if size(B.Z,2) < m
        B.Z = Matrix{T}(undef,B.dim,m)
        resize!(B.tmp,m)
    end
    Z = view(B.Z,:,1:m)
    copyto!(view(Z,1:n,:),B.U)
    fill!(view(Z,n+1:B.dim,:),0.)
    solve_updates!(B.base,Z,B.U)
    # A residual check can replace the chain factorization with a sparse one.
    MN.inertia(B.base) == (n+B.nslack,0,B.dim-n-B.nslack) || return
    size(B.W,1) == m || (B.W = lu_storage(m,T))
    W = B.W.factors
    mul!(W,B.U',view(Z,1:n,:))
    for j in 1:m
        W[j,j] += 1
    end
    factor!(B.W)
    B.active = m
    nothing
end
function MN.solve_linear_system!(B::Solver{T},x::AbstractVector{T}) where T
    base_solve!(B.base,x)
    nk = B.newton
    if nk !== nothing && nk.active
        if newton_solve!(B,x,nk)
            nk.solved = true
        else
            # Once refinement has started, keep the same target operator
            # even if a correction uses just the sparse preconditioner.
            nk.active = nk.solved
            nk.fallbacks += 1
        end
        return x
    end
    n,m = size(B.U,1),B.active
    if m > 0
        rhs = view(B.tmp,1:m)
        mul!(rhs,B.U',view(x,1:n))
        ldiv!(B.W,rhs)
        mul!(x,view(B.Z,:,1:m),rhs,-1,1)
    end
    x
end

if isdefined(MN,:LinearSolverBarrier)
    MN.create_kkt_system(::Type{MN.SparseKKTSystem},cb::MN.SparseCallback,
        ::Type{Solver};kwargs...) = CT._concrete_kkt(cb,Solver;kwargs...)
end

# Feasibility restoration sets the objective weight to zero in the sparse
# Hessian. Its matrix-free objective terms must vanish as well.
function MN.eval_lag_hess_wrapper!(s::MN.AbstractMadNLPSolver,
    kkt::MN.SparseKKTSystem{T,VT,MT,QN,<:Solver}, x::MN.PrimalVector{T},
    y::AbstractVector{T};is_resto=false) where {T,VT,MT,QN<:MN.ExactHessian}
    h = invoke(MN.eval_lag_hess_wrapper!,
        Tuple{typeof(s),MN.AbstractKKTSystem,typeof(x),typeof(y)},s,kkt,x,y;is_resto)
    if is_resto
        B = kkt.linear_solver
        # Discard both the update and the secant pairs spanning restoration.
        isnothing(B.reset_sr1!) || B.reset_sr1!()
        if B.newton !== nothing
            B.newton.ready = B.newton.active = false
        end
    end
    h
end

# The iterative refinement residual must include exactly the same update.
function MN.mul!(w::MN.AbstractKKTVector{T},
    kkt::MN.SparseKKTSystem{T,VT,MT,QN,<:Solver}, x::MN.AbstractKKTVector,
    α=one(T),β=zero(T)) where {T,VT,MT,QN<:MN.ExactHessian}
    invoke(MN.mul!,Tuple{typeof(w),MN.SparseKKTSystem{T,VT,MT,QN},
        typeof(x),typeof(α),typeof(β)},w,kkt,x,α,β)
    B = kkt.linear_solver
    nk = B.newton
    if nk !== nothing && nk.active
        coupling!(MN.primal(w),nk,MN.primal(x),α)
    end
    iszero(B.active) && return w
    U = B.U
    idx = axes(U,1)
    mul!(view(MN.primal(w),idx),U,U'*view(MN.primal(x),idx),T(α),one(T))
    w
end

"""Solve the reduced model with roundoff-aware filter pruning."""
optimize(a;kwargs...) = MN.solve!(solver_model(a;kwargs...).solver)

default_tol(T) = T === Float32 ? 1e-4 : 1e-8

function solver_model(a;_state_constraints=nothing,backend=nothing,memory=6,max_iter=CT.DEFAULT_MAX_ITER,linear_solver=:auto,hessian=nothing,opts...)
    T = CT._eltype(a.e)
    deterministic = isnothing(a.w)
    hessian = something(hessian,deterministic || a.k.openloop ? :exact : :approx)
    hessian in (:exact,:approx) || throw(ArgumentError("reduced hessian must be :exact or :approx"))
    deterministic && hessian !== :exact && throw(ArgumentError("reduced Det requires hessian=:exact"))
    !deterministic && a.k.covariance && hessian !== :approx &&
        throw(ArgumentError("reduced :covariance requires hessian=:approx"))
    get(opts,:fixed_variable_treatment,MN.RelaxBound) === MN.RelaxBound &&
        get(opts,:kkt_system,MN.SparseKKTSystem) === MN.SparseKKTSystem &&
        get(opts,:equality_treatment,MN.EnforceEquality) === MN.EnforceEquality ||
        throw(ArgumentError("reduced KKT requires the standard sparse system, RelaxBound and EnforceEquality"))
    !deterministic && hessian === :exact && isnothing(a.k.contract) &&
        throw(ArgumentError("hessian=:exact requires Midpoint.problem(...; exact=true)"))
    memory isa Integer && memory >= 0 || throw(ArgumentError("memory must be a nonnegative integer"))
    if isnothing(backend)
        linear_solver in (:auto,:mumps,:blocktridiag) || throw(ArgumentError(
            "reduced CPU solves support :auto, :mumps and :blocktridiag"))
    else
        device_solver = CT._is_metal(backend) ? :sds : :cudss
        linear_solver in (:auto,device_solver) ||
            throw(ArgumentError("this backend requires linear_solver=:$device_solver"))
    end
    hessian === :exact && (memory = 0)
    n = length(a.meta.x0)
    if !isnothing(_state_constraints)
        isnothing(backend) || throw(ArgumentError("Nominal state constraints require a CPU solver"))
    end
    block_compatible = n == a.e.nvar
    !block_compatible && linear_solver === :blocktridiag && throw(ArgumentError(
        ":blocktridiag does not support explicit feedback gains"))
    e = a.e
    solver = Ref{Solver}()
    function objective(a)
        if hessian === :exact && !deterministic
            return newton_callbacks(a)
        elseif iszero(memory)
            return a.cb,Returns(nothing),nothing
        end
        (secant_callbacks(a,solver,n,memory,T)...,nothing)
    end
    callbacks,reset!,nk = objective(a)
    # Subdivision changes the moment tape, never the outer sparsity or
    # variable layout. Keep MadNLP's three objective handles stable.
    handles = (;obj=Callback(T,callbacks.obj.f),grad! = Callback(T,callbacks.grad!.f),
               objh! = Callback(T,callbacks.objh!.f))
    function regrid!(next)
        cb,reset_next!,newton = objective(next)
        handles.obj.f = cb.obj.f
        handles.grad!.f = cb.grad!.f
        handles.objh!.f = cb.objh!.f
        solver[].newton = newton
        iszero(memory) || (solver[].reset_sr1! = reset_next!)
        reset_next!
    end
    reset_sr1! = iszero(memory) ? nothing : () -> solver[].reset_sr1!()
    stages = CT.StateStages()
    m = model(e,merge(callbacks,handles),a.meta,_state_constraints,stages)
    # MadNLP adds one primal slack per inequality. The objective updates
    # act only on the original variables, but inertia counts all primals.
    ns = length(stages.slacks)
    layout = isnothing(backend) && block_compatible && linear_solver !== :mumps ?
        CT.sweep_layout(e, stages) : nothing
    # Allocate the chain's batched right-hand sides for all SR1 columns.
    general_chain = !local_midpoint(e) || CT._has_interior(stages,e.M) ||
                    (CT._free_initial(e.prob.data) && isempty(stages.rows))
    options = (;linear_solver=Solver,kkt_backend=backend,sweep_layout=layout,reduced_nvar=n,reduced_slacks=ns,
        general_chain,sr1_memory=memory,
        intermediate_callback=RoundoffFilter.Guard(reset_sr1!),
        nlp_scaling=false,fixed_variable_treatment=MN.RelaxBound,bound_relax_factor=T === Float32 ? 10eps(T) : 1e-12,
        tol=default_tol(T),acceptable_tol=T === Float32 ? 1e-3 : 1e-10,
        max_iter,print_level=MN.ERROR,opts...)
    settings = CT._solver_precision!(Dict{Symbol,Any}(pairs(options)), T, e.prob.data, stages)
    ips = MN.MadNLPSolver(m;settings...)
    solver[] = ips.kkt.linear_solver
    if !isnothing(nk) && !isnothing(_state_constraints)
        foreach(vec -> resize!(vec,solver[].dim),nk.work)
    end
    solver[].newton = nk
    # Restoration also needs the reset when a user supplies their own callback.
    iszero(memory) || (solver[].reset_sr1! = reset!)
    (;solver=ips,model=m,last=nothing,reset!,regrid!,a)
end

function secant_callbacks(a,solver,n,memory,T=Float64)
    # Save the stochastic gradient. Only form secants at Hessian evaluations.
    cb,nominal = a.cb,a.nominal
    g,nom = zeros(T,n),zeros(T,n)
    lastg,lastx,at = similar(g),fill(T(NaN),n),fill(T(NaN),n)
    history = Tuple{Vector{T},Vector{T}}[]
    basis = Matrix{T}(undef,n,memory)
    projection = zeros(T,memory)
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
        if !all(isfinite,x) || !all(isfinite,g) || !all(isfinite,out)
            reset!()
            return out
        end
        if isfinite(lastx[1]) && lastx != x
            s,y = length(history) == memory ? popfirst!(history) : (similar(g),similar(g))
            s .= x .- lastx
            y .= g .- lastg
            o = cb.O
            for i in length(nominal.O.I)+1:length(out)
                r,c = o.I[i],o.J[i]
                y[r] -= out[i]*s[c]
                r == c || (y[c] -= out[i]*s[r])
            end
            if !all(isfinite,s) || !all(isfinite,y)
                reset!()
                return out
            end
            push!(history,(s,y))
            rank = 0
            residual = nom  # nominal gradient scratch is free during the update
            for (p,q) in Iterators.reverse(history)
                if rank == 0
                    copyto!(residual,q)
                else
                    U = view(basis,:,1:rank)
                    coeff = view(projection,1:rank)
                    mul!(coeff,U',p)
                    mul!(residual,U,coeff)
                    residual .= q .- residual
                end
                b = dot(p,residual)
                if b > max(T(0.1)*abs(dot(p,q)),max(T(1e-6),32eps(T))*norm(p)*norm(residual))
                    rank += 1
                    basis[:,rank] .= residual ./ sqrt(b)
                end
            end
            solver[].active = 0
            solver[].U = view(basis,:,1:rank)
        end
        copyto!(lastx,x)
        copyto!(lastg,g)
        out
    end
    function reset!()
        empty!(history)
        lastx[1] = at[1] = NaN
        solver[].active = 0
        solver[].U = view(basis,:,1:0)
    end
    merge(cb,(;grad! = Callback(T,grad!),objh! = Callback(T,objh!))),reset!
end
