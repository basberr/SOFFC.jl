function plot_evolution()

    # --- Data Loading ---
    path = @__DIR__
    listfiles = [path * "/results_continuous_eta=$(shorten(η))_Apert=$(shorten(A)).jld2"
                 for (η, A) in ((deg2rad(0.05), 0.0), (deg2rad(5.0), 0.0),       # NF: low η, high η
        (deg2rad(0.05), 300.0), (deg2rad(5.0), 300.0))]  # DF: low η, high η

    # 1 = NF, 2 = DF
    pert_level = [1, 1, 2, 2]
    # 1 = Low η, 2 = High η
    noise_level = [1, 2, 1, 2]

    colors = [:black, :gray60]

    data_matrix = zeros(4, 3)
    for (i, file) in enumerate(listfiles)
        if isfile(file)
            d = load(file)
            data_matrix[i, 1] = d["cocont"]
            data_matrix[i, 2] = d["stiffness_x"]
            data_matrix[i, 3] = d["fbgain_pos"]
        else
            @warn "File not found: $file"
        end
    end

    # --- Plotting ---
    size_cm = (19, 6)
    size_pt = 28.3465 .* size_cm
    fig = Figure(figure_padding=2, size=size_pt, fontsize=10)
    dpi = 300
    px_per_unit = size_cm[1] * dpi / size_pt[1]

    titles = ["Muscle Co-contraction", "Endpoint Stiffness", "Feedback Gain"]
    ylabels = ["Co-contraction [a.u.]", "x-axis Stiffness [N/m]", "Positional gain [a.u.]"]
    baselines = [0.0, 250.0, 20.0]

    axs = [Axis(fig[1, i]; title=titles[i], ylabel=ylabels[i],
        xticks=(1:2, ["NF", "DF"]),
        titlealign=:center, titlefont=:bold,
        xticklabelsize=8, yticklabelsize=8) for i in 1:3]

    for j in 1:3
        d_max = maximum(data_matrix[:, j])
        headroom_factor = (j == 1) ? 0.35 : 0.15
        y_top = d_max + (d_max - baselines[j]) * headroom_factor

        barplot!(axs[j], pert_level, data_matrix[:, j];
            fillto=baselines[j],
            dodge=noise_level,
            color=[colors[n] for n in noise_level],
            gap=0.1,
            dodge_gap=0.03)

        ylims!(axs[j], baselines[j], y_top)
    end

    # --- Legend inside Panel A ---
    labels = ["Vision", "No Vision"]
    elements = [PolyElement(polycolor=colors[i]) for i in 1:2]
    Legend(fig[1, 1], elements, labels;
        tellwidth=false, tellheight=false,
        halign=:left, valign=:top,
        patchsize=(12, 8),
        framevisible=true, framewidth=0,
        backgroundcolor=:white,
        labelsize=8, titlesize=10)

    # --- Panel labels ---
    for (i, label) in enumerate(["A", "B", "C"])
        Label(fig[1, i, TopLeft()], label;
            fontsize=16, font=:bold,
            padding=(0, 30, 5, 0), halign=:right)
    end

    colgap!(fig.layout, 15)
    display(fig)

    save(path * "/figures/fig3_result_planar_arm_params.png", fig; px_per_unit)
    save(path * "/figures/fig3_result_planar_arm_params.svg", fig)
    save(path * "/figures/fig3_result_planar_arm_params.pdf", fig)
end

# With `soffc` (the problem of run.jl), the NF panels also show `nsamples_nf` hand trajectories (green) of the NF
# policy applied in the DF: the saved NF solution of each η is stored in `soffc` (no solve: the LQG and the gains are
# rebuilt from it at the NF parameters), then simulated with the DF in the true arm only (simulate!(...; sim_par=
# (Apert=...,))): policy, Kalman gain and internal model are those of the NF.
function plot_trajectories(par, dim; soffc=nothing, nsamples_nf=5)

    nx = dim.nx
    ns = dim.ns
    nu = dim.nu

    # --- Load solutions ---
    path = @__DIR__

    filename = path * "/iniguess/planar_arm_ρ=0.1_η=0.0009_σₐ=0.025_σₘ=0.005_Apert=0.0_T=0.75_N=376_soffc.jld2"
    @load filename xopt uopt tsopt Kopt Lopt sopt popt
    sol_1 = (z=xopt, u=uopt, t=tsopt, K=Kopt, L=Lopt, s=sopt, p=popt)

    filename = path * "/iniguess/planar_arm_ρ=0.1_η=0.0009_σₐ=0.025_σₘ=0.005_Apert=300.0_T=0.75_N=376_soffc.jld2"
    @load filename xopt uopt tsopt Kopt Lopt sopt popt
    sol_2 = (z=xopt, u=uopt, t=tsopt, K=Kopt, L=Lopt, s=sopt, p=popt)

    filename = path * "/iniguess/planar_arm_ρ=0.1_η=0.0873_σₐ=0.025_σₘ=0.005_Apert=0.0_T=0.75_N=376_soffc.jld2"
    @load filename xopt uopt tsopt Kopt Lopt sopt popt
    sol_3 = (z=xopt, u=uopt, t=tsopt, K=Kopt, L=Lopt, s=sopt, p=popt)

    filename = path * "/iniguess/planar_arm_ρ=0.1_η=0.0873_σₐ=0.025_σₘ=0.005_Apert=300.0_T=0.75_N=376_soffc.jld2"
    @load filename xopt uopt tsopt Kopt Lopt sopt popt
    sol_4 = (z=xopt, u=uopt, t=tsopt, K=Kopt, L=Lopt, s=sopt, p=popt)

    list_sol = [sol_1 sol_2; sol_3 sol_4]
    list_β = [0.0, 300.0]
    list_η = [deg2rad(0.05), deg2rad(5.0)]

    (; l₁, l₂, Apert, T, k0, k, b0, b, r1, r2, r3, r4, r5, r6,
        a1, a2, a3, a4, a5, a6, a7, a8,
        lml01, lml02, lml03, lml04, lml05, lml06) = par

    # --- NF policy in the DF (green hand trajectories in the NF panels) ---
    # list_sol: row = η (vision / no vision), column = field (NF / DF)
    traj_nf_in_df = Any[nothing for _ in list_η]
    if soffc !== nothing
        for (iη, η) in enumerate(list_η)
            s = list_sol[iη, 1]   # NF solution for this η
            set_par!(soffc; η=η, Apert=0.0)   # NF model: gains, Kalman filter and internal model
            ContinuousTimeSOFFC._store_soffc_solution!(soffc, s.z, s.u, s.t, T, s.s, s.p, nothing; save=false)
            tr = Traj(soffc; n=nsamples_nf)
            simulate!(tr, soffc; ff_control=false, force_discretization=true, adaptive=true, fix_bounds=true, sim_par=(Apert=maximum(list_β),))
            traj_nf_in_df[iη] = tr
        end
    end

    filename_traj = path * "/results_continuous_traj_paper.jld2"
    @load filename_traj list_traj
    list_traj[2], list_traj[3] = list_traj[3], list_traj[2]

    # --- Figure setup ---
    size_cm = (16, 20)
    size_pt = 28.3465 .* size_cm
    fig = Figure(figure_padding=2, size=size_pt, fontsize=10)
    dpi = 300
    px_per_unit = size_cm[1] * dpi / size_pt[1]

    # field (title) and vision condition (subtitle), as two bold lines
    title_txt = Any["NF", "NF", "DF", "DF"]
    subtitle_txt = ["Vision", "No Vision", "Vision", "No Vision"]
    if any(!isnothing, traj_nf_in_df)   # the NF panels also show the NF policy in the DF (green)
        title_txt[1] = title_txt[2] = rich("NF", rich("/DF"; color=(:green, 0.4)))
    end
    list_ax_hand = [Axis(fig[1, i]; ylabel="y [m]", xlabel="x [m]",
        title=title_txt[i], subtitle=subtitle_txt[i], subtitlefont=:bold, subtitlegap=1, titlegap=4,
        xticklabelsize=8, yticklabelsize=8,
        aspect=DataAspect(), xticks=[-0.05, 0, 0.05]) for i in 1:4]
    list_ax_F1 = [Axis(fig[2, i]; ylabel="Muscle inputs [a.u.]", xlabel="Time [s]",
        xticklabelsize=8, yticklabelsize=8) for i in 1:4]
    list_ax_F2 = [Axis(fig[3, i]; ylabel="Muscle inputs [a.u.]", xlabel="Time [s]",
        xticklabelsize=8, yticklabelsize=8) for i in 1:4]
    list_ax_F3 = [Axis(fig[4, i]; ylabel="Muscle inputs [a.u.]", xlabel="Time [s]",
        xticklabelsize=8, yticklabelsize=8) for i in 1:4]
    list_ax_F = [list_ax_F1, list_ax_F2, list_ax_F3]

    for ax in list_ax_hand
        ax.topspinevisible = false
        ax.rightspinevisible = false
        ax.bottomspinevisible = false
        ax.leftspinevisible = false
    end

    # --- Fill panels ---
    for (i, β) in enumerate(list_β)
        for (j, η) in enumerate(list_η)

            cn = i + (j - 1) * 2
            sol = list_sol[i, j]
            xopt = sol[:z][1:nx, :]
            uopt = sol[:u]
            sopt = xopt[1:ns, :]
            topt = tsopt

            xhand_opt, _ = compute_handtraj(sopt, l₁, l₂)
            pcart_end, _ = compute_handtraj(sopt[1:ns, end], l₁, l₂)

            poly!(list_ax_hand[cn],
                Circle(Point2f(pcart_end[1], pcart_end[2]), 2.5e-2 / 2),
                color=(:grey60, 0.5), strokewidth=0)
            vlines!(list_ax_hand[cn], [-0.05, 0.05]; color=:black, linestyle=:solid, linewidth=1)
            lines!(list_ax_hand[cn], xhand_opt[1, :], xhand_opt[2, :]; linewidth=2, color=:black)

            lines!(list_ax_F[1][cn], topt, uopt[1, :]; linewidth=2, color=:grey20, label="Shoulder Flex.")
            lines!(list_ax_F[1][cn], topt, uopt[2, :]; linewidth=2, color=:grey60, label="Shoulder Ext.")
            lines!(list_ax_F[2][cn], topt, uopt[3, :]; linewidth=2, color=:grey20, label="Elbow Flex.")
            lines!(list_ax_F[2][cn], topt, uopt[4, :]; linewidth=2, color=:grey60, label="Elbow Ext.")
            lines!(list_ax_F[3][cn], topt, uopt[5, :]; linewidth=2, color=:grey20, label="Biarticular Flex.")
            lines!(list_ax_F[3][cn], topt, uopt[6, :]; linewidth=2, color=:grey60, label="Biarticular Ext.")

            # Sample trajectories
            nsamples = 5
            traj = list_traj[cn]
            random_trials = rand(1:traj.n, nsamples)

            for kk in 1:nsamples
                idx = random_trials[kk]
                xsample = traj.xs[:, :, idx]   # nx × N  (3D array)
                usample = traj.us[:, :, idx]   # nu × N  (3D array)

                lines!(list_ax_F[1][cn], topt, usample[1, :]; linewidth=0.5, color=(:grey40, 0.5))
                lines!(list_ax_F[1][cn], topt, usample[2, :]; linewidth=0.5, color=(:grey80, 0.5))
                lines!(list_ax_F[2][cn], topt, usample[3, :]; linewidth=0.5, color=(:grey40, 0.5))
                lines!(list_ax_F[2][cn], topt, usample[4, :]; linewidth=0.5, color=(:grey80, 0.5))
                lines!(list_ax_F[3][cn], topt, usample[5, :]; linewidth=0.5, color=(:grey40, 0.5))
                lines!(list_ax_F[3][cn], topt, usample[6, :]; linewidth=0.5, color=(:grey80, 0.5))

                xhand_sample, _ = compute_handtraj(xsample[1:ns, :], l₁, l₂)
                lines!(list_ax_hand[cn], xhand_sample[1, :], xhand_sample[2, :];
                    linewidth=1, color=(:grey, 0.5))
            end

            # NF policy in the DF (green hand trajectories), in the NF panels (j = 1, i = η index)
            if j == 1 && traj_nf_in_df[i] !== nothing
                tr = traj_nf_in_df[i]
                for kk in 1:tr.n
                    xhand_nf, _ = compute_handtraj(tr.xs[1:ns, :, kk], l₁, l₂)
                    lines!(list_ax_hand[cn], xhand_nf[1, :], xhand_nf[2, :]; linewidth=1, color=(:green, 0.4))
                end
            end

            xlims!(list_ax_hand[cn], (-0.10, 0.10))
            ylims!(list_ax_hand[cn], (0.25, 0.60))

            if cn > 1
                hideydecorations!(list_ax_hand[cn]; label=true, ticklabels=true, ticks=true, grid=false)
                hideydecorations!(list_ax_F[1][cn]; label=true, ticklabels=true, ticks=true, grid=false)
                hideydecorations!(list_ax_F[2][cn]; label=true, ticklabels=true, ticks=true, grid=false)
                hideydecorations!(list_ax_F[3][cn]; label=true, ticklabels=true, ticks=true, grid=false)
            end

            if cn == 1
                for k in 1:3
                    axislegend(list_ax_F[k][cn];
                        position=:lt, padding=(0, 0, 0, 0),
                        framevisible=true, framewidth=0,
                        backgroundcolor=:white,
                        orientation=:vertical, linewidth=4,
                        patchsize=(20, 10), rowgap=2, colgap=3, labelsize=8)
                end
            end

            ylims!(list_ax_F[1][cn], (0.0, 1.05))
            ylims!(list_ax_F[2][cn], (0.0, 1.05))
            ylims!(list_ax_F[3][cn], (0.0, 1.05))
        end
    end

    # --- Panel labels ---
    labels = ["A" "" "" ""; "B" "" "" ""]
    for ij in CartesianIndices(labels)
        i, j = ij[1], ij[2]
        Label(fig[i, j], labels[i, j];
            tellwidth=false, tellheight=false,
            valign=:top, halign=:left,
            padding=(-10, 0, 0, -25), fontsize=14, font=:bold)
    end

    rowsize!(fig.layout, 1, Relative(0.4))
    colgap!(fig.layout, 10)
    rowgap!(fig.layout, 15)
    resize_to_layout!(fig)
    display(fig)

    save(path * "/figures/fig4_result_planar_arm_trajectories.png", fig; px_per_unit)
    save(path * "/figures/fig4_result_planar_arm_trajectories.svg", fig)
    save(path * "/figures/fig4_result_planar_arm_trajectories.pdf", fig)
end