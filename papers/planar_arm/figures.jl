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

function plot_trajectories(par, dim,
    results=load(joinpath(@__DIR__, "results_continuous_traj_paper.jld2"), "results"))
    (; ns) = dim
    (; l₁, l₂) = par
    path = @__DIR__
    panels = sort(results; by=result -> (result.Apert, result.eta))

    # --- Figure setup ---
    size_cm = (16, 20)
    size_pt = 28.3465 .* size_cm
    fig = Figure(figure_padding=2, size=size_pt, fontsize=10)
    dpi = 300
    px_per_unit = size_cm[1] * dpi / size_pt[1]

    # field (title) and vision condition (subtitle), as two bold lines
    title_txt = [result.nf_in_df !== nothing ? rich("NF", rich("/DF"; color=(:green, 0.4))) :
                 iszero(result.Apert) ? "NF" : "DF" for result in panels]
    subtitle_txt = ["Vision", "No Vision", "Vision", "No Vision"]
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
    for (cn, result) in enumerate(panels)
        (; sol, traj, nf_in_df) = result
        sopt = sol.x[1:ns, :]
        uopt, topt = sol.u, sol.t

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
        random_trials = rand(1:traj.n, nsamples)

        for kk in 1:nsamples
            idx = random_trials[kk]
            xsample = traj.xs[:, :, idx]   # nx × N  (3D array)
            usample = traj.us[:, :, idx]   # nu × N  (3D array)

            lines!(list_ax_F[1][cn], traj.t, usample[1, :]; linewidth=0.5, color=(:grey40, 0.5))
            lines!(list_ax_F[1][cn], traj.t, usample[2, :]; linewidth=0.5, color=(:grey80, 0.5))
            lines!(list_ax_F[2][cn], traj.t, usample[3, :]; linewidth=0.5, color=(:grey40, 0.5))
            lines!(list_ax_F[2][cn], traj.t, usample[4, :]; linewidth=0.5, color=(:grey80, 0.5))
            lines!(list_ax_F[3][cn], traj.t, usample[5, :]; linewidth=0.5, color=(:grey40, 0.5))
            lines!(list_ax_F[3][cn], traj.t, usample[6, :]; linewidth=0.5, color=(:grey80, 0.5))

            xhand_sample, _ = compute_handtraj(xsample[1:ns, :], l₁, l₂)
            lines!(list_ax_hand[cn], xhand_sample[1, :], xhand_sample[2, :];
                linewidth=1, color=(:grey, 0.5))
        end

        # NF policy in the DF (green hand trajectories).
        if nf_in_df !== nothing
            for kk in 1:nf_in_df.n
                xhand_nf, _ = compute_handtraj(nf_in_df.xs[1:ns, :, kk], l₁, l₂)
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
