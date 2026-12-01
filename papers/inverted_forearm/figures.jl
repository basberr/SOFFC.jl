function plot_trajectories(list_traj, list_soffc)

    path = @__DIR__

    size_cm = (16, 18)
    size_pt = round.(Int, 28.3465 .* size_cm)
    fig = Figure(size=size_pt, fontsize=10)
    dpi = 300
    px_per_unit = size_cm[1] * dpi / size_pt[1]

    trial = 5 # sample trial shown in thin lines
    axopts = (; xticks=0:1:5, ytickformat="{:.1f}", xticklabelsize=8, yticklabelsize=8)

    ncol = length(list_traj)
    axs = Matrix{Axis}(undef, 4, ncol)

    for i in 1:ncol

        traj = list_traj[i]
        soffc = list_soffc[i]

        (; nx) = soffc.ocp.dim
        sqδ = round(sqrt(soffc.ocp.par.δ), sigdigits=6)   # H = η/√δ: the figure is in √δ

        ga = fig[1, i] = GridLayout()
        gb = fig[2, i] = GridLayout()

        t = soffc.sol.t
        ts = traj.t
        uopt = soffc.sol.u
        xopt = soffc.sol.x[1:nx, :]
        u_all = traj.us   # nu × N × n
        x_all = traj.xs   # nx × N × n

        cocont = round(mean(uopt[1, :] .+ uopt[2, :]), digits=2)

        first = i == 1
        ax11 = Axis(ga[1, 1]; axopts..., title=L"\sqrt{\delta} = %$sqδ",
            ylabel=first ? "Position [deg]" : "", yticklabelsvisible=first)
        ax21 = Axis(ga[2, 1]; axopts..., xlabel="Time [s]",
            ylabel=first ? "Velocity [deg/s]" : "", yticklabelsvisible=first)
        ax12 = Axis(gb[1, 1]; axopts..., title="Mean co-cont.=$cocont",
            ylabel=first ? "Flexor u₁ [a.u.]" : "", yticklabelsvisible=first)
        ax22 = Axis(gb[2, 1]; axopts..., xlabel="Time [s]",
            ylabel=first ? "Extensor u₂ [a.u.]" : "", yticklabelsvisible=first)
        axs[:, i] = [ax11, ax21, ax12, ax22]

        for g in (ga, gb)
            colgap!(g, 10)
            rowgap!(g, 10)
        end

        # Position and velocity: open-loop (thick) and sample trial (thin)
        lines!(ax11, t, rad2deg.(xopt[1, :]); linewidth=3, color=:black)
        lines!(ax21, t, rad2deg.(xopt[2, :]); linewidth=3, color=:black)
        lines!(ax11, ts, rad2deg.(x_all[1, :, trial]); linewidth=1, color=(:black, 0.5))
        lines!(ax21, ts, rad2deg.(x_all[2, :, trial]); linewidth=1, color=(:black, 0.5))

        # Muscle activations u₁ and u₂
        lines!(ax12, t[1:end-1], uopt[1, 1:end-1]; linewidth=3, color=:black)
        lines!(ax12, ts[1:end-1], u_all[1, 1:end-1, trial]; linewidth=1, color=(:black, 0.5))
        lines!(ax22, t[1:end-1], uopt[2, 1:end-1]; linewidth=3, color=:black)
        lines!(ax22, ts[1:end-1], u_all[2, 1:end-1, trial]; linewidth=1, color=(:black, 0.5))

        labs = ("ABC"[i], "DEF"[i])
        for (label, layout, raise) in zip(labs, (ga, gb), (0, 8))   # raise D/E/F above the u₁ titles
            Label(layout[1, 1, TopLeft()], string(label);
                fontsize=14, font=:bold,
                padding=(-13.5, 0, raise, -20), halign=:left)
        end
    end

    # Same y-range across δ levels for each row
    for r in 1:4
        linkyaxes!(axs[r, :]...)
    end

    display(fig)

    save(path * "/figures/fig2_results_inverse_forearm_trajectories.png", fig; px_per_unit)
    save(path * "/figures/fig2_results_inverse_forearm_trajectories.svg", fig)
    save(path * "/figures/fig2_results_inverse_forearm_trajectories.pdf", fig)
end


"""
    plot_evolution(; gain=:full, show_mc=true, show_limits=true, show_fullobs=true)

Metrics vs √δ from `results_δ.jld2`. `gain=:full` plots ‖L(t)‖_F in panel C,
`gain=:pos` the position gain ‖L(t)[:, 1]‖ only. `show_limits` adds the limits
of the sweep from `results_limits.jld2` (if present): SOOC (δ → 0, dashed) and
full information (δ → ∞, dotted). `show_fullobs` adds the same sweep with
full observation from `results_δ_fullobs.jld2` (if present), in light grey.
"""
function plot_evolution(; gain=:full, show_mc=true, show_limits=true, show_fullobs=true)

    path = @__DIR__

    filename = path * "/results_δ.jld2"
    data = load(filename)
    # Older result files may lack a status mask.
    solved_values(data, values) = ifelse.(get(data, "list_solved", true), values, NaN)
    list_δ = data["list_δ"]
    list_unorm_ol = solved_values(data, data["list_unorm_ol"])
    list_unorm_cl = solved_values(data, data["list_unorm_cl"])
    list_Lnorm = solved_values(data, data["list_Lnorm"])
    list_Lpos = solved_values(data, data["list_Lpos"])
    list_costs = solved_values(data, data["list_costs"])
    nanvec = fill(NaN, length(list_δ))
    list_unorm_cl_mc = solved_values(data, get(data, "list_unorm_cl_mc", nanvec))
    list_costs_mc = solved_values(data, get(data, "list_costs_mc", nanvec))
    sq_δ = sqrt.(list_δ)   # x axis: √δ (H = η/√δ)

    size_cm = (14, 12)
    size_pt = round.(Int, 28.3465 .* size_cm)
    fig = Figure(size=size_pt, fontsize=10, figure_padding=5)
    dpi = 300
    px_per_unit = size_cm[1] * dpi / size_pt[1]

    ga = fig[1, 1] = GridLayout()
    gb = fig[1, 2] = GridLayout()
    gc = fig[2, 1] = GridLayout()
    gd = fig[2, 2] = GridLayout()

    xscale = all(>(0), sq_δ) && maximum(sq_δ) / minimum(sq_δ) > 20 ? log10 : identity
    # log axis: whole decades only (at most 5 ticks), not Makie's 10^2.5 steps
    xticks = xscale === log10 ? let ks = ceil(Int, log10(minimum(sq_δ))):floor(Int, log10(maximum(sq_δ)))
        ks = first(ks):cld(length(ks), 5):last(ks)
        (exp10.(ks), [rich("10", superscript(string(k))) for k in ks])
    end : Makie.automatic
    axopts = (; xlabel=L"\sqrt{\delta}", xscale, xticks, ytickformat="{:.2f}", xticklabelsize=8, yticklabelsize=8)

    Lplot, Llabel, Ltitle = gain == :pos ?
                            (list_Lpos, "‖Lᵒˡ₁(t)‖ [a.u.]", "Position feedback gain") :
                            (list_Lnorm, "‖Lᵒˡ(t)‖ [a.u.]", "Feedback gain")

    ax11 = Axis(ga[1, 1]; axopts..., ylabel="‖uᵒˡ(t)‖ [a.u.]", title="Open-loop control")
    ax12 = Axis(gb[1, 1]; axopts..., ylabel="‖Lᵒˡ(t)(x̂−mᵒˡ)‖ [a.u.]", title="Closed-loop control")
    ax21 = Axis(gc[1, 1]; axopts..., ylabel=Llabel, title=Ltitle)
    ax22 = Axis(gd[1, 1]; axopts..., ylabel=L"\text{Expected cost } \text{ [a.u.]}", title="Optimal expected cost")

    thopts = (; linewidth=2.5, color=:black)   # theory: black thick
    leg_el, leg_lab = Any[], Any[]   # legend below the panels (only when there is something to compare)

    # Same sweep with full observation (results_δ_fullobs.jld2, see sweep_fullobs in
    # metrics.jl): light grey thick, under the black curves
    ffull = path * "/results_δ_fullobs.jld2"
    if show_fullobs && isfile(ffull)
        fo = load(ffull)
        sq_fo = sqrt.(fo["list_δ"])
        foopts = (; linewidth=2.5, color=:grey75)
        lines!(ax11, sq_fo, solved_values(fo, fo["list_unorm_ol"]); foopts...)
        lines!(ax12, sq_fo, solved_values(fo, fo["list_unorm_cl"]); foopts...)
        lines!(ax21, sq_fo, solved_values(fo, fo[gain == :pos ? "list_Lpos" : "list_Lnorm"]); foopts...)
        lines!(ax22, sq_fo, solved_values(fo, fo["list_costs"]); foopts...)
        push!(leg_el, LineElement(; thopts...), LineElement(; foopts...))
        push!(leg_lab, L"\text{Delayed position sensing}", L"\text{Delayed sensing} + \text{undelayed } \theta, \dot{\theta}")
    end

    lines!(ax11, sq_δ, list_unorm_ol; thopts...)
    lines!(ax12, sq_δ, list_unorm_cl; thopts..., label=L"\text{Theory } ||u^{\mathrm{cl}}||")
    lines!(ax21, sq_δ, Lplot; thopts...)
    lines!(ax22, sq_δ, list_costs; thopts..., label=L"\text{Theory } \mathcal{J}^*_{\mathrm{app}}")

    # Limits of the sweep (results_limits.jld2, see compute_limits in metrics.jl):
    # dashed = SOOC (δ → 0), dotted = full information (δ → ∞)
    flim = path * "/results_limits.jld2"
    if show_limits && isfile(flim)
        lim = load(flim)
        sooc_opts = (; linewidth=1.5, color=:grey45, linestyle=:dash)
        full_opts = (; linewidth=1.5, color=:grey45, linestyle=:dot)
        hlines!(ax11, lim["unorm_ol_sooc"]; sooc_opts...)
        hlines!(ax11, lim["unorm_ol_full"]; full_opts...)
        hlines!(ax12, lim["unorm_cl_full"]; full_opts...)
        hlines!(ax21, gain == :pos ? lim["Lpos_full"] : lim["Lnorm_full"]; full_opts...)
        hlines!(ax22, lim["cost_sooc"]; sooc_opts...)
        hlines!(ax22, lim["cost_full"]; full_opts...)
        push!(leg_el, LineElement(; sooc_opts...), LineElement(; full_opts...))
        push!(leg_lab, L"\text{SOOC } (\delta \to 0)", L"\text{Full information } (\delta \to \infty)")
    end

    # one legend for the four panels, in a row (two if long) below them
    isempty(leg_el) || Legend(fig[3, 1:2], leg_el, leg_lab;
        orientation=:horizontal, nbanks=length(leg_el) > 2 ? 2 : 1, framevisible=false,
        labelsize=9, patchsize=(18, 10), colgap=20, rowgap=0)

    # Monte Carlo: grey thin, drawn on top of the theory (z-shift); failed simulations are NaN → gaps
    for (ax, y, pos) in ((ax12, list_unorm_cl_mc, :rb), (ax22, list_costs_mc, :rt))
        show_mc && any(isfinite, y) || continue
        l = lines!(ax, sq_δ, y; linewidth=1, color=:grey60, label=L"\text{Monte Carlo}")
        translate!(l, 0, 0, 1)
        axislegend(ax; position=pos, framecolor=:white, labelsize=8, patchsize=(10, 10), rowgap=-2)
    end

    for (label, layout) in zip(["A", "B", "C", "D"], [ga, gb, gc, gd])
        Label(layout[1, 1, TopLeft()], label;
            fontsize=14, font=:bold,
            padding=(-5, 0, 0, -10), halign=:left)
    end

    colgap!(fig.layout, 10)
    rowgap!(fig.layout, 5)
    resize_to_layout!(fig)
    display(fig)

    save(path * "/figures/fig1_results_inverse_forearm_params.png", fig; px_per_unit)
    save(path * "/figures/fig1_results_inverse_forearm_params.svg", fig)
    save(path * "/figures/fig1_results_inverse_forearm_params.pdf", fig)
end
