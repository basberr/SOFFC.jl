#----- Paper style, shared by the four result figures -----#
const COND_LABELS = ["BL", "Early", "Mid", "Late"]
const COND_COLORS = Makie.to_color.(["#6E6E6E", "#0072B2", "#009E73", "#D55E00"])
const MODEL_COLOR = Makie.to_color("#B2182B")
const PAPER_THEME = Theme(fontsize=8, figure_padding=(4, 8, 4, 4),
    Axis=(xgridvisible=false, ygridvisible=false, topspinevisible=false, rightspinevisible=false, spinewidth=0.7,
        xtickwidth=0.7, ytickwidth=0.7, xticksize=3, yticksize=3, titlesize=8, titlefont=:bold, titlegap=3,
        xlabelpadding=1, ylabelpadding=2, xticklabelpad=1, yticklabelpad=1),
    Legend=(framevisible=false, labelsize=7, patchsize=(14, 6), padding=(0, 0, 0, 0), rowgap=0, colgap=10),
    Lines=(linewidth=1.2,), Scatter=(markersize=5,))
cm2pt(w, h) = round.(Int, 28.3465 .* (w, h)) # figure size [cm] → points

panel_label!(fig, r, c, s) = Label(fig[r, c, TopLeft()], s; fontsize=10, font=:bold, padding=(0, 8, 2, 0), halign=:right)

function save_paper(fig, soffc, name)
    path = @__DIR__
    datestr = Dates.format(now(), "dd-mm-yyyy")
    for ext in ("pdf", "svg", "png")
        file = path * "/figures/result_$(soffc.problem_name)_$(name)_$datestr.$ext"
        ext == "png" ? save(file, fig; px_per_unit=300 / 72) : save(file, fig; pt_per_unit=1)
    end
end

# unpushed and pushed trials of a simulation (indices), from the push variable ξ (last nξ states)
function split_pushed(traj, nξ)
    ξ = vec(sum(traj.xs[end-nξ+1:end, 1, :]; dims=1))
    return findall(iszero, ξ), findall(!iszero, ξ)
end

# Figure 1. Side-by-side comparison of the conditions (one column each: BL, Early, Mid, Late)
# muscles = :separate: rows a₁ (flexor), a₂ (extensor), saved as "conditions"; :combined: rows a₁ − a₂ (reciprocal) and
# a₁ + a₂ (co-contraction), saved as "conditions_cc"
function plot_conditions(conds, soffc; tgw=deg2rad(2.5), labels=COND_LABELS, colors=COND_COLORS, muscles=:separate)

    muscles in (:separate, :combined) || error("muscles must be :separate or :combined")
    rows = [("Position [rad]", x -> x[1, :, :]),
        ("Velocity [rad/s]", x -> x[2, :, :]),
        (muscles == :separate ? [("Flexor a₁", x -> x[3, :, :]), ("Extensor a₂", x -> x[4, :, :])] :
         [("Reciprocal a₁ − a₂", x -> x[3, :, :] .- x[4, :, :]), ("Co-contraction a₁ + a₂", x -> x[3, :, :] .+ x[4, :, :])])...]
    nr, nc = length(rows), length(conds)

    fig = with_theme(PAPER_THEME) do
        fig = Figure(size=cm2pt(17.4, 13))
        axs = [Axis(fig[i, j]; ylabel=(j == 1 ? rows[i][1] : ""), title=(i == 1 ? labels[j] : ""), titlecolor=colors[j])
               for i in 1:nr, j in 1:nc]

        for (j, c) in enumerate(conds)
            (; traj, par) = c
            t, x = traj.t, traj.xs
            (; θ0, θf) = par

            # BL: no torque, all trials are unperturbed; otherwise split by ξ (last state: 1 pushed, 0 unpushed)
            nξ = soffc.ocp.dim.nξ
            ξ = vec(sum(x[end-nξ+1:end, 1, :]; dims=1))
            perturbed = par.Apert != 0
            iu = perturbed ? findall(iszero, ξ) : collect(1:traj.n)
            ip = perturbed ? findall(!iszero, ξ) : Int[]

            # experimental clock: exit of the start target, entry into the end target (unperturbed trials)
            texit(i) = t[something(findfirst(>(θ0 + tgw), x[1, :, i]), 1)]
            tentry(i) = t[something(findfirst(θ -> abs(θ - θf) <= tgw, x[1, :, i]), length(t))]
            t0 = mean(texit.(iu))
            tp = t .- t0
            τ = [externaltorque(tk, 1.0, par) for tk in t]

            for i in 1:nr
                ax = axs[i, j]
                i == 1 && hspan!(ax, θf - tgw, θf + tgw, color=(:gray, 0.15))
                if perturbed && maximum(abs, τ) > 0
                    kon = findall(v -> abs(v) > 0.01 * maximum(abs, τ), τ)
                    vspan!(ax, tp[first(kon)], tp[last(kon)], color=(:gray, 0.3))
                end
                vlines!(ax, [0.0, mean(tentry.(iu)) - t0], color=:gray50, linewidth=0.6, linestyle=:dash)
                Y = rows[i][2](x)
                for (idx, ls, lw) in ((iu, :dash, 1.0), (ip, :solid, 1.4))
                    isempty(idx) && continue
                    m, s = vec(mean(Y[:, idx], dims=2)), vec(std(Y[:, idx], dims=2))
                    band!(ax, tp, m .- s, m .+ s, color=(colors[j], 0.15))
                    lines!(ax, tp, m, color=colors[j], linestyle=ls, linewidth=lw)
                end
            end
        end

        # shared axes: same y range per row, same time range everywhere; labels only on the outer axes
        for i in 1:nr
            linkyaxes!(axs[i, :]...)
        end
        linkxaxes!(axs...)
        for i in 1:nr, j in 1:nc
            j > 1 && hideydecorations!(axs[i, j], ticks=false)
            i < nr && hidexdecorations!(axs[i, j], ticks=false)
        end
        if muscles == :separate
            ylims!(axs[nr-1, 1], 0.0, 1.0) # activations on their full range [0, 1]
            ylims!(axs[nr, 1], 0.0, 1.0)
        else
            ylims!(axs[nr, 1], 0.0, 2.0) # co-contraction a₁ + a₂ on its full range [0, 2]
        end
        Label(fig[nr+1, 1:nc], "Time from start-target exit [s]")
        Legend(fig[nr+2, 1:nc], [LineElement(color=:black, linestyle=:dash, linewidth=1.0), LineElement(color=:black, linewidth=1.4),
                PolyElement(color=(:gray, 0.3)), PolyElement(color=(:gray, 0.15)), LineElement(color=:gray50, linestyle=:dash, linewidth=0.6)],
            ["unperturbed (mean ± SD)", "perturbed (mean ± SD)", "push", "target (±$(round(rad2deg(tgw), digits=1))°)",
                "start-target exit / target entry"], orientation=:horizontal)
        colgap!(fig.layout, 6)
        rowgap!(fig.layout, 5)
        fig
    end

    display(fig)
    save_paper(fig, soffc, muscles == :separate ? "conditions" : "conditions_cc")
    return fig
end

# Figure 2. Effect of the push, conditions overlaid (Early, Mid, Late)
function plot_deviation(conds, soffc; cf=nothing, window=(-0.150, 0.200), labels=COND_LABELS[2:4], colors=COND_COLORS[2:4],
    dperts=[0.3, 0.6, 0.9])

    (; ref, T) = (; ref=soffc.ocp.set.ref, T=soffc.ocp.par.T)
    nξ = soffc.ocp.dim.nξ
    # muscle torque of a set of trials (time × trials), muscle equilibrium θᵣ along the reference
    function τm(x, par, θr)
        aΣ = x[3, :, :] .+ x[4, :, :]
        return par.kn .* (x[3, :, :] .- x[4, :, :]) .- par.ks .* aΣ .* (x[1, :, :] .- θr) .- par.kd .* aΣ .* x[2, :, :]
    end
    panels = [("Position deviation [rad]", (x, _, _) -> x[1, :, :]),
        ("Velocity deviation [rad/s]", (x, _, _) -> x[2, :, :]),
        ("Δ muscle torque [N·m]", τm)]
    wms = 1000 .* window

    fig = with_theme(PAPER_THEME) do
        fig = Figure(size=cm2pt(17.4, 6.3))
        axs = [Axis(fig[1, j]; ylabel=panels[j][1], xlabel="Time from push onset [ms]", xticks=-100:100:200) for j in eachindex(panels)]
        for ax in axs
            vspan!(ax, 0.0, 1000 * PULSE_WIDTH, color=(:gray, 0.2))
            hlines!(ax, [0.0], color=:gray50, linewidth=0.5)
        end

        function draw!(p, color, ls; band=true)
            (; traj, par) = p
            t, x = traj.t, traj.xs
            iu, ip = split_pushed(traj, nξ)
            tp = 1000 .* (t .- par.tpert)
            w = wms[1] .<= tp .<= wms[2]
            θr = [ref(tk, T)[1] for tk in t]
            for (j, pnl) in enumerate(panels)
                D = pnl[2](x[:, :, ip], par, θr) .- mean(pnl[2](x[:, :, iu], par, θr); dims=2) # pushed - mean unpushed
                m, s = vec(mean(D; dims=2)), vec(std(D; dims=2))
                band && band!(axs[j], tp[w], (m.-s)[w], (m.+s)[w], color=(color, 0.15))
                lines!(axs[j], tp[w], m[w], color=color, linestyle=ls, linewidth=(band ? 1.4 : 1.0))
            end
            if band # mean target entry of the unpushed trials (5° targets)
                hw = deg2rad(2.5)
                ten = 1000 * (mean(t[something(findfirst(θ -> abs(θ - par.θf) <= hw, x[1, :, i]), length(t))] for i in iu) - par.tpert)
                wms[1] <= ten <= wms[2] && for ax in axs
                    vlines!(ax, [ten], color=color, linestyle=:dot, linewidth=1.0)
                end
            end
        end
        for (j, d) in enumerate(dperts)
            !isnothing(cf) && haskey(cf, d) && draw!(cf[d], colors[j], :dash; band=false)
            draw!(conds[j+1], colors[j], :solid)
        end
        # push τₑ on the torque panel (same for all conditions once aligned on the onset): the muscles oppose it
        par1 = conds[2].par
        tl = range(window..., length=401)
        lines!(axs[end], 1000 .* tl, [externaltorque(τ + par1.tpert, [1.0], par1) for τ in tl], color=:gray40, linewidth=1.0)
        linkxaxes!(axs...)
        xlims!(axs[1], wms...)
        for (j, s) in enumerate(("A", "B", "C"))
            panel_label!(fig, 1, j, s)
        end
        Legend(fig[2, 1:3], [[LineElement(color=c, linewidth=1.4) for c in colors]..., LineElement(color=:black, linewidth=1.4),
                LineElement(color=:black, linestyle=:dash, linewidth=1.0), LineElement(color=:gray40, linewidth=1.0),
                LineElement(color=:black, linestyle=:dot, linewidth=1.0)],
            [labels..., "own plan (mean ± SD)", "BL plan, same push", "push τₑ", "target entry"], orientation=:horizontal)
        colgap!(fig.layout, 14)
        rowgap!(fig.layout, 4)
        fig
    end

    display(fig)
    save_paper(fig, soffc, "deviation")
    return fig
end

# Figure 2 (variant). Same as plot_deviation, with the Δ muscle torque replaced by Δa₁ and Δa₂ (pushed - mean unpushed)
function plot_deviation_act(conds, soffc; cf=nothing, window=(-0.150, 0.200), labels=COND_LABELS[2:4], colors=COND_COLORS[2:4],
    dperts=[0.3, 0.6, 0.9], act=:a, epochs=(("SL", 20, 50), ("LL", 50, 100), ("Vol", 100, 200)), spread=:se)

    # second row: activations a (states 3-4), excitations e (states 5-6), saturated commands sat(u) driving e, or the
    # torque magnitude of each muscle (muscletorque = |τ₁| − |τ₂|: |τ₁| = a₁(kn − ks(θ − θᵣ) − kd θ̇),
    # |τ₂| = a₂(kn + ks(θ − θᵣ) + kd θ̇); both brackets stay ≈ kn ± 10 % here, so each muscle only pulls)
    act in (:a, :e, :u, :tau) || error("act must be :a, :e, :u or :tau")
    # bands: :se = standard error of Δ = mean(pushed) − mean(unpushed) (independent groups), :sd = SD of the pushed trials
    spread in (:se, :sd) || error("spread must be :se or :sd")
    nξ = soffc.ocp.dim.nξ
    (; ref, T) = (; ref=soffc.ocp.set.ref, T=soffc.ocp.par.T)
    function τk(tr, idx, par, θr, k)
        (; kn, ks, kd) = par
        a, θ, θ̇ = tr.xs[2+k, :, idx], tr.xs[1, :, idx], tr.xs[2, :, idx]
        return k == 1 ? a .* (kn .- ks .* (θ .- θr) .- kd .* θ̇) : a .* (kn .+ ks .* (θ .- θr) .+ kd .* θ̇)
    end
    sel(tr, idx, par, θr, k) = act == :tau ? τk(tr, idx, par, θr, k) :
                               act == :u ? (isdefined(Main, :grec) ? grec.(tr.us[k, :, idx], Ref(par)) : sat.(tr.us[k, :, idx])) : tr.xs[(act == :a ? 2 : 4)+k, :, idx]
    lab(k) = act == :tau ? "Δ|τ$(k == 1 ? "₁" : "₂")| [N·m]" : "Δ$(act)$(k == 1 ? "₁" : "₂")"
    panels = [("Position deviation [rad]", (tr, idx, _, _) -> tr.xs[1, :, idx]),
        ("Velocity deviation [rad/s]", (tr, idx, _, _) -> tr.xs[2, :, idx]),
        (lab(1), (tr, idx, par, θr) -> sel(tr, idx, par, θr, 1)),
        (lab(2), (tr, idx, par, θr) -> sel(tr, idx, par, θr, 2))]
    wms = 1000 .* window

    fig = with_theme(PAPER_THEME) do
        fig = Figure(size=cm2pt(17.4, 11))
        rc = [(1, 1), (2, 1), (1, 2), (2, 2)] # kinematics in the left column (position, velocity), muscles in the right (1 over 2)
        # 25 % headroom above the curves so that the epoch labels (SL, LL, Vol) on the top row stay clear of the data; the
        # muscle panels (right column) are zoomed out further
        axs = [Axis(fig[rc[j]...]; ylabel=panels[j][1], xlabel=(rc[j][1] == 2 ? "Time from push onset [ms]" : ""),
            xticks=-100:100:200, yautolimitmargin=(rc[j][2] == 1 ? (0.05, 0.25) : (0.2, 0.4))) for j in eachindex(panels)]
        # response epochs from push onset (ms), as in the paper: short-latency, long-latency, voluntary; push onset dotted
        for (j, ax) in enumerate(axs)
            for (k, (name, t1, t2)) in enumerate(epochs)
                vspan!(ax, t1, t2, color=(:gray, 0.08 + 0.18 * (k - 1) / max(length(epochs) - 1, 1))) # light → dark
                rc[j][1] == 1 && text!(ax, Point2f(((t1 + t2) / 2 - wms[1]) / (wms[2] - wms[1]), 0.98); text=name,
                    space=:relative, align=(:center, :top), fontsize=7, color=:gray30)
            end
            vlines!(ax, [0.0], color=:black, linestyle=:dot, linewidth=1.0)
            hlines!(ax, [0.0], color=:gray50, linewidth=0.5)
        end

        function draw!(p, color, ls; band=true)
            (; traj, par) = p
            t = traj.t
            iu, ip = split_pushed(traj, nξ)
            tp = 1000 .* (t .- par.tpert)
            w = wms[1] .<= tp .<= wms[2]
            θr = [ref(tk, T)[1] for tk in t] # muscle equilibrium along the reference
            for (j, pnl) in enumerate(panels)
                Yp, Yu = pnl[2](traj, ip, par, θr), pnl[2](traj, iu, par, θr)
                D = Yp .- mean(Yu; dims=2) # pushed - mean unpushed
                m = vec(mean(D; dims=2))
                s = spread == :se ? sqrt.(vec(var(Yp; dims=2)) ./ length(ip) .+ vec(var(Yu; dims=2)) ./ length(iu)) : vec(std(D; dims=2))
                band && band!(axs[j], tp[w], (m.-s)[w], (m.+s)[w], color=(color, 0.15))
                lines!(axs[j], tp[w], m[w], color=color, linestyle=ls, linewidth=(band ? 1.4 : 1.0))
            end
        end
        for (j, d) in enumerate(dperts)
            !isnothing(cf) && haskey(cf, d) && draw!(cf[d], colors[j], :dash; band=false)
            draw!(conds[j+1], colors[j], :solid)
        end
        linkxaxes!(axs...)
        linkyaxes!(axs[3], axs[4]) # same scale for both activations
        xlims!(axs[1], wms...)
        for (j, s) in enumerate(("A", "B", "C", "D"))
            panel_label!(fig, rc[j]..., s)
        end
        cfl = isnothing(cf) ? [] : [LineElement(color=:black, linestyle=:dash, linewidth=1.0)] # BL plan (only when cf is given)
        Legend(fig[3, 1:2], [[LineElement(color=c, linewidth=1.4) for c in colors]..., LineElement(color=:black, linewidth=1.4),
                cfl..., LineElement(color=:black, linestyle=:dot, linewidth=1.0)],
            [labels..., "mean ± $(spread == :se ? "SE" : "SD")", (isnothing(cf) ? [] : ["BL plan, same push"])..., "push onset"], orientation=:horizontal)
        colgap!(fig.layout, 14)
        rowgap!(fig.layout, 6)
        fig
    end

    display(fig)
    save_paper(fig, soffc, "deviation_$(act)")
    return fig
end

# Figure 3. Outcome of the push per condition (bars): success rate [%] and peak position deviation [deg] (mean ± SD) 
function plot_outcomes(conds, soffc; cf=nothing, hw=deg2rad(2.5), dwin=0.3, labels=COND_LABELS, colors=COND_COLORS,
    dperts=[0.3, 0.6, 0.9])

    nξ = soffc.ocp.dim.nξ
    # success rate [%] (final position within ±hw of θf) of the unpushed (pushed=false) or pushed trials of a simulation
    function rate(p, θf; pushed=true)
        x = p.traj.xs
        idx = split_pushed(p.traj, nξ)[pushed ? 2 : 1]
        ok = count(i -> abs(x[1, end, i] - θf) <= hw, idx) # final position in the target (no timing constraint)
        return 100 * ok / length(idx)
    end
    # peak deviation [deg] of each pushed trial from the mean of the unpushed trials, after the onset
    function peakdev(p)
        (; traj, par) = p
        t, x = traj.t, traj.xs
        iu, ip = split_pushed(traj, nξ)
        w = par.tpert .<= t .<= par.tpert + dwin
        θu = vec(mean(x[1, w, iu]; dims=2))
        return [rad2deg(maximum(abs, x[1, w, i] .- θu)) for i in ip]
    end

    ds = dperts
    hascf = !isnothing(cf) && all(d -> haskey(cf, d), ds)
    θf = conds[1].par.θf
    # one bar per condition (x = 2, 3, 4 for Early, Mid, Late), the BL plan beside it; BL alone at x = 1
    xs = 2:length(conds)
    succ = [rate(p, θf) for p in conds[xs]]
    dev = [peakdev(p) for p in conds[xs]]
    succ_cf = hascf ? [rate(cf[d], θf) for d in ds] : Float64[]
    dev_cf = hascf ? [peakdev(cf[d]) for d in ds] : Vector{Float64}[]
    succ_bl = hascf ? rate(cf[first(ds)], θf; pushed=false) : NaN

    fig = with_theme(PAPER_THEME) do
        fig = Figure(size=cm2pt(12, 5.8))
        ax1 = Axis(fig[1, 1]; ylabel="Success [%]", xticks=(1:4, labels), limits=(0.4, 4.6, 0, 112), yticks=0:25:100)
        ax2 = Axis(fig[1, 2]; ylabel="Peak deviation [deg]", xticks=(1:4, labels))
        text!(ax2, 1.0, 0.0; text="no push", align=(:center, :bottom), offset=(0, 2), fontsize=7, color=:gray40)
        off, wd = hascf ? 0.2 : 0.0, hascf ? 0.38 : 0.6
        barlabel!(ax, x, y, txt) = text!(ax, x, y; text=txt, align=(:center, :bottom), offset=(0, 1), fontsize=6)
        if hascf
            barplot!(ax1, [1.0], [succ_bl]; width=0.6, color=colors[1])
            barlabel!(ax1, 1.0, succ_bl, string(round(Int, succ_bl)))
        end
        for (j, x) in enumerate(xs)
            c = colors[x]
            barplot!(ax1, [x - off], [succ[j]]; width=wd, color=c)
            barlabel!(ax1, x - off, succ[j], string(round(Int, succ[j])))
            m, s = mean(dev[j]), std(dev[j])
            barplot!(ax2, [x - off], [m]; width=wd, color=c)
            errorbars!(ax2, [x - off], [m], [s]; whiskerwidth=3, color=:black, linewidth=0.7)
            hascf || continue
            barplot!(ax1, [x + off], [succ_cf[j]]; width=wd, color=(c, 0.3), strokecolor=c, strokewidth=0.8)
            barlabel!(ax1, x + off, succ_cf[j], string(round(Int, succ_cf[j])))
            m, s = mean(dev_cf[j]), std(dev_cf[j])
            barplot!(ax2, [x + off], [m]; width=wd, color=(c, 0.3), strokecolor=c, strokewidth=0.8)
            errorbars!(ax2, [x + off], [m], [s]; whiskerwidth=3, color=:black, linewidth=0.7)
        end
        devmax = maximum(mean(v) + std(v) for v in vcat(dev, dev_cf))
        limits!(ax2, 0.4, 4.6, 0, 1.1 * devmax)
        panel_label!(fig, 1, 1, "A")
        panel_label!(fig, 1, 2, "B")
        if hascf
            Legend(fig[2, 1:2], [PolyElement(color=:gray40), PolyElement(color=(:gray40, 0.3), strokecolor=:gray40, strokewidth=0.8)],
                ["own plan (anticipation)", "BL plan hit by the same push"], orientation=:horizontal, patchsize=(10, 7))
        end
        colgap!(fig.layout, 16)
        rowgap!(fig.layout, 4)
        fig
    end

    display(fig)
    save_paper(fig, soffc, "outcomes")
    return fig
end

# Figure 4. Mean and max co-contraction against the data of the paper 
function plot_cocont_fit(planned_mean, planned_max, sampled_mean, sampled_max, soffc; labels=COND_LABELS, colors=COND_COLORS,
    data_mean=[5.5, 8.1, 9.0, 10.9], data_mean_sd=[2.9, 4.1, 3.5, 3.5],
    data_max=[17.9, 25.8, 29.7, 35.1], data_max_sd=[5.9, 8.4, 7.7, 8.5], offset=false, stats=(:mean, :max))

    fitc(x, y) = offset ? [x ones(length(x))] \ y : [x \ y, 0.0] # (c, c₀) of y ≈ c·x + c₀
    affine(x, y) = [x ones(length(x))] \ y
    pearson(x, y) = sum((x .- mean(x)) .* (y .- mean(y))) / sqrt(sum((x .- mean(x)) .^ 2) * sum((y .- mean(y)) .^ 2))
    k = collect(eachindex(labels))
    panels = [("Mean co-contraction", data_mean, data_mean_sd, planned_mean, sampled_mean),
        ("Max co-contraction", data_max, data_max_sd, planned_max, sampled_max)][[s in stats for s in (:mean, :max)]]
    # one statistic: one row (A across conditions, B model vs data); both: 2 × 2 (A, B across conditions, C, D model vs data)
    single = length(panels) == 1
    posA(j) = single ? (1, 1) : (1, j)
    posC(j) = single ? (1, 2) : (2, j)

    fig = with_theme(PAPER_THEME) do
        fig = Figure(size=single ? cm2pt(17.4, 6.5) : cm2pt(17.4, 11.5))
        for (j, (ttl, d, sd, pl, sa)) in enumerate(panels)
            # A, B: data and model across the conditions
            c, c₀ = fitc(sa, d)
            axL = Axis(fig[posA(j)...]; title=ttl, ylabel="Data CI [% max]", xticks=(k, labels))
            axR = Axis(fig[posA(j)...]; yaxisposition=:right, ylabel="Model a₁ + a₂", ylabelcolor=MODEL_COLOR, yticklabelcolor=MODEL_COLOR,
                ytickcolor=MODEL_COLOR, rightspinecolor=MODEL_COLOR, rightspinevisible=true)
            hidespines!(axR, :l, :t, :b)
            hidexdecorations!(axR)
            linkxaxes!(axL, axR)
            band!(axL, k, d .- sd, d .+ sd, color=(:gray, 0.3))
            scatterlines!(axL, k, d; color=:black, markersize=6, linewidth=2.2)
            scatterlines!(axR, k, sa; color=MODEL_COLOR, markersize=5, linewidth=1.4)
            scatterlines!(axR, k, pl; color=MODEL_COLOR, linestyle=:dash, linewidth=1.0, marker=:circle, markercolor=:white,
                strokecolor=MODEL_COLOR, strokewidth=1, markersize=5)
            hi = 1.05 * max(maximum(d .+ sd), maximum(c .* [pl; sa] .+ c₀))
            lo = offset ? min(minimum(d .- sd), minimum(c .* [pl; sa] .+ c₀)) - 0.05hi : 0.0
            ylims!(axL, lo, hi)
            ylims!(axR, (lo - c₀) / c, (hi - c₀) / c)
            xlims!(axL, 0.6, 4.4)
            text!(axL, 0.97, 0.03; text=offset ? "CI = $(round(c, digits=1))·(a₁ + a₂) + $(round(c₀, digits=1))" :
                                        "CI = $(round(c, digits=1))·(a₁ + a₂)", space=:relative, align=(:right, :bottom), fontsize=7, color=MODEL_COLOR)

            # C, D: model against data, one point per condition (filled: with feedback, open: planned)
            axc = Axis(fig[posC(j)...]; xlabel="Data CI [% max]", ylabel="Model a₁ + a₂", title=ttl * ": model vs data")
            xr = [minimum(d), maximum(d)]
            for (v, filled, ls) in ((pl, false, :dash), (sa, true, :solid)) # filled points on top
                a, b = affine(d, v)
                lines!(axc, xr, a .* xr .+ b, color=MODEL_COLOR, linestyle=ls, linewidth=0.8)
                scatter!(axc, d, v; color=(filled ? colors : fill(Makie.to_color(:white), length(k))), strokecolor=colors,
                    strokewidth=1.2, markersize=7)
            end
            for i in k
                text!(axc, d[i], sa[i]; text=labels[i], fontsize=7, color=colors[i], offset=(-5, 3), align=(:right, :bottom))
            end
            rs, rp = pearson(d, sa), pearson(d, pl)
            text!(axc, 0.97, 0.03; text="with feedback: r = $(round(rs, digits=3))\nplanned: r = $(round(rp, digits=3))",
                space=:relative, align=(:right, :bottom), fontsize=7)
            xpad, ymod = 0.12 * (maximum(d) - minimum(d)), [pl; sa]
            ypad = 0.15 * (maximum(ymod) - minimum(ymod))
            limits!(axc, minimum(d) - xpad, maximum(d) + xpad, minimum(ymod) - ypad, maximum(ymod) + ypad)
        end
        for (s, (r, c)) in zip(("A", "B", "C", "D"), single ? ((1, 1), (1, 2)) : ((1, 1), (1, 2), (2, 1), (2, 2)))
            panel_label!(fig, r, c, s)
        end
        Legend(fig[single ? 2 : 3, 1:2], [[LineElement(color=:black, linewidth=2.2), MarkerElement(color=:black, marker=:circle, markersize=6)],
                PolyElement(color=(:gray, 0.3)),
                [LineElement(color=MODEL_COLOR, linewidth=1.4), MarkerElement(color=MODEL_COLOR, marker=:circle, markersize=5)],
                [LineElement(color=MODEL_COLOR, linestyle=:dash, linewidth=1.0),
                    MarkerElement(color=:white, strokecolor=MODEL_COLOR, strokewidth=1, marker=:circle, markersize=5)]],
            ["data, mean", "data, ± SD", "model, with feedback (sampled)", "model, planned"], orientation=:horizontal)
        colgap!(fig.layout, 22)
        rowgap!(fig.layout, 8)
        fig
    end

    display(fig)
    save_paper(fig, soffc, "cocontraction")
    return fig
end
