function build_settings(dim, par)
    return (;
        u_min=fill(par.umin, dim.nu), u_max=fill(par.umax, dim.nu),
        x_min=[deg2rad(-15), -10, deg2rad(-15), deg2rad(-15)],
        x_max=[deg2rad(15), 10, deg2rad(15), deg2rad(15)],
        x0=zeros(dim.nx), P0=1e-6 * eye(dim.nx),
        symb=(:η1, :ρ1, :η2, :ρ2, :δ, :T),
    )
end
