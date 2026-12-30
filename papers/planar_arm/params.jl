function build_params()
    return (;
        # Anthropometric and muscle parameters
        m₁=1.59,
        m₂=1.44,
        lg₁=0.18,
        lg₂=0.21,
        I₁=0.0477,
        I₂=0.0588,
        l₁=0.30,
        l₂=0.35,
        k=10 * 1621.6,
        k0=10 * 810.8,
        b=10 * 108.1,
        b0=10 * 54.1,
        r1=-3.491e-2,
        r2=3.491e-2,
        r3=-2.182e-2,
        r4=2.182e-2,
        r5=-5.498e-2,
        r6=5.498e-2,
        lml01=9.076e-2,
        lml02=-2.793e-2,
        lml03=5.672e-2,
        lml04=0.436e-2,
        lml05=14.294e-2,
        lml06=-1.343e-2,

        # Moment arms
        a1=0.04,
        a2=0.04,
        a3=0.025,
        a4=0.025,
        a5=0.028,
        a6=0.028,
        a7=0.035,
        a8=0.035,

        # Internal noise parameters
        σₐ=0.025,
        σₘ=0.005,
        ρ=0.10,
        ω1=0.01,
        ω2=0.01,
        T=0.75,

        # Disturbance properties
        Apert=300.0,

        # Minimum value for positive-definiteness
        ϵmin=1e-6,

        # Sensory uncertainty
        η=deg2rad(0.05),
        γ=0.06
    )
end

