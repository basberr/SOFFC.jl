# Scalar tunable parameters
function create_params()
    return (
        # Specific parameters for the dynamics
        J=0.0055, # combined inertia (hand + handle) (kg·m²)
        b=0.02, # passive joint viscosity (N·m·s/rad)
        kn=10.0, # torque (Milner 1995) (N·m)
        ks=2.5, # stiffness ks (N·m/rad)
        kd=0.05, # muscle damping (N·m·s/rad)
        σₐ=0.0005, # additive noise: sets BL co-contraction
        σₘ=0.0035, # multiplicative (signal-dependent) 
        ρ_prop=0.05, # sensory delay for proprioception (s)
        ρ_vis=0.10, # sensory delay for vision (s)
        ω=0.01, # sensory integration noise on the proprioceptive and visual lag states 
        γa=0.04, # time constant of the activation filter e → a (s)
        γe=0.03, # time constant of the excitation filter u → e (s): EMG = e

        # Duration and timestep
        T=1.0,
        Tr=1.5, # duration of the reference movement (asymmetric minimum jerk a = 2.5, b = 9, see wrist_target in dynamics.jl)
        thold=0.68, # centre of the smooth end-accuracy ramp on θ − θᵣ
        hsmooth=0.01, # width of that ramp (tanh time constant)

        # Disturbance properties
        Apert=0.0,
        tpert=0.0, # onset of the push (s): start-target exit of the BL mean + measured onset time 

        # Minimum value for positive-definiteness of matrices
        ϵmin=1e-6,

        # Uncertainty 
        α=0.50, # probability of disturbance ξ (Bernoulli-like)
        η1=deg2rad(0.2), # observation noise for proprioceptive position (°·√s) 
        η2=deg2rad(0.1), # observation noise for visual position (°·√s)
        η3=deg2rad(10.0), # observation noise for proprioceptive velocity (°/s·√s)

        # Initial angle
        θ0=-0.6, # (rad)

        # Final angle
        θf=0.3 # (rad)
    )

end

par = create_params()
