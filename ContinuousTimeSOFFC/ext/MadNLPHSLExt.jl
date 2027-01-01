module MadNLPHSLExt 

import MadNLPHSL
import JuMP
import ContinuousTimeSOFFC 

# HSL linear solvers for MadNLP: JuMPBackend(optim=:madnlp, linear_solver=:maXX)
ContinuousTimeSOFFC._madnlp_hsl_solver(::Val{:ma27}) = MadNLPHSL.Ma27Solver
ContinuousTimeSOFFC._madnlp_hsl_solver(::Val{:ma57}) = MadNLPHSL.Ma57Solver
ContinuousTimeSOFFC._madnlp_hsl_solver(::Val{:ma77}) = MadNLPHSL.Ma77Solver
ContinuousTimeSOFFC._madnlp_hsl_solver(::Val{:ma86}) = MadNLPHSL.Ma86Solver
ContinuousTimeSOFFC._madnlp_hsl_solver(::Val{:ma97}) = MadNLPHSL.Ma97Solver

"""
    MA97_NUM_THREADS

Thread count used for MA97. Defaults to `Sys.CPU_THREADS ÷ 2 + 1`, within 1–8 — a rough proxy for "performance cores only" on Apple Silicon (`Sys.CPU_THREADS` counts P+E cores, and Julia has no portable way to query the split). Override with `MadNLPHSLExt.MA97_NUM_THREADS[] = n`.
"""
const MA97_NUM_THREADS = Ref{Int}(clamp(Sys.CPU_THREADS ÷ 2 + 1, 1, 8))

function ContinuousTimeSOFFC._madnlp_ls_options!(::Val{:ma97}, model)
    JuMP.set_attribute(model, "ma97_order", MadNLPHSL.METIS)  # ≈ mumps_pivot_order 7
    JuMP.set_attribute(model, "ma97_scaling", MadNLPHSL.MC64) # ≈ permuting_scaling 7 + scaling 77 MadNLPHSL.MC64
    JuMP.set_attribute(model, "ma97_u", 1e-2)                 # = mumps_pivtol
    JuMP.set_attribute(model, "ma97_umax", 1e-1)              # = mumps_pivtolmax
    JuMP.set_attribute(model, "ma97_num_threads", MA97_NUM_THREADS[])
    @info "ma97_num_threads = " * string(MA97_NUM_THREADS[])
end

end
