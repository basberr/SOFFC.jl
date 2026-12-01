module HSL_jllExt

import HSL_jll
import ContinuousTimeSOFFC

# HSL library for Ipopt: JuMPBackend(optim=:ipopt, linear_solver=:ma27|:ma57|:ma77|:ma86|:ma97).
# HSL_jll is always loaded (UnoSolver → Uno_jll → HSL_jll), usually as the registry's
# unlicensed stub: only a licensed build reports itself functional.
function ContinuousTimeSOFFC._ipopt_hsllib(::Nothing)
    ccall((:LIBHSL_isfunctional, HSL_jll.libhsl), Bool, ()) ||
        error("linear_solver = :maXX with Ipopt needs a licensed HSL_jll (the loaded one is " *
              "the registry's non-functional stub): `Pkg.develop(path=\"<path>/HSL_jll.jl\")`, " *
              "or use linear_solver = :mumps.")
    return HSL_jll.libhsl
end

end
