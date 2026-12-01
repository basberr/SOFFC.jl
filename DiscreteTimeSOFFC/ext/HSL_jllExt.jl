module HSL_jllExt 

import HSL_jll 
import DiscreteTimeSOFFC 

# HSL library for Ipopt: JuMPBackend(optim=:ipopt, linear_solver=:ma27|:ma57|:ma77|:ma86|:ma97)
DiscreteTimeSOFFC._ipopt_hsllib(::Nothing) = HSL_jll.libhsl

end
