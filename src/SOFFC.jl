"""
    SOFFC

Stochastic Optimal Feedforward-Feedback Control: one install for the whole toolbox.

    using SOFFC.ContinuousTime       # = ContinuousTimeSOFFC (JuMP route, user API)
    using SOFFC.DiscreteTime         # = DiscreteTimeSOFFC

Loading `SOFFC` also loads `ContinuousTimeSOFFCExa`, so `ExaBackend` (the structured
solver route of `ContinuousTimeSOFFC`) is available.  Each package can also be installed
on its own, from its subfolder of this repository.
"""
module SOFFC

import ContinuousTimeSOFFC, DiscreteTimeSOFFC, ContinuousTimeSOFFCExa

const ContinuousTime = ContinuousTimeSOFFC
const DiscreteTime = DiscreteTimeSOFFC

end
