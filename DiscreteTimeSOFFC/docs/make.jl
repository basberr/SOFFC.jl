using Documenter
using DiscreteTimeSOFFC

makedocs(
    sitename  = "DiscreteTimeSOFFC.jl",
    authors   = "Bastien Berret",
    format    = Documenter.HTML(prettyurls = false),
    modules   = [DiscreteTimeSOFFC],
    remotes   = nothing,
    pages     = [
        "Home"            => "index.md",
        "Getting started" => "getting_started.md",
        "API reference"   => "api.md",
    ],
    checkdocs = :exports,
)
