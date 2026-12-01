using Documenter
using ContinuousTimeSOFFC

makedocs(
    sitename  = "ContinuousTimeSOFFC.jl",
    authors   = "Bastien Berret",
    format    = Documenter.HTML(prettyurls = false),
    modules   = [ContinuousTimeSOFFC],
    remotes   = nothing,    # no GitHub remote — local build only
    pages     = [
        "Home"            => "index.md",
        "Getting started" => "getting_started.md",
        "API reference"   => "api.md",
    ],
    checkdocs = :exports,
)
