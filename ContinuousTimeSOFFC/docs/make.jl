using Documenter
using ContinuousTimeSOFFC

makedocs(
    sitename  = "ContinuousTimeSOFFC.jl",
    authors   = "Bastien Berret",
    format    = Documenter.HTML(prettyurls = false, edit_link = nothing,
                                repolink = "https://github.com/basberr/SOFFC.jl"),
    modules   = [ContinuousTimeSOFFC],
    remotes   = nothing,
    pages     = [
        "Home"                     => "index.md",
        "Getting started"          => "getting_started.md",
        "Solutions and simulation" => "solutions.md",
        "Model and solver options" => "options.md",
        "API reference"            => "api.md",
    ],
    checkdocs = :exports,
)
