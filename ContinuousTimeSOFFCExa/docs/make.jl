using Documenter
using ContinuousTimeSOFFCExa

DocMeta.setdocmeta!(ContinuousTimeSOFFCExa, :DocTestSetup,
    :(using ContinuousTimeSOFFCExa); recursive=true)

const REPO = "github.com/basberr/SOFFC.jl"
const DEPLOY = "deploy" in ARGS
const CI = get(ENV, "CI", "false") == "true"
# Source links need a commit. Local builds also work from a source archive.
const SOURCE_LINKS = CI || DEPLOY
const REMOTE_OPTIONS = SOURCE_LINKS ? (; repo=Documenter.Remotes.GitHub("basberr", "SOFFC.jl")) :
                                     (; remotes=nothing)

makedocs(;
    modules = [ContinuousTimeSOFFCExa],
    authors = "Bastien Berret",
    sitename = "ContinuousTimeSOFFCExa.jl",
    REMOTE_OPTIONS...,
    format = Documenter.HTML(;
        prettyurls = CI,
        canonical = "https://basberr.github.io/SOFFC.jl/ContinuousTimeSOFFCExa",
        edit_link = SOURCE_LINKS ? "main" : nothing,
        repolink = "https://$REPO",
        sidebar_sitename = false,
    ),
    pages = [
        "Home" => "index.md",
        "Problem setup" => "formulation.md",
        "Full KKT" => "backends.md",
        "Reduced KKT" => "reduced.md",
        "Results and restarts" => "guide.md",
        "State chance constraints" => "chance.md",
        "Using Exa with ContinuousTimeSOFFC" => "bridge.md",
        "API reference" => "api.md",
    ],
    checkdocs = :exports,
    warnonly = false,
)

DEPLOY && deploydocs(;
    repo = REPO,
    dirname = "ContinuousTimeSOFFCExa",
    devbranch = "main",
)
