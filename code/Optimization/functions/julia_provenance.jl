# Prints, as one JSON object, the Julia version, the environments on the load
# path with the SHA256 of their manifests, and the versions of the packages the
# backends load, as resolved in this environment (JULIA_PROJECT and the stacked
# default environment). Called by workflow_common.runtime_metadata.
# Run: julia --startup-file=no code/Optimization/functions/julia_provenance.jl

using SHA

# Distributions and StableRNGs are loaded by the backends. StatsFuns and
# SpecialFunctions carry the t-distribution tails of the AP statistic.
const PACKAGES = ["Distributions", "StatsFuns", "SpecialFunctions", "StableRNGs"]

_json(x::AbstractString) = "\"" * replace(x, "\\" => "\\\\", "\"" => "\\\"") * "\""
_json(x::Nothing) = "null"
_json(d::AbstractDict) = "{" * join([_json(string(k)) * ":" * _json(v) for (k, v) in sort(collect(d); by = first)], ",") * "}"

# Load the direct backend dependencies, then read every package (also the
# transitive ones such as StatsFuns) from the modules that are actually loaded.
for name in ("Distributions", "StableRNGs")
    id = Base.identify_package(name)
    id === nothing || Base.require(id)
end
loaded = Dict(id.name => m for (id, m) in Base.loaded_modules)
packages = Dict{String, Any}(name => haskey(loaded, name) ? string(pkgversion(loaded[name])) : nothing
                             for name in PACKAGES)

manifests = Dict{String, Any}()
for env in Base.load_path()
    project = Base.env_project_file(env)
    project isa String || continue
    manifest = Base.project_file_manifest_path(project)
    manifests[project] = manifest === nothing || !isfile(manifest) ? nothing : bytes2hex(open(sha256, manifest))
end

println(_json(Dict("julia_version" => string(VERSION), "packages" => packages, "manifests" => manifests)))
