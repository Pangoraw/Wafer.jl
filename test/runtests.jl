using Wafer, Reactant, Test

function copy_kernel!(out_ref, x_ref)
    pid = Wafer.program_id(1) * Int32(8)
    offsets = pid .+ (1:1:8)

    x = x_ref[offsets]
    out_ref[offsets] = x

    return
end

function copy_kernel(x)
    out = similar(x)
    Wafer.wafer_call(copy_kernel!, out, x; grid=(1, 1, 1), cluster=(1, 1, 1))
    out
end

@testset "copy kernel" begin
    r = Reactant.to_rarray(randn(8))

    display(@code_hlo copy_kernel(r))
end