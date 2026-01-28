module Wafer

using Reactant
using Reactant.MLIR
using Reactant.MLIR.Dialects
using Reactant.MLIR.IR

include("./ControlFlow.jl")

include("./interpreter.jl")
include("./passes.jl")
include("./runtime.jl")
include("./compiler.jl")

# Reactant integration

reactant_to_ref(::Reactant.TracedRArray{T}) where {T} = Wafer.Ref{T}
reactant_to_ref(::Reactant.TracedRNumber{N}) where {N} = Wafer.Value{N}

"""
    wafer_call(f::Function, args...)

Calls a Wafer kernel and embeds its IR within a larger Reactant program.
"""
@noinline function wafer_call(f, args...; grid, cluster)
    T = map(reactant_to_ref, args)

    fn = Reactant.call_with_native(Wafer.compile_in_reactant, f, T)

    result_types = MLIR.IR.Type[]
    output_operand_aliases = MLIR.IR.Attribute[]
    output_to_arg = Int[]
    for (i, arg) in enumerate(args)
        if arg isa Reactant.TracedRArray
            push!(result_types, Reactant.Ops.mlir_type(typeof(arg), size(arg)))
            push!(
                output_operand_aliases,
                IR.Attribute(
                    Reactant.MLIR.API.stablehloOutputOperandAliasGet(
                        IR.current_context(), 1, Int64[i - 1], Int64(i - 1), 0, C_NULL
                    ),
                ),
            )
            push!(output_to_arg, i)
        end
    end

    function to_tensor(x)
        if x isa Reactant.TracedRNumber
            x.mlir_data
        else
            Reactant.Ops.constant(x).mlir_data
        end
    end

    gridx, gridy, gridz = grid
    clusterx, clustery, clusterz = cluster

    results = Dialects.enzymexla_tt_ext.call(
        to_tensor(gridx),
        to_tensor(gridy),
        to_tensor(gridz),
        to_tensor(clusterx),
        to_tensor(clustery),
        to_tensor(clusterz),
        [Reactant.TracedUtils.get_mlir_data(a) for a in args],
        result_0=result_types,
        fn=fn,
    )

    array_results = ()
    for i in 1:IR.nresults(results)
        arg = args[output_to_arg[i]]
        res = Reactant.TracedRArray{Reactant.unwrapped_eltype(arg),IR.ndims(arg)}(
            (), IR.result(results, i), size(arg)
        )
        copyto!(arg, res)
        array_results = (array_results..., res)
    end

    return array_results
end

export wafer_call, Ref

end # module Wafer
