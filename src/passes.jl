using Reactant.MLIR.IR

struct HoistIfOps <: IR.AbstractPass end

IR.opname(::HoistIfOps) = "func.func"

function hoist_if_ops!(if_op::IR.Operation)
end

function IR.pass_run(ctx::IR.Context, ::HoistIfOps, func_op::IR.Operation)
    return nothing
end

function run_if_hoisting!(mod)
    pass = HoistIfOps()
    opname = IR.opname(pass)
    pm = IR.PassManager()
    mlir_pass = IR.create_external_pass!(pm, pass, "hoist-if-ops", "hoist-if-ops", "", opname)

    if isempty(opname)
        IR.add_owned_pass!(pm, mlir_pass)
    else
        opm = IR.OpPassManager(pm, opname)
        IR.add_owned_pass!(opm, mlir_pass)
    end

    IR.run!(pm, mod)
end
