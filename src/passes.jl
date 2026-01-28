using Reactant.MLIR.IR

struct HoistIfOps <: IR.AbstractPass end

IR.opname(::HoistIfOps) = "tt.func"

const hoistable_ops = ("arith.addi", "scf.yield")

function hoist_if!(if_op)
    @assert IR.name(if_op) == "scf.if"
    IR.nregions(if_op) == 2 || return

    true_block = first(IR.region(if_op, 1))
    false_block = first(IR.region(if_op, 2))

    if IR.name(IR.first_op(true_block)) == "scf.yield"
        ops = collect(IR.OperationIterator(false_block))
        if all(op -> IR.name(op) ∈ hoistable_ops, ops)
            for op in ops
                if IR.name(op) != "scf.yield"
                    IR.move_before!(op, if_op)
                end
            end
            true_value = IR.operand(IR.first_op(true_block), 1)
            false_value = IR.operand(IR.first_op(false_block), 1)
            select = IR.with_block(IR.block(if_op)) do
                Dialects.arith.select(IR.operand(if_op, 1), false_value, true_value)
            end
            IR.move_before!(select, if_op)

            Reactant.MLIR.API.mlirValueReplaceAllUsesOfWith(
                IR.result(if_op, 1),
                IR.result(select, 1),
            )
        end
    end
end

function isvaluezeroi1(val)
    IR.is_op_res(val) || return false
    op = IR.op_owner(val)
    IR.name(op) == "arith.constant" || return false

    attr = IR.getattr(op, "value")
    IR.isinteger(attr) || return false

    return Int64(attr) == 0
end

function massage_while_cond!(while_op)
    #  %7 = arith.cmpi eq, %arg3, %c10_i64 : i64
    #  %8 = arith.addi %arg3, %c1_i64 : i64
    #  %9 = arith.select %7, %c0_i64, %8 : i64
    #  %10 = arith.cmpi eq, %7, %false : i1
    #  scf.condition(%10) %9, %6 : i64, f32

    # v7 = i == 10
    # v8 = i + 1
    # v9 = ifelse(v7, 0, v8)
    # v10 = !v7
    #
    # if v10 continue
    # end

    # v7 = i != 10

    @assert IR.nregions(while_op) == 2
    @assert IR.name(while_op) == "scf.while"

    before_block = first(IR.region(while_op, 1))
    ops = collect(IR.OperationIterator(before_block))

    cond_op = last(ops)
    @assert IR.name(cond_op) == "scf.condition"

    cond = IR.operand(cond_op, 1)
    IR.is_op_res(cond) || return

    cmpi = IR.op_owner(cond)
    IR.name(cmpi) == "arith.cmpi" || return

    pred = IR.getattr(cmpi, "predicate")
    (IR.isinteger(pred) && Int64(pred) == #=eq=#0) || return

    real_cond, false_val = IR.operand(cmpi, 1), IR.operand(cmpi, 2)
    IR.is_op_res(real_cond) && IR.is_op_res(false_val) || return
    IR.name(IR.op_owner(false_val)) == "arith.constant" || return
    isvaluezeroi1(false_val) || return
    IR.name(IR.op_owner(real_cond)) == "arith.cmpi" || return

    real_cond_op = IR.op_owner(real_cond)
    setattr!(real_cond_op, "predicate", IR.Attribute(1))

    IR.setoperand!(cond_op, 1, IR.result(real_cond_op))

    new_iv = IR.operand(cond_op, 2)
    if IR.name(IR.op_owner(new_iv)) == "arith.select"
        real_new_iv = IR.operand(IR.op_owner(new_iv), 2)
        IR.setoperand!(cond_op, 2, real_new_iv)
    end
end

function IR.pass_run(ctx::IR.Context, ::HoistIfOps, func_op::IR.Operation)
    ifs_to_hoist = IR.Operation[]
    whiles_to_massage = IR.Operation[]

    collect_ops(op) = begin
        IR.visit(collect_ops, op)
        if IR.name(op) == "scf.if"
            push!(ifs_to_hoist, op)
        elseif IR.name(op) == "scf.while"
            push!(whiles_to_massage, op)
        end
        return true
    end

    IR.visit(collect_ops, func_op)

    foreach(hoist_if!, ifs_to_hoist)
    foreach(massage_while_cond!, whiles_to_massage)

    return nothing
end

function run_wafer_passes!(mod)
    pass = HoistIfOps()
    opname = IR.opname(pass)
    pm = IR.PassManager()
    mlir_pass = IR.create_external_pass!(pm, pass, "hoist-if-ops", "hoist-if-ops",
                                         "a pass to hoist pure things out of ifs")

    if isempty(opname)
        IR.add_owned_pass!(pm, mlir_pass)
    else
        opm = IR.OpPassManager(pm, opname)
        IR.add_owned_pass!(opm, mlir_pass)
    end

    IR.run!(pm, mod)

    mod
end
