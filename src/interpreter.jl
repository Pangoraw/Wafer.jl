"""
Custom Interpreter for Wafer.

It controls how the Julia compiler will process the IR. 
"""
module Interpreter

import Core.Compiler as CC
import ..Wafer

hasgenerator(mi) = Base.hasgenerator(mi)

function get_staged(mi, world)
    CC.get_staged(mi, world)
end

function new_ssa_id(id, new_stmts)
    offset = something(findfirst(>=(id), new_stmts), length(new_stmts) + 1) - 1
    new_id = id + offset
    return new_id
end

function renumber(stmt, new_stmts, num_new_slots)
    if stmt isa Core.Argument
        return Core.Argument(stmt.n + num_new_slots)
    end
    if stmt isa Core.SlotNumber
        return Core.SlotNumber(stmt.id + num_new_slots)
    end
    if stmt isa Core.ReturnNode
        return Core.ReturnNode(renumber(stmt.val, new_stmts, num_new_slots))
    end
    if stmt isa Core.SSAValue
        new_id = new_ssa_id(stmt.id, new_stmts)
        @assert new_id > 0
        return Core.SSAValue(new_id)
    end
    if stmt isa Core.GotoIfNot
        new_dest = new_ssa_id(stmt.dest, new_stmts)
        return Core.GotoIfNot(stmt.cond, new_dest)
    end
    if stmt isa Core.GotoNode
        new_dest = new_ssa_id(stmt.label, new_stmts)
        return Core.GotoNode(new_dest)
    end
    if stmt isa Expr
        return Expr(stmt.head, map(arg -> renumber(arg, new_stmts, num_new_slots),
                                                   stmt.args)...)
    end
    return stmt
end

function convert_gotoifnot!(ci; add_first_slot=false)
    if add_first_slot
        ci.nargs += 1
        pushfirst!(ci.slotnames, Symbol("#self#2"))
        pushfirst!(ci.slotflags, ci.slotflags[1])
        isnothing(ci.slottypes) || pushfirst!(ci.slottypes, G)
        num_new_slots = 1
    else
        num_new_slots = 0
    end

    new_stmts = Int[]
    for (i, ex) in enumerate(ci.code)
        ex isa Core.GotoIfNot || continue
        push!(new_stmts, i)
    end

    # codelocs = @ccall jl_uncompress_codelocs(ci.debuginfo.codelocs::Any, length(ci.code)::Csize_t)::Any

    for (i, pc) in enumerate(new_stmts)
        offset = i - 1
        pc = pc + offset
        br = ci.code[pc]
        cond = br.cond
        ci.code[pc] = Core.GotoIfNot(Core.SSAValue(pc), br.dest)
        insert!(ci.code, pc, Expr(:call, Wafer.convert_to_bool, cond))
        insert!(ci.ssaflags, pc, ci.ssaflags[pc])
        ci.ssavaluetypes isa Integer &&
           (ci.ssavaluetypes += 1)
    end

    # Make sure debuginfo is not invalid
    # ci.debuginfo = Core.DebugInfo(ci.debuginfo.def, ci.debuginfo.linetable, Core.svec(), "")

    for (i, stmt) in enumerate(ci.code)
        ci.code[i] = renumber(stmt, new_stmts, num_new_slots)
    end

    return ci
end

# function lowered_code_generator(world::UInt, G, _, FT, argtypes)
#     F = FT.instance
#     mi = get_method_instance(F, argtypes; world)
#     ci = Core.Compiler.retrieve_code_info(mi, world)
#     isnothing(ci) && error("cannot retrieve code for $F")
# 
#     return convert_gotoifnot!(ci)
# end

# @eval function retrieve_ir(FT, argtypes...)
#     $(Expr(:meta, :generated, lowered_code_generator))
#     $(Expr(:meta, :generated_only))
# end

# Create the Wafer method table
@Base.Experimental.MethodTable WaferMethodTable

# Create cached method table type based on version compatibility
const WaferMethodTableView = CC.CachedMethodTable{CC.OverlayMethodTable}

function get_method_table_view(world::UInt)
    CC.CachedMethodTable(CC.OverlayMethodTable(world, WaferMethodTable))
end

"""
Custom interpreter that supports overlay method tables for Wafer compilation.
This is necessary because NativeInterpreter has a fixed method_table type parameter.
"""
struct WaferInterpreter <: CC.AbstractInterpreter
    world::UInt
    method_table::WaferMethodTableView
    inf_cache::Vector{CC.InferenceResult}
    inf_params::CC.InferenceParams
    opt_params::CC.OptimizationParams
end

function WaferInterpreter(world::UInt=Base.get_world_counter();
                          always_inline::Bool=true)
    method_table = get_method_table_view(world)
    inf_cache = Vector{CC.InferenceResult}()
    inf_params = CC.InferenceParams()
    opt_params = if always_inline
        CC.OptimizationParams(; inline_cost_threshold=typemax(Int))
    else
        CC.OptimizationParams(; inline_cost_threshold=0)
    end
    return WaferInterpreter(world, method_table, inf_cache, inf_params, opt_params)
end

# Required AbstractInterpreter interface methods
CC.InferenceParams(interp::WaferInterpreter) = interp.inf_params
CC.OptimizationParams(interp::WaferInterpreter) = interp.opt_params
CC.get_inference_cache(interp::WaferInterpreter) = interp.inf_cache

# World age
@static if isdefined(CC, :get_inference_world)
    CC.get_inference_world(interp::WaferInterpreter) = interp.world
else
    CC.get_world_counter(interp::WaferInterpreter) = interp.world
end

# Method table - this enables the overlays
CC.method_table(interp::WaferInterpreter) = interp.method_table

# Locking - not needed for non-cached compilation
CC.lock_mi_inference(::WaferInterpreter, ::CC.MethodInstance) = nothing
CC.unlock_mi_inference(::WaferInterpreter, ::CC.MethodInstance) = nothing

# Cache owner - use a unique identifier to cache inference results separately
CC.cache_owner(::WaferInterpreter) =  nothing #:Wafer

# Optimization flags
CC.may_optimize(::WaferInterpreter) = true
CC.may_compress(::WaferInterpreter) = true
CC.may_discard_trees(::WaferInterpreter) = true

# Disable semi-concrete interpretation (broken with overlays per JuliaLang/julia#47349)
function CC.concrete_eval_eligible(interp::WaferInterpreter,
    @nospecialize(f), result::CC.MethodCallResult, arginfo::CC.ArgInfo, sv::CC.InferenceState)
    ret = @invoke CC.concrete_eval_eligible(interp::CC.AbstractInterpreter,
        f::Any, result::CC.MethodCallResult, arginfo::CC.ArgInfo, sv::CC.InferenceState)
    if ret === :semi_concrete_eval
        return :none
    end
    return ret
end

function CC.OptimizationState(mi::CC.MethodInstance, interp::WaferInterpreter)
    world = CC.get_inference_world(interp)
    src = CC.retrieve_code_info(mi, world)
    isnothing(src) && return nothing

    convert_gotoifnot!(src)

    return CC.OptimizationState(mi, src, interp)
end

function CC.InferenceState(result::CC.InferenceResult, cache_mode::UInt8, interp::WaferInterpreter)
    # prepare an InferenceState object for inferring lambda
    world = CC.get_inference_world(interp)
    mi = result.linfo
    src = CC.retrieve_code_info(mi, world)
    src === nothing && return nothing

    convert_gotoifnot!(src)

    CC.maybe_validate_code(mi, src, "lowered")
    return CC.InferenceState(result, src, cache_mode, interp)
end

"""
    get_method_instance(f, argtypes; world=Base.get_world_counter()) -> CC.MethodInstance

Get the MethodInstance for a function call.
"""
function get_method_instance(@nospecialize(f), @nospecialize(argtypes); world::UInt = Base.get_world_counter())
    tt = Base.signature_type(f, argtypes)
    match = Base._which(tt; world)
    return CC.specialize_method(match)
end

function get_lowered_codeinfo(@nospecialize(f), @nospecialize(argtypes); world::UInt = Base.get_world_counter())
    mi = get_method_instance(f, argtypes; world)
    ci = Core.Compiler.retrieve_code_info(mi, world)
    return convert_gotoifnot!(ci)
end

"""
    get_ircode(f, argtypes; world=Base.get_world_counter(), always_inline=true) -> (IRCode, return_type)

Get the optimized IRCode for a function with the given argument types.
Uses Wafer's method overlay table to redirect Base operations to cuTile intrinsics.
If always_inline=true (default), forces all functions to be inlined.
"""
function get_ircode(@nospecialize(f), @nospecialize(argtypes);
                    world::UInt = Base.get_world_counter(),
                    always_inline::Bool = true)
    interp = WaferInterpreter(world; always_inline)
    mi = get_method_instance(f, argtypes; world)
    result = CC.typeinf_ircode(interp, mi, nothing)

    if result === nothing
        error("Type inference failed for $f with argument types $argtypes")
    end

    ir, rettype = result
    return ir, rettype
end

end # module Interpreter