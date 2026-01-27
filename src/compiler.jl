struct Undefined end
const undef = Undefined()

struct InterpState
    argvals::Vector{Any}
    ssavals::Vector{Any}
    blocks::Vector{IR.Block}
end
InterpState(nargs, nssa) =
    InterpState(
       fill!(Vector{Any}(Base.undef, nargs), undef),
       fill!(Vector{Any}(Base.undef, nssa), undef),
       IR.Block[])

resolve_value(::InterpState, g::GlobalRef) = getproperty(g.mod, g.name)
resolve_value(state::InterpState, val::Core.SSAValue) = state.ssavals[val.id]
resolve_value(state::InterpState, slot::Core.SlotNumber) = state.slotvals[slot.id]
resolve_value(state::InterpState, arg::Core.Argument) = state.argvals[arg.n - 1]
resolve_value(::InterpState, qn::QuoteNode) = qn.value
resolve_value(::InterpState, any) = any

to_mlir_val(t::Tensor) = t.mlir_val
to_mlir_val(r::Value) = r.mlir_val
to_mlir_val(r::Ref) = r.mlir_val
to_mlir_val(r::Union{AbstractFloat,Integer,Bool}) =
    Dialects.arith.constant(;value=r) |> IR.result

function get_mlir_type(::Type{Ref{T}}) where {T}
    str = sprint(show, get_mlir_type(T))[9 : end - 4]
    str = "!tt.ptr<$str>"
    parse(IR.Type, str)
end
function get_mlir_type(::UnionAll)
    # str = sprint(show, get_mlir_type(T))[9 : end - 4]
    str = "tensor<?xf32>"
    parse(IR.Type, str)
end
get_mlir_type(::Type{T}) where {T} = IR.Type(T)
get_mlir_type(::Type{Value{T}}) where {T} = get_mlir_type(T)

function interp_stmt(state, ir, ssa, ex)
    if Meta.isexpr(ex, :call)
        local f, args... = resolve_value.((state,), ex.args)
        result = if f isa Core.IntrinsicFunction
            handle_intrinsic(state, f, args)
        elseif f isa Core.Builtin
            handle_builtin(state, f, args)
        else
            @debug "call" f args
            f(args...)
        end
        state.ssavals[ssa] = result
    elseif Meta.isexpr(ex, :invoke)
        local ci, args... = resolve_value.((state,), ex.args)
        m = ci.def.def

        if m.name === :convert_to_bool && m.module === Wafer
            state.ssavals[ssa] = last(args)
            return false
        end

        f = getproperty(m.module, m.name)
        popfirst!(args)
        @debug "invoke" f args
        state.ssavals[ssa] = f(args...)
    elseif Meta.isexpr(ex, :(=))
        local dst, val = ex.args[1], interp_stmt(state, ir, ssa, ex.args[2])
        @assert dst isa Core.SlotNumber
        state.slotvals[dst.id] = val
    elseif ex isa GlobalRef || ex isa Core.SlotNumber
        state.ssavals[ssa] = resolve_value(state, ex)
    elseif ex isa Core.ReturnNode
        Dialects.tt.return_(IR.Value[])
        return true
    elseif ex isa Core.PhiNode
        # noop
    elseif ex isa Core.GotoNode
        cur_block = Core.Compiler.block_for_inst(ir, ssa)
        if length(ir.cfg.blocks[cur_block].succs) > 1
            return false
        end
        vals = phivalues(state, ir, cur_block, ex.label)
        vals = to_mlir_val.(vals)
        cf.br(vals; dest = state.blocks[ex.label])
        return true
    elseif ex isa Core.GotoIfNot
        cur_block = Core.Compiler.block_for_inst(ir, ssa)
        bb = ir.cfg.blocks[cur_block]

        false_args = to_mlir_val.(phivalues(state, ir, cur_block, ex.dest))
        cond = to_mlir_val(resolve_value(state, ex.cond))
        @assert length(bb.succs) == 2 # NOTE: We assume that length(bb.succs) == 2, this might be wrong
        other_dest = only(setdiff(bb.succs, ex.dest))
        true_args = to_mlir_val.(phivalues(state, ir, cur_block, other_dest))

        cf.cond_br(
            cond, true_args, false_args;
            trueDest=state.blocks[other_dest],
            falseDest=state.blocks[ex.dest],
        )
        return true
    elseif ex isa Core.NewvarNode
        # pass
    elseif Meta.isexpr(ex, :boundscheck)
        state.ssavals[ssa] = false
    elseif isnothing(ex)
        state.ssavals[ssa] = nothing
    else
        @warn "unsupported ex" ex
    end

    return false
end

function phivalues(state, ir, from, to)
    to = ir.cfg.blocks[to]
    values = []
    for s in to.stmts
        stmt = ir.stmts[s]
        inst = stmt[:inst]
        inst isa Core.PhiNode || break

        edge = findfirst(==(from), inst.edges)
        value = if isnothing(edge)
            resolve_value(state, zero(stmt[:type]))
            # error("invalid edge (poison)")
        else
            inst.values[edge]
        end
        push!(values, resolve_value(state, value))
    end
    return values
end

function phitypes(ir, b)
    types = []
    for s in b.stmts
        stmt = ir.stmts[s]
        inst = stmt[:inst]

        if !isa(inst, Core.PhiNode)
            break
        end

        T = stmt[:type]
        push!(types, T)
    end
    types
end

wrapped_type(::Value{T}) where {T} = T

function handle_builtin(state, builtin, args)
    if builtin === Base.:(===)
        return if !all(arg -> isa(arg, Integer), args)
            a, b = promote(args...)
            Value{wrapped_type(a)}(
                IR.result(Dialects.arith.cmpi(to_mlir_val(a), to_mlir_val(b); predicate=0))
            )
        else
            a === b
        end
    end


    builtin(args...)
    # error("did not handle builtin $builtin")
end

function handle_intrinsic(state, intrinsic, args)
    @assert intrinsic isa Core.IntrinsicFunction intrinsic

    if intrinsic === Base.add_int
        return if !all(arg -> isa(arg, Integer), args)
            a, b = promote(args...)
            Value{wrapped_type(a)}(
                IR.result(Dialects.arith.addi(to_mlir_val(a), to_mlir_val(b)))
            )
        else
            Base.add_int(args...)
        end
    end

    if intrinsic === Base.not_int
        a = only(args)
        return if !isa(a, Integer)
            T = wrapped_type(a)
            Value{T}(
                IR.result(Dialects.arith.cmpi(to_mlir_val(a), to_mlir_val(zero(T));
                                              predicate=0))
            )
        else
            Base.not_int(args...)
        end
    end

    error("unhandled intrinsic $intrinsic")
end

function compile(f, T; func_name=nothing, always_inline=false)
    ir, RT = Interpreter.get_ircode(f, T; always_inline)

    # if RT !== Nothing
    #     display(ir)
    #     error("kernel $f does not return nothing ($RT)")
    # end

    # todo: support closures
    nargs = length(T)
    state = InterpState(nargs, length(ir.stmts))

    IR.with_context(; allow_use_existing=true) do ctx
        types = get_mlir_type.(T) |> collect

        reg = Region()
        for _ in ir.cfg.blocks
            bl = Block()
            push!(state.blocks, bl)
            push!(reg, bl)
        end

        fnbody = first(state.blocks)

        args = []
        for (i, TT) in enumerate(T)
            arg = IR.push_argument!(fnbody, get_mlir_type(TT))
            arg = state.argvals[i] = TT(arg)
            push!(args, arg)
        end

        for (i, b) in enumerate(ir.cfg.blocks)
            mlir_block = if i != 1
                bl = state.blocks[i]

                ϕtypes = phitypes(ir, b)

                for (i, T) in enumerate(ϕtypes)
                    IR.push_argument!(bl, get_mlir_type(T))

                    s = b.stmts[i]

                    # HACK
                    if T isa UnionAll
                        T = Tensor{(8,), Float32}
                    end

                    if T <: Integer
                        T = Value{T}
                    end

                    state.ssavals[s] = T(IR.argument(bl, i))
                end

                bl
            else
                fnbody
            end
            IR.with_block(mlir_block) do
                terminated = false
                for ssa in b.stmts
                    terminated |= interp_stmt(state, ir, ssa, ir.stmts[ssa][:inst])
                end

                if !terminated
                    dest = only(b.succs)
                    vals = to_mlir_val.(phivalues(state, ir, i, dest))
                    cf.br(vals; dest=state.blocks[dest])
                end
            end
        end

        name = something(func_name, f isa Function ? string(nameof(f)) : string(f))

        modreg = Region()
        modbody = Block()
        push!(modreg, modbody)

        in_compile = !isnothing(IR.current_module(; throw_error=false))
        mod = if in_compile
            ext_modreg = Region()
            ext_modbody = Block()
            push!(ext_modreg, ext_modbody)

            current_top_level_mod = IR.Operation(IR.current_module())
            IR.with_block(IR.first_block(IR.region(current_top_level_mod, 1))) do
                Dialects.enzymexla_tt_ext.module_(; sym_name=name, bodyRegion=ext_modreg)
            end

            mod = IR.with_block(ext_modbody) do
                Dialects.builtin.module_(; sym_name=name, bodyRegion=modreg)
            end
        else
            Dialects.builtin.module_(; sym_name=name, bodyRegion=modreg)
        end

        fn = IR.with_block(modbody) do
            fn = Dialects.tt.func(; sym_name=name, function_type=IR.FunctionType(types, IR.Type[]), body=reg)
            IR.verify(fn)
            fn
        end

        pm = IR.PassManager()
        parse(IR.OpPassManager(pm), "builtin.module(enzyme-lift-cf-to-scf,canonicalize,func.func(canonicalize-loops),affine-cfg,canonicalize,canonicalize-scf-for,func.func(canonicalize-loops))")
        IR.run!(pm, mod)

        run_wafer_passes!(mod)

        IR.run!(pm, mod)

        return in_compile ? MLIR.IR.SymbolRefAttribute(
            name,
            MLIR.IR.Attribute[
                MLIR.IR.FlatSymbolRefAttribute(name),
                MLIR.IR.FlatSymbolRefAttribute(name),
            ],
        ) : mod
    end
end
