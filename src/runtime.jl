struct Ref{T}
    mlir_val::IR.Value
end

struct Tensor{S, T}
    mlir_val::IR.Value
end

Base.size(::Tensor{S}) where {S} = S
Base.length(::Tensor{S}) where {S} = prod(S)

function splat(x::T, size::NTuple{N, Int}) where {N, T}
    r = Reactant.Ops.constant(fill(x, size)).mlir_data
    Tensor{size, T}(r)
end

function Base.:+(a::Tensor{S,T}, b::Tensor{S,T}) where {S,T}
    op = if T <: AbstractFloat
        Dialects.arith.addf(a.mlir_val, b.mlir_val)
    else
        Dialects.arith.addi(a.mlir_val, b.mlir_val)
    end
    r = IR.result(op)

    Tensor{S,T}(r)
end

function Base.:*(a::Tensor{S,T}, b::Tensor{S,T}) where {S,T}
    op = if T <: AbstractFloat
        Dialects.arith.mulf(a.mlir_val, b.mlir_val)
    else
        Dialects.arith.muli(a.mlir_val, b.mlir_val)
    end
    r = IR.result(op)

    Tensor{S,T}(r)
end

struct Value{T} <: Number
    mlir_val::IR.Value
end

function Base.promote_rule(::Type{Value{A}}, ::Type{B}) where {A, B}
    T = Value{promote_type(A, B)}
    T
end

Base.convert(::Type{Value{Int64}}, v::Value{Int32}) =
    Value{Int64}(Dialects.arith.extsi(v.mlir_val; out=get_mlir_type(Int64)) |> IR.result)

Base.convert(::Type{Value{Float64}}, v::Value{Int64}) =
    Value{Float64}(Dialects.arith.sitofp(v.mlir_val; out=get_mlir_type(Float64)) |> IR.result)

Base.convert(::Type{Value{Float64}}, v::Value{Int32}) =
    Value{Float64}(Dialects.arith.sitofp(v.mlir_val; out=get_mlir_type(Float64)) |> IR.result)

function Base.convert(::Type{Value{A}}, v::B) where {A<:Union{AbstractFloat,Integer},B<:Union{AbstractFloat,Integer}}
    out = Value{A}(to_mlir_val(convert(A, v)))
    out
end

@noinline program_id(dim) =
    Value{Int32}(IR.result(Dialects.tt.get_program_id(; axis=Int32(dim-1))))

@noinline function Base.getindex(r::Ref{T}, I::Integer) where {T}
    ptr = IR.result(Dialects.tt.addptr(r.mlir_val, to_mlir_val(I); result=IR.type(r.mlir_val)))
    r = Dialects.tt.load(ptr; result= get_mlir_type(T))
    Value{T}(IR.result(r, 1))
end

@noinline Base.getindex(r::Ref{T}, ur::UnitRange) where {T} =
    getindex(r, StepRangeLen(first(ur), last(ur), 1, 1))
@noinline function Base.getindex(r::Ref{T}, rg::StepRangeLen) where {T}
    ttr = Dialects.tt.make_range(
        result=IR.TensorType(
            [rg.len],
            IR.Type(Int32),
        ),
        start=zero(Int32),
        end_=Int32(rg.len),
    ) |> IR.result

    step = to_mlir_val(rg.step |> Int32)
    step = Dialects.tt.splat(step; result=IR.TensorType([rg.len], IR.Type(Int32))) |> IR.result

    ttr = Dialects.arith.muli(ttr, step) |> IR.result
    ptr = IR.result(Dialects.tt.splat(r.mlir_val; result=IR.TensorType([rg.len], IR.type(r.mlir_val) ) ))
    ptr = IR.result(Dialects.tt.addptr(ptr, ttr; result=IR.type(ptr)))

    r = Dialects.tt.load(ptr; result=IR.TensorType([rg.len], get_mlir_type(T))) |> IR.result
    l = (rg.len,)

    Tensor{l, T}(r)
end

@noinline function Base.getindex(r::Ref{T}) where {T}
    return r[1]
end

@noinline function Base.getindex(r::Ref{T}, val::Value{I}) where {T, I <: Integer}
    offset = IR.result(Dialects.arith.subi(val.mlir_val, to_mlir_val(one(I))))
    ptr = IR.result(Dialects.tt.addptr(r.mlir_val, offset; result=IR.type(r.mlir_val)))
    r = Dialects.tt.load(ptr)
    Value{T}(IR.result(r, 1))
end

@noinline function Base.setindex!(r::Ref{T}, val::Value{T}) where {T}
    Dialects.tt.store(r.mlir_val, val.mlir_val)
    return val
end

@noinline function Base.setindex!(r::Ref{T}, val::Value{T}, I::Integer) where {T}
    ptr = IR.result(Dialects.tt.addptr(r.mlir_val, to_mlir_val(I - 1); result=IR.type(r.mlir_val)))
    Dialects.tt.store(ptr, val.mlir_val, )
    return val
end

@noinline Base.setindex!(r::Ref{T}, val::Tensor{S, T}, ur::UnitRange) where {S, T} =
    setindex!(r, val, StepRangeLen(first(ur), last(ur), step(ur), one(eltype(ur))))

@noinline function Base.setindex!(r::Ref{T}, val::Tensor{S, T}, rg::StepRangeLen) where {S, T}
    ttr = Dialects.tt.make_range(
        result=IR.TensorType(
            [rg.len],
            IR.Type(Int32),
        ),
        start=zero(Int32),
        end_=Int32(rg.len),
    )
    ptr = IR.result(Dialects.tt.splat(r.mlir_val; result=IR.TensorType([rg.len], IR.type(r.mlir_val) ) ))
    ptr = IR.result(Dialects.tt.addptr(ptr, IR.result(ttr); result=IR.type(ptr)))
    Dialects.tt.store(ptr, val.mlir_val)
    return val
end

@noinline function Base.:+(a::Value{T}, b::Value{T}) where {T <: Integer}
    return Value{T}(IR.result(Dialects.arith.addi(a.mlir_val, b.mlir_val), 1))
end

@noinline function Base.:+(a::Value{T}, b::Value{T}) where {T <: AbstractFloat}
    return Value{T}(IR.result(Dialects.arith.addf(a.mlir_val, b.mlir_val), 1))
end

@noinline function Base.:*(a::Value{T}, b::Value{T}) where {T <: Integer}
    return Value{T}(IR.result(Dialects.arith.muli(a.mlir_val, b.mlir_val), 1))
end

@noinline function Base.:(==)(a::Wafer.Value{T}, b::F) where {T <: AbstractFloat, F <: AbstractFloat}
    b = IR.result(Dialects.arith.constant(; value=convert(T, b)))
    comp = Dialects.arith.cmpf(a.mlir_val, b; predicate=0)
    return Value{Bool}(IR.result(comp))
end

convert_to_bool(b::Bool) = b
@noinline function convert_to_bool(v::Value{Bool})
    rand(Bool)::Bool
end

function (::Base.Colon)(a::Value{T}, b, c) where {T}
    r = Dialects.tt.make_range(
        result=IR.TensorType(
            [8],
            IR.Type(Int32),
        ),
        start=a,
        end_=to_mlir_val(b),
    )

    res = IR.result(r)
    RT = IR.type(res)
    s = size(RT)
    RT = IR.julia_type(RT)
    IR.Value{Tensor{s, RT}}(res)
end

# Base.abs(a::Value{F}) where {F <: AbstractFloat} = Value{F}(IR.result(Dialects.arith))

