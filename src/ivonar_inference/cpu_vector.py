from __future__ import annotations

import llvmlite.binding as llvm_binding
import numba
from llvmlite import ir
from numba import types
from numba.core import cgutils
from numba.core.extending import intrinsic

PLANE = 32
GROUP = 128

_I8 = ir.IntType(8)
_I16 = ir.IntType(16)
_I32 = ir.IntType(32)
_F32 = ir.FloatType()
_V32I8 = ir.VectorType(_I8, 32)
_V16I16 = ir.VectorType(_I16, 16)
_V32I16 = ir.VectorType(_I16, 32)
_V8I32 = ir.VectorType(_I32, 8)
_V8F32 = ir.VectorType(_F32, 8)


def _host_has_avx2() -> bool:
    if numba.config.CPU_NAME not in (None, "", "host") or numba.config.CPU_FEATURES:
        return False
    try:
        features = llvm_binding.get_host_cpu_features()
    except RuntimeError:
        return False
    return bool(features.get("avx2", False))


HAS_AVX2 = _host_has_avx2()


def _declare(module: ir.Module, name: str, result: ir.Type, arguments: list[ir.Type]) -> ir.Function:
    existing = module.globals.get(name)
    if existing is not None:
        return existing
    return ir.Function(module, ir.FunctionType(result, arguments), name=name)


def _load_vector(builder: ir.IRBuilder, pointer: ir.Value, vector: ir.VectorType) -> ir.Value:
    return builder.load(builder.bitcast(pointer, vector.as_pointer()), align=1, typ=vector)


def _shuffle(builder: ir.IRBuilder, vector: ir.Value, indices: range | list[int]) -> ir.Value:
    mask = ir.Constant(ir.VectorType(_I32, len(indices)), [int(index) for index in indices])
    return builder.shuffle_vector(vector, ir.Constant(vector.type, None), mask)


def _codes(builder: ir.IRBuilder, packed: ir.Value, plane: int) -> ir.Value:
    shifted = packed if plane == 0 else builder.lshr(packed, ir.Constant(_V32I8, [2 * plane] * PLANE))
    return builder.and_(shifted, ir.Constant(_V32I8, [3] * PLANE))


def _group_sums_avx2(builder: ir.IRBuilder, packed: ir.Value, activations: list[ir.Value]) -> ir.Value:
    maddubs = _declare(builder.module, "llvm.x86.avx2.pmadd.ub.sw", _V16I16, [_V32I8, _V32I8])
    maddwd = _declare(builder.module, "llvm.x86.avx2.pmadd.wd", _V8I32, [_V16I16, _V16I16])
    total = None
    for plane in range(4):
        pairs = builder.call(maddubs, [_codes(builder, packed, plane), activations[plane]])
        total = pairs if total is None else builder.add(total, pairs)
    return builder.call(maddwd, [total, ir.Constant(_V16I16, [1] * 16)])


def _pair_sums(builder: ir.IRBuilder, vector: ir.Value) -> ir.Value:
    width = vector.type.count
    return builder.add(_shuffle(builder, vector, range(0, width, 2)), _shuffle(builder, vector, range(1, width, 2)))


def _group_sums_portable(builder: ir.IRBuilder, packed: ir.Value, activations: list[ir.Value]) -> ir.Value:
    total = None
    for plane in range(4):
        codes = builder.zext(_codes(builder, packed, plane), _V32I16)
        pairs = _pair_sums(builder, builder.mul(codes, builder.sext(activations[plane], _V32I16)))
        total = pairs if total is None else builder.add(total, pairs)
    return _pair_sums(builder, builder.sext(total, ir.VectorType(_I32, 16)))


def _row_dot_codegen(avx2: bool):
    group_sums = _group_sums_avx2 if avx2 else _group_sums_portable

    def codegen(context, builder, signature, args):
        planes_type, _, q_type, gsum_type, scales_type = signature.args
        planes_value, row, q_value, gsum_value, scales_value = args
        planes = context.make_array(planes_type)(context, builder, planes_value)
        scales = context.make_array(scales_type)(context, builder, scales_value)
        q = context.make_array(q_type)(context, builder, q_value)
        gsum = context.make_array(gsum_type)(context, builder, gsum_value)
        intp = context.get_value_type(types.intp)
        row = context.cast(builder, row, signature.args[1], types.intp)
        zero = ir.Constant(intp, 0)
        planes_shape = cgutils.unpack_tuple(builder, planes.shape, 2)
        planes_strides = cgutils.unpack_tuple(builder, planes.strides, 2)
        scales_shape = cgutils.unpack_tuple(builder, scales.shape, 2)
        scales_strides = cgutils.unpack_tuple(builder, scales.strides, 2)
        row_bytes = cgutils.get_item_pointer2(
            context, builder, planes.data, planes_shape, planes_strides, planes_type.layout, [row, zero]
        )
        row_scales = cgutils.get_item_pointer2(
            context, builder, scales.data, scales_shape, scales_strides, scales_type.layout, [row, zero]
        )
        groups = scales_shape[1]
        accumulator = cgutils.alloca_once_value(builder, ir.Constant(_V8F32, [0.0] * 8))
        lane_zero = ir.Constant(_V8I32, None)
        with cgutils.for_range(builder, groups, intp=intp) as loop:
            group = loop.index
            packed = _load_vector(builder, builder.gep(row_bytes, [builder.mul(group, ir.Constant(intp, PLANE))]), _V32I8)
            base = builder.mul(group, ir.Constant(intp, GROUP))
            activations = [
                _load_vector(builder, builder.gep(q.data, [builder.add(base, ir.Constant(intp, PLANE * plane))]), _V32I8)
                for plane in range(4)
            ]
            sums = group_sums(builder, packed, activations)
            offset = builder.load(builder.gep(gsum.data, [group]))
            sums = builder.sub(sums, builder.insert_element(lane_zero, offset, ir.Constant(_I32, 0)))
            scale = builder.load(builder.gep(row_scales, [group]))
            splat = builder.insert_element(ir.Constant(_V8F32, None), scale, ir.Constant(_I32, 0))
            splat = _shuffle(builder, splat, [0] * 8)
            scaled = builder.fmul(builder.sitofp(sums, _V8F32), splat, flags=("contract",))
            builder.store(builder.fadd(builder.load(accumulator), scaled, flags=("contract",)), accumulator)
        total = builder.load(accumulator)
        lanes = [builder.extract_element(total, ir.Constant(_I32, lane)) for lane in range(8)]
        while len(lanes) > 1:
            lanes = [builder.fadd(lanes[index], lanes[index + 1]) for index in range(0, len(lanes), 2)]
        return lanes[0]

    return codegen


def _type_row_dot(planes, row, q, gsum, scales, avx2: bool):
    valid = (
        isinstance(planes, types.Array) and planes.dtype == types.uint8 and planes.ndim == 2 and planes.layout == "C"
        and isinstance(scales, types.Array) and scales.dtype == types.float32 and scales.ndim == 2
        and scales.layout == "C"
        and isinstance(q, types.Array) and q.dtype == types.int8 and q.ndim == 1 and q.layout == "C"
        and isinstance(gsum, types.Array) and gsum.dtype == types.int32 and gsum.ndim == 1 and gsum.layout == "C"
        and isinstance(row, types.Integer)
    )
    if not valid:
        return None
    return types.float32(planes, row, q, gsum, scales), _row_dot_codegen(avx2)


@intrinsic
def row_dot_avx2(typingctx, planes, row, q, gsum, scales):
    return _type_row_dot(planes, row, q, gsum, scales, avx2=True)


@intrinsic
def row_dot_portable(typingctx, planes, row, q, gsum, scales):
    return _type_row_dot(planes, row, q, gsum, scales, avx2=False)


def _row_dot_pair_codegen(avx2: bool):
    group_sums = _group_sums_avx2 if avx2 else _group_sums_portable

    def codegen(context, builder, signature, args):
        planes_type, _, q_type, gsum_type, _, _, scales_type = signature.args
        planes_value, row, first_q, first_gsum, second_q, second_gsum, scales_value = args
        planes = context.make_array(planes_type)(context, builder, planes_value)
        scales = context.make_array(scales_type)(context, builder, scales_value)
        rows = [
            (context.make_array(q_type)(context, builder, q_value), context.make_array(gsum_type)(context, builder, gsum_value))
            for q_value, gsum_value in ((first_q, first_gsum), (second_q, second_gsum))
        ]
        intp = context.get_value_type(types.intp)
        row = context.cast(builder, row, signature.args[1], types.intp)
        zero = ir.Constant(intp, 0)
        planes_shape = cgutils.unpack_tuple(builder, planes.shape, 2)
        planes_strides = cgutils.unpack_tuple(builder, planes.strides, 2)
        scales_shape = cgutils.unpack_tuple(builder, scales.shape, 2)
        scales_strides = cgutils.unpack_tuple(builder, scales.strides, 2)
        row_bytes = cgutils.get_item_pointer2(
            context, builder, planes.data, planes_shape, planes_strides, planes_type.layout, [row, zero]
        )
        row_scales = cgutils.get_item_pointer2(
            context, builder, scales.data, scales_shape, scales_strides, scales_type.layout, [row, zero]
        )
        groups = scales_shape[1]
        accumulators = [cgutils.alloca_once_value(builder, ir.Constant(_V8F32, [0.0] * 8)) for _ in rows]
        lane_zero = ir.Constant(_V8I32, None)
        with cgutils.for_range(builder, groups, intp=intp) as loop:
            group = loop.index
            packed = _load_vector(builder, builder.gep(row_bytes, [builder.mul(group, ir.Constant(intp, PLANE))]), _V32I8)
            base = builder.mul(group, ir.Constant(intp, GROUP))
            scale = builder.load(builder.gep(row_scales, [group]))
            for (q, gsum), accumulator in zip(rows, accumulators):
                activations = [
                    _load_vector(builder, builder.gep(q.data, [builder.add(base, ir.Constant(intp, PLANE * plane))]), _V32I8)
                    for plane in range(4)
                ]
                sums = group_sums(builder, packed, activations)
                offset = builder.load(builder.gep(gsum.data, [group]))
                sums = builder.sub(sums, builder.insert_element(lane_zero, offset, ir.Constant(_I32, 0)))
                splat = builder.insert_element(ir.Constant(_V8F32, None), scale, ir.Constant(_I32, 0))
                splat = _shuffle(builder, splat, [0] * 8)
                scaled = builder.fmul(builder.sitofp(sums, _V8F32), splat, flags=("contract",))
                builder.store(builder.fadd(builder.load(accumulator), scaled, flags=("contract",)), accumulator)
        results = []
        for accumulator in accumulators:
            total = builder.load(accumulator)
            lanes = [builder.extract_element(total, ir.Constant(_I32, lane)) for lane in range(8)]
            while len(lanes) > 1:
                lanes = [builder.fadd(lanes[index], lanes[index + 1]) for index in range(0, len(lanes), 2)]
            results.append(lanes[0])
        return context.make_tuple(builder, signature.return_type, results)

    return codegen


def _type_row_dot_pair(planes, row, first_q, first_gsum, second_q, second_gsum, scales, avx2: bool):
    if _type_row_dot(planes, row, first_q, first_gsum, scales, avx2) is None:
        return None
    if first_q != second_q or first_gsum != second_gsum:
        return None
    signature = types.UniTuple(types.float32, 2)(planes, row, first_q, first_gsum, second_q, second_gsum, scales)
    return signature, _row_dot_pair_codegen(avx2)


@intrinsic
def row_dot_pair_avx2(typingctx, planes, row, first_q, first_gsum, second_q, second_gsum, scales):
    return _type_row_dot_pair(planes, row, first_q, first_gsum, second_q, second_gsum, scales, avx2=True)


@intrinsic
def row_dot_pair_portable(typingctx, planes, row, first_q, first_gsum, second_q, second_gsum, scales):
    return _type_row_dot_pair(planes, row, first_q, first_gsum, second_q, second_gsum, scales, avx2=False)


row_dot = row_dot_avx2 if HAS_AVX2 else row_dot_portable
row_dot_pair = row_dot_pair_avx2 if HAS_AVX2 else row_dot_pair_portable


@intrinsic
def prefetch_rows(typingctx, planes, first, last):
    if not (isinstance(planes, types.Array) and planes.dtype == types.uint8 and planes.ndim == 2 and planes.layout == "C"):
        return None
    if not (isinstance(first, types.Integer) and isinstance(last, types.Integer)):
        return None

    def codegen(context, builder, signature, args):
        planes_type = signature.args[0]
        planes_value, first_value, last_value = args
        intp = context.get_value_type(types.intp)
        array = context.make_array(planes_type)(context, builder, planes_value)
        width = cgutils.unpack_tuple(builder, array.shape, 2)[1]
        start = builder.mul(context.cast(builder, first_value, signature.args[1], types.intp), width)
        stop = builder.mul(context.cast(builder, last_value, signature.args[2], types.intp), width)
        lines = builder.udiv(builder.add(builder.sub(stop, start), ir.Constant(intp, 63)), ir.Constant(intp, 64))
        prefetch = _declare(builder.module, "llvm.prefetch.p0", ir.VoidType(), [ir.PointerType(_I8), _I32, _I32, _I32])
        base = builder.bitcast(array.data, ir.PointerType(_I8))
        with cgutils.for_range(builder, lines, intp=intp) as loop:
            offset = builder.add(start, builder.mul(loop.index, ir.Constant(intp, 64)))
            address = builder.gep(base, [offset])
            builder.call(prefetch, [address, ir.Constant(_I32, 0), ir.Constant(_I32, 3), ir.Constant(_I32, 1)])
        return context.get_dummy_value()

    return types.none(planes, first, last), codegen
