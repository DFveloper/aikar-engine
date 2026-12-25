#include "common.h"

kernel void kernel_argmax_f32(
        constant ggml_metal_kargs_argmax & args,
        device   const char * src0,
        device         char * dst,
        threadgroup    char * shmem [[threadgroup(0)]],
        uint  tgpig[[threadgroup_position_in_grid]],
        uint  tpitg[[thread_position_in_threadgroup]],
        uint  sgitg[[simdgroup_index_in_threadgroup]],
        uint  tiisg[[thread_index_in_simdgroup]],
        uint    ntg[[threads_per_threadgroup]]) {
    device const float * x_row = (device const float *) ((device const char *) src0 + tgpig * args.nb01);

    float   lmax = -INFINITY;
    int32_t larg = -1;

    for (int i00 = tpitg; i00 < args.ne00; i00 += ntg) {
        if (x_row[i00] > lmax || (larg < 0 && x_row[i00] == lmax)) {
            lmax = x_row[i00];
            larg = i00;
        }
    }

    // find the argmax value in the block
    float max_val = simd_max(lmax);
    int32_t arg_val = simd_max(select(-1, larg, lmax == max_val));

    device int32_t * dst_i32 = (device int32_t *) dst;

    threadgroup   float * shared_maxval = (threadgroup   float *) shmem;
    threadgroup int32_t * shared_argmax = (threadgroup int32_t *) shmem + N_SIMDWIDTH;

    if (ntg > N_SIMDWIDTH) {
        if (sgitg == 0) {
            shared_maxval[tiisg] = -INFINITY;
            shared_argmax[tiisg] = -1;
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tiisg == 0) {
            shared_maxval[sgitg] = max_val;
            shared_argmax[sgitg] = arg_val;
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        max_val = shared_maxval[tiisg];
        arg_val = shared_argmax[tiisg];

        float max_val_reduced   = simd_max(max_val);
        int32_t arg_val_reduced = simd_max(select(-1, arg_val, max_val == max_val_reduced));

        dst_i32[tgpig] = arg_val_reduced;

        return;
    }

    dst_i32[tgpig] = arg_val;
}

kernel void kernel_argmax_part_f32(
        constant ggml_metal_kargs_argmax & args,
        device   const char * src0,
        device         char * tmp,
        threadgroup    char * shmem [[threadgroup(0)]],
        uint3 tgpig[[threadgroup_position_in_grid]],
        uint3 tpitg[[thread_position_in_threadgroup]],
        uint  sgitg[[simdgroup_index_in_threadgroup]],
        uint  tiisg[[thread_index_in_simdgroup]],
        uint3  ntg[[threads_per_threadgroup]]) {
    const int row  = tgpig.y;
    const int part = tgpig.x;
    const int ne00 = (int) args.ne00;
    const int npart = (int) args.npart;
    const int chunk = (ne00 + npart - 1) / npart;
    const int start = part * chunk;
    const int end   = min(start + chunk, ne00);

    device const float * x_row = (device const float *) ((device const char *) src0 + row * args.nb01);

    float   lmax = -INFINITY;
    int32_t larg = -1;

    for (int i00 = start + tpitg.x; i00 < end; i00 += ntg.x) {
        if (x_row[i00] > lmax || (larg < 0 && x_row[i00] == lmax)) {
            lmax = x_row[i00];
            larg = i00;
        }
    }

    // find the argmax value in the block
    float max_val = simd_max(lmax);
    int32_t arg_val = simd_max(select(-1, larg, lmax == max_val));

    threadgroup   float * shared_maxval = (threadgroup   float *) shmem;
    threadgroup int32_t * shared_argmax = (threadgroup int32_t *) shmem + N_SIMDWIDTH;

    if (ntg.x > N_SIMDWIDTH) {
        if (sgitg == 0) {
            shared_maxval[tiisg] = -INFINITY;
            shared_argmax[tiisg] = -1;
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tiisg == 0) {
            shared_maxval[sgitg] = max_val;
            shared_argmax[sgitg] = arg_val;
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        max_val = shared_maxval[tiisg];
        arg_val = shared_argmax[tiisg];

        float max_val_reduced   = simd_max(max_val);
        int32_t arg_val_reduced = simd_max(select(-1, arg_val, max_val == max_val_reduced));

        max_val = max_val_reduced;
        arg_val = arg_val_reduced;
    }

    if (tpitg.x == 0) {
        device float * tmp_max = (device float *) tmp;
        device int32_t * tmp_arg = (device int32_t *) tmp + npart * (int) args.ne01;

        tmp_max[row*npart + part] = max_val;
        tmp_arg[row*npart + part] = arg_val;
    }
}

kernel void kernel_argmax_final_f32(
        constant ggml_metal_kargs_argmax & args,
        device   const char * tmp,
        device         char * dst,
        threadgroup    char * shmem [[threadgroup(0)]],
        uint3 tgpig[[threadgroup_position_in_grid]],
        uint3 tpitg[[thread_position_in_threadgroup]],
        uint  sgitg[[simdgroup_index_in_threadgroup]],
        uint  tiisg[[thread_index_in_simdgroup]],
        uint3  ntg[[threads_per_threadgroup]]) {
    const int row = tgpig.x;
    const int npart = (int) args.npart;

    device const float * tmp_max = (device const float *) tmp;
    device const int32_t * tmp_arg = (device const int32_t *) tmp + npart * (int) args.ne01;

    float   lmax = -INFINITY;
    int32_t larg = -1;

    for (int i = tpitg.x; i < npart; i += ntg.x) {
        if (tmp_arg[row*npart + i] >= 0 && (tmp_max[row*npart + i] > lmax || (larg < 0 && tmp_max[row*npart + i] == lmax))) {
            lmax = tmp_max[row*npart + i];
            larg = tmp_arg[row*npart + i];
        }
    }

    // find the argmax value in the block
    float max_val = simd_max(lmax);
    int32_t arg_val = simd_max(select(-1, larg, lmax == max_val));

    threadgroup   float * shared_maxval = (threadgroup   float *) shmem;
    threadgroup int32_t * shared_argmax = (threadgroup int32_t *) shmem + N_SIMDWIDTH;

    if (ntg.x > N_SIMDWIDTH) {
        if (sgitg == 0) {
            shared_maxval[tiisg] = -INFINITY;
            shared_argmax[tiisg] = -1;
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tiisg == 0) {
            shared_maxval[sgitg] = max_val;
            shared_argmax[sgitg] = arg_val;
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        max_val = shared_maxval[tiisg];
        arg_val = shared_argmax[tiisg];

        float max_val_reduced   = simd_max(max_val);
        int32_t arg_val_reduced = simd_max(select(-1, arg_val, max_val == max_val_reduced));

        max_val = max_val_reduced;
        arg_val = arg_val_reduced;
    }

    if (tpitg.x == 0) {
        ((device int32_t *) dst)[row] = arg_val;
    }
}

kernel void kernel_diag_f32(
        constant ggml_metal_kargs_diag & args,
        device   const char * src0,
        device         char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiitg[[thread_index_in_threadgroup]]) {
    constexpr short NW = N_SIMDWIDTH;

    const int32_t i3 = tgpig.z;
    const int32_t i2 = tgpig.y;
    const int32_t i1 = tgpig.x;

    device const float * src0_ptr = (device const float *)(src0 +                i2*args.nb02 + i3*args.nb03);
    device       float * dst_ptr  = (device       float *)(dst  + i1*args.nb01 + i2*args.nb2  + i3*args.nb3);

    for (int i0 = tiitg; i0 < args.ne0; i0 += NW) {
        dst_ptr[i0] = i0 == i1 ? src0_ptr[i0] : 0.0f;
    }
}

kernel void kernel_roll_f32(
    constant ggml_metal_kargs_roll & args,
    device  const char * src0,
    device        char * dst,
    uint3 tgpig[[threadgroup_position_in_grid]],
    uint3 tpitg[[thread_position_in_threadgroup]],
    uint3   ntg[[threads_per_threadgroup]]) {

    const int64_t i3 = tgpig.z;
    const int64_t i2 = tgpig.y;
    const int64_t i1 = tgpig.x;

    device const float * src0_ptr = (device const float *) src0;
    device       float * dst_ptr  = (device       float *) dst;

    for (int i0 = tpitg.x; i0 < args.ne0; i0 += ntg.x) {
        // apply shifts and wrap around
        int64_t i00 = i0 - args.s0;
        int64_t i01 = i1 - args.s1;
        int64_t i02 = i2 - args.s2;
        int64_t i03 = i3 - args.s3;

        if (i00 < 0) { i00 += args.ne00; } else if (i00 >= args.ne00) { i00 -= args.ne00; }
        if (i01 < 0) { i01 += args.ne01; } else if (i01 >= args.ne01) { i01 -= args.ne01; }
        if (i02 < 0) { i02 += args.ne02; } else if (i02 >= args.ne02) { i02 -= args.ne02; }
        if (i03 < 0) { i03 += args.ne03; } else if (i03 >= args.ne03) { i03 -= args.ne03; }

        int64_t src_idx = i03*args.ne02*args.ne01*args.ne00 + i02*args.ne01*args.ne00 + i01*args.ne00 + i00;
        int64_t dst_idx = i3 *args.ne2 *args.ne1 *args.ne0  + i2 *args.ne1 *args.ne0  + i1 *args.ne0  + i0;

        dst_ptr[dst_idx] = src0_ptr[src_idx];
    }
}

constant bool FC_pad_circular [[function_constant(FC_PAD + 0)]];

// circular means on a torus, so the coordinates wrap around
static inline int32_t wrap_around(int32_t coord, int32_t size) {
    return ((coord % size) + size) % size;
}

kernel void kernel_pad_f32(
    constant ggml_metal_kargs_pad & args,
    device  const char * src0,
    device        char * dst,
    uint3 tgpig[[threadgroup_position_in_grid]],
    uint3 tpitg[[thread_position_in_threadgroup]],
    uint3   ntg[[threads_per_threadgroup]]) {
    const int32_t i3 = tgpig.z;
    const int32_t i2 = tgpig.y;
    const int32_t k0 = tgpig.x/args.ne1;
    const int32_t i1 = tgpig.x - k0*args.ne1;

    const int32_t ne00 = args.ne00;
    const int32_t ne01 = args.ne01;
    const int32_t ne02 = args.ne02;
    const int32_t ne03 = args.ne03;

    int32_t i01 = i1 - args.lp1;
    int32_t i02 = i2 - args.lp2;
    int32_t i03 = i3 - args.lp3;

    if (FC_pad_circular) {
        i01 = wrap_around(i01, ne01);
        i02 = wrap_around(i02, ne02);
        i03 = wrap_around(i03, ne03);
    }

    device float * dst_ptr = (device float *) (dst + i3*args.nb3 + i2*args.nb2 + i1*args.nb1);

    // the row lies in the padded region, so no source row backs it
    if (i01 < 0 || i01 >= ne01 ||
        i02 < 0 || i02 >= ne02 ||
        i03 < 0 || i03 >= ne03) {
        for (int32_t l0 = 0; l0 < 1024; l0 += ntg.x) {
            const int32_t i0 = k0*1024 + tpitg.x + l0;
            if (i0 >= args.ne0) {
                break;
            }

            dst_ptr[i0] = 0.0f;
        }

        return;
    }

    device const char * src0_row = src0 + i03*args.nb03 + i02*args.nb02 + i01*args.nb01;

    for (int32_t l0 = 0; l0 < 1024; l0 += ntg.x) {
        const int32_t i0 = k0*1024 + tpitg.x + l0;
        if (i0 >= args.ne0) {
            break;
        }

        int32_t i00 = i0 - args.lp0;

        if (FC_pad_circular) {
            i00 = wrap_around(i00, ne00);
        }

        dst_ptr[i0] = i00 >= 0 && i00 < ne00 ? *((device const float *) (src0_row + i00*args.nb00)) : 0.0f;
    }
}

// TODO: this is slow - optimize
kernel void kernel_pad_reflect_1d_f32(
    constant   ggml_metal_kargs_pad_reflect_1d & args,
    device  const char * src0,
    device        char * dst,
    uint3 tgpig[[threadgroup_position_in_grid]],
    uint3  tgpg[[threadgroups_per_grid]],
    uint3 tpitg[[thread_position_in_threadgroup]],
    uint3   ntg[[threads_per_threadgroup]]) {

    const int64_t i3 = tgpig.z;
    const int64_t i2 = tgpig.y;
    const int64_t i1 = tgpig.x;

    const int64_t i03 = i3;
    const int64_t i02 = i2;
    const int64_t i01 = i1;

    device const float * src0_ptr = (device const float *) (src0 + i03*args.nb03 + i02*args.nb02 + i01*args.nb01);
    device       float * dst_ptr  = (device       float *) (dst  +  i3*args.nb3  +  i2*args.nb2  +  i1*args.nb1);

    if (i1 < args.ne01 && i2 < args.ne02 && i3 < args.ne03) {
        for (int i0 = tpitg.x; i0 < args.ne0; i0 += ntg.x) {
            if (i0 < args.p0) {
                dst_ptr[i0] = src0_ptr[args.p0 - i0];
            } else if (i0 < args.ne0 - args.p1) {
                dst_ptr[i0] = src0_ptr[i0 - args.p0];
            } else {
                dst_ptr[i0] = src0_ptr[(args.ne0 - args.p1 - args.p0) - (args.p1 + 1 - (args.ne0 - i0)) - 1];
            }
        }
    }
}

kernel void kernel_arange_f32(
    constant   ggml_metal_kargs_arange & args,
    device        char * dst,
    uint3 tgpig[[threadgroup_position_in_grid]],
    uint3 tpitg[[thread_position_in_threadgroup]],
    uint3   ntg[[threads_per_threadgroup]]) {

    device float * dst_ptr = (device float *) dst;

    for (int i0 = tpitg.x; i0 < args.ne0; i0 += ntg.x) {
        dst_ptr[i0] = args.start + args.step * i0;
    }
}

kernel void kernel_timestep_embedding_f32(
    constant  ggml_metal_kargs_timestep_embedding & args,
    device  const char * src0,
    device        char * dst,
    uint3 tgpig[[threadgroup_position_in_grid]],
    uint3 tpitg[[thread_position_in_threadgroup]],
    uint3   ntg[[threads_per_threadgroup]]) {

    int i = tgpig.x;
    device float * embed_data = (device float *)(dst + i*args.nb1);

    int half_ = args.dim / 2;
    for (int j = tpitg.x; j < half_; j += ntg.x) {
        float timestep = ((device float *)src0)[i];
        float freq = (float)exp(-log((float)args.max_period) * j / half_);
        float arg = timestep * freq;
        embed_data[j        ] = cos(arg);
        embed_data[j + half_] = sin(arg);
    }

    if (args.dim % 2 != 0 && tpitg.x == 0) {
        embed_data[2 * half_] = 0.f;
    }
}

kernel void kernel_opt_step_adamw_f32(
        constant    ggml_metal_kargs_opt_step_adamw & args,
        device       float * x,
        device const float * g,
        device       float * g_m,
        device       float * g_v,
        device const float * pars,
        uint        gid[[thread_position_in_grid]]) {

    if (gid >= args.np) {
        return;
    }

    const float alpha  = pars[0];
    const float beta1  = pars[1];
    const float beta2  = pars[2];
    const float eps    = pars[3];
    const float wd     = pars[4];
    const float beta1h = pars[5];
    const float beta2h = pars[6];
    const float gclip  = pars[7];

    const float gi = (gclip > 0.0f) ? clamp(g[gid], -gclip, gclip) : g[gid];
    const float gmi = g_m[gid] * beta1 +      gi * (1.0f - beta1);
    const float gvi = g_v[gid] * beta2 + gi * gi * (1.0f - beta2);

    g_m[gid] = gmi;
    g_v[gid] = gvi;

    const float mh =      gmi * beta1h;
    const float vh = sqrt(gvi * beta2h) + eps;

    x[gid] = x[gid] * (1.0f - alpha * wd) - alpha * mh / vh;
}

kernel void kernel_opt_step_sgd_f32(
        constant    ggml_metal_kargs_opt_step_sgd & args,
        device       float * x,
        device const float * g,
        device const float * pars,
        uint        gid[[thread_position_in_grid]]) {

    if (gid >= args.np) {
        return;
    }

    x[gid] = x[gid] * (1.0f - pars[0] * pars[1]) - pars[0] * g[gid];
}

kernel void kernel_out_prod_f32(
        constant ggml_metal_kargs_training & args [[buffer(0)]],
        device const float * src0 [[buffer(1)]],
        device const float * src1 [[buffer(2)]],
        device float * dst [[buffer(3)]],
        uint gid [[thread_position_in_grid]]) {
    if (gid >= args.ne) {
        return;
    }

    uint index = gid;
    const uint i0 = index % args.ne0; index /= args.ne0;
    const uint i1 = index % args.ne1; index /= args.ne1;
    const uint i2 = index % args.ne2; index /= args.ne2;
    const uint i3 = index;

    const uint a0 = i0 % args.ne00;
    const uint a2 = i2/(args.ne2/args.ne02);
    const uint a3 = i3/(args.ne3/args.ne03);
    const uint b0 = i1 % args.ne10;

    float sum = 0.0f;
    for (uint k = 0; k < args.ne01; ++k) {
        const uint ai = ((a3*args.ne02 + a2)*args.ne01 + k)*args.ne00 + a0;
        const uint bi = ((i3*args.ne12 + i2)*args.ne11 + k)*args.ne10 + b0;
        sum += src0[ai]*src1[bi];
    }
    dst[gid] = sum;
}

kernel void kernel_out_prod_id_f32(
        constant ggml_metal_kargs_training & args [[buffer(0)]],
        device const float * src0 [[buffer(1)]],
        device const float * src1 [[buffer(2)]],
        device const int32_t * ids [[buffer(3)]],
        device float * dst [[buffer(4)]],
        uint gid [[thread_position_in_grid]]) {
    if (gid >= args.ne) {
        return;
    }

    uint index = gid;
    const uint col = index % args.ne0; index /= args.ne0;
    const uint row = index % args.ne1; index /= args.ne1;
    const uint expert = index;

    float sum = 0.0f;
    for (uint token = 0; token < args.ne02; ++token) {
        for (uint slot = 0; slot < args.ne01; ++slot) {
            if (ids[token*args.ne01 + slot] == int(expert)) {
                sum += src0[(token*args.ne01 + slot)*args.ne00 + col] *
                       src1[(token*args.ne11 + slot)*args.ne10 + row];
            }
        }
    }
    dst[gid] = sum;
}

kernel void kernel_get_rows_back_f32(
        constant ggml_metal_kargs_training & args [[buffer(0)]],
        device const float * src0 [[buffer(1)]],
        device const int32_t * ids [[buffer(2)]],
        device float * dst [[buffer(3)]],
        uint gid [[thread_position_in_grid]]) {
    if (gid >= args.ne) {
        return;
    }

    uint index = gid;
    const uint col = index % args.ne0; index /= args.ne0;
    const uint row = index % args.ne1; index /= args.ne1;
    const uint batch = index;
    float sum = 0.0f;
    for (uint i = 0; i < args.ne10; ++i) {
        if (ids[batch*args.ne10 + i] == int(row)) {
            sum += src0[(batch*args.ne01 + i)*args.ne00 + col];
        }
    }
    dst[gid] = sum;
}

kernel void kernel_repeat_back_f32(
        constant ggml_metal_kargs_training & args [[buffer(0)]],
        device const float * src0 [[buffer(1)]],
        device float * dst [[buffer(2)]],
        uint gid [[thread_position_in_grid]]) {
    if (gid >= args.ne) {
        return;
    }

    uint index = gid;
    const uint i0 = index % args.ne0; index /= args.ne0;
    const uint i1 = index % args.ne1; index /= args.ne1;
    const uint i2 = index % args.ne2; index /= args.ne2;
    const uint i3 = index;

    float sum = 0.0f;
    for (uint s3 = i3; s3 < args.ne03; s3 += args.ne3) {
        for (uint s2 = i2; s2 < args.ne02; s2 += args.ne2) {
            for (uint s1 = i1; s1 < args.ne01; s1 += args.ne1) {
                for (uint s0 = i0; s0 < args.ne00; s0 += args.ne0) {
                    sum += src0[((s3*args.ne02 + s2)*args.ne01 + s1)*args.ne00 + s0];
                }
            }
        }
    }
    dst[gid] = sum;
}

kernel void kernel_rms_norm_back_f32(
        constant ggml_metal_kargs_training & args [[buffer(0)]],
        device const float * grad [[buffer(1)]],
        device const float * x [[buffer(2)]],
        device float * dst [[buffer(3)]],
        uint gid [[thread_position_in_grid]]) {
    if (gid >= args.ne) {
        return;
    }

    const uint ncols = args.ne00;
    const uint row = gid/ncols;
    const uint base = row*ncols;
    float sum_xx = 0.0f;
    float sum_xg = 0.0f;
    for (uint col = 0; col < ncols; ++col) {
        sum_xx += x[base + col]*x[base + col];
        sum_xg += x[base + col]*grad[base + col];
    }
    const float scale_g = rsqrt(sum_xx/float(ncols) + args.param);
    const float scale_x = -scale_g*sum_xg/(sum_xx + float(ncols)*args.param);
    dst[gid] = scale_g*grad[gid] + scale_x*x[gid];
}

kernel void kernel_soft_max_back_f32(
        constant ggml_metal_kargs_training & args [[buffer(0)]],
        device const float * grad [[buffer(1)]],
        device const float * y [[buffer(2)]],
        device float * dst [[buffer(3)]],
        uint gid [[thread_position_in_grid]]) {
    if (gid >= args.ne) {
        return;
    }

    const uint ncols = args.ne00;
    const uint base = (gid/ncols)*ncols;
    float dot = 0.0f;
    for (uint col = 0; col < ncols; ++col) {
        dot += y[base + col]*grad[base + col];
    }
    dst[gid] = args.param*(grad[gid] - dot)*y[gid];
}

kernel void kernel_cross_entropy_loss_f32(
        constant ggml_metal_kargs_training & args [[buffer(0)]],
        device const float * logits [[buffer(1)]],
        device const float * labels [[buffer(2)]],
        device float * dst [[buffer(3)]],
        uint gid [[thread_position_in_grid]]) {
    if (gid != 0) {
        return;
    }

    const uint nclasses = args.ne00;
    const uint nrows = args.ne00 > 0 ? args.ne/args.ne00 : 0;
    float total = 0.0f;
    for (uint row = 0; row < nrows; ++row) {
        const uint base = row*nclasses;
        float labels_sum = 0.0f;
        float max_logit = -INFINITY;
        for (uint col = 0; col < nclasses; ++col) {
            labels_sum += labels[base + col];
            max_logit = max(max_logit, logits[base + col]);
        }
        if (labels_sum == 0.0f) {
            continue;
        }

        float sum_exp = 0.0f;
        for (uint col = 0; col < nclasses; ++col) {
            sum_exp += exp(logits[base + col] - max_logit);
        }
        const float log_sum = log(sum_exp);
        for (uint col = 0; col < nclasses; ++col) {
            if (labels[base + col] != 0.0f) {
                total -= (logits[base + col] - max_logit - log_sum)*labels[base + col];
            }
        }
    }
    dst[0] = total/float(nrows);
}

kernel void kernel_cross_entropy_loss_back_f32(
        constant ggml_metal_kargs_training & args [[buffer(0)]],
        device const float * grad [[buffer(1)]],
        device const float * logits [[buffer(2)]],
        device const float * labels [[buffer(3)]],
        device float * dst [[buffer(4)]],
        uint gid [[thread_position_in_grid]]) {
    if (gid >= args.ne) {
        return;
    }

    const uint nclasses = args.ne00;
    const uint nrows = args.ne/nclasses;
    const uint base = (gid/nclasses)*nclasses;
    float labels_sum = 0.0f;
    float max_logit = -INFINITY;
    for (uint col = 0; col < nclasses; ++col) {
        labels_sum += labels[base + col];
        max_logit = max(max_logit, logits[base + col]);
    }
    if (labels_sum == 0.0f) {
        dst[gid] = 0.0f;
        return;
    }

    float sum_exp = 0.0f;
    for (uint col = 0; col < nclasses; ++col) {
        sum_exp += exp(logits[base + col] - max_logit);
    }
    const float prob = exp(logits[gid] - max_logit)/sum_exp;
    dst[gid] = (prob*labels_sum - labels[gid])*grad[0]/float(nrows);
}

template<typename T>
kernel void kernel_memset(
        constant ggml_metal_kargs_memset & args,
        device T * dst,
        uint tpig[[thread_position_in_grid]]) {
    dst[tpig] = args.val;
}

typedef decltype(kernel_memset<int64_t>) kernel_memset_t;

template [[host_name("kernel_memset_i64")]] kernel kernel_memset_t kernel_memset<int64_t>;

constant short FC_count_equal_nsg [[function_constant(FC_COUNT_EQUAL + 0)]];

template<typename T>
kernel void kernel_count_equal(
        constant ggml_metal_kargs_count_equal & args,
        device   const char * src0,
        device   const char * src1,
        device   atomic_int * dst,
        threadgroup int32_t * shmem_i32 [[threadgroup(0)]],
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    using T4 = typename value_type_4<T>::type;

    const short NSG = FC_count_equal_nsg;

    const int i3 = tgpig.z;
    const int i2 = tgpig.y;
    const int i1 = tgpig.x;

    if (i3 >= args.ne03 || i2 >= args.ne02 || i1 >= args.ne01) {
        return;
    }

    int sum = 0;

    device const char * base0 = src0 + i1*args.nb01 + i2*args.nb02 + i3*args.nb03;
    device const char * base1 = src1 + i1*args.nb11 + i2*args.nb12 + i3*args.nb13;

    for (int64_t i0 = tpitg.x; i0 < args.ne00; i0 += ntg.x) {
        const T v0 = *(device const T *)(base0 + i0*args.nb00);
        const T v1 = *(device const T *)(base1 + i0*args.nb10);
        sum += (v0 == v1);
    }

    sum = simd_sum(sum);

    if (tiisg == 0) {
        shmem_i32[sgitg] = sum;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgitg == 0) {
        float v = 0.0f;
        if (tpitg.x < NSG) {
            v = shmem_i32[tpitg.x];
        }

        float total = simd_sum(v);
        if (tpitg.x == 0) {
            atomic_fetch_add_explicit(dst, (int32_t) total, memory_order_relaxed);
        }
    }
}

typedef decltype(kernel_count_equal<int32_t>) kernel_count_equal_t;

template [[host_name("kernel_count_equal_i32")]] kernel kernel_count_equal_t kernel_count_equal<int32_t>;

template <typename T>
kernel void kernel_snake(
        constant ggml_metal_kargs_snake & args,
        device const T     * x,
        device const float * a,
        device const float * inv_b,
        device       T     * dst,
        uint         tgpig [[threadgroup_position_in_grid]],
        uint         tpitg [[thread_position_in_threadgroup]],
        uint         ntg   [[threads_per_threadgroup]]) {

    const int idx = tgpig * ntg + tpitg;
    if (idx >= args.T * args.C) {
        return;
    }

    const int   c  = idx / args.T;  // x is [T, C], a / inv_b collapse to [1, C]
    const float xi = float(x[idx]);
    const float si = sin(a[c] * xi);
    dst[idx] = T(xi + si * si * inv_b[c]);
}

template [[host_name("kernel_snake_f32")]]  kernel void kernel_snake<float>(constant ggml_metal_kargs_snake &, device const float *, device const float *, device const float *, device float *, uint, uint, uint);
template [[host_name("kernel_snake_f16")]]  kernel void kernel_snake<half>(constant ggml_metal_kargs_snake &, device const half *, device const float *, device const float *, device half *, uint, uint, uint);
#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_snake_bf16")]] kernel void kernel_snake<bfloat>(constant ggml_metal_kargs_snake &, device const bfloat *, device const float *, device const float *, device bfloat *, uint, uint, uint);
#endif

template<int N, typename src_t>
kernel void kernel_fwht(
        constant ggml_metal_kargs_fwht & args,
        device const src_t * src,
        device float * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort sgitg[[simdgroup_index_in_threadgroup]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort3  ntg[[threads_per_threadgroup]]) {

    constexpr int NW = N_SIMDWIDTH;
    constexpr int NE = N / NW;

    const float scale = 1.0f / sqrt((float) N);

    const int sg_per_tg = ntg.x / NW;
    const int64_t r = tgpig.x * sg_per_tg + sgitg;
    if (r >= args.nrows) {
        return;
    }

    src += r * N;
    dst += r * N;

    const int lane = tiisg;

    float reg[NE];
    for (int i = 0; i < NE; i++) {
        reg[i] = float(src[i*NW + lane])*scale;
    }
    for (int i = 1; i < NW; i *= 2) {
        for (int j = 0; j < NE; j++) {
            const float val = reg[j];
            const float val2 = simd_shuffle_xor(val, i);
            reg[j] = val2 - val + 2*((lane & i) == 0)*val;
        }
    }

    for (int i = NW; i < N; i *= 2) {
        const int step = i / NW;
        for (int j = 0; j < NE; j += (2 * step)) {
            for (int k = 0; k < step; k++) {
                const float x = reg[j + k ];
                const float y = reg[j + k + step];
                reg[j + k]        = x + y;
                reg[j + k + step] = x - y;
            }
        }
    }

    for (int i = 0; i < NE; i++) {
        dst[i*NW + lane] = reg[i];
    }
}

// Wide blocks: one row per threadgroup instead of per simdgroup, so each thread keeps
// N/NT values rather than N/32. Butterflies below the simdgroup width still shuffle;
// those up to NT go through threadgroup memory; the rest stay in registers.
// TODO: try avoiding branch https://github.com/ggml-org/llama.cpp/pull/29094#discussion_r4049563223
// TODO: try to unroll loops
template<int N, int NT, typename src_t>
kernel void kernel_fwht_tg(
        constant ggml_metal_kargs_fwht & args,
        device const src_t * src,
        device float * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort sgitg[[simdgroup_index_in_threadgroup]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort3  ntg[[threads_per_threadgroup]]) {

    constexpr int NW = N_SIMDWIDTH;
    constexpr int NE = N / NT;

    threadgroup float shmem[N];

    const float scale = 1.0f / sqrt((float) N);

    const int64_t r = tgpig.x;
    if (r >= args.nrows) {
        return;
    }

    src += r * N;
    dst += r * N;

    const int tid = sgitg * NW + tiisg;

    float reg[NE];
    for (int i = 0; i < NE; i++) {
        reg[i] = float(src[i*NT + tid])*scale;
    }

    for (int i = 1; i < NW; i *= 2) {
        for (int j = 0; j < NE; j++) {
            const float val  = reg[j];
            const float val2 = simd_shuffle_xor(val, i);
            reg[j] = (tid & i) == 0 ? val2 + val : val2 - val;
        }
    }

    for (int i = NW; i < NT; i *= 2) {
        for (int j = 0; j < NE; j++) {
            shmem[j*NT + tid] = reg[j];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int j = 0; j < NE; j++) {
            const float val  = reg[j];
            const float val2 = shmem[j*NT + (tid ^ i)];
            reg[j] = (tid & i) == 0 ? val2 + val : val2 - val;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (int i = NT; i < N; i *= 2) {
        const int step = i / NT;
        for (int j = 0; j < NE; j += (2 * step)) {
            for (int k = 0; k < step; k++) {
                const float x = reg[j + k ];
                const float y = reg[j + k + step];
                reg[j + k]        = x + y;
                reg[j + k + step] = x - y;
            }
        }
    }

    for (int i = 0; i < NE; i++) {
        dst[i*NT + tid] = reg[i];
    }
}

typedef decltype(kernel_fwht<64, float>) kernel_fwht_f32_t;
typedef decltype(kernel_fwht<64, half>)  kernel_fwht_f16_t;

template [[host_name("kernel_fwht_f32_64")]]  kernel kernel_fwht_f32_t kernel_fwht<64,  float>;
template [[host_name("kernel_fwht_f32_128")]] kernel kernel_fwht_f32_t kernel_fwht<128, float>;
template [[host_name("kernel_fwht_f32_256")]] kernel kernel_fwht_f32_t kernel_fwht<256, float>;

template [[host_name("kernel_fwht_f16_64")]]  kernel kernel_fwht_f16_t kernel_fwht<64,  half>;
template [[host_name("kernel_fwht_f16_128")]] kernel kernel_fwht_f16_t kernel_fwht<128, half>;
template [[host_name("kernel_fwht_f16_256")]] kernel kernel_fwht_f16_t kernel_fwht<256, half>;

template [[host_name("kernel_fwht_f32_512")]]  kernel kernel_fwht_f32_t kernel_fwht_tg<512,  GGML_METAL_FWHT_TG_NT, float>;
template [[host_name("kernel_fwht_f32_1024")]] kernel kernel_fwht_f32_t kernel_fwht_tg<1024, GGML_METAL_FWHT_TG_NT, float>;
template [[host_name("kernel_fwht_f32_2048")]] kernel kernel_fwht_f32_t kernel_fwht_tg<2048, GGML_METAL_FWHT_TG_NT, float>;
template [[host_name("kernel_fwht_f32_4096")]] kernel kernel_fwht_f32_t kernel_fwht_tg<4096, GGML_METAL_FWHT_TG_NT, float>;
template [[host_name("kernel_fwht_f32_8192")]] kernel kernel_fwht_f32_t kernel_fwht_tg<8192, GGML_METAL_FWHT_TG_NT, float>;

template [[host_name("kernel_fwht_f16_512")]]  kernel kernel_fwht_f16_t kernel_fwht_tg<512,  GGML_METAL_FWHT_TG_NT, half>;
template [[host_name("kernel_fwht_f16_1024")]] kernel kernel_fwht_f16_t kernel_fwht_tg<1024, GGML_METAL_FWHT_TG_NT, half>;
template [[host_name("kernel_fwht_f16_2048")]] kernel kernel_fwht_f16_t kernel_fwht_tg<2048, GGML_METAL_FWHT_TG_NT, half>;
template [[host_name("kernel_fwht_f16_4096")]] kernel kernel_fwht_f16_t kernel_fwht_tg<4096, GGML_METAL_FWHT_TG_NT, half>;
template [[host_name("kernel_fwht_f16_8192")]] kernel kernel_fwht_f16_t kernel_fwht_tg<8192, GGML_METAL_FWHT_TG_NT, half>;

constant int FC_dsv4_hc_n_hc [[function_constant(FC_DSV4_HC + 0)]];

kernel void kernel_dsv4_hc_comb_f32(
        constant ggml_metal_kargs_dsv4_hc_comb & args,
        device const char * mixes,
        device const char * scale,
        device const char * base,
        device       char * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    constexpr ushort hc = 4;
    constexpr ushort comb_offset = 2*hc;

    const int it = tgpig.x*ntg.y + sgitg;
    if (it >= args.n_tokens) {
        return;
    }

    float scale_lane = 0.0f;
    if (tiisg == 0) {
        scale_lane = *(device const float *) (scale + 2*args.nb_s0);
    }
    const float scale_comb = simd_shuffle(scale_lane, 0);

    float v = 0.0f;
    if (tiisg < hc*hc) {
        v = *(device const float *) (mixes + (comb_offset + tiisg)*args.nb_m0 + it*args.nb_m1)*scale_comb
          + *(device const float *) (base   + (comb_offset + tiisg)*args.nb_b0);
    }

    // Softmax across destinations (the four contiguous lanes for each source).
    float vmax = max(v, simd_shuffle_xor(v, 1));
    vmax = max(vmax, simd_shuffle_xor(vmax, 2));
    v = exp(v - vmax);

    float sum = v + simd_shuffle_xor(v, 1);
    sum += simd_shuffle_xor(sum, 2);
    v = v/sum + args.eps;

    // Normalize columns: equal destination indices are four lanes apart.
    sum = v + simd_shuffle_xor(v, 4);
    sum += simd_shuffle_xor(sum, 8);
    v /= sum + args.eps;

    for (int i = 1; i < args.n_iter; ++i) {
        sum = v + simd_shuffle_xor(v, 1);
        sum += simd_shuffle_xor(sum, 2);
        v /= sum + args.eps;

        sum = v + simd_shuffle_xor(v, 4);
        sum += simd_shuffle_xor(sum, 8);
        v /= sum + args.eps;
    }

    if (tiisg < hc*hc) {
        const ushort idst = tiisg & 3;
        const ushort isrc = tiisg >> 2;
        *(device float *) (dst + idst*args.nb_d0 + isrc*args.nb_d1 + it*args.nb_d2) = v;
    }
}

kernel void kernel_dsv4_hc_pre_f32(
        constant ggml_metal_kargs_dsv4_hc_pre & args,
        device const char * x,
        device const char * weights,
        device       char * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    const int it = tgpig.y;
    const int i0 = ((int) tgpig.x*ntg.y + sgitg)*32 + tiisg;

    if (i0 >= args.n_embd) {
        return;
    }

    device const char * xb = x + i0*args.nb_x0 + it*args.nb_x2;
    float result = 0.0f;
    FOR_UNROLL (int ih = 0; ih < FC_dsv4_hc_n_hc; ++ih) {
        const float xv = *(device const float *) (xb + ih*args.nb_x1);
        const float wv = *(device const float *) (weights + ih*args.nb_w0 + it*args.nb_w1);
        result = fma(xv, wv, result);
    }

    *(device float *) (dst + i0*args.nb_d0 + it*args.nb_d1) = args.scale*result;
}

kernel void kernel_dsv4_hc_pre_gated_f32(
        constant ggml_metal_kargs_dsv4_hc_pre & args,
        device const char * x,
        device const char * gate,
        device       char * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    const int it = tgpig.y;
    const int i0 = ((int) tgpig.x*ntg.y + sgitg)*32 + tiisg;

    if (i0 >= args.n_embd) {
        return;
    }

    device const char * xb = x    + i0*args.nb_x0 + it*args.nb_x2;
    device const char * gb = gate + i0*args.nb_w0 + it*args.nb_w2;
    float result = 0.0f;
    FOR_UNROLL (int ih = 0; ih < FC_dsv4_hc_n_hc; ++ih) {
        const float g  = 1.0f/(1.0f + exp(-*(device const float *) (gb + ih*args.nb_w1)));
        const float xv = *(device const float *) (xb + ih*args.nb_x1);
        result = fma(xv, g, result);
    }

    *(device float *) (dst + i0*args.nb_d0 + it*args.nb_d1) = args.scale*result;
}

kernel void kernel_dsv4_hc_post_nocomb_f32(
        constant ggml_metal_kargs_dsv4_hc_post & args,
        device const char * x,
        device const char * residual,
        device const char * post,
        device       char * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    constexpr ushort hc = 4;

    const int it = tgpig.y;
    const int i0 = ((int) tgpig.x*ntg.y + sgitg)*32 + tiisg;

    float post_lane = 0.0f;
    if (tiisg < hc) {
        post_lane = *(device const float *) (post + tiisg*args.nb_p0 + it*args.nb_p1);
    }

    float post_reg[hc];
    FOR_UNROLL (ushort idst = 0; idst < hc; ++idst) {
        post_reg[idst] = simd_shuffle(post_lane, idst);
    }

    if (i0 >= args.n_embd) {
        return;
    }

    const float xv = *(device const float *) (x + i0*args.nb_x0 + it*args.nb_x1);
    device const char * rb = residual + i0*args.nb_r0 + it*args.nb_r2;
    FOR_UNROLL (ushort idst = 0; idst < hc; ++idst) {
        const float rv = *(device const float *) (rb + idst*args.nb_r1);
        *(device float *) (dst + i0*args.nb_d0 + idst*args.nb_d1 + it*args.nb_d2) = xv*post_reg[idst] + rv;
    }
}

kernel void kernel_dsv4_hc_post_f32(
        constant ggml_metal_kargs_dsv4_hc_post & args,
        device const char * x,
        device const char * residual,
        device const char * post,
        device const char * comb,
        device       char * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    constexpr ushort hc = 4;

    const int it = tgpig.y;
    const int i0 = ((int) tgpig.x*ntg.y + sgitg)*32 + tiisg;

    float coeff_lane = 0.0f;
    if (tiisg < hc) {
        coeff_lane = *(device const float *) (post + tiisg*args.nb_p0 + it*args.nb_p1);
    } else if (tiisg < hc + hc*hc) {
        const ushort idx  = tiisg - hc;
        const ushort idst = idx & 3;
        const ushort isrc = idx >> 2;
        coeff_lane = *(device const float *) (comb + idst*args.nb_c0 + isrc*args.nb_c1 + it*args.nb_c2);
    }

    float post_reg[hc];
    float comb_reg[hc][hc];
    FOR_UNROLL (ushort idst = 0; idst < hc; ++idst) {
        post_reg[idst] = simd_shuffle(coeff_lane, idst);
    }
    FOR_UNROLL (ushort isrc = 0; isrc < hc; ++isrc) {
        FOR_UNROLL (ushort idst = 0; idst < hc; ++idst) {
            comb_reg[isrc][idst] = simd_shuffle(coeff_lane, hc + idst + hc*isrc);
        }
    }

    if (i0 >= args.n_embd) {
        return;
    }

    const float xv = *(device const float *) (x + i0*args.nb_x0 + it*args.nb_x1);
    float result[hc];
    FOR_UNROLL (ushort idst = 0; idst < hc; ++idst) {
        result[idst] = xv*post_reg[idst];
    }

    device const char * rb = residual + i0*args.nb_r0 + it*args.nb_r2;
    FOR_UNROLL (ushort isrc = 0; isrc < hc; ++isrc) {
        const float rv = *(device const float *) (rb + isrc*args.nb_r1);
        FOR_UNROLL (ushort idst = 0; idst < hc; ++idst) {
            result[idst] = fma(rv, comb_reg[isrc][idst], result[idst]);
        }
    }

    FOR_UNROLL (ushort idst = 0; idst < hc; ++idst) {
        *(device float *) (dst + i0*args.nb_d0 + idst*args.nb_d1 + it*args.nb_d2) = result[idst];
    }
}

constant bool FC_top_k_mask_has_score  [[function_constant(FC_TOP_K_MASK + 0)]];
constant bool FC_top_k_mask_has_blocks [[function_constant(FC_TOP_K_MASK + 1)]];
constant bool FC_top_k_mask_has_extra  [[function_constant(FC_TOP_K_MASK + 2)]];
constant bool FC_top_k_mask_vec        [[function_constant(FC_TOP_K_MASK + 3)]];

// the fill runs before the scatter, both are fully parallel over the whole dst and over the picks of one row
template <typename T>
kernel void kernel_top_k_mask_fill(
        constant ggml_metal_kargs_top_k_mask & args,
        device char * dst,
        uint  tid[[thread_position_in_grid]],
        uint ntot[[threads_per_grid]]) {
    using T4 = typename value_type_4<T>::type;

    const T ninf = T(-INFINITY);

    if (FC_top_k_mask_vec) {
        device T4 * dst_4 = (device T4 *) dst;
        for (int64_t i = tid; i < args.n_elems/4; i += ntot) {
            dst_4[i] = T4(ninf);
        }
    } else {
        device T * dst_t = (device T *) dst;
        for (int64_t i = tid; i < args.n_elems; i += ntot) {
            dst_t[i] = ninf;
        }
    }
}

typedef decltype(kernel_top_k_mask_fill<half>)  kernel_top_k_mask_fill_h_t;
typedef decltype(kernel_top_k_mask_fill<float>) kernel_top_k_mask_fill_f_t;

template [[host_name("kernel_top_k_mask_fill_f16")]] kernel kernel_top_k_mask_fill_h_t kernel_top_k_mask_fill<half>;
template [[host_name("kernel_top_k_mask_fill_f32")]] kernel kernel_top_k_mask_fill_f_t kernel_top_k_mask_fill<float>;

// one threadgroup per row: copy the mask cells of the live picks and of the extra cells over the fill
template <typename T>
kernel void kernel_top_k_mask(
        constant ggml_metal_kargs_top_k_mask & args,
        device const  char * mask,
        device const  char * top_k,
        device const  char * score,
        device const  char * blocks,
        device const  char * extra,
        device        char * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        uint3   tpitg[[thread_position_in_threadgroup]],
        uint3 ntg_max[[threads_per_threadgroup]]) {
    using T4 = typename value_type_4<T>::type;

    const int i1 = tgpig.x;
    const int i2 = tgpig.y;
    const int i3 = tgpig.z;

    const int   tiitg = tpitg.x;
    const int     ntg = ntg_max.x;

    device const char * mask_row  = mask  + (i1 % args.m1)*args.nbm1 + (i2 % args.m2)*args.nbm2 + (i3 % args.m3)*args.nbm3;
    device       char * dst_row   = dst   + i1*args.nb1 + i2*args.nb2 + i3*args.nb3;
    device const char * top_k_row = top_k + i1*args.nbk1 + i2*args.nbk2 + i3*args.nbk3;

    device const T * mask_row_t = (device const T *) mask_row;
    device       T * dst_row_t  = (device       T *) dst_row;

    for (int i = tiitg; i < args.n_top; i += ntg) {
        const int32_t p = *(device const int32_t *) (top_k_row + i*args.nbk0);
        if (p < 0 || p >= args.n_pick) {
            continue;
        }
        if (FC_top_k_mask_has_score && !(*(device const float *) (score + p*args.nbs0 + i1*args.nbs1 + i2*args.nbs2 + i3*args.nbs3) > -INFINITY)) {
            continue;
        }
        if (FC_top_k_mask_has_blocks) {
            FOR_UNROLL (int k = 0; k < args.n_blk; ++k) {
                const int32_t c = *(device const int32_t *) (blocks + k*args.nbb0 + p*args.nbb1);
                if (c >= 0 && c < args.n_kv) {
                    dst_row_t[c] = mask_row_t[c];
                }
            }
        } else if (p < args.n_kv) {
            dst_row_t[p] = mask_row_t[p];
        }
    }

    if (FC_top_k_mask_has_extra) {
        for (int i = tiitg; i < args.n_extra; i += ntg) {
            const int32_t c = *(device const int32_t *) (extra + i*args.nbe0 + i1*args.nbe1 + i2*args.nbe2 + i3*args.nbe3);
            if (c >= 0 && c < args.n_kv) {
                dst_row_t[c] = mask_row_t[c];
            }
        }
    }
}

typedef decltype(kernel_top_k_mask<half>)  kernel_top_k_mask_h_t;
typedef decltype(kernel_top_k_mask<float>) kernel_top_k_mask_f_t;

template [[host_name("kernel_top_k_mask_f16")]] kernel kernel_top_k_mask_h_t kernel_top_k_mask<half>;
template [[host_name("kernel_top_k_mask_f32")]] kernel kernel_top_k_mask_f_t kernel_top_k_mask<float>;
// pattern A: SQR -> MEAN(sum_rows, float4 path, same thread count/order) -> SCALE -> SQRT -> DIV(mixraw, rms) -> MUL(scale) -> ADD(base) -> SIGMOID
// one threadgroup of 1024 threads; outputs mixes (the DIV result) and pre (the SIGMOID result)
kernel void kernel_raon_hc_a_f32(
        constant ggml_metal_kargs_raon_hc_a & args,
        device const float4 * x,
        device const float  * mixraw,
        device const float  * scale_w,
        device const float  * base_w,
        device       float  * mixes,
        device       float  * pre,
        threadgroup  char   * shmem [[threadgroup(0)]],
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    threadgroup float4 * shmem_t = (threadgroup float4 *) shmem;
    device const float4 * xt  = (device const float4 *) ((device const char *) x      + tgpig.x*args.x_nb1);
    device const float  * mrt = (device const float  *) ((device const char *) mixraw + tgpig.x*args.mr_nb1);
    device       float  * mxt = (device       float  *) ((device       char *) mixes  + tgpig.x*args.mx_nb1);
    device       float  * prt = (device       float  *) ((device       char *) pre    + tgpig.x*args.pre_nb1);

    if (sgitg == 0) {
        shmem_t[tiisg] = 0.0f;
    }

    float4 sumf = float4(0.0f);

    for (int i0 = tpitg.x; i0 < args.ne00_4; i0 += ntg.x) {
        float4 v  = xt[i0];
        float4 sq = v*v;
        // the SQR kernel stored the rounded square before sum_rows added it: no fma contraction
        sq[0] = simd_shuffle(sq[0], tiisg);
        sq[1] = simd_shuffle(sq[1], tiisg);
        sq[2] = simd_shuffle(sq[2], tiisg);
        sq[3] = simd_shuffle(sq[3], tiisg);
        sumf += sq;
    }

    sumf = simd_sum(sumf);

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tiisg == 0) {
        shmem_t[sgitg] = sumf;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    sumf = shmem_t[tiisg];
    sumf = simd_sum(sumf);

    // every thread holds the same sum; each step is made opaque (a lane shuffle) so that it is rounded like the separate kernels were,
    // without fast-math re-association across the original kernel boundaries (a/c*s+b -> a*(s/c)+b, fma formation)
    float mean = sum(sumf) / (4*(args.ne00_4));
    mean = simd_shuffle(mean, tiisg);
    float t = args.sc * mean + args.bi;   // kernel_unary scale
    t = simd_shuffle(t, tiisg);
    float rms = sqrt(t);                   // kernel_unary sqrt
    rms = simd_shuffle(rms, tiisg);

    const uint  i  = tpitg.x;
    const uint  ic = i < (uint) args.nmix ? i : 0;
    float m = mrt[ic] / rms;               // kernel_bin DIV
    m = simd_shuffle(m, tiisg);

    if (i < (uint) args.nmix) {
        mxt[i] = m;
    }

    float t1 = m * scale_w[0];                          // MUL result is rounded in memory before the ADD
    t1 = simd_shuffle(t1, tiisg);

    if (i < (uint) args.npre) {
        const float a = t1 + base_w[i];
        prt[i] = 1 / (1 + exp(-a));
    }
}

// pattern B: MUL(z, scale) -> ADD(base) -> SIGMOID -> SCALE(sc, bi)   (one threadgroup, n <= 32)
kernel void kernel_raon_hc_b_f32(
        constant ggml_metal_kargs_raon_hc_bz & args,
        device const char  * z,
        device const float * scale_w,
        device const float * base_w,
        device       char  * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort  tiisg[[thread_index_in_simdgroup]]) {
    device const float * zt = (device const float *) (z   + tgpig.x*args.z_nb1);
    device       float * dt = (device       float *) (dst + tgpig.x*args.d_nb1);
    const uint i  = tpitg.x;
    const uint ic = i < (uint) args.n ? i : 0;
    float t1 = zt[ic] * scale_w[0];
    t1 = simd_shuffle(t1, tiisg);
    float a = t1 + base_w[ic];
    a = simd_shuffle(a, tiisg);
    float sg = 1 / (1 + exp(-a));
    sg = simd_shuffle(sg, tiisg);
    if (i < (uint) args.n) {
        dt[i] = args.sc * sg + args.bi;
    }
}

// pattern Z: MUL(z, scale) -> ADD(base) -> CONT
kernel void kernel_raon_hc_z_f32(
        constant ggml_metal_kargs_raon_hc_bz & args,
        device const char  * z,
        device const float * scale_w,
        device const float * base_w,
        device       char  * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort  tiisg[[thread_index_in_simdgroup]]) {
    device const float * zt = (device const float *) (z   + tgpig.x*args.z_nb1);
    device       float * dt = (device       float *) (dst + tgpig.x*args.d_nb1);
    const uint i  = tpitg.x;
    const uint ic = i < (uint) args.n ? i : 0;
    float t1 = zt[ic] * scale_w[0];
    t1 = simd_shuffle(t1, tiisg);
    if (i < (uint) args.n) {
        dt[i] = t1 + base_w[i];
    }
}

// pattern C: DIV(e, chart) -> NEG -> POOL_1D(max,16) -> CLAMP -> SCALE -> DIV(e, rho) -> ADD(chart) -> SUB(ident) -> SIGMOID(gamma) -> MUL -> ADD(ident); 4x4, one token
kernel void kernel_raon_hc_c_f32(
        constant ggml_metal_kargs_raon_hc_c & args,
        device const char  * e_,
        device const float * chart,
        device const float * ident,
        device const float * gamma_w,
        device       char  * dst_,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort  tiisg[[thread_index_in_simdgroup]]) {
    device const float * e   = (device const float *) (e_   + tgpig.x*args.e_nb);
    device       float * dst = (device       float *) (dst_ + tgpig.x*args.d_nb);
    const uint k  = tpitg.x;
    const uint kc = k < 16 ? k : 0;
    float t = e[kc] / chart[kc];
    t = simd_shuffle(t, tiisg);
    float ng = -t;
    ng = simd_shuffle(ng, tiisg);
    float rho = k < 16 ? ng : -INFINITY;
    rho = simd_max(rho);
    rho = clamp(rho, args.mn, args.mx);
    rho = simd_shuffle(rho, tiisg);
    rho = args.sc * rho + args.bi;
    rho = simd_shuffle(rho, tiisg);
    float phi = e[kc] / rho;
    phi = simd_shuffle(phi, tiisg);
    phi = phi + chart[kc];
    phi = simd_shuffle(phi, tiisg);
    float diff = phi - ident[kc];
    diff = simd_shuffle(diff, tiisg);
    float gamma = 1 / (1 + exp(-gamma_w[0]));
    gamma = simd_shuffle(gamma, tiisg);
    float pr = diff * gamma;
    pr = simd_shuffle(pr, tiisg);
    if (k < 16) {
        dst[k] = pr + ident[k];
    }
}

// pattern G: ADD(x, dt) -> MUL(ssm_a per head) -> SCALE -> SIGMOID -> SCALE   (rda_g1, 5120 = 40 heads x 128)
kernel void kernel_raon_rda_g_f32(
        constant ggml_metal_kargs_raon_rda & args,
        device const float * x,
        device const float * dt,
        device const float * a,
        device       float * dst,
        uint    gid  [[thread_position_in_grid]],
        ushort  tiisg[[thread_index_in_simdgroup]]) {
    const uint ic = gid < (uint) args.n ? gid : 0;
    const uint r = ic % (uint) args.per;                // element within the token (dt and the per-head ssm_a repeat per token)
    float t0 = x[ic] + dt[r];
    t0 = simd_shuffle(t0, tiisg);
    float t1 = t0 * a[r / args.hd];
    t1 = simd_shuffle(t1, tiisg);
    float t2 = args.sc1 * t1 + args.bi1;
    t2 = simd_shuffle(t2, tiisg);
    float sg = 1 / (1 + exp(-t2));
    sg = simd_shuffle(sg, tiisg);
    if (gid < (uint) args.n) {
        dst[gid] = args.sc2 * sg + args.bi2;
    }
}

// pattern V: ADD(beta, rda) -> NEG -> SOFTPLUS -> SUB(sp1, .) -> EXP -> MUL(v_conv, per head)   (rda_v_scaled, 5120)
kernel void kernel_raon_rda_v_f32(
        constant ggml_metal_kargs_raon_rda & args,
        device const float * beta,
        device const float * rda,
        device const float * sp1,
        device const float * v,
        device       float * dst,
        uint    gid  [[thread_position_in_grid]],
        ushort  tiisg[[thread_index_in_simdgroup]]) {
    const uint ic = gid < (uint) args.n ? gid : 0;
    const uint h  = ic / args.hd;
    float t = beta[h] + rda[h];
    t = simd_shuffle(t, tiisg);
    float ng = -t;
    ng = simd_shuffle(ng, tiisg);
    float sp = select(log(1 + exp(ng)), ng, ng > 20);
    sp = simd_shuffle(sp, tiisg);
    float d = sp1[h] - sp;
    d = simd_shuffle(d, tiisg);
    float e = exp(d);
    e = simd_shuffle(e, tiisg);
    if (gid < (uint) args.n) {
        dst[gid] = v[gid] * e;
    }
}

// pattern O: SIGMOID(g) -> MUL(normed, .) -> CONT
kernel void kernel_raon_rda_o_f32(
        constant ggml_metal_kargs_raon_rda & args,
        device const float * g,
        device const float * normed,
        device       float * dst,
        uint    gid  [[thread_position_in_grid]],
        ushort  tiisg[[thread_index_in_simdgroup]]) {
    const uint ic = gid < (uint) args.n ? gid : 0;
    float sg = 1 / (1 + exp(-g[ic]));
    sg = simd_shuffle(sg, tiisg);
    if (gid < (uint) args.n) {
        dst[gid] = normed[gid] * sg;
    }
}

// pattern P1: SCALE -> TANH -> SCALE (softcap) and SIGMOID(x) of the same input -> MUL        out = (sc2*tanh(sc1*x+bi1)+bi2) * sigmoid(x)
kernel void kernel_raon_situ1_f32(
        constant ggml_metal_kargs_raon_rda & args,
        device const float * x,
        device       float * dst,
        uint    gid  [[thread_position_in_grid]],
        ushort  tiisg[[thread_index_in_simdgroup]]) {
    const uint ic = gid < (uint) args.n ? gid : 0;
    const float xv = x[ic];
    float t1 = args.sc1 * xv + args.bi1;
    t1 = simd_shuffle(t1, tiisg);
    float t2 = precise::tanh(t1);
    t2 = simd_shuffle(t2, tiisg);
    float t3 = args.sc2 * t2 + args.bi2;
    t3 = simd_shuffle(t3, tiisg);
    float sg = 1 / (1 + exp(-xv));
    sg = simd_shuffle(sg, tiisg);
    if (gid < (uint) args.n) {
        dst[gid] = t3 * sg;
    }
}

// pattern P2: SCALE -> TANH -> SCALE (softcap of the up projection) -> MUL(prev, .)
kernel void kernel_raon_situ2_f32(
        constant ggml_metal_kargs_raon_rda & args,
        device const float * x,
        device const float * prev,
        device       float * dst,
        uint    gid  [[thread_position_in_grid]],
        ushort  tiisg[[thread_index_in_simdgroup]]) {
    const uint ic = gid < (uint) args.n ? gid : 0;
    float t1 = args.sc1 * x[ic] + args.bi1;
    t1 = simd_shuffle(t1, tiisg);
    float t2 = precise::tanh(t1);
    t2 = simd_shuffle(t2, tiisg);
    float t3 = args.sc2 * t2 + args.bi2;
    t3 = simd_shuffle(t3, tiisg);
    if (gid < (uint) args.n) {
        dst[gid] = prev[gid] * t3;
    }
}

// out1[r1*4 + r0] = sum_i A[r0][i]*B[r1][i] (r0 < 4, r1 < 3); out2[r1*4 + r0] = sum_i A[r0][i]*out1[i*4 + r1] (r0, r1 < 4).
// Same sequential accumulation as kernel_mul_mv_f32_f32_short; the transposed copy (CONT) is read through its address instead.
kernel void kernel_raon_comb_f32(
        constant ggml_metal_kargs_raon_comb & args,
        device const char * a,
        device const char * b_,
        device       char * dst_,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]]) {
    const ushort tid = tpitg.x;
    device const char * b   = b_   + tgpig.x*args.b_nb2;
    device       char * dst = dst_ + tgpig.x*args.d_nb2;
    threadgroup float s1[12];
    if (tid < 12) {
        const uint r0 = tid % 4;
        const uint r1 = tid / 4;
        device const float * x = (device const float *) (a + r0*args.a_nb01);
        device const float * y = (device const float *) (b + r1*args.b_nb11);
        float res = 0.0f;
        for (int i = 0; i < 3; ++i) {
            res += x[i] * y[i];
        }
        s1[r1*4 + r0] = res;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 16) {
        const uint r0 = tid % 4;
        const uint r1 = tid / 4;
        device const float * x = (device const float *) (a + r0*args.a_nb01);
        float res = 0.0f;
        for (int i = 0; i < 3; ++i) {
            res += x[i] * s1[i*4 + r1];
        }
        ((device float *) dst)[r1*4 + r0] = res;
    }
}
