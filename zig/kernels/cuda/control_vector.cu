// Pure-FP32 GLP v1-v5 / llama.cpp control-vector apply and post-layer residual capture kernels.
// Supports BF16 and FP32 residual streams, optional pending delta materialization (h = h + r),
// single/mean/per_stream/concat stream conventions, rank up to 64, oblique probes, affine biases,
// ReLU + tau half-space clamping, FP64-accumulated norm preservation, and decode_only gating.

#include <cuda_bf16.h>
#include <math.h>
#include <stdint.h>

namespace tf_cvec {

constexpr int NT = 256;
constexpr int WARPS = NT / 32;
constexpr int MAX_RANK = 64;

template <typename T>
__device__ __forceinline__ float load_elem(const T* p, int64_t idx);

template <>
__device__ __forceinline__ float load_elem<__nv_bfloat16>(const __nv_bfloat16* p, int64_t idx) {
    return __bfloat162float(p[idx]);
}

template <>
__device__ __forceinline__ float load_elem<float>(const float* p, int64_t idx) {
    return p[idx];
}

template <typename T>
__device__ __forceinline__ void store_elem(T* p, int64_t idx, float v);

template <>
__device__ __forceinline__ void store_elem<__nv_bfloat16>(__nv_bfloat16* p, int64_t idx, float v) {
    p[idx] = __float2bfloat16_rn(v);
}

template <>
__device__ __forceinline__ void store_elem<float>(float* p, int64_t idx, float v) {
    p[idx] = v;
}

__device__ __forceinline__ float block_sum_f32(float val, float* smem) {
    unsigned mask = 0xffffffffu;
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(mask, val, offset);
    }
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    if (lane == 0) smem[wid] = val;
    __syncthreads();
    float total = 0.0f;
    if (wid == 0) {
        total = (lane < WARPS) ? smem[lane] : 0.0f;
        for (int offset = 4; offset > 0; offset >>= 1) {
            total += __shfl_down_sync(mask, total, offset);
        }
        if (lane == 0) smem[0] = total;
    }
    __syncthreads();
    return smem[0];
}

__device__ __forceinline__ double block_sum_f64(double val, double* smem) {
    unsigned mask = 0xffffffffu;
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(mask, val, offset);
    }
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    if (lane == 0) smem[wid] = val;
    __syncthreads();
    double total = 0.0;
    if (wid == 0) {
        total = (lane < WARPS) ? smem[lane] : 0.0;
        for (int offset = 4; offset > 0; offset >>= 1) {
            total += __shfl_down_sync(mask, total, offset);
        }
        if (lane == 0) smem[0] = total;
    }
    __syncthreads();
    return smem[0];
}

// flags:
//   bit 0:    is_project (1 = project, 0 = add)
//   bits 1-2: stream_conv (0 = mean, 1 = per_stream, 2 = concat, 3 = single)
//   bit 3:    clamp_relu (1 = relu, 0 = none)
//   bit 4:    preserve_norm (1 = true, 0 = false)
template <typename T>
__device__ void apply_impl(
    T* __restrict__ h,
    const T* __restrict__ r,
    const float* __restrict__ dirs,
    const float* __restrict__ probes,
    const float* __restrict__ alphas,
    const float* __restrict__ biases,
    const int* __restrict__ row_pos,
    int rows,
    int num_streams,
    int hidden,
    int rank,
    int flags,
    float tau,
    int steer_from_pos
) {
    const int row = blockIdx.x;
    if (row >= rows) return;
    const int tid = threadIdx.x;
    const int64_t row_elems = (int64_t)num_streams * (int64_t)hidden;
    T* h_row = h + (int64_t)row * row_elems;
    const T* r_row = (r != nullptr) ? (r + (int64_t)row * row_elems) : nullptr;

    // 1. Materialize pending residual add (h = T(h + r)) when r != nullptr.
    if (r_row != nullptr) {
        for (int64_t c = tid; c < row_elems; c += NT) {
            const float sum = load_elem<T>(h_row, c) + load_elem<T>(r_row, c);
            store_elem<T>(h_row, c, sum);
        }
        __syncthreads();
    }

    // 2. If no control vector is active (rank <= 0) or decode_only skips this position, stop here.
    if (rank <= 0 || dirs == nullptr || alphas == nullptr) return;
    if (steer_from_pos >= 0 && row_pos != nullptr && row_pos[row] < steer_from_pos) return;

    const bool is_project = (flags & 1) != 0;
    const int stream_conv = (flags >> 1) & 3;
    const bool clamp_relu = (flags & 8) != 0;
    const bool preserve_norm = (flags & 16) != 0;
    const int k = (rank <= MAX_RANK) ? rank : MAX_RANK;
    const float* read_dirs = (probes != nullptr) ? probes : dirs;

    __shared__ float s_reduce[WARPS];
    __shared__ double s_d1[WARPS];
    __shared__ double s_d2[WARPS];
    __shared__ float s_coeff[MAX_RANK];
    __shared__ int s_any_active;

    if (!is_project) {
        // Additive mode: h += sum_j alpha_j * d_j
        if (stream_conv == 2 && num_streams > 1) {
            // concat across all streams
            const int width = num_streams * hidden;
            for (int c = tid; c < width; c += NT) {
                float delta = 0.0f;
                for (int j = 0; j < k; ++j) {
                    delta += alphas[j] * dirs[(int64_t)j * width + c];
                }
                if (delta != 0.0f) {
                    store_elem<T>(h_row, c, load_elem<T>(h_row, c) + delta);
                }
            }
        } else {
            const int s_end = (stream_conv == 3 && num_streams > 1) ? 1 : num_streams;
            for (int s = 0; s < s_end; ++s) {
                T* hs = h_row + (int64_t)s * hidden;
                for (int c = tid; c < hidden; c += NT) {
                    float delta = 0.0f;
                    for (int j = 0; j < k; ++j) {
                        delta += alphas[j] * dirs[(int64_t)j * hidden + c];
                    }
                    if (delta != 0.0f) {
                        store_elem<T>(hs, c, load_elem<T>(hs, c) + delta);
                    }
                }
            }
        }
        return;
    }

    // Projective mode: h <- h - sum_j alpha_j * phi(w_j . h - b_j) * v_j
    if (stream_conv == 2 && num_streams > 1) {
        // concat: flattened [S * H]
        const int width = num_streams * hidden;
        if (tid == 0) s_any_active = 0;
        __syncthreads();
        for (int j = 0; j < k; ++j) {
            float partial = 0.0f;
            const float* wj = read_dirs + (int64_t)j * width;
            for (int c = tid; c < width; c += NT) {
                partial += load_elem<T>(h_row, c) * wj[c];
            }
            float dot = block_sum_f32(partial, s_reduce);
            if (tid == 0) {
                if (biases != nullptr) dot -= biases[j];
                if (clamp_relu) dot = fmaxf(dot - tau, 0.0f);
                const float eff = dot * alphas[j];
                s_coeff[j] = eff;
                if (eff != 0.0f) s_any_active = 1;
            }
            __syncthreads();
        }
        if (s_any_active == 0) return;

        if (!preserve_norm) {
            for (int c = tid; c < width; c += NT) {
                float delta = 0.0f;
                for (int j = 0; j < k; ++j) delta += s_coeff[j] * dirs[(int64_t)j * width + c];
                store_elem<T>(h_row, c, load_elem<T>(h_row, c) - delta);
            }
        } else {
            double old_sq = 0.0;
            double new_sq = 0.0;
            for (int c = tid; c < width; c += NT) {
                const float orig = load_elem<T>(h_row, c);
                float delta = 0.0f;
                for (int j = 0; j < k; ++j) delta += s_coeff[j] * dirs[(int64_t)j * width + c];
                const float upd = orig - delta;
                old_sq += (double)orig * (double)orig;
                new_sq += (double)upd * (double)upd;
            }
            const double tot_old = block_sum_f64(old_sq, s_d1);
            const double tot_new = block_sum_f64(new_sq, s_d2);
            const double on = sqrt(tot_old);
            const double nn = sqrt(tot_new);
            const double ratio = (on > 1e-6 && nn > 1e-6) ? (on / nn) : 1.0;
            const bool ok_scale = (on > 1e-6 && nn > 1e-6) && isfinite(ratio);
            const float scale = ok_scale ? (float)ratio : 1.0f;
            for (int c = tid; c < width; c += NT) {
                const float orig = load_elem<T>(h_row, c);
                float delta = 0.0f;
                for (int j = 0; j < k; ++j) delta += s_coeff[j] * dirs[(int64_t)j * width + c];
                float upd = orig - delta;
                if (ok_scale) upd *= scale;
                store_elem<T>(h_row, c, upd);
            }
        }
        return;
    }

    if (num_streams > 1 && stream_conv == 0) {
        // mean: reduce across streams, clamp once, broadcast subtraction to every stream
        const float inv_s = 1.0f / (float)num_streams;
        if (tid == 0) s_any_active = 0;
        __syncthreads();
        for (int j = 0; j < k; ++j) {
            float partial = 0.0f;
            const float* wj = read_dirs + (int64_t)j * hidden;
            for (int c = tid; c < hidden; c += NT) {
                float m = 0.0f;
                for (int s = 0; s < num_streams; ++s) {
                    m += load_elem<T>(h_row, (int64_t)s * hidden + c);
                }
                partial += (m * inv_s) * wj[c];
            }
            float dot = block_sum_f32(partial, s_reduce);
            if (tid == 0) {
                if (biases != nullptr) dot -= biases[j];
                if (clamp_relu) dot = fmaxf(dot - tau, 0.0f);
                const float eff = dot * alphas[j];
                s_coeff[j] = eff;
                if (eff != 0.0f) s_any_active = 1;
            }
            __syncthreads();
        }
        if (s_any_active == 0) return;

        for (int s = 0; s < num_streams; ++s) {
            T* hs = h_row + (int64_t)s * hidden;
            if (!preserve_norm) {
                for (int c = tid; c < hidden; c += NT) {
                    float delta = 0.0f;
                    for (int j = 0; j < k; ++j) delta += s_coeff[j] * dirs[(int64_t)j * hidden + c];
                    store_elem<T>(hs, c, load_elem<T>(hs, c) - delta);
                }
            } else {
                double old_sq = 0.0;
                double new_sq = 0.0;
                for (int c = tid; c < hidden; c += NT) {
                    const float orig = load_elem<T>(hs, c);
                    float delta = 0.0f;
                    for (int j = 0; j < k; ++j) delta += s_coeff[j] * dirs[(int64_t)j * hidden + c];
                    const float upd = orig - delta;
                    old_sq += (double)orig * (double)orig;
                    new_sq += (double)upd * (double)upd;
                }
                const double tot_old = block_sum_f64(old_sq, s_d1);
                const double tot_new = block_sum_f64(new_sq, s_d2);
                const double on = sqrt(tot_old);
                const double nn = sqrt(tot_new);
                const double ratio = (on > 1e-6 && nn > 1e-6) ? (on / nn) : 1.0;
                const bool ok_scale = (on > 1e-6 && nn > 1e-6) && isfinite(ratio);
                const float scale = ok_scale ? (float)ratio : 1.0f;
                for (int c = tid; c < hidden; c += NT) {
                    const float orig = load_elem<T>(hs, c);
                    float delta = 0.0f;
                    for (int j = 0; j < k; ++j) delta += s_coeff[j] * dirs[(int64_t)j * hidden + c];
                    float upd = orig - delta;
                    if (ok_scale) upd *= scale;
                    store_elem<T>(hs, c, upd);
                }
            }
            __syncthreads();
        }
        return;
    }

    // single (S==1 or stream 0 only on S>1) or per_stream (each stream independently)
    const int s_end = (stream_conv == 1 && num_streams > 1) ? num_streams : 1;
    for (int s = 0; s < s_end; ++s) {
        T* hs = h_row + (int64_t)s * hidden;
        if (tid == 0) s_any_active = 0;
        __syncthreads();
        for (int j = 0; j < k; ++j) {
            float partial = 0.0f;
            const float* wj = read_dirs + (int64_t)j * hidden;
            for (int c = tid; c < hidden; c += NT) {
                partial += load_elem<T>(hs, c) * wj[c];
            }
            float dot = block_sum_f32(partial, s_reduce);
            if (tid == 0) {
                if (biases != nullptr) dot -= biases[j];
                if (clamp_relu) dot = fmaxf(dot - tau, 0.0f);
                const float eff = dot * alphas[j];
                s_coeff[j] = eff;
                if (eff != 0.0f) s_any_active = 1;
            }
            __syncthreads();
        }
        if (s_any_active == 0) {
            __syncthreads();
            continue;
        }

        if (!preserve_norm) {
            for (int c = tid; c < hidden; c += NT) {
                float delta = 0.0f;
                for (int j = 0; j < k; ++j) delta += s_coeff[j] * dirs[(int64_t)j * hidden + c];
                store_elem<T>(hs, c, load_elem<T>(hs, c) - delta);
            }
        } else {
            double old_sq = 0.0;
            double new_sq = 0.0;
            for (int c = tid; c < hidden; c += NT) {
                const float orig = load_elem<T>(hs, c);
                float delta = 0.0f;
                for (int j = 0; j < k; ++j) delta += s_coeff[j] * dirs[(int64_t)j * hidden + c];
                const float upd = orig - delta;
                old_sq += (double)orig * (double)orig;
                new_sq += (double)upd * (double)upd;
            }
            const double tot_old = block_sum_f64(old_sq, s_d1);
            const double tot_new = block_sum_f64(new_sq, s_d2);
            const double on = sqrt(tot_old);
            const double nn = sqrt(tot_new);
            const double ratio = (on > 1e-6 && nn > 1e-6) ? (on / nn) : 1.0;
            const bool ok_scale = (on > 1e-6 && nn > 1e-6) && isfinite(ratio);
            const float scale = ok_scale ? (float)ratio : 1.0f;
            for (int c = tid; c < hidden; c += NT) {
                const float orig = load_elem<T>(hs, c);
                float delta = 0.0f;
                for (int j = 0; j < k; ++j) delta += s_coeff[j] * dirs[(int64_t)j * hidden + c];
                float upd = orig - delta;
                if (ok_scale) upd *= scale;
                store_elem<T>(hs, c, upd);
            }
        }
        __syncthreads();
    }
}

// Capture selected row indices into contiguous FP32 buffer out[pos_i, out_dim].
// stream_mode: 0 = mean (H), 1 = per_stream (S*H), 2 = concat (S*H), 3 = single (stream 0, H).
template <typename T>
__device__ void capture_impl(
    const T* __restrict__ h,
    const T* __restrict__ r,
    const int* __restrict__ row_indices,
    float* __restrict__ out,
    int num_pos,
    int num_streams,
    int hidden,
    int stream_mode
) {
    const int pi = blockIdx.x;
    if (pi >= num_pos) return;
    const int row = row_indices[pi];
    const int tid = threadIdx.x;
    const int64_t row_elems = (int64_t)num_streams * (int64_t)hidden;
    const T* h_row = h + (int64_t)row * row_elems;
    const T* r_row = (r != nullptr) ? (r + (int64_t)row * row_elems) : nullptr;

    if (stream_mode == 1 || stream_mode == 2) {
        // per_stream or concat -> [S * H]
        float* dst = out + (int64_t)pi * row_elems;
        for (int64_t c = tid; c < row_elems; c += NT) {
            float val = load_elem<T>(h_row, c);
            if (r_row != nullptr) {
                // Match exact post-layer residual rounding (T(h + r))
                val = __bfloat162float(__float2bfloat16_rn(val + load_elem<T>(r_row, c)));
            }
            dst[c] = val;
        }
    } else if (stream_mode == 3 || num_streams == 1) {
        // single (stream 0) -> [H]
        float* dst = out + (int64_t)pi * hidden;
        for (int c = tid; c < hidden; c += NT) {
            float val = load_elem<T>(h_row, c);
            if (r_row != nullptr) {
                val = __bfloat162float(__float2bfloat16_rn(val + load_elem<T>(r_row, c)));
            }
            dst[c] = val;
        }
    } else {
        // mean across streams -> [H]
        float* dst = out + (int64_t)pi * hidden;
        const float inv_s = 1.0f / (float)num_streams;
        for (int c = tid; c < hidden; c += NT) {
            float acc = 0.0f;
            for (int s = 0; s < num_streams; ++s) {
                const int64_t idx = (int64_t)s * hidden + c;
                float val = load_elem<T>(h_row, idx);
                if (r_row != nullptr) {
                    val = __bfloat162float(__float2bfloat16_rn(val + load_elem<T>(r_row, idx)));
                }
                acc += val;
            }
            dst[c] = acc * inv_s;
        }
    }
}

template <>
__device__ void capture_impl<float>(
    const float* __restrict__ h,
    const float* __restrict__ r,
    const int* __restrict__ row_indices,
    float* __restrict__ out,
    int num_pos,
    int num_streams,
    int hidden,
    int stream_mode
) {
    const int pi = blockIdx.x;
    if (pi >= num_pos) return;
    const int row = row_indices[pi];
    const int tid = threadIdx.x;
    const int64_t row_elems = (int64_t)num_streams * (int64_t)hidden;
    const float* h_row = h + (int64_t)row * row_elems;
    const float* r_row = (r != nullptr) ? (r + (int64_t)row * row_elems) : nullptr;

    if (stream_mode == 1 || stream_mode == 2) {
        float* dst = out + (int64_t)pi * row_elems;
        for (int64_t c = tid; c < row_elems; c += NT) {
            float val = h_row[c];
            if (r_row != nullptr) val += r_row[c];
            dst[c] = val;
        }
    } else if (stream_mode == 3 || num_streams == 1) {
        float* dst = out + (int64_t)pi * hidden;
        for (int c = tid; c < hidden; c += NT) {
            float val = h_row[c];
            if (r_row != nullptr) val += r_row[c];
            dst[c] = val;
        }
    } else {
        float* dst = out + (int64_t)pi * hidden;
        const float inv_s = 1.0f / (float)num_streams;
        for (int c = tid; c < hidden; c += NT) {
            float acc = 0.0f;
            for (int s = 0; s < num_streams; ++s) {
                const int64_t idx = (int64_t)s * hidden + c;
                float val = h_row[idx];
                if (r_row != nullptr) val += r_row[idx];
                acc += val;
            }
            dst[c] = acc * inv_s;
        }
    }
}

} // namespace tf_cvec

extern "C" __global__ void tf_cvec_apply_bf16(
    __nv_bfloat16* h,
    const __nv_bfloat16* r,
    const float* dirs,
    const float* probes,
    const float* alphas,
    const float* biases,
    const int* row_pos,
    int rows,
    int num_streams,
    int hidden,
    int rank,
    int flags,
    float tau,
    int steer_from_pos
) {
    tf_cvec::apply_impl<__nv_bfloat16>(
        h, r, dirs, probes, alphas, biases, row_pos, rows, num_streams, hidden, rank, flags, tau, steer_from_pos
    );
}

extern "C" __global__ void tf_cvec_apply_f32(
    float* h,
    const float* r,
    const float* dirs,
    const float* probes,
    const float* alphas,
    const float* biases,
    const int* row_pos,
    int rows,
    int num_streams,
    int hidden,
    int rank,
    int flags,
    float tau,
    int steer_from_pos
) {
    tf_cvec::apply_impl<float>(
        h, r, dirs, probes, alphas, biases, row_pos, rows, num_streams, hidden, rank, flags, tau, steer_from_pos
    );
}

extern "C" __global__ void tf_cvec_capture_bf16(
    const __nv_bfloat16* h,
    const __nv_bfloat16* r,
    const int* row_indices,
    float* out,
    int num_pos,
    int num_streams,
    int hidden,
    int stream_mode
) {
    tf_cvec::capture_impl<__nv_bfloat16>(h, r, row_indices, out, num_pos, num_streams, hidden, stream_mode);
}

extern "C" __global__ void tf_cvec_capture_f32(
    const float* h,
    const float* r,
    const int* row_indices,
    float* out,
    int num_pos,
    int num_streams,
    int hidden,
    int stream_mode
) {
    tf_cvec::capture_impl<float>(h, r, row_indices, out, num_pos, num_streams, hidden, stream_mode);
}
