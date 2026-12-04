#define POSIX_C_SOURCE 200809L
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
#include <omp.h>
#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"

#if defined(NEON_MOCK)
    // scalar emulation of NEON intrinsics, lets us test the NEON code path on x86
    #include "tests/neon_mock.h"
    #define USE_NEON_OPTIMIZATION 1
#elif defined(__ARM_NEON) || defined(__aarch64__)
    #include <arm_neon.h>
    #define USE_NEON_OPTIMIZATION 1
#else
    #define USE_NEON_OPTIMIZATION 0
#endif

#include <stdbool.h>
#include "arena_plan.h"
#ifndef nullptr
#define nullptr NULL
#endif
#ifndef constexpr
#define constexpr const
#endif
// =======> MEMORY ALLOCATION <=======
/*
 * The most important part is not for Windows cause edge devices are mainly arm os
 * Alignment is optimization for ARM NEON registers, ARM NEON on raspberry pi 4b is 16B
 * so 4 float numbers, most optimized will be to work on few registers simultaneously, so alignment
 * to 32B will be good to work on 4 floats at the same time with one cache read
 */
static void *allocate_aligned(size_t alignment, size_t size) {
#if defined(_WIN32) || defined(_WIN64)
    return _aligned_malloc(size, alignment);
#else
    void *ptr = NULL;
    const uint32_t res = posix_memalign(&ptr, alignment, size);
    if (res != 0) {
        fprintf(stderr, "ERROR: posix_memalign returned code %d\n", res);
        return NULL;
    }
    return ptr;
#endif
}

static void free_aligned(void *ptr) {
    if (!ptr) {
        return;
    }
#if defined(_WIN32) || defined(_WIN64)
    _aligned_free(ptr);
#else
    free(ptr);
#endif
}

//======================================

// =========> FLOAT VECTOR <============
typedef struct {
    float *data;
    size_t capacity;
    size_t size;
} Float_vector;

static void vec_init(Float_vector *v, const size_t init_capacity) {
    v->size = 0;
    v->capacity = init_capacity > 0 ? init_capacity : 4;
    v->data = (float *) malloc(v->capacity * sizeof(float));
    if (v->data == NULL) {
        fprintf(stderr, "ERROR: WRONG VECTOR ALLOCATION\n");
        exit(1);
    }
}

static void vec_push(Float_vector *v, const float val) {
    if (v->size == v->capacity) {
        v->capacity *= 2;
        float *new_data = realloc(v->data, v->capacity * sizeof(float));
        if (new_data == NULL) {
            fprintf(stderr, "ERROR: WRONG VECTOR REALLOCATION\n");
            exit(1);
        }
        v->data = new_data;
    }
    v->data[v->size] = val;
    ++v->size;
}

static void vec_free(Float_vector *v) {
    if (v->data != NULL) {
        free(v->data);
        v->data = nullptr;
    }
    v->size = 0;
    v->capacity = 0;
}

// ===================================

// ============> TENSOR <=============
/*
* tensor shape is [n,c,h,w] (batch size,  number of channels, height, width)
* we want it to be linear for memory so caching would be faster ( no 4 dimensions or more...)
*/
typedef struct {
    uint32_t batch, channel, height, width;
    float *data;
} Tensor;

//calculate index of pixel in location [n,c,h,w] (linear distribution in memory :) )
static size_t get_index_of_pixel(const Tensor *t, const uint32_t n, const uint32_t c, const uint32_t h,
                                 const uint32_t w) {
    return (size_t) n * (t->channel * t->width * t->height) +
           (size_t) c * (t->width * t->height) + (size_t) h * t->width + w;
}

// While forward_network runs, it sets this to the arena slot planned for the next layer's output.
// The next create_Tensor then wraps that slot instead of calling malloc (every op creates exactly one output).
static float *g_next_output_buffer = NULL;

static Tensor create_Tensor(const uint32_t n, const uint32_t c, const uint32_t h, const uint32_t w) {
    Tensor t;
    t.batch = n;
    t.channel = c;
    t.height = h;
    t.width = w;

    // arena memory is not zeroed, every op overwrites its whole output
    if (g_next_output_buffer != NULL) {
        t.data = g_next_output_buffer;
        g_next_output_buffer = NULL;
        return t;
    }

    //initialize data as zeros
    const size_t numOfPixels = (size_t) n * c * h * w;
    const size_t bytes = numOfPixels * sizeof(float);
    void *ptr = NULL;
    ptr = allocate_aligned(32, bytes);
    if (ptr == NULL) {
        fprintf(stderr, "CRITICAL ERROR: no memory for the tensor :( not good\n");
        exit(1);
    }
    t.data = (float *) (ptr);
    memset(t.data, 0, bytes);
    return t;
}

static void free_tensor(Tensor *t) {
    if (t->data != NULL) {
        free_aligned(t->data);
        t->data = nullptr;
    }
    t->batch = t->channel = t->height = t->width = 0;
}
// ===============================





// ===================> LAYERS <==========================

// ===========> RELU <============
// lets do this in place
// max(0, x)
static Tensor relu(Tensor *t) {
    const size_t total_elements = (size_t) t->batch * t->channel * t->height * t->width;
    for (size_t i = 0; i < total_elements; ++i) {
        if (t->data[i] < 0.0f) {
            t->data[i] = 0.0f;
        }
    }
    const Tensor res = *t;
    t->data = nullptr;
    t->batch = t->channel = t->height = t->width = 0;
    return res;
}

// ===============================

// =========> SIGMOID <===========
// 1 / (1 + e^(-x))
static Tensor sigmoid(Tensor *t) {
    const size_t total_elements = (size_t) t->batch * t->channel * t->height * t->width;
    for (size_t i = 0; i < total_elements; ++i) {
        t->data[i] = 1.0f / (1.0f + expf(-t->data[i]));
    }
    const Tensor res = *t;
    t->data = nullptr;
    t->batch = t->channel = t->height = t->width = 0;
    return res;
}

// ===============================

// =========> RESHAPE <===========
static Tensor reshape(Tensor *t, const uint32_t new_n, const uint32_t new_c, const uint32_t new_h,
                      const uint32_t new_w) {
    const size_t total_elements = (size_t) t->batch * t->channel * t->height * t->width;
    const size_t new_total_elements = (size_t) new_n * new_c * new_h * new_w;
    if (new_total_elements != total_elements) {
        fprintf(stderr, "ERROR: Reshape dimensions do not match original size!\n");
        exit(1);
    }
    Tensor res;
    res.batch = new_n;
    res.channel = new_c;
    res.height = new_h;
    res.width = new_w;
    res.data = t->data;

    t->data = nullptr;
    t->batch = t->channel = t->height = t->width = 0;
    return res;
}

// ===============================

// ========> ADD <================
static Tensor add_tensors(const Tensor *t_1, const Tensor *t_2) {
    const Tensor res = create_Tensor(t_1->batch, t_1->channel, t_1->height, t_1->width);
    if (t_1->channel != t_2->channel || t_1->height != t_2->height || t_1->width != t_2->width) {
        fprintf(stderr, "CRITICAL ERROR: Tensors must have the same size to add them!\n");
        exit(1);
    }
    const size_t total_t1 = (size_t) t_1->channel * t_1->batch * t_1->height * t_1->width;
    for (size_t i = 0; i < total_t1; ++i) {
        res.data[i] = t_1->data[i] + t_2->data[i];
    }
    return res;
}

// ===============================

// =======> TRANSPOSE <===========
// change from nhwc to nchw
static Tensor transpose(const Tensor *t) {
    //                              n           c           h               w
    const Tensor res = create_Tensor(t->batch, t->height, t->width, t->channel);
    for (uint32_t b = 0; b < t->batch; ++b) {
        for (uint32_t c = 0; c < t->channel; ++c) {
            for (uint32_t h = 0; h < t->height; ++h) {
                for (uint32_t w = 0; w < t->width; ++w) {
                    const size_t original_indx = get_index_of_pixel(t, b, c, h, w);
                    const size_t after_indx = (size_t) b * (t->height * t->channel * t->width) +
                                              (size_t) h * (t->channel * t->width) +
                                              (size_t) w * t->channel + c;
                    res.data[after_indx] = t->data[original_indx];
                }
            }
        }
    }
    return res;
}

// ===============================

// =======> MAX-POOL_2D <=============
static Tensor maxPool(const Tensor *t, uint32_t pool_size, uint32_t stride) {
    const uint32_t new_h = (t->height - pool_size) / stride + 1;
    const uint32_t new_w = (t->width - pool_size) / stride + 1;
    const Tensor res = create_Tensor(t->batch, t->channel, new_h, new_w);
    for (uint32_t b = 0; b < t->batch; ++b) {
        for (uint32_t c = 0; c < t->channel; ++c) {
            for (uint32_t h = 0; h < new_h; ++h) {
                for (uint32_t w = 0; w < new_w; ++w) {
                    const uint32_t res_indx = get_index_of_pixel(&res, b, c, h, w);
                    float max_val = -INFINITY;
                    for (uint32_t i = 0; i < pool_size; ++i) {
                        for (uint32_t j = 0; j < pool_size; ++j) {
                            const uint32_t t_i = (h * stride) + i; //columna ten
                            const uint32_t t_j = (w * stride) + j; //row
                            const uint32_t t_index = get_index_of_pixel(t, b, c, t_i, t_j);
                            if (t->data[t_index] > max_val) {
                                max_val = t->data[t_index];
                            }
                        }
                    }
                    res.data[res_indx] = max_val;
                }
            }
        }
    }
    return res;
}

// ===============================

// ==========> RESIZE <===========
// yunet resize is asymmetric and algorithm is nearest neighbour with floor variant so first we make new tensor,
// and for every pixel we do simple operation old_tensor_id = floor(new_tensor_index/ scale)
// resize for channel and batches are left 1:1 hopefully...
// ===============================
static Tensor resize_nn_asymmetric(const Tensor *t, const uint32_t new_width, const uint32_t new_height) {
    const Tensor res = create_Tensor(t->batch, t->channel, new_height, new_width);
    const float scale_x = (float) new_width / (float) t->width;
    const float scale_y = (float) new_height / (float) t->height;
    for (uint32_t b = 0; b < t->batch; ++b) {
        for (uint32_t c = 0; c < t->channel; ++c) {
            for (uint32_t y = 0; y < new_height; ++y) {
                for (uint32_t x = 0; x < new_width; ++x) {
                    uint32_t old_y = (uint32_t) (y / scale_y);
                    uint32_t old_x = (uint32_t) (x / scale_x);

                    if (old_y >= t->height) old_y = t->height - 1;
                    if (old_x >= t->width) old_x = t->width - 1;

                    const size_t new_tensor_index = get_index_of_pixel(&res, b, c, y, x);
                    const size_t old_tensor_index = get_index_of_pixel(t, b, c, old_y, old_x);

                    res.data[new_tensor_index] = t->data[old_tensor_index];
                }
            }
        }
    }
    return res;
}

// ===============================

// ====> Batch Normalization <====
// ===============================

// ===========> PRelu <===========
static Tensor PRelu(Tensor *t, const Float_vector *slope) {
    const size_t planeSize = t->height * t->width;
    for (uint32_t b = 0; b < t->batch; ++b) {
        for (uint32_t c = 0; c < t->channel; ++c) {
            float s = slope->data[c];
            float *ptr = t->data + (b * t->channel + c) * planeSize;
            for (size_t i = 0; i < planeSize; ++i) {
                if (ptr[i] < 0.0f) ptr[i] *= s;
            }
        }
    }
    const Tensor res = *t;
    t->data = nullptr;
    t->batch = t->channel = t->height = t->width = 0;
    return res;
}

// ===============================
// ========> GEMM <==============
// GEMM: out[i] = bias[i] + sum_j(weight[i*in + j] * input[j])
// weight shape: [out_features, in_features], np. [128, 50176]
static Tensor GEMM(const Tensor *t, const Tensor *weight, const Float_vector *bias) {
    const uint32_t out_features = weight->batch;
    const uint32_t in_features = weight->channel;
    Tensor res = create_Tensor(1, out_features, 1, 1);
#pragma omp parallel for
    for (uint32_t i = 0; i < out_features; ++i) {
        const float *w_row = weight->data + i * in_features;
        float sum = bias && bias->data ? bias->data[i] : 0.0f;
        for (uint32_t j = 0; j < in_features; ++j) {
            sum += w_row[j] * t->data[j];
        }
        res.data[i] = sum;
    }
    return res;
}

// ===============================
// =======> Flatten <=============
// N,C,H,W -> N, C*H*W, 1, 1
static Tensor flatten(Tensor *t) {
    const uint32_t flat_size = t->channel * t->height * t->width;
    Tensor res;
    res.batch = t->batch;
    res.channel = flat_size;
    res.height = 1;
    res.width = 1;
    res.data = t->data;
    t->data = nullptr;
    t->batch = t->channel = t->height = t->width = 0;
    return res;
}

// ===============================

// =========> subtract Scalar <==========
static Tensor sub_scalar(Tensor *t, const float sub) {
    const size_t total_elements = (size_t) t->batch * t->channel * t->height * t->width;
    for (size_t i = 0; i < total_elements; ++i) {
        t->data[i] -= sub;
    }
    const Tensor res = *t;
    t->data = nullptr;
    t->batch = t->channel = t->height = t->width = 0;
    return res;
}

// ===============================

// ========> multiply scalar <===========
static Tensor mul_scalar(Tensor *t, const float mul) {
    const size_t total_elements = (size_t) t->batch * t->channel * t->height * t->width;
    for (size_t i = 0; i < total_elements; ++i) {
        t->data[i] *= mul;
    }
    const Tensor res = *t;
    t->data = nullptr;
    t->batch = t->channel = t->height = t->width = 0;
    return res;
}

// ===============================

// ==========> CONV <=============

static Tensor conv_1x1_x86(const Tensor *input, const Tensor *filter_tensor, const Float_vector *bias,
    const uint32_t stride, bool apply_relu) {
    const uint32_t out_channels = filter_tensor->batch; // number of filters
    const uint32_t in_channels = filter_tensor->channel; // filter Z coordinate
    if (input->channel != in_channels) {
        fprintf(stderr, "CRITICAL ERROR: 1x1 conv channel mismatch (%u vs %u)\n", input->channel, in_channels);
        exit(1);
    }
    const uint32_t out_h = (input->height - 1) / stride + 1;
    const uint32_t out_w = (input->width - 1) / stride + 1;
    const Tensor out = create_Tensor(input->batch, out_channels, out_h, out_w);

    const size_t out_channel_size = (size_t) out_h * out_w;
    const size_t input_channel_size = input->height * input->width;

    for (uint32_t b = 0; b < input->batch; ++b) {
        const float *in_b = input->data + b * in_channels * input_channel_size;
#pragma omp parallel for
        for (uint32_t c = 0; c < out_channels; ++c) {
            float *out_c_pointer = out.data + b * out_channels * out_channel_size + c * out_channel_size;
            const float bias_val = bias != NULL && bias->size > c ? bias->data[c] : 0.0f;
            const float *filter_pointer = filter_tensor->data + c * in_channels;
            for (uint32_t y = 0; y < out_h; ++y) {
                for (uint32_t x = 0; x < out_w; ++x) {
                    float sum = bias_val;
                    //pointer to value from input tensor
                    size_t p = (size_t)  y*stride * input->width + x*stride;
                    //go through every channel from input tensor
                    for (uint32_t ci = 0; ci < in_channels; ++ci) {
                        sum += filter_pointer[ci]* in_b[ci*input_channel_size + p];
                    }
                    if (apply_relu && sum < 0.0f) sum = 0.0f;
                    out_c_pointer[y * out_w + x] = sum;
                }
            }
        }
    }
    return out;
}
#if USE_NEON_OPTIMIZATION
static void conv1x1_scalar(const float *in_b, const float *w, const uint32_t c_in, const size_t in_plane,
                           const uint32_t in_w, const uint32_t out_w, const uint32_t stride,
                           const float bias_val, const bool relu,
                           float *out_plane, const size_t p_begin, const size_t p_end) {
    for (size_t p = p_begin; p < p_end; ++p) {
        const size_t src = (p / out_w) * stride * in_w + (p % out_w) * stride;
        float sum = bias_val;
        for (uint32_t ic = 0; ic < c_in; ++ic) sum += w[ic] * in_b[ic * in_plane + src];
        out_plane[p] = relu && sum < 0.0f ? 0.0f : sum;
    }
}
void conv1x1_arm_neon_block(const float *input_b, const float *weights,const float *biases,float* out_block, const bool apply_relu,
    const uint32_t channels_in, const size_t channel_size, const size_t p) {
   //saving 8 pixels on plane and 4 on channel parameterr (so 2 vectors on xy and 8vectors on xyz)
    float32x4_t acc[4][2];
    for (uint32_t i = 0; i < 4; ++i) {
        //load biases (bias is per channel)
        acc[i][0] = acc[i][1] =  vdupq_n_f32(biases[i]);
    }

    for (uint32_t c = 0; c < channels_in; ++c) {
        const float32x4_t x0 = vld1q_f32(input_b + channel_size*c + p);
        const float32x4_t x1 = vld1q_f32(input_b + channel_size*c + p + 4);
        for (uint32_t i = 0; i < 4; ++i) {
            //get kernel
            const float w = weights[(size_t)i*channels_in+c];
            // acc[i] += input*weight
#if defined(__aarch64__)
            acc[i][0] = vfmaq_n_f32(acc[i][0], x0, w);
            acc[i][1] = vfmaq_n_f32(acc[i][1], x1, w);
#else
            acc[i][0] = vmlaq_n_f32(acc[i][0], x0, w);
            acc[i][1] = vmlaq_n_f32(acc[i][1], x1, w);
#endif
        }
    }
    const float32x4_t zero = vdupq_n_f32(0.0f);
    for (int j = 0; j < 4; ++j) {
        if (apply_relu) {
            acc[j][0] = vmaxq_f32(acc[j][0], zero);
            acc[j][1] = vmaxq_f32(acc[j][1], zero);
        }
        //save to tensor
        vst1q_f32(out_block + j * channel_size + p, acc[j][0]);
        vst1q_f32(out_block + j * channel_size + p + 4, acc[j][1]);
    }
}
static Tensor conv_1x1_arm_neon(const Tensor *input, const Tensor *filter_tensor, const Float_vector *bias,
    const uint32_t stride, const bool apply_relu) {
    const uint32_t out_channels = filter_tensor->batch; // number of filters
    const uint32_t in_channels = filter_tensor->channel; // filter Z coordinate
    if (input->channel != in_channels) {
        fprintf(stderr, "CRITICAL ERROR: 1x1 conv channel mismatch (%u vs %u)\n", input->channel, in_channels);
        exit(1);
    }

    const uint32_t out_h = (input->height - 1) / stride + 1;
    const uint32_t out_w = (input->width - 1) / stride + 1;
    const Tensor out = create_Tensor(input->batch, out_channels, out_h, out_w);
    const size_t out_channel_size = (size_t) out_h * out_w;
    const size_t input_channel_size = input->height * input->width;
    const uint32_t n_blocks = (out_channels+3)/4;

    for (uint32_t b = 0; b < input->batch; ++b) {
        const float *in_b = input->data + b * in_channels * input_channel_size;
        float *out_b = out.data + b * out_channels * out_channel_size;
#pragma omp parallel for schedule(static)
        for (uint32_t block = 0; block < n_blocks; ++block) {
            //check if it has 4 channels or these are leftovers
            const uint32_t nof_channels = out_channels - block*4 <4 ? out_channels - block*4 : 4;
            float biases[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (uint32_t c = 0; c < nof_channels; ++c) {
                biases[c]= bias != NULL && bias->size > c + block*4 ? bias->data[c + block*4] : 0.0f;
            }
            const float *weights = filter_tensor->data +  block*4 * in_channels;
            float *out_block =out_b+ block*4 * out_channel_size;
            uint32_t p = 0;
            if (nof_channels == 4 && stride == 1) {
                for (; p+8 <=out_channel_size; p+=8) {
                    conv1x1_arm_neon_block(in_b,weights, biases,out_block,apply_relu,in_channels,out_channel_size,p);
                }
            }
            //leftovers
            for (uint32_t j = 0; j < nof_channels; ++j) {
                conv1x1_scalar(in_b, weights + (size_t) j * in_channels, in_channels, input_channel_size, input->width, out_w, stride,
                               biases[j], apply_relu, out_block + j * out_channel_size, p, out_channel_size);
            }

        }
    }
    return out;
}
#endif
    // classical conv
    // out size formula is same for height and width O= floor((I-K+2P)/S) + 1, where I is input size, K is kernel size,
    // p is padding and S is Stride
    // filter tensor params are [C_out, C_in, K_h, K_w] - c_out is number of channels on out tensor and C_in is channels _in
    static Tensor conv(const Tensor *input, const Tensor *filter_tensor, const Float_vector *bias, const uint32_t stride,
                       const uint32_t padding, bool apply_relu) {
        if (filter_tensor->width == 1 && filter_tensor->height == 1 && padding == 0) {
            #if USE_NEON_OPTIMIZATION
            return conv_1x1_arm_neon(input,filter_tensor,bias,stride,apply_relu);
            #else
            return conv_1x1_x86(input,filter_tensor,bias,stride,apply_relu);
            #endif
        }
        //more clean names
        const uint32_t out_channels = filter_tensor->batch; // number of filters
        const uint32_t in_channels = filter_tensor->channel; // filter Z coordinate
        const uint32_t kernel_h = filter_tensor->height; // filter Y coordinate
        const uint32_t kernel_w = filter_tensor->width; // filter X coordinate

        if (input->channel != in_channels) {
            fprintf(stderr, "CRITICAL ERROR: Input channels (%u) do not match weight in_channels (%u)!\n", input->channel,
                    in_channels);
            exit(1);
        }

        const uint32_t out_h = (input->height - kernel_h + 2 * padding) / stride + 1;
        const uint32_t out_w = (input->width - kernel_w + 2 * padding) / stride + 1;
        const Tensor out = create_Tensor(input->batch, out_channels, out_h, out_w);

        const size_t out_channel_size = (size_t) out_h * out_w;
        const size_t input_channel_size = input->height * input->width;

        for (uint32_t b = 0; b < input->batch; ++b) {
#pragma omp parallel for
            for (uint32_t c = 0; c < out_channels; ++c) {
                float *out_c_pointer = out.data + b * out_channels * out_channel_size + c * out_channel_size;
                const float bias_val = bias != NULL && bias->size > c ? bias->data[c] : 0.0f;
                const float *filter_pointer = filter_tensor->data + c * in_channels * kernel_h * kernel_w;

                for (uint32_t y = 0; y < out_h; ++y) {
                    for (uint32_t x = 0; x < out_w; ++x) {
                        float sum = bias_val;
                        const float *weight_pointer = filter_pointer;
                        // we go through every filter tensor and tensor has parameters [ic,kh,kw] b in filter tensor is number of tensors
                        for (uint32_t ic = 0; ic < in_channels; ++ic) {
                            const float *input_channel_ptr =
                                    input->data + b * in_channels * input_channel_size + (ic * input_channel_size);
                            for (uint32_t ky = 0; ky < kernel_h; ++ky) {
                                //if padding we skip (do not bother multiplying with 0)
                                const int32_t in_y = (y * stride) + ky - padding;
                                if (in_y < 0 || in_y >= (int32_t) input->height) {
                                    weight_pointer += kernel_w;
                                    continue;
                                }
                                for (uint32_t kx = 0; kx < kernel_w; ++kx) {
                                    const int32_t in_x = (x * stride) + kx - padding;
                                    //check if it is not padding (zeros)
                                    if (in_x >= 0 && in_x < (int32_t) input->width) {
                                        const size_t in_idx = in_y * input->width + in_x;
                                        sum += input_channel_ptr[in_idx] * *weight_pointer;
                                    }
                                    weight_pointer++;
                                }
                            }
                        }
                        if (apply_relu && sum < 0.0f) {
                            sum = 0.0f;
                        }
                        *out_c_pointer = sum;
                        out_c_pointer++;
                    }
                }
            }
        }
        return out;
    }
// ===============================

// =======> DepthWise Conv <======
static Tensor depthwise_conv2D(const Tensor *input, const Tensor *filter_tensor, const Float_vector *bias,
                               const uint32_t stride,
                               const uint32_t padding, bool apply_relu) {
    // In Depthwise conv weights parameters are [number of channels, 1, kernel_h,kernel_w]
    const uint32_t channels = filter_tensor->batch; // number of filters
    const uint32_t kernel_h = filter_tensor->height; // filter Y coordinate
    const uint32_t kernel_w = filter_tensor->width; // filter X coordinate

    if (input->channel != channels) {
        fprintf(stderr, "CRITICAL ERROR: Input channels (%u) do not match weight filters (%u)!\n", input->channel,
                channels);
        exit(1);
    }

    const uint32_t out_h = (input->height - kernel_h + 2 * padding) / stride + 1;
    const uint32_t out_w = (input->width - kernel_w + 2 * padding) / stride + 1;
    const Tensor out = create_Tensor(input->batch, channels, out_h, out_w);

    const size_t input_channel_size = input->height * input->width;
    const size_t filter_size = kernel_h * kernel_w;
    const size_t out_channel_size = (size_t) out_h * out_w;

    for (uint32_t b = 0; b < input->batch; ++b) {
#pragma omp parallel for
        for (uint32_t c = 0; c < channels; ++c) {
            float *out_c_pointer = out.data + b * channels * out_channel_size + c * out_channel_size;
            const float bias_val = bias != NULL && bias->size > c ? bias->data[c] : 0.0f;
            const float *filter_base_ptr = filter_tensor->data + c * filter_size;
            const float *input_channel_ptr = input->data + b * channels * input_channel_size + c * input_channel_size;

            for (uint32_t y = 0; y < out_h; ++y) {
                for (uint32_t x = 0; x < out_w; ++x) {
                    float sum = bias_val;
                    const float *w_ptr = filter_base_ptr;
                    // we go through every filter tensor (2 dimensions not 3 like standard conv [kw,kh]
                    // b in filter tensor is number of tensor
                    for (uint32_t ky = 0; ky < kernel_h; ++ky) {
                        const int32_t in_y = y * stride + ky - padding;
                        if (in_y < 0 || in_y >= (int32_t) input->height) {
                            w_ptr += kernel_w;
                            continue;
                        }
                        for (uint32_t kx = 0; kx < kernel_w; ++kx) {
                            //calculate parameters of input tensor
                            const int32_t in_x = x * stride + kx - padding;
                            //check if it is not padding (zeros)
                            if (in_x >= 0 && in_x < (int32_t) input->width) {
                                const size_t input_indx_x = in_y * input->width + in_x;
                                sum += input_channel_ptr[input_indx_x] * *w_ptr;
                            }
                            w_ptr++;
                        }
                    }
                    if (apply_relu && sum < 0.0f) {
                        sum = 0.0f;
                    }

                    *out_c_pointer = sum;
                    out_c_pointer++;
                }
            }
        }
    }
    return out;
}
// ===============================


// ===========>  FORWARD PASS <==============
typedef enum {
    LAYER_CONV,
    LAYER_DEPTHWISE_CONV,
    LAYER_MAXPOOL,
    LAYER_RESIZE,
    LAYER_TRANSPOSE,
    LAYER_ADD,
    LAYER_RESHAPE,
    LAYER_SIGMOID,
    LAYER_RELU,
    LAYER_PRELU,
    LAYER_FLATTEN,
    LAYER_GEMM,
    LAYER_SUB_SCALAR,
    LAYER_MUL_SCALAR,
} LayerType;

//what .cfg file can have (for more check build_nn_graph.py)
typedef struct {
    LayerType type;
    int32_t id;

    //indexes of input neurons
    //in yunet only neuron ADD has 2 input neurons :3
    int32_t input1_idx;
    int32_t input2_idx;

    // kernels sizes
    uint32_t kernel_h;
    uint32_t kernel_w;

    uint32_t stride;
    uint32_t padding;
    //optimization for conv - conv+relu simultaneously
    bool apply_relu;
    float scalar_val;

    // Dimensions for Reshape / Resize
    uint32_t out_n, out_c, out_h, out_w;


    // weights for conv layers
    Tensor weights;
    Float_vector bias;

    // how many times neuron is used as input
    int32_t ref_count;
    char out_name[32]; // e.g. "cls_8", "bbox_16", or ""
} Layer;


typedef enum {
    PLACE_NEW_BLOCK, // layer writes its result to a fresh block (conv, depthwise_conv...)
    PLACE_IN_PLACE, // layer is in place and only 1 input layer ( Sigmoid, reshape,flateen...)
    PLACE_COPY_THEN_IN_PLACE // in-place op, but input is shared/external: copy it into a new block first
} Placement;

typedef struct {
    bool valid;
    uint32_t input_shape[4];
    float *arena;
    size_t arena_floats;

    // information about every layer
    size_t *offset; // its "address" in memory arena
    size_t *block_size; // size of reserved block for this layer in arena in floats (rounded to 64B)
    uint32_t (*shape)[4]; // per layer n,c,h,w
    Placement *placement; // type of layer (difference in savings in place or not in place basicly)
} MemoryPlan;

typedef struct {
    Layer *layers;
    size_t num_layers;
    MemoryPlan plan;
} Network;

typedef struct {
    char name[32]; // "cls_8", "bbox_16",   "fc1"
    Tensor tensor;
} OutputTensor;

// for example: yunet has 12 outputs and sface has 1 output
typedef struct {
    OutputTensor *outputs;
    size_t count;
} NetworkOutputs;

static void free_network_outputs(NetworkOutputs *outs) {
    for (size_t i = 0; i < outs->count; ++i) {
        free_tensor(&outs->outputs[i].tensor);
    }
    if (outs->outputs != NULL) {
        free(outs->outputs);
        outs->outputs = nullptr;
    }
    outs->count = 0;
}

static void free_memory_plan(MemoryPlan *p) {
    free_aligned(p->arena);
    free(p->offset);
    free(p->block_size);
    free(p->shape);
    free(p->placement);
    memset(p, 0, sizeof(*p));
}

static void free_network(Network *net) {
    free_memory_plan(&net->plan);
    for (size_t i = 0; i < net->num_layers; ++i) {
        if (net->layers[i].type == LAYER_CONV ||
            net->layers[i].type == LAYER_DEPTHWISE_CONV ||
            net->layers[i].type == LAYER_GEMM) {
            free_tensor(&net->layers[i].weights);
            vec_free(&net->layers[i].bias);
        } else if (net->layers[i].type == LAYER_PRELU) {
            vec_free(&net->layers[i].bias);
        }
    }
    if (net->layers) {
        free(net->layers);
        net->layers = nullptr;
    }
    net->num_layers = 0;
}

static Tensor load_weights(const char *filepath, const uint32_t n, const uint32_t c, const uint32_t h,
                           const uint32_t w) {
    const Tensor t = create_Tensor(n, c, h, w);
    FILE *f = fopen(filepath, "rb");
    if (!f) {
        fprintf(stderr, "CRITICAL ERROR: Cannot open weight file %s\n", filepath);
        exit(1);
    }
    const size_t total_floats = (size_t) n * c * h * w;
    const size_t read_count = fread(t.data, sizeof(float), total_floats, f);
    if (read_count != total_floats) {
        fprintf(stderr, "ERROR: Expected %zu floats in %s, read %zu\n", total_floats, filepath, read_count);
    }
    fclose(f);
    return t;
}

static void load_bias(const char *filepath, Float_vector *vec, uint32_t size) {
    vec_init(vec, size);
    FILE *f = fopen(filepath, "rb");
    if (!f) {
        fprintf(stderr, "CRITICAL ERROR: Cannot open bias file %s\n", filepath);
        exit(1);
    }
    const size_t read_count = fread(vec->data, sizeof(float), size, f);
    if (read_count != size) {
        fprintf(stderr, "ERROR: Expected %u bias floats in %s, read %zu\n", size, filepath, read_count);
    }
    vec->size = size;
    fclose(f);
}

static Network load_network(const char *cfg_path, const char *weights_dir) {
    // loading data
    FILE *f = fopen(cfg_path, "r");
    char final_weights_dir[256];
    strncpy(final_weights_dir, weights_dir, sizeof(final_weights_dir));

    if (!f) {
        char fallback_cfg[512];
        snprintf(fallback_cfg, sizeof(fallback_cfg), "../%s", cfg_path);
        f = fopen(fallback_cfg, "r");
        if (f) {
            snprintf(final_weights_dir, sizeof(final_weights_dir), "../%s", weights_dir);
        }
    }

    if (!f) {
        fprintf(stderr, "CRITICAL ERROR: Cannot open cfg file %s (also tried ../%s)\n", cfg_path, cfg_path);
        exit(1);
    }

    size_t num_layers = 0;
    char line[512];
    while (fgets(line, sizeof(line), f)) {
        if (strlen(line) > 3) num_layers++;
    }
    //reset pointer
    rewind(f);

    Network net;
    net.num_layers = num_layers;
    net.layers = (Layer *) malloc(num_layers * sizeof(Layer));
    memset(net.layers, 0, num_layers * sizeof(Layer));
    memset(&net.plan, 0, sizeof(net.plan));

    size_t idx = 0;
    while (fgets(line, sizeof(line), f) && idx < num_layers) {
        if (strlen(line) <= 3) continue;

        Layer *l = &net.layers[idx];
        l->input1_idx = -1;
        l->input2_idx = -1;

        char type_str[32];
        sscanf(line, "%d %31s", &l->id, type_str);

        if (strcmp(type_str, "CONV") == 0) l->type = LAYER_CONV;
        else if (strcmp(type_str, "DEPTHWISE") == 0) l->type = LAYER_DEPTHWISE_CONV;
        else if (strcmp(type_str, "MAXPOOL") == 0) l->type = LAYER_MAXPOOL;
        else if (strcmp(type_str, "RESIZE") == 0) l->type = LAYER_RESIZE;
        else if (strcmp(type_str, "ADD") == 0) l->type = LAYER_ADD;
        else if (strcmp(type_str, "TRANSPOSE") == 0) l->type = LAYER_TRANSPOSE;
        else if (strcmp(type_str, "RESHAPE") == 0) l->type = LAYER_RESHAPE;
        else if (strcmp(type_str, "SIGMOID") == 0) l->type = LAYER_SIGMOID;
        else if (strcmp(type_str, "RELU") == 0) l->type = LAYER_RELU;
        else if (strcmp(type_str, "PRELU") == 0) l->type = LAYER_PRELU;
        else if (strcmp(type_str, "FLATTEN") == 0) l->type = LAYER_FLATTEN;
        else if (strcmp(type_str, "GEMM") == 0) l->type = LAYER_GEMM;
        else if (strcmp(type_str, "SUB_SCALAR") == 0) l->type = LAYER_SUB_SCALAR;
        else if (strcmp(type_str, "MUL_SCALAR") == 0) l->type = LAYER_MUL_SCALAR;

        char *p;
        if ((p = strstr(line, "inputs="))) {
            char in_str[64];
            sscanf(p + 7, "%63s", in_str);
            if (strchr(in_str, ',')) {
                sscanf(in_str, "%d,%d", &l->input1_idx, &l->input2_idx);
            } else {
                sscanf(in_str, "%d", &l->input1_idx);
            }
        }
        if ((p = strstr(line, "scalar="))) sscanf(p + 7, "%f", &l->scalar_val);
        if ((p = strstr(line, "stride="))) sscanf(p + 7, "%u", &l->stride);
        if ((p = strstr(line, "pad="))) sscanf(p + 4, "%u", &l->padding);
        int relu_int = 0;
        if ((p = strstr(line, "relu="))) {
            sscanf(p + 5, "%d", &relu_int);
            l->apply_relu = (relu_int == 1);
        }
        if ((p = strstr(line, "kernel="))) {
            sscanf(p + 7, "%u", &l->kernel_h);
            l->kernel_w = l->kernel_h;
        }
        if ((p = strstr(line, "ref_count="))) sscanf(p + 10, "%d", &l->ref_count);
        if ((p = strstr(line, "out_name="))) sscanf(p + 9, "%31s", l->out_name);

        if ((p = strstr(line, "out_shape="))) {
            char s_buf[64];
            sscanf(p + 10, "%63s", s_buf);
            uint32_t d1 = 1, d2 = 1, d3 = 1, d4 = 1;
            const int count = sscanf(s_buf, "%u,%u,%u,%u", &d1, &d2, &d3, &d4);
            if (count == 4) {
                l->out_n = d1;
                l->out_c = d2;
                l->out_h = d3;
                l->out_w = d4;
            } else if (count == 3) {
                l->out_n = d1;
                l->out_c = 1;
                l->out_h = d2;
                l->out_w = d3;
            }
        }

        if (l->type == LAYER_CONV || l->type == LAYER_DEPTHWISE_CONV || l->type == LAYER_GEMM) {
            char w_file[128] = {0};
            char b_file[128] = {0};
            if ((p = strstr(line, "weights="))) sscanf(p + 8, "%127s", w_file);
            if ((p = strstr(line, "bias="))) sscanf(p + 5, "%127s", b_file);

            const char *ws = strstr(line, "w_shape=");
            if (ws && strcmp(w_file, "NULL") != 0) {
                uint32_t wn, wc, wh, ww;
                sscanf(ws + 8, "%u,%u,%u,%u", &wn, &wc, &wh, &ww);
                char path[256];
                snprintf(path, sizeof(path), "%s/%s", final_weights_dir, w_file);
                l->weights = load_weights(path, wn, wc, wh, ww);
            }

            if (strcmp(b_file, "NULL") != 0) {
                char path[256];
                snprintf(path, sizeof(path), "%s/%s", final_weights_dir, b_file);
                load_bias(path, &l->bias, l->weights.batch);
            }
        }
        if (l->type == LAYER_PRELU) {
            char b_file[128] = {0};
            uint32_t slope_len = 0;
            if ((p = strstr(line, "bias="))) sscanf(p + 5, "%127s", b_file);
            if ((p = strstr(line, "slope_len="))) sscanf(p + 10, "%u", &slope_len);
            if (slope_len > 0 && strcmp(b_file, "NULL") != 0) {
                char path[256];
                snprintf(path, sizeof(path), "%s/%s", final_weights_dir, b_file);
                load_bias(path, &l->bias, slope_len);
            }
        }
        idx++;
    }
    fclose(f);
    return net;
}

static bool is_in_place_type(const LayerType t) {
    return t == LAYER_RESHAPE || t == LAYER_SIGMOID || t == LAYER_RELU || t == LAYER_PRELU ||
           t == LAYER_FLATTEN || t == LAYER_SUB_SCALAR || t == LAYER_MUL_SCALAR;
}

static void infer_output_shape(const Layer *l, const uint32_t in[4], uint32_t out[4]) {
    switch (l->type) {
        case LAYER_CONV:
        case LAYER_DEPTHWISE_CONV:
            out[0] = in[0];
            out[1] = l->weights.batch;
            out[2] = (in[2] - l->weights.height + 2 * l->padding) / l->stride + 1;
            out[3] = (in[3] - l->weights.width + 2 * l->padding) / l->stride + 1;
            break;
        case LAYER_MAXPOOL:
            out[0] = in[0];
            out[1] = in[1];
            out[2] = (in[2] - l->kernel_h) / l->stride + 1;
            out[3] = (in[3] - l->kernel_h) / l->stride + 1;
            break;
        case LAYER_RESIZE:
            out[0] = in[0];
            out[1] = in[1];
            out[2] = l->out_h;
            out[3] = l->out_w;
            break;
        case LAYER_TRANSPOSE: // nchw -> nhwc
            out[0] = in[0];
            out[1] = in[2];
            out[2] = in[3];
            out[3] = in[1];
            break;
        case LAYER_RESHAPE:
            out[0] = l->out_n;
            out[1] = l->out_c;
            out[2] = l->out_h;
            out[3] = l->out_w;
            break;
        case LAYER_FLATTEN:
            out[0] = in[0];
            out[1] = in[1] * in[2] * in[3];
            out[2] = out[3] = 1;
            break;
        case LAYER_GEMM:
            out[0] = 1;
            out[1] = l->weights.batch;
            out[2] = out[3] = 1;
            break;
        default: // add, sigmoid, relu, prelu, sub/mul scalar keep the shape
            memcpy(out, in, 4 * sizeof(uint32_t));
            break;
    }
}

static size_t shape_elements(const uint32_t s[4]) {
    return (size_t) s[0] * s[1] * s[2] * s[3];
}

// Dry run: walk the graph in execution order, simulating allocations and frees (ref_count -> 0 frees a block)
// for every layer in order as in cfg files remember where is their place in memory arena and everyyhing about them
// so there won't be any playing with memory in forward pass
static void plan_memory(Network *net, const Tensor *input) {
    MemoryPlan *p = &net->plan;
    free_memory_plan(p);
    const size_t nof_layers = net->num_layers;
    p->offset = (size_t *) malloc(nof_layers * sizeof(size_t));
    p->block_size = (size_t *) malloc(nof_layers * sizeof(size_t));
    p->shape = malloc(nof_layers * sizeof(*p->shape));
    p->placement = (Placement *) malloc(nof_layers * sizeof(Placement));
    int32_t *live_refs = (int32_t *) malloc(nof_layers * sizeof(int32_t));
    if (!p->offset || !p->block_size || !p->shape || !p->placement || !live_refs) {
        fprintf(stderr, "CRITICAL ERROR: no memory for the memory plan\n");
        exit(1);
    }
    p->input_shape[0] = input->batch;
    p->input_shape[1] = input->channel;
    p->input_shape[2] = input->height;
    p->input_shape[3] = input->width;

    ArenaPlanner planner;
    arena_planner_init(&planner);
    //save number of references for every layer
    for (size_t i = 0; i < nof_layers; ++i) live_refs[i] = net->layers[i].ref_count;

    //go thourgh every layer
    for (size_t i = 0; i < nof_layers; ++i) {
        const Layer *l = &net->layers[i];
        const uint32_t *in_shape = l->input1_idx == -1 ? p->input_shape : p->shape[l->input1_idx];
        infer_output_shape(l, in_shape, p->shape[i]);
        //if in place and only one reference
        if (is_in_place_type(l->type) && l->input1_idx != -1 && net->layers[l->input1_idx].ref_count == 1) {
            p->placement[i] = PLACE_IN_PLACE;
            p->offset[i] = p->offset[l->input1_idx];
            p->block_size[i] = p->block_size[l->input1_idx];
        } else {
            p->placement[i] = is_in_place_type(l->type) ? PLACE_COPY_THEN_IN_PLACE : PLACE_NEW_BLOCK;
            p->block_size[i] = arena_round_up(shape_elements(p->shape[i]));
            p->offset[i] = arena_plan_alloc(&planner, p->block_size[i]);
        }

        // output is allocated before inputs are released, if live_refs == 0 relese space in arena
        const int32_t inputs[2] = {l->input1_idx, l->input2_idx};
        for (int k = 0; k < 2; ++k) {
            const int32_t idx = inputs[k];
            if (idx < 0) continue;
            live_refs[idx]--;
            const bool block_moved_to_output = k == 0 && p->placement[i] == PLACE_IN_PLACE;
            if (live_refs[idx] == 0 && !block_moved_to_output) {
                arena_plan_release(&planner, p->offset[idx], p->block_size[idx]);
            }
        }
    }

    p->arena_floats = planner.peak;
    p->arena = (float *) allocate_aligned(64, (planner.peak ? planner.peak : 1) * sizeof(float));
    if (!p->arena) {
        fprintf(stderr, "CRITICAL ERROR: no memory for the tensor arena\n");
        exit(1);
    }
    p->valid = true;
    arena_planner_free(&planner);
    free(live_refs);
}

static void print_memory_plan(const char *name, const Network *net) {
    size_t no_reuse = 0;
    for (size_t i = 0; i < net->num_layers; ++i) {
        if (net->plan.placement[i] != PLACE_IN_PLACE) no_reuse += net->plan.block_size[i];
    }
    printf("[*] %s arena: %.2f MB (without reuse: %.2f MB)\n", name,
           net->plan.arena_floats * sizeof(float) / 1048576.0, no_reuse * sizeof(float) / 1048576.0);
}

static NetworkOutputs forward_network(Network *net, const Tensor *input) {
    MemoryPlan *plan = &net->plan;
    if (!plan->valid || plan->input_shape[0] != input->batch || plan->input_shape[1] != input->channel ||
        plan->input_shape[2] != input->height || plan->input_shape[3] != input->width) {
        plan_memory(net, input);
    }

    Tensor *outputs = malloc(net->num_layers * sizeof(Tensor));
    if (!outputs) {
        fprintf(stderr, "CRITICAL ERROR: Memory allocation failed for outputs array\n");
        exit(1);
    }

    for (size_t i = 0; i < net->num_layers; ++i) {
        const Layer *layer = &net->layers[i];
        float *dst = plan->arena + plan->offset[i];
        //check if it is input layer
        Tensor *in1 = layer->input1_idx == -1 ? (Tensor *) input : &outputs[layer->input1_idx];
        const Tensor *in2 = layer->input2_idx != -1 ? &outputs[layer->input2_idx] : nullptr;

        Tensor copy;
        if (plan->placement[i] == PLACE_COPY_THEN_IN_PLACE) {
            copy = *in1;
            copy.data = dst;
            memcpy(dst, in1->data, shape_elements(plan->shape[i]) * sizeof(float));
            in1 = &copy;
        }
        if (plan->placement[i] == PLACE_NEW_BLOCK) g_next_output_buffer = dst;

        switch (layer->type) {
            case LAYER_CONV:
                outputs[i] = conv(in1, &layer->weights, &layer->bias, layer->stride, layer->padding, layer->apply_relu);
                break;
            case LAYER_DEPTHWISE_CONV:
                outputs[i] = depthwise_conv2D(in1, &layer->weights, &layer->bias, layer->stride, layer->padding,
                                              layer->apply_relu);
                break;
            case LAYER_MAXPOOL:
                outputs[i] = maxPool(in1, layer->kernel_h, layer->stride);
                break;
            case LAYER_RESIZE:
                outputs[i] = resize_nn_asymmetric(in1, layer->out_w, layer->out_h);
                break;
            case LAYER_ADD:
                outputs[i] = add_tensors(in1, in2);
                break;
            case LAYER_TRANSPOSE:
                outputs[i] = transpose(in1);
                break;
            case LAYER_RESHAPE:
                outputs[i] = reshape(in1, layer->out_n, layer->out_c, layer->out_h, layer->out_w);
                break;
            case LAYER_SIGMOID:
                outputs[i] = sigmoid(in1);
                break;
            case LAYER_RELU:
                outputs[i] = relu(in1);
                break;
            case LAYER_PRELU:
                outputs[i] = PRelu(in1, &layer->bias);
                break;
            case LAYER_FLATTEN:
                outputs[i] = flatten(in1);
                break;
            case LAYER_GEMM:
                outputs[i] = GEMM(in1, (Tensor *) &layer->weights, (Float_vector *) &layer->bias);
                break;
            case LAYER_SUB_SCALAR:
                outputs[i] = sub_scalar(in1, layer->scalar_val);
                break;
            case LAYER_MUL_SCALAR:
                outputs[i] = mul_scalar(in1, layer->scalar_val);
                break;
            default:
                fprintf(stderr, "CRITICAL ERROR: Unsupported layer type %d at index %zu\n", layer->type, i);
                exit(1);
        }
        g_next_output_buffer = NULL;
        // ops are written against the planned shapes: catch any mismatch before it corrupts the arena
        if (outputs[i].data != dst || outputs[i].batch != plan->shape[i][0] ||
            outputs[i].channel != plan->shape[i][1] || outputs[i].height != plan->shape[i][2] ||
            outputs[i].width != plan->shape[i][3]) {
            fprintf(stderr, "CRITICAL ERROR: layer %zu output does not match the memory plan\n", i);
            exit(1);
        }
    }
    size_t out_count = 0;
    for (size_t i = 0; i < net->num_layers; ++i) {
        if (net->layers[i].ref_count == 0) {
            out_count++;
        }
    }

    NetworkOutputs net_out;
    net_out.count = out_count;
    net_out.outputs = (OutputTensor *) malloc(out_count * sizeof(OutputTensor));

    // the arena is reused by the next forward pass, so results are copied out (they are tiny)
    size_t out_idx = 0;
    for (size_t i = 0; i < net->num_layers; ++i) {
        if (net->layers[i].ref_count == 0) {
            const Tensor *src = &outputs[i];
            strncpy(net_out.outputs[out_idx].name, net->layers[i].out_name, 31);
            net_out.outputs[out_idx].name[31] = '\0';
            net_out.outputs[out_idx].tensor = create_Tensor(src->batch, src->channel, src->height, src->width);
            memcpy(net_out.outputs[out_idx].tensor.data, src->data, shape_elements(plan->shape[i]) * sizeof(float));
            out_idx++;
        }
    }

    free(outputs);
    return net_out;
}

// ==================> Face objects <============
typedef struct {
    float x, y, w, h; // [x,y,width,height] of bbox (x y are center of bbox not lef top corner)
    float landmarks[10]; // [x1,y2  x2,y2...] 5 face point left\right eye, nose , left/right side of mouth
    float confidence; //result of cls*obj (confidence there is a face * quality of bounding box)
    bool isRemoved; //true after nms
} Face;

typedef struct {
    Face *faces;
    size_t size;
    size_t capacity;
} FaceVector;

static void face_vec_init(FaceVector *v, const size_t init_capacity) {
    v->size = 0;
    v->capacity = (init_capacity > 0) ? init_capacity : 16;
    v->faces = (Face *) malloc(v->capacity * sizeof(Face));
    if (v->faces == NULL) {
        fprintf(stderr, "ERROR: WRONG FACE VECTOR ALLOCATION\n");
        exit(1);
    }
}

static void face_vec_push(FaceVector *v, Face f) {
    if (v->size == v->capacity) {
        v->capacity *= 2;
        Face *new_faces = (Face *) realloc(v->faces, v->capacity * sizeof(Face));
        if (new_faces == NULL) {
            fprintf(stderr, "ERROR: WRONG FACE VECTOR ALLOCATION\n");
            exit(1);
        }
        v->faces = new_faces;
    }
    v->faces[v->size] = f;
    ++v->size;
}

static void face_vec_free(FaceVector *v) {
    if (v->faces != NULL) {
        free(v->faces);
        v->faces = nullptr;
    }
    v->capacity = 0;
    v->size = 0;
}

static Tensor *find_output_tensor(const NetworkOutputs *outs, const char *name) {
    for (size_t k = 0; k < outs->count; ++k) {
        if (strcmp(outs->outputs[k].name, name) == 0) {
            return &outs->outputs[k].tensor;
        }
    }
    return nullptr;
}

// ========> Yunet Decoding <============
static void decode_yunet(const NetworkOutputs *outs, FaceVector *faces,
                         const uint32_t input_height, const uint32_t input_width, const float score_treshold) {
    uint32_t strides[3] = {8, 16, 32};
    const float score_tresh_sq = score_treshold * score_treshold;

    for (int s = 0; s < 3; ++s) {
        const uint32_t stride = strides[s];
        char cls_name[16], obj_name[16], bbox_name[16], kps_name[16];
        snprintf(cls_name, sizeof(cls_name), "cls_%u", stride);
        snprintf(obj_name, sizeof(obj_name), "obj_%u", stride);
        snprintf(bbox_name, sizeof(bbox_name), "bbox_%u", stride);
        snprintf(kps_name, sizeof(kps_name), "kps_%u", stride);

        //GET OUTPUT FOR EVERY STRIDE
        const Tensor *cls_t = find_output_tensor(outs, cls_name);
        const Tensor *obj_t = find_output_tensor(outs, obj_name);
        const Tensor *bbox_t = find_output_tensor(outs, bbox_name);
        const Tensor *kps_t = find_output_tensor(outs, kps_name);

        if (!cls_t || !obj_t || !bbox_t || !kps_t) {
            fprintf(stderr, "WARNING: Missing heads for stride %u\n", stride);
            continue;
        }
        // how many potential faces for every stride
        const uint32_t columns = input_width / stride;
        const uint32_t rows = input_height / stride;
        const float *cls_ptr = cls_t->data;
        const float *obj_ptr = obj_t->data;
        const float *bbox_ptr = bbox_t->data;
        const float *kps_ptr = kps_t->data;

        for (uint32_t r = 0; r < rows; ++r) {
            for (uint32_t c = 0; c < columns; ++c) {
                size_t indx = r * columns + c;

                float cls = cls_ptr[indx];
                if (cls < score_tresh_sq) continue;
                if (cls > 1.0f)cls = 1.0f;

                float obj = obj_ptr[indx];
                if (obj <= 0.0f) continue;
                if (obj > 1.0f) obj = 1.0f;


                const float scr = cls * obj;
                if (scr < score_tresh_sq) continue;

                const float score = sqrtf(scr);

                //decode bbox (every bbox has 4 parameters)
                const float *b = &bbox_ptr[indx * 4];
                const float center_x = ((float) c + b[0]) * (float) stride;
                const float center_y = ((float) r + b[1]) * (float) stride;
                //remember that r and c are indexes of these small squares
                const float w = expf(b[2]) * (float) stride;
                const float h = expf(b[3]) * (float) stride;

                Face face;
                face.confidence = score;
                face.x = center_x - w * 0.5f;
                face.y = center_y - h * 0.5f;
                face.w = w;
                face.h = h;
                face.isRemoved = false;

                //decode landmarks
                const float *kps = &kps_ptr[indx * 10];
                for (uint32_t k = 0; k < 5; ++k) {
                    face.landmarks[k * 2] = (kps[k * 2] + (float) c) * (float) stride;
                    face.landmarks[k * 2 + 1] = (kps[k * 2 + 1] + (float) r) * (float) stride;
                }
                face_vec_push(faces, face);
            }
        }
    }
}

// ============> NMS - leave only real faces with the highest possibility <========
//calculate how much lider's bounding box is in this "b" bounding box if more than threshold it is removed, if not it is other face
static float calculate_iou(const Face *a, const Face *b) {
    // get union area of 2 possible faces
    const float x1 = a->x > b->x ? a->x : b->x;
    const float y1 = a->y > b->y ? a->y : b->y;
    const float x2 = a->x + a->w < b->x + b->w ? a->x + a->w : b->x + b->w;
    const float y2 = a->y + a->h < b->y + b->h ? a->y + a->h : b->y + b->h;
    const float inter_w = x2 - x1;
    const float inter_h = y2 - y1;
    if (inter_w <= 0.0f || inter_h <= 0.0f) return 0.0f;

    const float inter_area = inter_w * inter_h;
    const float union_area = a->w * a->h + b->w * b->h - inter_area;

    return union_area > 0.0f ? inter_area / union_area : 0.0f;
}

static int compare_faces_desc(const void *a, const void *b) {
    const Face *fa = (const Face *) a;
    const Face *fb = (const Face *) b;
    if (fb->confidence > fa->confidence) return 1;
    if (fb->confidence < fa->confidence) return -1;
    return 0;
}

static void nms(FaceVector *faces_vector, const float nms_thresh) {
    if (faces_vector->size <= 1) return;
    qsort(faces_vector->faces, faces_vector->size, sizeof(Face), compare_faces_desc);

    for (size_t i = 0; i < faces_vector->size; ++i) {
        if (faces_vector->faces[i].isRemoved) continue;
        for (size_t j = i + 1; j < faces_vector->size; ++j) {
            if (faces_vector->faces[j].isRemoved) continue;
            if (calculate_iou(&faces_vector->faces[i], &faces_vector->faces[j]) > nms_thresh) {
                faces_vector->faces[j].isRemoved = true;
            }
        }
    }
    //compact vector
    size_t write_idx = 0;
    for (size_t i = 0; i < faces_vector->size; ++i) {
        if (!faces_vector->faces[i].isRemoved) {
            if (write_idx != i) {
                faces_vector->faces[write_idx] = faces_vector->faces[i];
            }
            write_idx++;
        }
    }
    faces_vector->size = write_idx;
}

// =============> Face Alignment - Kabsh-Umeyama Algorithm <===============
static const float REFERENCE_FACIAL_POINTS[5][2] = {
    {38.2946f, 51.6963f}, // left eye
    {73.5318f, 51.6963f}, // right eye
    {55.9020f, 71.7366f}, // nose
    {41.5493f, 92.3655f}, // left mouth
    {70.7299f, 92.3655f} // right mouth
};

typedef struct {
    float m[2][3];
} AffineMatrix_2x3;

static AffineMatrix_2x3 calculate_affine_matrix(const float src_landmarks[10]) {
    // calculate centroids
    float src_mean_x = 0.0f, src_mean_y = 0.0f;
    float dst_mean_x = 0.0f, dst_mean_y = 0.0f;
    for (int i = 0; i < 5; ++i) {
        src_mean_x += src_landmarks[i * 2 + 0];
        src_mean_y += src_landmarks[i * 2 + 1];
        dst_mean_x += REFERENCE_FACIAL_POINTS[i][0];
        dst_mean_y += REFERENCE_FACIAL_POINTS[i][1];
    }
    src_mean_x /= 5.0f;
    src_mean_y /= 5.0f;
    dst_mean_x /= 5.0f;
    dst_mean_y /= 5.0f;

    // Variance and cross-Variance
    float var_x = 0.0f; // source variance
    float A_dot = 0.0f; // scalar of source and dest
    float B_dot = 0.0f; // vector of source and dest

    for (int i = 0; i < 5; ++i) {
        const float sx = src_landmarks[i * 2 + 0] - src_mean_x;
        const float sy = src_landmarks[i * 2 + 1] - src_mean_y;
        const float dx = REFERENCE_FACIAL_POINTS[i][0] - dst_mean_x;
        const float dy = REFERENCE_FACIAL_POINTS[i][1] - dst_mean_y;

        var_x += sx * sx + sy * sy;
        A_dot += dx * sx + dy * sy;
        B_dot += dy * sx - dx * sy;
    }
    if (var_x < 1e-6f) var_x = 1e-6f;

    const float a = A_dot / var_x;
    const float b = B_dot / var_x;
    const float tx = dst_mean_x - (a * src_mean_x - b * src_mean_y);
    const float ty = dst_mean_y - (b * src_mean_x + a * src_mean_y);

    AffineMatrix_2x3 M;
    M.m[0][0] = a;
    M.m[0][1] = -b;
    M.m[0][2] = tx;
    M.m[1][0] = b;
    M.m[1][1] = a;
    M.m[1][2] = ty;
    return M;
}

// Warp Affine
static Tensor align_crop_face(const unsigned char *src_img, const int img_w, const int img_h, float src_landmarks[10]) {
    //create input tensor for sFace
    constexpr uint32_t out_w = 112;
    constexpr uint32_t out_h = 112;
    const Tensor aligned = create_Tensor(1, 3, out_h, out_w);
    constexpr size_t plane_size = (size_t) out_h * out_w;
    // M = |a -b tx|
    //     |b  a ty|
    const AffineMatrix_2x3 M = calculate_affine_matrix(src_landmarks);
    const float a = M.m[0][0];
    const float b = M.m[1][0];
    const float tx = M.m[0][2];
    const float ty = M.m[1][2];
    //calculate determinant
    float det = a * a + b * b;
    if (det < 1e-8f) det = 1e-8f;
    // u = a*x - b*y + tx   v = b*x - a*x + ty
    // we know u and v so we want to get x and y
    // x = (a * (u -tx) + b * (v-ty))/det   y = (-b * (u -tx) + a * (v -ty)) / det
    for (uint32_t v = 0; v < out_h; ++v) {
        for (uint32_t u = 0; u < out_w; ++u) {
            //inverse mapping [u,v] = [src_x,src_y]
            const float src_x = (a * (u - tx) + b * (v - ty)) / det;
            const float src_y = (-b * (u - tx) + a * (v - ty)) / det;

            const int x0 = (int) floorf(src_x);
            const int y0 = (int) floorf(src_y);
            const int x1 = x0 + 1;
            const int y1 = y0 + 1;

            const float fx = src_x - (float) x0;
            const float fy = src_y - (float) y0;

            float r = 0.0f, g = 0.0f, bl = 0.0f;

            if (x0 >= 0 && x1 < img_w && y0 >= 0 && y1 < img_h) {
                const float w00 = (1.0f - fx) * (1.0f - fy);
                const float w10 = fx * (1.0f - fy);
                const float w01 = (1.0f - fx) * fy;
                const float w11 = fx * fy;

                const int idx00 = (y0 * img_w + x0) * 3;
                const int idx10 = (y0 * img_w + x1) * 3;
                const int idx01 = (y1 * img_w + x0) * 3;
                const int idx11 = (y1 * img_w + x1) * 3;

                r = w00 * src_img[idx00 + 0] + w10 * src_img[idx10 + 0] + w01 * src_img[idx01 + 0] + w11 * src_img[
                        idx11 + 0];
                g = w00 * src_img[idx00 + 1] + w10 * src_img[idx10 + 1] + w01 * src_img[idx01 + 1] + w11 * src_img[
                        idx11 + 1];
                bl = w00 * src_img[idx00 + 2] + w10 * src_img[idx10 + 2] + w01 * src_img[idx01 + 2] + w11 * src_img[
                         idx11 + 2];
            }

            const size_t out_idx = v * out_w + u;

            aligned.data[0 * plane_size + out_idx] = r;
            aligned.data[1 * plane_size + out_idx] = g;
            aligned.data[2 * plane_size + out_idx] = bl;
        }
    }
    return aligned;
}

static Tensor load_image_as_tensor(const char *filepath, const uint32_t target_w, const uint32_t target_h) {
    int img_w, img_h, channels;
    // load RGB
    unsigned char *raw_data = stbi_load(filepath, &img_w, &img_h, &channels, 3);
    if (!raw_data) {
        fprintf(stderr, "ERROR: Cannot load image file '%s'\n", filepath);
        exit(1);
    }
    printf("[+] Image '%s' loaded! Dimensions: %dx%d\n", filepath, img_w, img_h);

    // [1, 3, img_h, img_w]
    Tensor raw_tensor = create_Tensor(1, 3, img_h, img_w);

    // HWC -> NCHW
    size_t plane_size = (size_t) img_h * img_w;
    for (size_t i = 0; i < plane_size; ++i) {
        raw_tensor.data[0 * plane_size + i] = (float) raw_data[i * 3 + 2]; // B
        raw_tensor.data[1 * plane_size + i] = (float) raw_data[i * 3 + 1]; // G
        raw_tensor.data[2 * plane_size + i] = (float) raw_data[i * 3 + 0]; // R
    }
    stbi_image_free(raw_data);

    // if it has good size
    if ((uint32_t) img_w == target_w && (uint32_t) img_h == target_h) {
        return raw_tensor;
    }

    //resize if not
    printf("[*] Resizing tensor from [%dx%d] to [%ux%u]...\n", img_w, img_h, target_w, target_h);
    const Tensor resized = resize_nn_asymmetric(&raw_tensor, target_w, target_h);
    free_tensor(&raw_tensor);

    return resized;
}

static void draw_point(unsigned char *img, const int img_w, const int img_h, const int cx, const int cy,
                       const int radius, const unsigned char r,
                       const unsigned char g, const unsigned char b) {
    for (int dy = -radius; dy <= radius; ++dy) {
        for (int dx = -radius; dx <= radius; ++dx) {
            if (dx * dx + dy * dy <= radius * radius) {
                int px = cx + dx;
                int py = cy + dy;
                if (px >= 0 && px < img_w && py >= 0 && py < img_h) {
                    const int idx = (py * img_w + px) * 3;
                    img[idx + 0] = r;
                    img[idx + 1] = g;
                    img[idx + 2] = b;
                }
            }
        }
    }
}

static void draw_detections(const char *image_path, const FaceVector *faces, const char *output_path) {
    int w, h, ch;
    unsigned char *img = stbi_load(image_path, &w, &h, &ch, 3);
    if (!img) {
        char fallback[512];
        snprintf(fallback, sizeof(fallback), "../%s", image_path);
        img = stbi_load(fallback, &w, &h, &ch, 3);
    }

    if (!img) {
        fprintf(stderr, "ERROR: Cannot open image '%s' to draw detections!\n", image_path);
        return;
    }

    const float scale_x = (float) w / 640.0f;
    const float scale_y = (float) h / 640.0f;

    for (size_t i = 0; i < faces->size; ++i) {
        const Face *f = &faces->faces[i];

        const int rx = (int) (f->x * scale_x);
        const int ry = (int) (f->y * scale_y);
        const int rw = (int) (f->w * scale_x);
        const int rh = (int) (f->h * scale_y);

        const int x_min = rx < 0 ? 0 : rx;
        const int y_min = ry < 0 ? 0 : ry;
        const int x_max = rx + rw >= w ? w - 1 : rx + rw;
        const int y_max = ry + rh >= h ? h - 1 : ry + rh;

        // DRAW BOX
        for (int y = y_min; y <= y_max; ++y) {
            for (int x = x_min; x <= x_max; ++x) {
                constexpr int thickness = 3;
                if (x < rx + thickness || x > rx + rw - thickness ||
                    y < ry + thickness || y > ry + rh - thickness) {
                    const int idx = (y * w + x) * 3;
                    img[idx + 0] = 0; // R
                    img[idx + 1] = 255; // G
                    img[idx + 2] = 0; // B
                }
            }
        }

        for (int k = 0; k < 5; ++k) {
            const unsigned char colors[5][3] = {
                {255, 0, 0},
                {255, 0, 0},
                {0, 120, 255},
                {255, 255, 0},
                {255, 255, 0}
            };
            const int lx = (int) (f->landmarks[k * 2 + 0] * scale_x);
            const int ly = (int) (f->landmarks[k * 2 + 1] * scale_y);
            draw_point(img, w, h, lx, ly, 4, colors[k][0], colors[k][1], colors[k][2]);
        }
    }

    stbi_write_png(output_path, w, h, 3, img, w * 3);
    printf("[+] Successfully saved annotated image to: %s\n", output_path);
    stbi_image_free(img);
}

static void save_tensor_to_png(const Tensor *t, const char *filepath) {
    const uint32_t w = t->width;
    const uint32_t h = t->height;
    const size_t plane_size = (size_t) w * h;

    unsigned char *rgb_buf = (unsigned char *) malloc(plane_size * 3);
    if (!rgb_buf) {
        fprintf(stderr, "ERROR: Cannot allocate buffer for PNG export!\n");
        return;
    }

    for (size_t i = 0; i < plane_size; ++i) {
        const float b = t->data[0 * plane_size + i];
        const float g = t->data[1 * plane_size + i];
        const float r = t->data[2 * plane_size + i];

        rgb_buf[i * 3 + 0] = (unsigned char) (r < 0.0f ? 0 : (r > 255.0f ? 255 : (int) roundf(r)));
        rgb_buf[i * 3 + 1] = (unsigned char) (g < 0.0f ? 0 : (g > 255.0f ? 255 : (int) roundf(g)));
        rgb_buf[i * 3 + 2] = (unsigned char) (b < 0.0f ? 0 : (b > 255.0f ? 255 : (int) roundf(b)));
    }

    if (stbi_write_png(filepath, (int) w, (int) h, 3, rgb_buf, (int) w * 3)) {
        printf("[+] Successfully saved aligned face crop: '%s'\n", filepath);
    } else {
        char fallback[512];
        snprintf(fallback, sizeof(fallback), "../%s", filepath);
        if (stbi_write_png(fallback, (int) w, (int) h, 3, rgb_buf, (int) w * 3)) {
            printf("[+] Successfully saved aligned face crop (fallback): '%s'\n", fallback);
        } else {
            fprintf(stderr, "ERROR: Failed to save aligned face PNG to '%s'\n", filepath);
        }
    }
    free(rgb_buf);
}

static void l2_normalize(float *vec, const size_t n) {
    float sum_sq = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        sum_sq += vec[i] * vec[i];
    }
    const float inv_norm = 1.0f / sqrtf(sum_sq + 1e-12f);
    for (size_t i = 0; i < n; ++i) {
        vec[i] *= inv_norm;
    }
}

static float cosine_similarity(const float *a, const float *b, const size_t n) {
    float dot = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        dot += a[i] * b[i];
    }
    return dot;
}

static bool extract_face_feature(Network *sface_net, const Tensor *aligned_face, float out_vec[128]) {
    // forward_network does not modify or free its input
    NetworkOutputs sface_outs = forward_network(sface_net, aligned_face);
    const Tensor *feat_tensor = find_output_tensor(&sface_outs, "fc1");

    if (!feat_tensor || (feat_tensor->channel * feat_tensor->batch != 128)) {
        fprintf(stderr, "[-] ERROR: Nie znaleziono tensora wyjsciowego 'fc1' (128D) w SFace!\n");
        free_network_outputs(&sface_outs);
        return false;
    }

    memcpy(out_vec, feat_tensor->data, 128 * sizeof(float));
    l2_normalize(out_vec, 128);

    free_network_outputs(&sface_outs);
    return true;
}

// input picture -> network forward (yunet)-> decoding -> nms -> face alignment
#define SFACE_COSINE_THRESHOLD 0.363f

int main() {
    const int32_t total_cores = omp_get_num_procs();
    const int32_t threads_available = total_cores > 1 ? total_cores - 1 : 1;
    omp_set_num_threads(threads_available);
    printf("[*] Wykryto%d rdzeni CPU. Uzywam %d watkow OpenMP .\n", total_cores, threads_available);

    printf("[*] Ladowanie sieci YuNet (detektor)...\n");
    Network yunet = load_network("models/yunet.cfg", "models/yunet_weights");
    printf("[+] YuNet zaladowany! Liczba warstw: %zu\n", yunet.num_layers);

    printf("[*] Ladowanie sieci SFace (rozpoznawanie)...\n");
    Network sface = load_network("models/sface.cfg", "models/sface_weights");
    printf("[+] SFace zaladowany! Liczba warstw: %zu\n", sface.num_layers);


        const char *baseline_path = "dataset/raw/roberto.jpg";
        printf("\n[*] === REJESTRACJA WZORCA: %s ===\n", baseline_path);

    int base_w = 0, base_h = 0, base_ch = 0;
    unsigned char *base_raw = stbi_load(baseline_path, &base_w, &base_h, &base_ch, 3);
    if (!base_raw) {
        char fallback[512];
        snprintf(fallback, sizeof(fallback), "../%s", baseline_path);
        base_raw = stbi_load(fallback, &base_w, &base_h, &base_ch, 3);
    }
    if (!base_raw) {
        fprintf(stderr, "[-] BLAD: Nie mozna otworzyc zdjecia referencyjnego '%s'!\n", baseline_path);
        exit(1);
    }

    Tensor base_input = load_image_as_tensor(baseline_path, 640, 640);
    NetworkOutputs base_outs = forward_network(&yunet, &base_input);
    print_memory_plan("YuNet", &yunet);

    FaceVector base_faces;
    face_vec_init(&base_faces, 16);
    decode_yunet(&base_outs, &base_faces, 640, 640, 0.6f);
    nms(&base_faces, 0.3f);

    if (base_faces.size == 0) {
        fprintf(stderr, "[-] BLAD: Nie wykryto zadnej twarzy na zdjeciu wzorcowym!\n");
        exit(1);
    }
    printf("[+] Wykryto twarz wzorcowa! (Pewnosc detekcji: %.2f%%)\n", base_faces.faces[0].confidence * 100.0f);

    const float base_scale_x = (float) base_w / 640.0f;
    const float base_scale_y = (float) base_h / 640.0f;
    float base_landmarks[10];
    for (int k = 0; k < 5; ++k) {
        base_landmarks[k * 2 + 0] = base_faces.faces[0].landmarks[k * 2 + 0] * base_scale_x;
        base_landmarks[k * 2 + 1] = base_faces.faces[0].landmarks[k * 2 + 1] * base_scale_y;
    }
    Tensor aligned_base = align_crop_face(base_raw, base_w, base_h, base_landmarks);

    float roberto_embedding[128];
    if (!extract_face_feature(&sface, &aligned_base, roberto_embedding)) {
        fprintf(stderr, "[-] BLAD: Ekstrakcja cech wzorca nie powiodla sie!\n");
        exit(1);
    }
    printf("[+] Pomyslnie zarejestrowano embedding Roberto (128D, norma L2 = 1.0)!\n");

    free_tensor(&aligned_base);
    free_tensor(&base_input);
    free_network_outputs(&base_outs);
    face_vec_free(&base_faces);
    stbi_image_free(base_raw);


        const char *test_path = "dataset/raw/roberto3.jpg";
        printf("\n[*] === TEST ROZPOZNAWANIA: %s ===\n", test_path);

    int test_w = 0, test_h = 0, test_ch = 0;
    unsigned char *test_raw = stbi_load(test_path, &test_w, &test_h, &test_ch, 3);
    if (!test_raw) {
        char fallback[512];
        snprintf(fallback, sizeof(fallback), "../%s", test_path);
        test_raw = stbi_load(fallback, &test_w, &test_h, &test_ch, 3);
    }
    if (!test_raw) {
        fprintf(stderr, "[-] BLAD: Nie mozna otworzyc zdjecia testowego '%s'!\n", test_path);
        exit(1);
    }

    Tensor test_input = load_image_as_tensor(test_path, 640, 640);
    NetworkOutputs test_outs = forward_network(&yunet, &test_input);

    FaceVector test_faces;
    face_vec_init(&test_faces, 32);
    decode_yunet(&test_outs, &test_faces, 640, 640, 0.6f);
    nms(&test_faces, 0.3f);
    printf("[+] Znaleziono twarzy na zdjeciu testowym: %zu\n", test_faces.size);

    const float test_scale_x = (float) test_w / 640.0f;
    const float test_scale_y = (float) test_h / 640.0f;

    for (size_t i = 0; i < test_faces.size; ++i) {
        const Face *f = &test_faces.faces[i];
        float test_landmarks[10];
        for (int k = 0; k < 5; ++k) {
            test_landmarks[k * 2 + 0] = f->landmarks[k * 2 + 0] * test_scale_x;
            test_landmarks[k * 2 + 1] = f->landmarks[k * 2 + 1] * test_scale_y;
        }

        Tensor aligned_test = align_crop_face(test_raw, test_w, test_h, test_landmarks);

        float test_embedding[128];
        extract_face_feature(&sface, &aligned_test, test_embedding);
        free_tensor(&aligned_test);

        const float similarity = cosine_similarity(roberto_embedding, test_embedding, 128);

        printf("\n    -> Twarz [%zu]: bbox=[%.1f, %.1f, %.1f, %.1f], Detekcja: %.2f%%\n",
               i, f->x, f->y, f->w, f->h, f->confidence * 100.0f);

        if (similarity >= SFACE_COSINE_THRESHOLD) {
            printf(
                "       [+] \033[1;32mSUKCES: Rozpoznano Roberto!\033[0m (Podobienstwo: %.2f%%, Score: %.4f >= %.3f)\n",
                similarity * 100.0f, similarity, SFACE_COSINE_THRESHOLD);
        } else {
            printf(
                "       [-] \033[1;31mODRZUCONO: Nieznana osoba (Intruz)!\033[0m (Podobienstwo: %.2f%%, Score: %.4f < %.3f)\n",
                similarity * 100.0f, similarity, SFACE_COSINE_THRESHOLD);
        }
    }

        draw_detections(test_path, &test_faces, "dataset/raw/recognition_result.png");

    stbi_image_free(test_raw);
    face_vec_free(&test_faces);
    free_tensor(&test_input);
    free_network_outputs(&test_outs);
    free_network(&yunet);
    free_network(&sface);

    printf("\n[+] Pamiec zwolniona prawidlowo. Program zakonczony sukcesem!\n");
    return 0;
}
