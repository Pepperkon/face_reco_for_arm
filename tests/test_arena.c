// Tests for the arena planner (arena_plan.h) and for forward_network running inside the planned arena.
// Build from repo root:
//   gcc -O2 -fopenmp -I. tests/test_arena.c -lm -o test_arena
#define main engine_main
#include "../main.c"
#undef main

static int failures = 0;
#define CHECK(cond, msg) \
    do { if (!(cond)) { printf("[FAIL] %s (line %d)\n", msg, __LINE__); failures++; } } while (0)

// ---------- planner ----------

static void test_planner_basics(void) {
    ArenaPlanner p;
    arena_planner_init(&p);
    const size_t a = arena_plan_alloc(&p, 32);
    const size_t b = arena_plan_alloc(&p, 48);
    CHECK(a == 0 && b == 32 && p.end == 80 && p.peak == 80, "sequential allocs grow the arena");

    arena_plan_release(&p, a, 32);
    const size_t c = arena_plan_alloc(&p, 16);
    CHECK(c == 0, "hole at the front is reused");

    arena_plan_release(&p, b, 48);
    CHECK(p.end == 16 && p.free_count == 0, "hole merged with the neighbour reaches the end and shrinks it");
    arena_plan_release(&p, c, 16);
    CHECK(p.end == 0 && p.free_count == 0 && p.peak == 80, "everything released: end back to 0, peak remembered");
    arena_planner_free(&p);
}

static void test_planner_best_fit_and_coalesce(void) {
    ArenaPlanner p;
    arena_planner_init(&p);
    const size_t a = arena_plan_alloc(&p, 64);
    const size_t b = arena_plan_alloc(&p, 16);
    const size_t c = arena_plan_alloc(&p, 32);
    const size_t d = arena_plan_alloc(&p, 16); // keeps c from touching the end
    (void) d;
    arena_plan_release(&p, a, 64); // hole {0,64}
    arena_plan_release(&p, c, 32); // hole {80,32}
    const size_t e = arena_plan_alloc(&p, 32);
    CHECK(e == c, "best fit picks the smallest hole that fits");

    arena_plan_release(&p, e, 32);
    arena_plan_release(&p, b, 16); // merges {0,64} + {64,16} + {80,32}
    CHECK(p.free_count == 1 && p.free_blocks[0].offset == 0 && p.free_blocks[0].size == 112,
          "neighbouring holes are merged");
    arena_planner_free(&p);
}

// random alloc/release: live blocks never overlap, offsets stay 64B aligned, peak bounds the live set
static void test_planner_stress(void) {
    enum { SLOTS = 40 };
    ArenaPlanner p;
    arena_planner_init(&p);
    size_t off[SLOTS], size[SLOTS];
    bool live[SLOTS] = {0};
    srand(7);
    for (int step = 0; step < 20000; ++step) {
        const int s = rand() % SLOTS;
        if (live[s]) {
            arena_plan_release(&p, off[s], size[s]);
            live[s] = false;
        } else {
            size[s] = arena_round_up(1 + (size_t) (rand() % 5000));
            off[s] = arena_plan_alloc(&p, size[s]);
            live[s] = true;
            CHECK(off[s] % ARENA_ALIGN_FLOATS == 0, "offset aligned to 64B");
            CHECK(off[s] + size[s] <= p.peak, "block inside the arena");
        }
        for (int i = 0; i < SLOTS; ++i) {
            if (!live[i]) continue;
            for (int j = i + 1; j < SLOTS; ++j) {
                if (live[j] && off[i] < off[j] + size[j] && off[j] < off[i] + size[i]) {
                    printf("[FAIL] overlap at step %d\n", step);
                    failures++;
                    arena_planner_free(&p);
                    return;
                }
            }
        }
    }
    arena_planner_free(&p);
}

// ---------- forward in the arena vs. plain malloc reference ----------

static float rand_float(void) {
    return (float) rand() / (float) RAND_MAX * 2.0f - 1.0f;
}

static void fill(Tensor *t) {
    const size_t n = (size_t) t->batch * t->channel * t->height * t->width;
    for (size_t i = 0; i < n; ++i) t->data[i] = rand_float();
}

static void set_weights(Layer *l, uint32_t n, uint32_t c, uint32_t h, uint32_t w) {
    l->weights = create_Tensor(n, c, h, w);
    fill(&l->weights);
    vec_init(&l->bias, n);
    for (uint32_t i = 0; i < n; ++i) vec_push(&l->bias, rand_float());
}

static Layer make_layer(const LayerType type, const int32_t in1, const int32_t in2, const int32_t refs) {
    Layer l;
    memset(&l, 0, sizeof(l));
    l.type = type;
    l.input1_idx = in1;
    l.input2_idx = in2;
    l.stride = 1;
    l.ref_count = refs;
    return l;
}

// Covers every placement: new block, in-place (ref_count 1), copy-then-in-place (shared input and network
// input), ADD with two inputs, reshape/flatten, and several network outputs.
static Network build_test_network(void) {
    Network net;
    memset(&net, 0, sizeof(net));
    net.num_layers = 15;
    net.layers = (Layer *) calloc(net.num_layers, sizeof(Layer));
    Layer *L = net.layers;

    L[0] = make_layer(LAYER_SUB_SCALAR, -1, -1, 1);
    L[0].scalar_val = 0.25f;
    L[1] = make_layer(LAYER_CONV, 0, -1, 2);
    set_weights(&L[1], 8, 3, 1, 1);
    L[1].apply_relu = true;
    L[2] = make_layer(LAYER_DEPTHWISE_CONV, 1, -1, 1);
    set_weights(&L[2], 8, 1, 3, 3);
    L[2].padding = 1;
    L[3] = make_layer(LAYER_PRELU, 2, -1, 1);
    vec_init(&L[3].bias, 8);
    for (int i = 0; i < 8; ++i) vec_push(&L[3].bias, 0.1f * (float) i);
    L[4] = make_layer(LAYER_MAXPOOL, 3, -1, 1);
    L[4].kernel_h = 2;
    L[4].stride = 2;
    L[5] = make_layer(LAYER_PRELU, 1, -1, 1); // input 1 is shared with layer 2 -> must be copied
    vec_init(&L[5].bias, 8);
    for (int i = 0; i < 8; ++i) vec_push(&L[5].bias, 0.05f * (float) i);
    L[6] = make_layer(LAYER_MAXPOOL, 5, -1, 1);
    L[6].kernel_h = 2;
    L[6].stride = 2;
    L[7] = make_layer(LAYER_ADD, 4, 6, 2);
    L[8] = make_layer(LAYER_CONV, 7, -1, 1);
    set_weights(&L[8], 4, 8, 3, 3);
    L[8].padding = 1;
    L[9] = make_layer(LAYER_RESIZE, 8, -1, 1);
    L[9].out_h = L[9].out_w = 16;
    L[10] = make_layer(LAYER_TRANSPOSE, 9, -1, 1);
    L[11] = make_layer(LAYER_RESHAPE, 10, -1, 1);
    L[11].out_n = 1;
    L[11].out_c = 1;
    L[11].out_h = 256;
    L[11].out_w = 4;
    L[12] = make_layer(LAYER_SIGMOID, 11, -1, 0);
    strcpy(L[12].out_name, "sig");
    L[13] = make_layer(LAYER_FLATTEN, 7, -1, 1);
    L[14] = make_layer(LAYER_GEMM, 13, -1, 0);
    set_weights(&L[14], 5, 512, 1, 1);
    strcpy(L[14].out_name, "gemm");
    return net;
}

static Tensor clone_tensor(const Tensor *t) {
    Tensor c = create_Tensor(t->batch, t->channel, t->height, t->width);
    memcpy(c.data, t->data, (size_t) t->batch * t->channel * t->height * t->width * sizeof(float));
    return c;
}

// straightforward evaluation: every output in its own malloc, nothing freed or reused
static NetworkOutputs reference_forward(const Network *net, const Tensor *input) {
    Tensor *out = (Tensor *) calloc(net->num_layers, sizeof(Tensor));
    for (size_t i = 0; i < net->num_layers; ++i) {
        const Layer *l = &net->layers[i];
        Tensor in1 = clone_tensor(l->input1_idx == -1 ? input : &out[l->input1_idx]);
        const Tensor *in2 = l->input2_idx != -1 ? &out[l->input2_idx] : NULL;
        switch (l->type) {
            case LAYER_CONV: out[i] = conv(&in1, &l->weights, &l->bias, l->stride, l->padding, l->apply_relu); break;
            case LAYER_DEPTHWISE_CONV:
                out[i] = depthwise_conv2D(&in1, &l->weights, &l->bias, l->stride, l->padding, l->apply_relu);
                break;
            case LAYER_MAXPOOL: out[i] = maxPool(&in1, l->kernel_h, l->stride); break;
            case LAYER_RESIZE: out[i] = resize_nn_asymmetric(&in1, l->out_w, l->out_h); break;
            case LAYER_ADD: out[i] = add_tensors(&in1, in2); break;
            case LAYER_TRANSPOSE: out[i] = transpose(&in1); break;
            case LAYER_RESHAPE: out[i] = reshape(&in1, l->out_n, l->out_c, l->out_h, l->out_w); break;
            case LAYER_SIGMOID: out[i] = sigmoid(&in1); break;
            case LAYER_PRELU: out[i] = PRelu(&in1, &l->bias); break;
            case LAYER_FLATTEN: out[i] = flatten(&in1); break;
            case LAYER_GEMM: out[i] = GEMM(&in1, &l->weights, &l->bias); break;
            case LAYER_SUB_SCALAR: out[i] = sub_scalar(&in1, l->scalar_val); break;
            default: printf("unsupported layer in reference\n"); exit(1);
        }
        free_tensor(&in1); // no-op when an in-place op already took the data
    }
    NetworkOutputs res;
    res.count = 0;
    for (size_t i = 0; i < net->num_layers; ++i) res.count += net->layers[i].ref_count == 0;
    res.outputs = (OutputTensor *) malloc(res.count * sizeof(OutputTensor));
    size_t k = 0;
    for (size_t i = 0; i < net->num_layers; ++i) {
        if (net->layers[i].ref_count == 0) {
            strcpy(res.outputs[k].name, net->layers[i].out_name);
            res.outputs[k++].tensor = out[i];
        } else {
            free_tensor(&out[i]);
        }
    }
    free(out);
    return res;
}

static void expect_same_outputs(const NetworkOutputs *got, const NetworkOutputs *want, const char *what) {
    CHECK(got->count == want->count, "same number of outputs");
    for (size_t i = 0; i < want->count && i < got->count; ++i) {
        const Tensor *a = find_output_tensor(got, want->outputs[i].name);
        const Tensor *b = &want->outputs[i].tensor;
        CHECK(a != NULL, "output present");
        if (!a) continue;
        CHECK(a->batch == b->batch && a->channel == b->channel && a->height == b->height && a->width == b->width,
              "output shape");
        const size_t n = (size_t) b->batch * b->channel * b->height * b->width;
        float max_diff = 0.0f;
        for (size_t j = 0; j < n; ++j) {
            const float d = fabsf(a->data[j] - b->data[j]);
            if (d > max_diff) max_diff = d;
        }
        if (max_diff > 1e-5f) {
            printf("[FAIL] %s: output %s max_diff=%g\n", what, want->outputs[i].name, max_diff);
            failures++;
        }
    }
}

static void test_forward_matches_reference(void) {
    srand(99);
    Network net = build_test_network();
    Tensor input = create_Tensor(1, 3, 16, 16);
    fill(&input);
    Tensor input_backup = clone_tensor(&input);

    NetworkOutputs want = reference_forward(&net, &input);
    NetworkOutputs got = forward_network(&net, &input);
    expect_same_outputs(&got, &want, "first run");

    CHECK(memcmp(input.data, input_backup.data, 3 * 16 * 16 * sizeof(float)) == 0, "forward does not modify its input");
    CHECK(input.data != NULL, "forward does not consume its input");

    size_t no_reuse = 0;
    for (size_t i = 0; i < net.num_layers; ++i)
        if (net.plan.placement[i] != PLACE_IN_PLACE) no_reuse += net.plan.block_size[i];
    CHECK(net.plan.arena_floats < no_reuse, "arena is smaller than one block per layer");
    CHECK(net.plan.placement[0] == PLACE_COPY_THEN_IN_PLACE, "in-place op on network input is copied");
    CHECK(net.plan.placement[3] == PLACE_IN_PLACE, "single-use input is reused in place");
    CHECK(net.plan.placement[5] == PLACE_COPY_THEN_IN_PLACE, "in-place op on shared input is copied");
    for (size_t i = 0; i < net.num_layers; ++i)
        CHECK(net.plan.offset[i] % ARENA_ALIGN_FLOATS == 0, "layer offset aligned to 64B");

    // second pass reuses the same arena and the same plan
    float *arena_before = net.plan.arena;
    NetworkOutputs got2 = forward_network(&net, &input);
    CHECK(net.plan.arena == arena_before, "plan and arena reused for same input shape");
    expect_same_outputs(&got2, &want, "second run");
    // earlier results must survive the second pass (they were copied out of the arena)
    expect_same_outputs(&got, &want, "first result after second run");

    free_network_outputs(&got);
    free_network_outputs(&got2);
    free_network_outputs(&want);
    free_tensor(&input);
    free_tensor(&input_backup);
    free_network(&net);
}

int main(void) {
    test_planner_basics();
    test_planner_best_fit_and_coalesce();
    test_planner_stress();
    test_forward_matches_reference();
    if (failures) {
        printf("%d checks FAILED\n", failures);
        return 1;
    }
    printf("arena tests passed\n");
    return 0;
}
