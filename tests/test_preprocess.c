#ifdef TEST_FACE_ENGINE
#include "../face_engine.c"
#define ENGINE_NAME "face_engine.c"
#else
#define main engine_main
#include "../main.c"
#undef main
#define ENGINE_NAME "main.c"
#endif

static int g_failed = 0;
static int g_total = 0;

static void check(const bool cond, const char *name) {
    ++g_total;
    if (!cond) {
        ++g_failed;
        printf("[FAIL] %s\n", name);
    }
}

static float max_alignment_error(const AffineMatrix_2x3 *M, const float src[10]) {
    float max_err = 0.0f;
    for (int i = 0; i < 5; ++i) {
        const float x = src[i * 2 + 0];
        const float y = src[i * 2 + 1];
        const float xp = M->m[0][0] * x + M->m[0][1] * y + M->m[0][2];
        const float yp = M->m[1][0] * x + M->m[1][1] * y + M->m[1][2];
        const float err = fmaxf(fabsf(xp - REFERENCE_FACIAL_POINTS[i][0]), fabsf(yp - REFERENCE_FACIAL_POINTS[i][1]));
        if (err > max_err) max_err=err;
    }
    return max_err;
}

static void test_affine_identity(void) {
    float src[10];
    for (int i =0; i<5; ++i) {
        src[i*2+0] = REFERENCE_FACIAL_POINTS[i][0];
        src[i*2+1] = REFERENCE_FACIAL_POINTS[i][1];
    }
    const AffineMatrix_2x3 M = calculate_affine_matrix(src);
    check(fabsf(M.m[0][0] - 1.0f) < 1e-4f && fabsf(M.m[1][0]) < 1e-4f, "affine_identity: a=1 b=0");
    check(fabsf(M.m[0][2]) < 1e-3f && fabsf(M.m[1][2]) < 1e-3f, "affine_identity: tx=0 ty=0");
}


static void test_affine_known_similarity(void) {
    const float scale = 0.5f;
    const float angle = 0.35f;
    const float tx = 10.0f, ty = -5.0f;
    const  float a = scale * cosf(angle);
    const float b = scale * sinf(angle);
    const float det = a*a + b*b;

    float src[10];
    for (int i =0; i<5; ++i) {
        const float dx = REFERENCE_FACIAL_POINTS[i][0] -tx;
        const float dy = REFERENCE_FACIAL_POINTS[i][1] -ty;
        src[i*2 + 0] = (a*dx + b*dy) /det;
        src[i*2 + 1] = (-b*dx + a*dy) /det;
    }
    const AffineMatrix_2x3 M = calculate_affine_matrix(src);
    check(fabsf(M.m[0][0] - a) < 1e-4f && fabsf(M.m[1][0] - b) < 1e-4f, "affine_known_similarity: a=scale cos(angle) b=scale sin(angle)");
    check(fabsf(M.m[0][2] - tx) < 1e-2f && fabsf(M.m[1][2] - ty) < 1e-2f, "affine_known_similarity: tx=10 ty=-5");
    check(max_alignment_error(&M, src) < 1e-2f, "affine_known_similarity: alignment error");
}

static void test_align_crop_rgb_order(void) {
    const int w = 200, h=200;
    const float shift = 40.0f;
    unsigned char *img = malloc((size_t) w*h *3);
    for (int y=0; y<h; ++y) {
        for (int x = 0; x< w; ++x) {
            img[(y*w + x) * 3 + 0] = (unsigned char)x;
            img[(y*w+x) *3 + 1] = (unsigned char)y;
            img[(y*w+x) *3 + 2] = 77;
        }
    }
    float landmarks[10];
    for (int i=0; i<5; ++i) {
        landmarks[i*2+0] = REFERENCE_FACIAL_POINTS[i][0]+shift;
        landmarks[i*2+1] = REFERENCE_FACIAL_POINTS[i][1]+shift;
    }
    Tensor aligned = align_crop_face(img, w, h, landmarks);
    check(aligned.batch == 1 && aligned.channel == 3 && aligned.height == 112 && aligned.width == 112,
          "align crop: output is 3x112x112");

    const size_t plane =112*112;
    const size_t idx = 20 * 112 + 30;
    check(fabsf(aligned.data[idx] - 70.0f) < 0.01f &&
          fabsf(aligned.data[plane + idx] - 60.0f) < 0.01f &&
          fabsf(aligned.data[2 * plane + idx] - 77.0f) < 0.01f,
          "align crop: RGB channels and translation");
    free_tensor(&aligned);
    free(img);
}

int main(void) {
    test_affine_identity();
    test_affine_known_similarity();
    test_align_crop_rgb_order();
    printf("%s: %d/%d checks passed\n", ENGINE_NAME, g_total - g_failed, g_total);
    return g_failed ? 1 : 0;
}
