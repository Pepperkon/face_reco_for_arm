// Preprocessing tests: channel order of YuNet / SFace inputs and face alignment geometry.
// No model files needed. Build from repo root (once per engine source):
//   gcc -O2 -fopenmp -I. tests/test_preprocess.c -lm -o test_preprocess
//   gcc -O2 -fopenmp -I. -DTEST_FACE_ENGINE tests/test_preprocess.c -lm -o test_preprocess_lib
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

// maps src landmarks with M and returns the largest distance to REFERENCE_FACIAL_POINTS
static float max_alignment_error(const AffineMatrix_2x3 *M, const float src[10]) {
    float max_err = 0.0f;
    for (int i = 0; i < 5; ++i) {
        const float x = src[i * 2 + 0];
        const float y = src[i * 2 + 1];
        const float u = M->m[0][0] * x + M->m[0][1] * y + M->m[0][2];
        const float v = M->m[1][0] * x + M->m[1][1] * y + M->m[1][2];
        const float err = fmaxf(fabsf(u - REFERENCE_FACIAL_POINTS[i][0]), fabsf(v - REFERENCE_FACIAL_POINTS[i][1]));
        if (err > max_err) max_err = err;
    }
    return max_err;
}

// landmarks equal to the template -> identity transform
static void test_affine_identity(void) {
    float src[10];
    for (int i = 0; i < 5; ++i) {
        src[i * 2 + 0] = REFERENCE_FACIAL_POINTS[i][0];
        src[i * 2 + 1] = REFERENCE_FACIAL_POINTS[i][1];
    }
    const AffineMatrix_2x3 M = calculate_affine_matrix(src);
    check(fabsf(M.m[0][0] - 1.0f) < 1e-4f && fabsf(M.m[1][0]) < 1e-4f, "affine identity: a=1, b=0");
    check(fabsf(M.m[0][2]) < 1e-3f && fabsf(M.m[1][2]) < 1e-3f, "affine identity: tx=0, ty=0");
}

// landmarks = template rotated, scaled and shifted -> M must recover the exact similarity transform
static void test_affine_known_similarity(void) {
    const float scale = 0.5f; // src face is 2x bigger than template
    const float angle = 0.35f; // ~20 degrees
    const float tx = 10.0f, ty = -5.0f;
    const float a = scale * cosf(angle);
    const float b = scale * sinf(angle);
    const float det = a * a + b * b;

    // dst = [a -b; b a] * src + t  =>  src = [a b; -b a] * (dst - t) / det
    float src[10];
    for (int i = 0; i < 5; ++i) {
        const float dx = REFERENCE_FACIAL_POINTS[i][0] - tx;
        const float dy = REFERENCE_FACIAL_POINTS[i][1] - ty;
        src[i * 2 + 0] = (a * dx + b * dy) / det;
        src[i * 2 + 1] = (-b * dx + a * dy) / det;
    }
    const AffineMatrix_2x3 M = calculate_affine_matrix(src);
    check(fabsf(M.m[0][0] - a) < 1e-4f && fabsf(M.m[1][0] - b) < 1e-4f, "affine similarity: recovers a, b");
    check(fabsf(M.m[0][2] - tx) < 1e-2f && fabsf(M.m[1][2] - ty) < 1e-2f, "affine similarity: recovers tx, ty");
    check(max_alignment_error(&M, src) < 1e-2f, "affine similarity: landmarks land on template");
}

// SFace expects RGB planes (OpenCV FaceRecognizerSF uses blobFromImage with swapRB=true)
// image pixel (x, y) has R = x, G = y, B = 77; landmarks are the template shifted by (40, 40),
// so aligned pixel (u, v) must come from (u + 40, v + 40)
static void test_align_crop_rgb_order(void) {
    const int w = 200, h = 200;
    const float shift = 40.0f;
    unsigned char *img = malloc((size_t) w * h * 3);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            img[(y * w + x) * 3 + 0] = (unsigned char) x;
            img[(y * w + x) * 3 + 1] = (unsigned char) y;
            img[(y * w + x) * 3 + 2] = 77;
        }
    }
    float landmarks[10];
    for (int i = 0; i < 5; ++i) {
        landmarks[i * 2 + 0] = REFERENCE_FACIAL_POINTS[i][0] + shift;
        landmarks[i * 2 + 1] = REFERENCE_FACIAL_POINTS[i][1] + shift;
    }

    Tensor aligned = align_crop_face(img, w, h, landmarks);
    check(aligned.channel == 3 && aligned.height == 112 && aligned.width == 112, "align crop: output is 3x112x112");

    const size_t plane = 112 * 112;
    float max_err_r = 0.0f, max_err_g = 0.0f, max_err_b = 0.0f;
    for (uint32_t v = 0; v < 112; ++v) {
        for (uint32_t u = 0; u < 112; ++u) {
            const size_t i = v * 112 + u;
            max_err_r = fmaxf(max_err_r, fabsf(aligned.data[0 * plane + i] - ((float) u + shift)));
            max_err_g = fmaxf(max_err_g, fabsf(aligned.data[1 * plane + i] - ((float) v + shift)));
            max_err_b = fmaxf(max_err_b, fabsf(aligned.data[2 * plane + i] - 77.0f));
        }
    }
    if (max_err_r > 0.5f || max_err_g > 0.5f || max_err_b > 0.5f)
        printf("       max error R=%.3f G=%.3f B=%.3f\n", max_err_r, max_err_g, max_err_b);
    check(max_err_r < 0.5f, "align crop: plane 0 is R (SFace expects RGB)");
    check(max_err_g < 0.5f, "align crop: plane 1 is G");
    check(max_err_b < 0.5f, "align crop: plane 2 is B");

    free_tensor(&aligned);
    free(img);
}

// YuNet expects BGR planes (OpenCV FaceDetectorYN uses blobFromImage with swapRB=false)
static void test_yunet_input_bgr_order(void) {
    const char *path = "test_tmp_channel_order.png";
    const int w = 64, h = 48;
    unsigned char *img = malloc((size_t) w * h * 3);
    for (int i = 0; i < w * h; ++i) {
        img[i * 3 + 0] = 200; // R
        img[i * 3 + 1] = 100; // G
        img[i * 3 + 2] = 50; // B
    }
    const bool written = stbi_write_png(path, w, h, 3, img, w * 3) != 0;
    check(written, "yunet input: temporary png written");
    free(img);
    if (!written) return;

    Tensor t = load_image_as_tensor(path, (uint32_t) w, (uint32_t) h);
    remove(path);
    const size_t plane = (size_t) w * h;
    bool ok = true;
    for (size_t i = 0; i < plane; ++i) {
        if (t.data[0 * plane + i] != 50.0f || t.data[1 * plane + i] != 100.0f || t.data[2 * plane + i] != 200.0f) {
            ok = false;
            break;
        }
    }
    check(ok, "yunet input: planes are B, G, R");
    free_tensor(&t);
}

int main(void) {
    printf("[*] Preprocessing tests for %s\n", ENGINE_NAME);
    test_affine_identity();
    test_affine_known_similarity();
    test_align_crop_rgb_order();
    test_yunet_input_bgr_order();
    printf("[%s] %d/%d checks passed\n", g_failed ? "-" : "+", g_total - g_failed, g_total);
    return g_failed ? 1 : 0;
}
