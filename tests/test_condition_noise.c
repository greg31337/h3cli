/* CPU-only parity with the former full-noise algorithm. Production-size
 * cases inspect allocation requests without allocating or executing them. */
#include "src/sglang/sglang.h"
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
static unsigned checks;
#define CHECK(x) do { checks++; if (!(x)) { \
    fprintf(stderr, "FAIL %d: %s\n", __LINE__, #x); exit(1); } } while (0)

void *__real_malloc(size_t bytes);
static int inspect_allocation;
static size_t requested_bytes;
void *__wrap_malloc(size_t bytes) {
    if (inspect_allocation) { requested_bytes = bytes; return NULL; }
    return __real_malloc(bytes);
}
static void prefixes(uint64_t seed, size_t channels, size_t span, size_t stride) {
    size_t n = channels * stride, kept = channels * span;
    float *full = malloc(n * sizeof(float)), *result = malloc((kept + 2) * sizeof(float));
    CHECK(full && result);
    result[0] = result[kept + 1] = 12345.0f;
    CHECK(h3_sglang_normal(seed, full, n));
    CHECK(h3_sglang_normal_prefixes(seed, result + 1, channels, span, stride));
    for (size_t c = 0; c < channels; c++)
        CHECK(!memcmp(result + 1 + c * span, full + c * stride, span * sizeof(float)));
    CHECK(result[0] == 12345.0f && result[kept + 1] == 12345.0f);
    free(full); free(result);
}
static void packed(uint64_t seed, int time, int height, int width, int target, int references) {
    size_t area = (size_t)height * (size_t)width, full_time = (size_t)(target + references);
    size_t kept = 24 * (size_t)time * area, n = 24 * full_time * area;
    float *noise = malloc(n * sizeof(float)), *expected = malloc(kept * sizeof(float));
    float *result = malloc((kept + 2) * sizeof(float));
    CHECK(noise && expected && result);
    result[0] = result[kept + 1] = 12345.0f;
    for (size_t i = 0; i < kept; i++) expected[i] = result[i + 1] = (float)((int)(i % 103) - 51) / 16.f;
    CHECK(h3_sglang_normal(seed, noise, n));
    /* Frozen old full [24, target+references, H, W] gather and FP32 blend. */
    const float timestep = .999f, complement = 1.f - timestep;
    for (int t = 0; t < time; t++) for (int y = 0; y < height/2; y++) for (int x = 0; x < width/2; x++) {
        size_t row = ((size_t)t * (size_t)(height/2) + (size_t)y) * (size_t)(width/2) + (size_t)x;
        for (int c = 0; c < 96; c++) {
            size_t source = ((size_t)(c/4) * full_time + (size_t)t) * area +
                (size_t)(2*y + c/2%2) * (size_t)width + (size_t)(2*x + c%2);
            float a = timestep * expected[row*96 + (size_t)c], b = complement * noise[source];
            expected[row*96 + (size_t)c] = a + b;
        }
    }
    CHECK(h3_sglang_video_condition(result + 1, time, height, width, target, references, seed));
    CHECK(!memcmp(result + 1, expected, kept * sizeof(float)));
    CHECK(result[0] == 12345.0f && result[kept + 1] == 12345.0f);
    free(noise); free(expected); free(result);
}
static void allocation_plan(int time, int height, int width, int target, int references) {
    float untouched = 17.f;
    size_t expected = 24 * (size_t)time * (size_t)height * (size_t)width * sizeof(float);
    requested_bytes = 0; inspect_allocation = 1;
    int ok = h3_sglang_video_condition(&untouched, time, height, width, target, references, 702);
    inspect_allocation = 0;
    CHECK(!ok); /* Injected allocation failure, before any tensor access. */
    CHECK(untouched == 17.f);
    CHECK(requested_bytes == expected);
}
int main(void) {
    const uint64_t seeds[] = {0, 42, 702, 917, UINT64_C(4294967338)};
    for (size_t i = 0; i < sizeof(seeds)/sizeof(*seeds); i++) {
        prefixes(seeds[i], 16, 1, 1);       /* Shared normal16 group. */
        prefixes(seeds[i], 24, 4, 12);      /* Unaligned stride. */
        prefixes(seeds[i], 24, 12, 12);     /* No discarded values. */
        prefixes(seeds[i], 16, 23, 37);     /* Both ends unaligned. */
        prefixes(seeds[i], 24, 33, 64);
        prefixes(seeds[i], 24, 240, 1600);
        packed(seeds[i], 1, 2, 2, 2, 1);
        packed(seeds[i], 3, 4, 4, 7, 2);
        packed(seeds[i], 7, 6, 10, 12, 3);
        packed(seeds[i], 1, 4, 6, 212, 2); /* 719-frame stride, small fixture. */
        packed(seeds[i], 1, 4, 6, 427, 9); /* 1450-frame stride, small fixture. */
        packed(seeds[i], 7, 4, 6, 7, 2);
    }
    /* Descriptor/allocation probes: no full-size movie tensors or RNG. */
    allocation_plan(1, 128, 228, 212, 2); /* Two 16:9 max images, 719 frames. */
    allocation_plan(1, 128, 512, 427, 9); /* Largest accepted max image. */
    allocation_plan(1, 68, 120, 427, 2);  /* Maximum native first/last anchors. */
    allocation_plan(91, 48, 84, 212, 2);  /* Reference-video prefix. */
    float value = 17.f;
    CHECK(!h3_sglang_normal_prefixes(42, NULL, 24, 4, 12));
    CHECK(!h3_sglang_normal_prefixes(42, &value, 0, 4, 12));
    CHECK(!h3_sglang_normal_prefixes(42, &value, 24, 0, 12));
    CHECK(!h3_sglang_normal_prefixes(42, &value, 24, 13, 12));
    CHECK(!h3_sglang_normal_prefixes(42, &value, 1, 1, 17));
    CHECK(!h3_sglang_normal_prefixes(42, &value, SIZE_MAX, 4, 12));
    CHECK(!h3_sglang_normal_prefixes(42, &value, 1, SIZE_MAX/4 + 1, SIZE_MAX - 15));
    CHECK(!h3_sglang_video_condition(NULL, 1, 4, 4, 7, 2, 42));
    CHECK(!h3_sglang_video_condition(&value, 1, 3, 4, 7, 2, 42));
    CHECK(!h3_sglang_video_condition(&value, 10, 4, 4, 7, 2, 42));
    CHECK(!h3_sglang_video_condition(&value, 1, INT_MAX - 1, INT_MAX - 1, 1000, 100, 42));
    CHECK(!h3_sglang_video_condition(&value, 1000, 128, 128, 1000, 1, 42));
    CHECK(value == 17.f);
    printf("PASS %u CPU condition-noise checks: exact seeded parity, bounds and reference-only allocations\n", checks);
    return 0;
}
