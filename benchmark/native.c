/* Measurement control: unverified scalar row-major left-fold matmul. */
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include <stdlib.h>
#include <time.h>

#if defined(__GNUC__) || defined(__clang__)
__attribute__((noinline))
#endif
static double *product(const double *a, const double *b, size_t m, size_t k, size_t n) {
    double *out = malloc(m * n * sizeof(*out));
    if (!out) {
        perror("malloc");
        exit(1);
    }
    for (size_t row = 0; row < m; row++)
        for (size_t col = 0; col < n; col++) {
            double sum = 0.0;
            for (size_t t = 0; t < k; t++)
                sum += a[row * k + t] * b[t * n + col];
            out[row * n + col] = sum;
        }
    return out;
}
static unsigned long long nanos(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts)) {
        perror("clock_gettime");
        exit(1);
    }
    return (unsigned long long)ts.tv_sec * 1000000000ULL + (unsigned long long)ts.tv_nsec;
}
static void bench(size_t m, size_t k, size_t n, size_t reps) {
    double *a = malloc(m * k * sizeof(*a)), *b = malloc(k * n * sizeof(*b));
    if (!a || !b) {
        perror("malloc");
        exit(1);
    }
    for (size_t i = 0; i < m * k; i++)
        a[i] = ((double)(i % 19) - 9.0) / 8.0;
    for (size_t i = 0; i < k * n; i++)
        b[i] = ((double)(i % 13) - 6.0) / 8.0;
    for (int i = 0; i < 10; i++) {
        double *warm = product(a, b, m, k, n);
        free(warm);
    }
    double *out = NULL;
    unsigned long long elapsed;
    for (;;) {
        unsigned long long start = nanos();
        for (size_t i = 0; i < reps; i++) {
            double *next = product(a, b, m, k, n);
            free(out);
            out = next;
#if defined(__GNUC__) || defined(__clang__)
            __asm__ __volatile__("" : : "g"(out) : "memory");
#endif
        }
        elapsed = nanos() - start;
        if (elapsed >= 50000000ULL) break;
        if (reps > SIZE_MAX / 2) {
            fputs("repetition count overflow\n", stderr);
            exit(1);
        }
        reps *= 2;
    }
    printf("MAT %zu %zu %zu %zu %llu\n", m, k, n, reps, elapsed);
    for (size_t i = 0; i < m * n; i++)
        printf("%.17g\n", out[i]);
    free(a);
    free(b);
    free(out);
}
int main(int argc, char **argv) {
    if (argc > 2 || (argc == 2 && strcmp(argv[1], "--reverse") != 0)) {
        fputs("usage: control [--reverse]\n", stderr);
        return 2;
    }
    if (argc == 2) {
        bench(64, 64, 64, 10);
        bench(32, 32, 32, 40);
        bench(13, 17, 11, 100);
    } else {
        bench(13, 17, 11, 100);
        bench(32, 32, 32, 40);
        bench(64, 64, 64, 10);
    }
    return 0;
}
