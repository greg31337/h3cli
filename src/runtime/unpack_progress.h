#ifndef H3_UNPACK_PROGRESS_H
#define H3_UNPACK_PROGRESS_H

#include <stdint.h>
#include <stdio.h>
#include <unistd.h>

typedef struct {
    uint64_t total, written;
    unsigned percent;
    int terminal;
} h3_unpack_progress;

static inline h3_unpack_progress h3_unpack_begin(uint64_t total) {
    h3_unpack_progress progress = {.total = total, .terminal = isatty(STDERR_FILENO)};
    fputs("h3cli: Unpacking bundled runtime for first use...\n", stderr);
    if (progress.terminal)
        fputs("  0%\r", stderr);
    return progress;
}

static inline void h3_unpack_advance(h3_unpack_progress *progress, size_t bytes) {
    if (!progress->terminal || !progress->total)
        return;
    progress->written += bytes;
    unsigned percent = (unsigned)(progress->written * 100 / progress->total);
    /* Reserve 100% for successful verification and publication of the cache. */
    if (percent > progress->percent && percent < 100) {
        progress->percent = percent;
        fprintf(stderr, "%3u%%\r", percent);
    }
}

static inline void h3_unpack_finish(const h3_unpack_progress *progress) {
    if (progress->terminal)
        fputs("100%\n", stderr);
    fputs("h3cli: Bundled runtime ready.\n", stderr);
}

#endif
