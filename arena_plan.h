// arena planer purpose is to create optimized memory arena for tensors
// It does dry-run on cfg files before network forward to create best possible memory arena
#ifndef ARENA_PLAN_H
#define ARENA_PLAN_H

#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>

// every block starts at a multiple of 16 floats = 64 B (cache line on Cortex-A72)
#define ARENA_ALIGN_FLOATS 16

typedef struct {
    size_t offset;
    size_t size;
} ArenaBlock;

typedef struct {
    ArenaBlock *free_blocks; // "holes" in arena, merged if are neighbors (basicly a vector of Arena Block)
    size_t free_count; // free blocks count
    size_t free_capacity; //capacity of free_block arena
    size_t end; // first float after the last used block
    size_t peak; // highest value `end` ever reached = size of the arena we need
} ArenaPlanner;

static size_t arena_round_up(const size_t floats) {
    return (floats + ARENA_ALIGN_FLOATS - 1) / ARENA_ALIGN_FLOATS * ARENA_ALIGN_FLOATS;
}

static void arena_planner_init(ArenaPlanner *p) {
    p->free_blocks = NULL;
    p->free_count = p->free_capacity = 0;
    p->end = p->peak = 0;
}

static void arena_planner_free(ArenaPlanner *p) {
    free(p->free_blocks);
    arena_planner_init(p);
}

//shift rest of free blocks
static void arena_remove_free(ArenaPlanner *p, const size_t idx) {
    for (size_t i = idx + 1; i < p->free_count; ++i) {
        p->free_blocks[i - 1] = p->free_blocks[i];
    }
    p->free_count--;
}

// it finds the best fitting hole available if there is none new block is added at the end of arena planner

static size_t arena_plan_alloc(ArenaPlanner *p, const size_t floats) {
    size_t best = p->free_count;
    for (size_t i = 0; i < p->free_count; ++i) {
        const size_t s = p->free_blocks[i].size;
        if (s >= floats && (best == p->free_count || s < p->free_blocks[best].size)) best = i;
    }
    //if there is a fitting block
    if (best != p->free_count) {
        const size_t offset = p->free_blocks[best].offset;
        //clean removal of best free block
        if (p->free_blocks[best].size == floats) {
            arena_remove_free(p, best);
        }
        // shrink this block
        else {
            p->free_blocks[best].offset += floats;
            p->free_blocks[best].size -= floats;
        }
        return offset;
    }
    //it ther is no fitting block we grow arena
    const size_t offset = p->end;
    p->end += floats;
    if (p->end > p->peak) p->peak = p->end;
    return offset;
}

// realese block if not used anymore: merge with neighbouring holes, and if it touches the end of the arena just shrink `end`
static void arena_plan_release(ArenaPlanner *p, const size_t offset, const size_t floats) {
    size_t pos = 0;
    while (pos < p->free_count && p->free_blocks[pos].offset < offset) pos++;

    if (p->free_count == p->free_capacity) {
        if (p->free_capacity != 0) {
            p->free_capacity = p->free_capacity * 2;
        } else {
            p->free_capacity = 16;
        }
        ArenaBlock *nb = (ArenaBlock *) realloc(p->free_blocks, p->free_capacity * sizeof(ArenaBlock));
        if (!nb) {
            fprintf(stderr, "CRITICAL ERROR: no memory for arena planner\n");
            exit(1);
        }
        p->free_blocks = nb;
    }

    for (size_t i = p->free_count; i > pos; --i) {
        p->free_blocks[i] = p->free_blocks[i - 1];
    }
    p->free_blocks[pos].offset = offset;
    p->free_blocks[pos].size = floats;
    p->free_count++;

    // merge with right neighbour
    if (pos + 1 < p->free_count &&
        p->free_blocks[pos].offset + p->free_blocks[pos].size == p->free_blocks[pos + 1].offset) {
        p->free_blocks[pos].size += p->free_blocks[pos + 1].size;
        arena_remove_free(p, pos + 1);
    }

    //merge with left neighbour
    if (pos > 0 &&
        p->free_blocks[pos - 1].offset + p->free_blocks[pos - 1].size == p->free_blocks[pos].offset) {
        p->free_blocks[pos - 1].size += p->free_blocks[pos].size;
        arena_remove_free(p, pos);
        pos--;
    }
    //delete tail if it was last block in arena
    if (p->free_blocks[pos].offset + p->free_blocks[pos].size == p->end) {
        p->end = p->free_blocks[pos].offset;
        arena_remove_free(p, pos);
    }
}

#endif
