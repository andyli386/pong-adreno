/* SPDX-License-Identifier: MIT */
/* NativeAdrenoCacheLanes.h (Thor, v267; v268: a lane number for each lane): one phase of a submit's cache maintenance
 * over several lanes.
 *
 * A submit maintains every imported surface the client's scope names: it publishes each one before the GPU reads and
 * acquires each writable one after the GPU wrote.  In the log of v266 the render server's one phase held 37 surfaces
 * (362 MiB) and took 5.9 ms, so two phases took 12 ms of the 16.7 ms a 60 Hz frame has, on the threads that submit
 * and that wait for the GPU.  Until now only an import of 16 MiB or more was split in two (v173, v258); everything
 * else was one lane.  Here the caller and up to three thread calls take the surfaces one at a time from a shared counter,
 * so a phase takes a quarter of the time on the thread that waits for it.  The cache operations are those of the single
 * lane, on other threads: they are tagged by physical address, so a core maintains lines another core left.
 *
 * The algorithm is written against the primitives the includer defines before this header, so that the kernel driver and
 * a host test (thor/tests/cachelanes) compile the same lines: the lock with its try-lock, sleeping on an event and
 * waking it, the barrier before the first operation, and the dispatch of a worker. */
#ifndef NATIVEADRENOCACHELANES_H
#define NATIVEADRENOCACHELANES_H
#include <stddef.h>
#include <stdint.h>

namespace NativeAdrenoCacheLanes {

constexpr unsigned most = 4;                /* lanes at the most: the caller and three thread calls */
constexpr size_t bytesPerLane = 4u << 20;   /* a lane is worth a thread call for this much work at least */

struct Job {
	void **items;                           /* pinned by the caller until start() returns */
	size_t count;
	int (*maintain)(void *context, void *item, unsigned lane);   /* the caller is lane 0, a worker 1, 2 or 3 */
	void *context;
	uint32_t next;                          /* the next item to take (atomic) */
	uint32_t joined;                        /* workers that took a lane (atomic): at most most - 1 */
	uint32_t active;                        /* lanes still running, the caller included (atomic) */
	volatile int status;                    /* the first failure (atomic): every lane stops taking items */
};

static Job *current;                       /* the job lanes may join: under the lock */

/* One lane: items until there are none or one failed. */
static inline void
run(Job &job, unsigned lane)
{
	for (;;) {
		if (__atomic_load_n(&job.status, __ATOMIC_RELAXED)) break;
		const uint32_t i = __atomic_fetch_add(&job.next, 1, __ATOMIC_RELAXED);
		if (i >= job.count) break;
		const int status = job.maintain(job.context, job.items[i], lane);
		if (status) {
			int first = 0;
			(void)__atomic_compare_exchange_n(&job.status, &first, status, false, __ATOMIC_RELAXED, __ATOMIC_RELAXED);
			break;
		}
	}
}

/* A worker: it counts itself under the lock while the job is current, takes items, and uncounts under the lock; the last
 * lane wakes the caller.  A worker that comes late, after the caller left, finds no job and returns: it never touches
 * the record the caller kept on its stack.  One that comes while another caller's job is current joins that one. */
static inline void
worker()
{
	NativeAdrenoLaneLock();
	Job *job = current;
	if (job) {
		/* A lane of its own (1 to most - 1): a worker more than that (a thread call that runs again after a phase
		 * ended) finds no lane and leaves without being counted. */
		const uint32_t taken = __atomic_fetch_add(&job->joined, 1, __ATOMIC_RELAXED);
		if (taken + 1 < most) {
			const unsigned lane = taken + 1;
			(void)__atomic_fetch_add(&job->active, 1, __ATOMIC_RELAXED);
			NativeAdrenoLaneUnlock();
			run(*job, lane);
			NativeAdrenoLaneLock();
			/* The caller holds one count for as long as it waits: the lane that brings the count back to 1 wakes it. */
			if (__atomic_fetch_sub(&job->active, 1, __ATOMIC_RELAXED) == 2) NativeAdrenoLaneWake(&job->active);
		}
	}
	NativeAdrenoLaneUnlock();
}

/* How many workers a phase is given: by its items and by its bytes, at most three. */
static inline unsigned
workersFor(size_t count, size_t bytes)
{
	if (count < 2) return 0;
	size_t lanes = bytes / bytesPerLane;
	if (lanes < 1) lanes = 1;
	if (lanes > count) lanes = count;
	if (lanes > most) lanes = most;
	return static_cast<unsigned>(lanes - 1);
}

/* The caller: it starts the job, dispatches the workers, takes items itself, and waits until every worker that joined has
 * finished.  Returns false when the lanes are not available (not started, or another caller holds them): the caller
 * then does the work itself, as it did before.  With no worker due it returns false too: nothing is gained there. */
static inline bool
start(void **items, size_t count, size_t bytes, int (*maintain)(void *context, void *item, unsigned lane), void *context,
    int &status)
{
	if (!NativeAdrenoLaneReady() || !NativeAdrenoLaneTryLock()) return false;
	if (current) {
		NativeAdrenoLaneUnlock();
		return false;
	}
	const unsigned workers = workersFor(count, bytes);
	if (!workers) {
		NativeAdrenoLaneUnlock();
		return false;
	}
	Job job{};
	job.items = items; job.count = count; job.maintain = maintain; job.context = context;
	job.next = 0;
	__atomic_store_n(&job.active, 1, __ATOMIC_RELAXED);
	job.status = 0;
	/* This core's writes are completed before another core maintains what they wrote. */
	NativeAdrenoLaneBarrier();
	current = &job;
	for (unsigned i = 0; i < workers; ++i) NativeAdrenoLaneDispatch(i);
	NativeAdrenoLaneUnlock();
	run(job, 0);
	NativeAdrenoLaneLock();
	/* The caller's own count stays until here: 1 means every worker that joined has finished. */
	while (__atomic_load_n(&job.active, __ATOMIC_ACQUIRE) != 1) NativeAdrenoLaneSleep(&job.active);
	/* No lane can join any more: a worker takes the job and counts itself under this lock. */
	current = nullptr;
	NativeAdrenoLaneUnlock();
	status = job.status;
	return true;
}

} /* namespace NativeAdrenoCacheLanes */
#endif /* NATIVEADRENOCACHELANES_H */
