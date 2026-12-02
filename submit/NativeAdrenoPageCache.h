/* SPDX-License-Identifier: MIT */
/* NativeAdrenoPageCache.h (Thor, v272): the bookkeeping of the cache of prepared pages.
 *
 * Why.  A buffer object (BO) of a client that is not contiguous is backed by system pages: at BoAlloc the driver
 * makes an IOBufferMemoryDescriptor, wires it (the kernel's VM zeroes and pins every page: 8 to 21 ms for 32 to 64 MiB),
 * walks the physical segments and maintains their caches; at BoFree the descriptor is unwired and the pages go back to
 * the kernel (5 to 11.5 ms).  The render server allocates three such objects for every frame it composes (32, 36 and
 * 64 MiB), and while somebody touches the phone the one prepared spare of 64 MiB is not refilled, so its render thread
 * wires them itself: about 25 ms of stall in every frame, and the kernel spends about 15 ms of processor time a frame
 * at rest (the load lines of the logs of v266 to v269: kernel_task 150 ms in a second of ten frames).
 *
 * What.  A block of pages that a BO no longer needs is not unwired but made as good as new (zeroed, its caches
 * published) and kept, so that the next allocation of the same size takes it at once.  Only the bookkeeping is here;
 * the kernel driver (NativeAdrenoMemory.cpp) and the host test (thor/tests/pagecache) compile these lines over what
 * the includer defines before this header:
 *   NativeAdrenoCachePages       the type of a slot: what a kept block is (its size is 0 when the slot is empty)
 *   NativeAdrenoCacheBytes(slot) an expression: the bytes of a slot (0 when it is empty)
 *   NativeAdrenoCacheNow()       a uint64_t that grows with time
 *   NativeAdrenoCacheSlots       the number of slots (6 unless defined)
 * Every function runs under the includer's own lock, which the caller takes and gives.
 *
 * The rules.  A block is taken by its size exactly (the first slot found).  A block is kept when its size is within
 * the limit, the virtual memory has headroom (the caller says so), and a slot is free or the oldest block can be let go
 * of without breaking the limit; blocks older than the age are let go of whenever one is kept or the sweep runs, and
 * nothing is kept when the cache was not started (a limit of 0).  A block that is let go of is moved out to the caller,
 * which gives its pages back: the table never keeps what it let go of. */
#ifndef NATIVEADRENOPAGECACHE_H
#define NATIVEADRENOPAGECACHE_H
#include <stddef.h>
#include <stdint.h>
#ifndef NativeAdrenoCacheSlots
#define NativeAdrenoCacheSlots 6
#endif
#ifndef NativeAdrenoCacheSizes
#define NativeAdrenoCacheSizes 8
#endif

namespace NativeAdrenoPageCache {

struct Counts {
	uint32_t takes, hits;          /* sizes asked for, and given from the cache */
	uint32_t keeps, no_room, no_headroom, replaced;   /* blocks kept; refused by the limit or by the memory; let go of for a newer one */
	uint32_t aged, swept;          /* blocks let go of for their age when one was kept, and by the sweep */
};

static NativeAdrenoCachePages slots[NativeAdrenoCacheSlots];
static uint64_t times[NativeAdrenoCacheSlots];      /* when each slot was filled: read while it is not empty */
static size_t held, limit;
static uint64_t age, last_use;
static Counts counts;

/* v274 (Thor): the account of sizes.  On the first session of v273 the cache took 1536 and served 63 (the lines ended
 * at the 24th, in the second minute): which sizes are asked for, served and offered is what the next tuning needs.
 * The sizes of the latest asks, at most NativeAdrenoCacheSizes; a size not in the table takes the place of the one
 * asked for least. */
struct Size { size_t bytes; uint32_t takes, hits, offers; };
static Size sizes[NativeAdrenoCacheSizes];

/* The entry of `bytes` in the account of sizes (bytes never 0). */
static inline Size &
sized(size_t bytes)
{
	Size *empty = nullptr, *least = sizes;
	for (unsigned i = 0; i < NativeAdrenoCacheSizes; ++i) {
		if (sizes[i].bytes == bytes) return sizes[i];
		if (!sizes[i].bytes && !empty) empty = &sizes[i];
		if (sizes[i].takes < least->takes) least = &sizes[i];
	}
	if (empty) return *empty = Size{bytes, 0, 0, 0};
	return *least = Size{bytes, 0, 0, 0};
}

/* Under the lock.  Every slot must be empty. */
static inline void
start(size_t limit_bytes, uint64_t age_ticks)
{
	for (unsigned i = 0; i < NativeAdrenoCacheSlots; ++i) times[i] = 0;
	for (auto &size : sizes) size = Size{};
	held = 0;
	limit = limit_bytes;
	age = age_ticks;
	last_use = NativeAdrenoCacheNow();
	counts = Counts{};
}

static inline bool
on()
{
	return limit != 0;
}

/* Let one slot go of its block: the block is moved into `gone` (the caller's array, which holds room for every slot)
 * for the caller to give back, and the slot is made empty. */
static inline void
release(int slot, NativeAdrenoCachePages *gone, unsigned &gone_count)
{
	if (NativeAdrenoCacheBytes(slots[slot])) {
		gone[gone_count++] = slots[slot];
		held -= NativeAdrenoCacheBytes(slots[slot]);
	}
	slots[slot] = NativeAdrenoCachePages{};
	times[slot] = 0;
}

/* A block of this size goes out into `out` and its slot is made empty.  False when there is none of this size (or
 * the cache is off, or the size is 0). */
static inline bool
take(size_t bytes, NativeAdrenoCachePages &out)
{
	if (!bytes || !on()) return false;
	++counts.takes;
	Size &size = sized(bytes);
	++size.takes;
	for (unsigned i = 0; i < NativeAdrenoCacheSlots; ++i) {
		if (NativeAdrenoCacheBytes(slots[i]) == bytes) {
			out = slots[i];
			held -= NativeAdrenoCacheBytes(slots[i]);
			slots[i] = NativeAdrenoCachePages{};
			times[i] = 0;
			++counts.hits;
			++size.hits;
			last_use = NativeAdrenoCacheNow();
			return true;
		}
	}
	return false;
}

/* Where a block of `bytes` goes.  Returns the slot to fill (the caller copies its block into it and calls filled()),
 * or -1 when the limit refuses it, or -2 when the virtual memory has no headroom for it.  Before either answer every
 * block older than the age is let go of, and so is the oldest block when that is what makes room: their blocks are
 * moved into `gone`, up to `gone_count` (the caller gives their pages back; its array holds room for every slot) and
 * their slots are empty now.  The caller that gets a slot must fill it, or give its own block back. */
static inline int
keep(size_t bytes, bool headroom, NativeAdrenoCachePages *gone, unsigned &gone_count)
{
	const uint64_t now = NativeAdrenoCacheNow();
	gone_count = 0;
	int oldest = -1;
	if (bytes) ++sized(bytes).offers;     /* v274: asked for, whether or not it is kept */
	for (unsigned i = 0; i < NativeAdrenoCacheSlots; ++i) {
		const size_t there = NativeAdrenoCacheBytes(slots[i]);
		if (!there) continue;
		if (now - times[i] >= age) {
			release(static_cast<int>(i), gone, gone_count);
			++counts.aged;
		} else if (oldest < 0 || times[i] < times[oldest]) {
			oldest = static_cast<int>(i);
		}
	}
	if (!bytes || bytes > limit) {
		++counts.no_room;
		return -1;
	}
	if (!headroom) {
		++counts.no_headroom;
		return -2;
	}
	int free_slot = -1;
	for (unsigned i = 0; i < NativeAdrenoCacheSlots; ++i) {
		if (!NativeAdrenoCacheBytes(slots[i])) {
			free_slot = static_cast<int>(i);
			break;
		}
	}
	bool room = held + bytes <= limit;
	while (oldest >= 0 && (!room || free_slot < 0)) {
		/* the oldest block goes when that is what makes room or a slot */
		const int which = oldest;
		oldest = -1;
		release(which, gone, gone_count);
		++counts.replaced;
		if (free_slot < 0) free_slot = which;
		room = held + bytes <= limit;
		if (!room) {
			/* the oldest of those left, if the limit is still broken */
			for (unsigned i = 0; i < NativeAdrenoCacheSlots; ++i) {
				if (NativeAdrenoCacheBytes(slots[i]) && (oldest < 0 || times[i] < times[oldest])) oldest = static_cast<int>(i);
			}
		}
	}
	if (!room) {
		++counts.no_room;
		return -1;
	}
	++counts.keeps;
	last_use = now;
	return free_slot;
}

/* The caller copied its block into the slot the table gave it: the table counts its bytes in. */
static inline void
filled(int slot)
{
	held += NativeAdrenoCacheBytes(slots[slot]);
	times[slot] = NativeAdrenoCacheNow();
}

/* The bytes the slots hold. */
static inline size_t
heldBytes()
{
	return held;
}

/* The sweep: every block older than the age is let go of, moved into `gone` (room for every slot) for the caller to
 * give back; how many there were. */
static inline unsigned
sweep(NativeAdrenoCachePages *gone)
{
	const uint64_t now = NativeAdrenoCacheNow();
	unsigned count = 0;
	for (unsigned i = 0; i < NativeAdrenoCacheSlots; ++i) {
		if (NativeAdrenoCacheBytes(slots[i]) && now - times[i] >= age) {
			release(static_cast<int>(i), gone, count);
			++counts.swept;
		}
	}
	return count;
}

/* Nothing was taken or kept for the age. */
static inline bool
resting(uint64_t now)
{
	return now - last_use >= age;
}

/* The table's account equals what the slots hold (a check for the host test and for the log line). */
static inline bool
sound()
{
	size_t sum = 0;
	for (unsigned i = 0; i < NativeAdrenoCacheSlots; ++i) {
		const size_t bytes = NativeAdrenoCacheBytes(slots[i]);
		if (bytes) {
			if (!times[i]) return false;
			sum += bytes;
		} else if (times[i]) return false;
	}
	return sum == held;
}

} /* namespace NativeAdrenoPageCache */
#endif /* NATIVEADRENOPAGECACHE_H */
