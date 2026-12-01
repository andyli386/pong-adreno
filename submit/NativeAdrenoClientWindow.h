/* SPDX-License-Identifier: MIT */
/* NativeAdrenoClientWindow.h (Thor, v273): the window of the GPU's virtual addresses that a user client maps in.
 *
 * Why.  Every BO and every imported surface of a process is mapped into that process's own window of the one GPU
 * address space, and the bridge keeps its addresses below 4 GiB.  The render server holds 0x20000000-0x70000000
 * (it used all of it in the wallpaper picker on v269); SpringBoard was given 0x70000000-0x90000000 and never opens
 * the device; every other process had to find a hole in 0x90000000-0x100000000, asking 384 MiB when its name says
 * Poster or Wallpaper (MercuryPoster ran out of addresses with 128 MiB on an earlier version), 256 MiB for InputUI
 * and Preferences, 128 MiB otherwise, and less by steps of 64 MiB until something fitted.  On v269, in the picker,
 * five leases filled those 1792 MiB and the next mounts failed with NoSpace (AegirPoster seven times, once
 * MercuryPosterExtension): a process without a device aborts as soon as it asks the device for anything.  The Metal
 * client list grew by sixteen names since, so it would have failed far more often.
 *
 * The rule from v273.  A process whose name says Poster or Wallpaper asks for a quarter of what is free when it comes,
 * never more than 384 MiB and never less than 64 MiB, in whole steps: the first ones get what they need and the later ones
 * still find a window (on an empty aperture: 384, 384, 384, 256, 192, 128, 128 and then 64 MiB each: fourteen windows, one
 * for every client slot there is).  InputUI and Preferences ask for 256 MiB, anything else for 128 MiB.  Whatever is
 * asked, the search goes down by 64 MiB until a hole fits.  The hole is looked for where every client but the render
 * server was put until v272 (0x90000000 to the end of the 4 GiB space) first; SpringBoard's window (0x70000000-0x90000000,
 * given to SpringBoard by the first driver and used by no client until v273) is a reserve that is taken only when nothing
 * fits above.  SpringBoard's window counts as taken only while SpringBoard is a client, and SpringBoard's mount is
 * refused (not overlapped) while another client holds it.  Nothing is ever relocated: a live mapping keeps its addresses.
 *
 * Only the rule is here; the kernel driver (NativeAdrenoPublish.cpp) and the host test of the device repository
 * (thor/tests/clientwindows) compile these lines alike.  The namespace is named in the plural: the publisher has a
 * struct of the singular name, its own record of a window (start, bytes). */

#ifndef NATIVEADRENOCLIENTWINDOW_H
#define NATIVEADRENOCLIENTWINDOW_H
#include <stddef.h>
#include <stdint.h>
#include <string.h>

namespace NativeAdrenoClientWindows {

enum : unsigned {most = 16};                        /* client slots: the render server's is 0, SpringBoard's is 1 */
enum : uint64_t {
    renderStart = 0x20000000ull, renderBytes = 0x50000000ull,
    boardStart = 0x70000000ull, boardBytes = 0x20000000ull,
    apertureStart = boardStart, apertureEnd = 0x100000000ull,
    upperStart = 0x90000000ull,                    /* where every client but the render server was put until v272 */
    step = 0x04000000ull,                           /* 64 MiB: the least window and the step of the search */
    mostPoster = 0x18000000ull,                     /* 384 MiB */
    middle = 0x10000000ull                          /* 256 MiB */
};

struct Window {
    uint64_t start = 0, bytes = 0;                 /* bytes 0: no window */
};

/* What the publisher keeps: whether a slot is live and its window. */
struct Table {
    bool live[most]{};
    Window window[most]{};
};

/* A process of the wallpaper: its name says Poster or Wallpaper in its first twenty letters. */
static inline bool
poster(const char *name)
{
    for (unsigned at = 0; at < 20 && name[at]; ++at) {
        if (!strncmp(name + at, "Poster", 6) || !strncmp(name + at, "Wallpaper", 9)) return true;
    }
    return false;
}

/* The bytes of the aperture that no live window holds (slots 1 and more; they do not overlap). */
static inline uint64_t
freeRoom(const Table &table)
{
    uint64_t held = 0;
    for (unsigned i = 1; i < most; ++i) {
        if (table.live[i]) held += table.window[i].bytes;
    }
    return apertureEnd - apertureStart > held ? apertureEnd - apertureStart - held : 0;
}

/* What a client asks for at the most, in whole steps. */
static inline uint64_t
asked(const char *name, uint64_t free)
{
    if (poster(name)) {
        uint64_t quarter = free / 4;
        if (quarter > mostPoster) quarter = mostPoster;
        if (quarter < step) quarter = step;
        return quarter - quarter % step;
    }
    return (!strcmp(name, "InputUI") || !strcmp(name, "Preferences")) ? middle : step * 2;
}

/* The first hole of `amount` bytes between `from` and `to` that no live window of slots 1 and more touches. */
static inline Window
hole(const Table &table, uint64_t amount, uint64_t from, uint64_t to)
{
    for (uint64_t start = from; start + amount <= to;) {
        uint64_t next = start;
        for (unsigned i = 1; i < most; ++i) {
            if (!table.live[i]) continue;
            const Window &window = table.window[i];
            if (start < window.start + window.bytes && window.start < start + amount && next < window.start + window.bytes) {
                next = window.start + window.bytes;
            }
        }
        if (next == start) return {start, amount};
        start = next;
    }
    return {};
}

/* The window looked for: in the upper part of the aperture first (0x90000000 to its end), then in SpringBoard's part
 * (0x70000000-0x90000000), which is taken only when nothing fits above. */
static inline Window
find(const Table &table, uint64_t amount)
{
    if (!amount || (amount & (step - 1))) return {};
    const Window upper = hole(table, amount, upperStart, apertureEnd);
    return upper.bytes ? upper : hole(table, amount, boardStart, upperStart);
}

/* The window of the client that takes `slot`: fixed for the render server and for SpringBoard; for any other, what
 * it asks and less by steps until a hole fits (the upper part of the aperture first); no window when nothing of a
 * step fits. */
static inline Window
of(const Table &table, unsigned slot, const char *name)
{
    if (slot == 0) return {renderStart, renderBytes};
    if (slot == 1) return {boardStart, boardBytes};
    for (uint64_t amount = asked(name, freeRoom(table)); amount >= step && amount != 0; amount -= step) {
        const Window window = find(table, amount);
        if (window.bytes) return window;
        if (amount == step) break;                  /* the step below would pass through zero */
    }
    return {};
}

/* Whether SpringBoard's fixed window is free of the windows of the other clients. */
static inline bool
boardRoom(const Table &table)
{
    for (unsigned i = 2; i < most; ++i) {
        if (!table.live[i]) continue;
        const Window &window = table.window[i];
        if (boardStart < window.start + window.bytes && window.start < boardStart + boardBytes) return false;
    }
    return true;
}

} /* namespace NativeAdrenoClientWindows */
#endif /* NATIVEADRENOCLIENTWINDOW_H */
