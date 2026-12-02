# PongAdreno

Adreno 730 平台支持：GMU、CP、HFI、ZAP 认证、SMMU 与 scanout，冷启动按原厂顺序进行。

## 适配硬件

- SM8475 的 Adreno 730（Cape GPUCC）：两路 LUCID_OLE PLL 配置，GPU SMMU 为 QSMMU V500（ACTLR `0x32b`）
- GPU 中断 SPI300 / GIC INTID332；SID 0/1 与 mask `0x400` 的 user 与 lpac 上下文
- `pong_adreno_start=1` 才发起一次异步冷启动；否则不碰 GPU MMIO

## 仓库关系

Pong 专属实现，不来自 `UniXNU/Adreno740`（那是 740 的固件与寄存器）。`ArmSmmu4K/` 供 Wi-Fi 与音频共用，`submit/` 是 NativeAdreno 的 Mesa/Turnip 侧。

## 说明

- `PongAdrenoCpProfile.h` 由 NothingOSS SM8475 gen7 源码生成，是 GPL-2.0-only；其余多为 BSD-2-Clause-Patent 与 MIT，逐文件 SPDX 标注。

构建、接口与组件目录见 [UniXNU 组件目录](https://unixnu.com/reference/components)，板级输入与编译入口在 [UniXNU-pong](https://github.com/Chengdong-Yu/UniXNU-pong)。

## Sheng activation chain / Pong20G81

Pong uses Nothing's SM8475 bootstrap ordering: CP initialization packets,
real RPTR drain plus RBBM idle, authenticated ZAP, an unfenced nonsecure
switch, then a real CP memory write and timestamp fence. Sheng's ordinary
fence-before-ZAP startup must not replace this board sequence. IRQ/timer,
native user clients and system Metal discovery follow actual CP execution. `NativeAdrenoPwrupList` packs Pong's
register list; `NativeAdrenoIrq` owns and acknowledges Pong SPI300/INTID332.
The former ACK-clear wait at GBIF release has been removed: ACK indicates
halt completion and is not Sheng's release prerequisite.

Pong's Cape GPUCC also needs its two LUCID_OLE PLL configurations before
GMU rate requests: PLL0 L/alpha `0x1d/0xb000`, PLL1 `0x34/0x1555`, with
the Cape calibration/configuration values. Running PLLs are preserved;
stopped PLLs are left in STANDBY for firmware rate control. Initial GMU/HUB
clocks still use GPLL0. CX GBIF halt is released before CM3 boot as in
Nothing's gen7 driver. The GPU SMMU is QSMMU V500, so its ACTLR remains
Pong's DT value `0x32b`, rather than borrowing Sheng's MMU-500 workaround.
Fence timeouts now also latch real SMMU faults and retain DMA memory.

Pong's live DT also declares `gfx3d_lpac` at SID1/mask0x400, in addition
to `gfx3d_user` at SID0/mask0x400. The A730 firmware starts its BR/BV/LPAC
engines before processing PM4; BR at PC0xa2 waits for their THREAD_SYNC
semaphore. Lease exact SIDs0/0x400/1/0x401 in the same single GPU context
so all engines can read the uploaded firmware and shared BOs. The secure
SID2/0x402 remains outside this lease. Include the vendor's terminal dynamic
restore triplet `PIPE_NONE, RBBM_PERFCTR_CNTL, 1` even with counters disabled.

A 256MiB BO pool is requested before fragmentation (halving on allocation
failure). The CPU uses WC buffers and the submit path reasserts real pmap
attributes, matching Sheng. GPU fence waits sleep on IRQ wakeups with bounded
timeouts. The render server retains its own 1GiB GPU address window.

`--metal-accelerator` includes the original20G81 base implementation in the
prelink. Only its empty IOAcceleratorES metaclass is initialized; the original
Apple IOSurface/AGX providers do not replace Pong's working services. The
Pong accelerator class is initialized afterwards and routes native clients
to the same real CP backend. Board clock, GMEM, SID, ZAP and firmware values
remain those of SM8475 rather than the A740 board.

## v99: actual v98 failure and scanout handoff

The v98 pmsg confirms GMU native4K context setup succeeded, then GPU/SQE
preparation returned `0xe00002c2`. SQE is75920 payload bytes, while
`NativeAdrenoMemory::publishForDevice` owns full4096-byte pages. Publish the
owned0x13000 backing, not the short payload; likewise publish the full restore
list page. Buffer budgets remain allocation budgets, not alignments.

`PongAdrenoScanout.cpp` adapts NativeMobileDisplay's offer/wait/complete
transport to Pong's existing Mini framebuffer. A separate backboardd connection
(`0x4148`) exposes only the actual framebuffer and offered IOSurface pages.
It leaves the BO/submission connection available while the worker waits.
`pong_gpu_scanout=1` enables the path. The20G81 Metal plugin imports the real
pages and uses NativeMetal's GPU blit presenter; only real command completion
retires an offered frame. Timeout/error after delivery retains DMA backing and
the previous screen. Before delivery, CPU scanout remains available. Reopening
a rejected scanout connection does not disconnect an existing owner.

Initial supported layout: one full-panel, unscaled, plain BGRA surface with
the panel pitch. Multi-layer/scaled/other-format swaps retain existing CPU
composition. No synthetic workload, readback validation, fake completion,
arbitrary physical-memory API or A740 board profile is introduced.
This source/compiled path alone does not establish hardware acceleration;
actual CP/Metal/scanout results must come from the next device log.

## Sources and differences

- Pong's captured `evidence/recovery-20261020/live.dts`: GPU chip id
  `0x07030002`, model Adreno730v3, Cape GPUCC, GMU `0x03d68000/0x37000`,
  RSCC `0x03d50000/0x10000`, GPU SMMU `0x03da0000/0x40000`, GMU SID 5.
- [Nothing SM8475 source](https://github.com/NothingOSS/android_kernel_msm-5.10_nothing_sm8475/tree/sm8475/t/drivers/gpu/msm):
  gen7_reg.h, adreno_gen7_gmu.c, adreno_gen7_hfi.c, adreno_hfi.h and
  adreno-gpulist.h. The matching gen7-4-0 profile uses 2 MiB GMEM,
  gmu_gen70000.bin, a730_sqe.fw and a730_zap. Its clocks are described in
  drivers/clk/qcom/gpucc-waipio.c, with the `qcom,cape-gpucc` fixup.
- [UniXNU AdrenoFirmware](https://github.com/UniXNU/AdrenoFirmware):
  original firmware structure planner and the basis of the isolated HFI fork.
- UniXNU-Sheng/package/ShengGmu.c: startup structure and one-shot failure
  policy. No A740 register map, firmware hash or clock/voltage votes were copied.
- Earlier port redwood_adreno.c: separation of platform power,
  native4K GMU/GPU mappings, ZAP authentication, CP start and user-client
  publication. Its A642L register/firmware values are not applicable here.

In particular, this Pong vendor HFI implementation reserves 17 header slots:
the table is 210 dwords, followed by queue storage at byte 848 (16-byte
alignment). Three queues are active; the debug priority is 40. The current
Sheng transport instead uses table field 168, page-spaced queues and other
header fields. The Pong fork uses the actual vendor layout and leaves its
reserved fields zero. A matching sequence alone is insufficient: require an
actual ACK packet type. RSCC sequencer memory starts at dword 0x180 here.

Mesa's freedreno device table names this exact `0x07030002` revision
Adreno730v3 / FD725 (A7XX Gen1) with a revision-specific compiler property.
Do not change the ID to FD730/`0x07030001` or A740 to pass a profile check.
The GMU timer's offset relative to Pong's mapping is 0x16220/0x16224,
not Sheng's 0x14220/0x14224. The supplied DT declares 21 context banks and
24 stream slots; these are capacity facts, not permission to take a bank.

## Implemented module

- `PongAdrenoPlatform.cpp`: actual Pong GCC, APSS DRV2 active TCS3 and
  command-db adapters, cold-master ownership, contiguous native4K allocations,
  real cache maintenance, exact GMU SID5/0x405 context setup and bounded
  firmware/HFI/power startup. It checks actual GX-off/CM3-reset prerequisites
  and refuses to take over a live GPU. Until a shared RPMh aggregator exists,
  parent CX/MX votes retain the highest ACTUAL allowed AUX corner without
  changing CPU/GPU frequency. Only TCS3 is used; sleep/wake votes are intact.
  GMU faults are polled during every hardware wait with IRQs explicitly
  masked, fault reporting enabled and retained DMA backing on failure.
  Stage/results are written to the independent ramoops diagnostic pmsg area.
  Normal boot continues after PASS/FAIL/SKIP. GMU completion alone does not
  qualify CP execution or Metal readiness.
  v95 uses real command ISSUED|COMPL plus idle/fresh-transaction observation
  for polled RSC completion, not an enabled-IRQ prerequisite. It checks
  active TCS4 for conflicting ARC work and reclaims only its own trigger.
- `PongAdrenoGmu.c`: SM8475 resource windows/identity, native4K backing
  requirements, firmware load plan, Pong RSCC/PDC sequence, real cache/TCM
  upload, GMU chip-id conversion to 0x07030200, fresh CM3/HFI readiness waits.
  All I/O uses bounded window callbacks and actual platform prerequisite
  callbacks. Timeout and iteration bounds apply; failure after mutation
  poisons the device, attempts reset and retains DMA backing.
- `PongAdrenoHfi.c`: isolated actual-Pong queue serialization and matching
  ACK transport; no fabricated ACK/fence and no GPU-ready service publication.
- `AdrenoFirmware.c`: original structural firmware planner. No runtime
  image hash, image readback audit or benchmark is introduced.
- `PongAdrenoSmmu.c` / `ArmSmmu4K/`: leased native4K GPU/GMU context and
  exact stream attachment, physical table checks, observation and fault-first
  stop. GPU SID0/0x400/1/0x401 and GMU SID5/0x405 are separate exact routes. Capacity
  does not establish ownership. The v94 adapter leases only cold GMU routes,
  applies Pong's actual ACTLR policy and uses explicit synchronous fault
  polling. The CP now has a separate owned bank0 lower-region context in
  `PongAdrenoCp.cpp`; user/LPAC routes are leased while GX is stopped;
  secure and GMU routes are excluded.
  The local fork no longer silently accepts TBI/ASIDPNE readback differences
  observed only on Sheng. A Pong exception requires actual Pong evidence.
- `PongAdrenoPower.c`: reads actual retained command-db aux data and builds
  Pong's 58-word PERF and159-word BW payloads. It uses rounded primary ARC
  corners to select secondary dependencies, actual gfx/mx/cx levels, zero
  DDR average, peak votes and the actual ACV/CN0 encoding. This serializer
  does not invent command-db addresses; the platform adapter issues the
  actual parent RPMh votes before calling it.
- `PongAdrenoClocks.c`: bounded CX GDSC and Cape200MHz GMU/150MHz HUB/XO
  clock setup, GCC and GPUCC branches. Parent clocks/votes and exclusive
  stopped-master ownership are prerequisites. No A740 PLL program is reused.
- `PongAdrenoGmuStartPower`: real matching-ACK PERF -> BW -> CORE_FW_START
  -> selected blocking GX/BW vote after actual HFI readiness. Darwin24 defaults
  to `pong_gpu_pwrlevel=0` (Pong DT 900 MHz, DDR index11); `=11` restores
  the previous 285 MHz request. Frequency, ARC dependencies and bandwidth
  remain paired; GMU acknowledgement is not a measurement of actual frequency.
  Vendor START10
  belongs later in GPU boot before OOB_GPU, not in this cold HFI sequence.
- `PongAdrenoZap.c`: structural split ELF32 MDT planner and actual PAS13
  shutdown/init/mem-setup/auth-reset flow through a bounded SCM adapter.
  Pong's load header selects `a730_zap.b01`; its `.b02` is certificate/hash
  metadata. Repack the actual header and separate signature file as the
  vendor loader does; no assumption about the packed MDT tail is needed.
  Reservation is0x8b91a000/0x2000, with the PAS image span derived
  from the ELF and rounded to4KiB. Metadata must use retained contiguous
  non-cacheable native4K backing (the vendor XPU requirement). No SCM error
  is turned into an assumed previously-loaded success. No host hash is run.
- `submit/`: generic A7xx PM4/ring/CP-init/timer fork from NativeAdreno.
  Pong CP_ME_INIT disables unnegotiated DMS with bit11; GMU timestamps use
  actual SM8475 offsets0x16220/24. These modules compile and link but do not
  run until GX, actual a730 SQE/ZAP, GPU context ownership and a completed
  init fence are established. No A740 hardware-init table is imported.
- `scripts/build-pong-adreno-platform.py`: derives register facts from the
  matching Nothing gen7_reg.h and builds an arm64 kernel archive. The
  generated register header and build report live beside that archive. Use
  kernel mode, general registers only (no SIMD), and the kernel's iOS16.0
  deployment floor; the runtime target remains the existing 16.6.1 system.

All CPU pages/backing translations must be 4 KiB. A 16 KiB hardware TCM
extent or four-page HFI allocation is not a 16 KiB CPU subpage configuration.
The caller must provide real powered/exclusive mappings, real native4K SMMU
ownership and real cache publication before calling the GMU loader. Merely
copying a firmware file or setting a software flag does not establish them.

## Build artifacts and phone state

Local development artifacts are under
`/Volumes/PongDev/build/Pong-iOS16-adreno-development/`. `platform/` contains
the current kernel archive and its exact compiler commands; `metal/` and
`turnip/` contain the iOS16.6.1 userspace bridge and Vulkan library. See
`../PongMetal/README.md` for the remaining private iOS ABI work.

v93 used the saved v92 kernel with an inactive GMU/HFI foundation. v94
attempted startup but recorded `FAIL parent votes`; no CX clock, SMMU or
firmware stage ran. Its later panic was PID1 exiting because a packager
dropped the RAM helper boot argument and ran the old console-stdout helper.
v95 fixes that argument inheritance and the polled completion logic. See
`/Volumes/PongDev/build/Pong-iOS16-v95-adreno-panic-fix/NOTES.md` for the
actual evidence, construction and boot command/result. The software UI,
touch and saved v92/v93 kernels are retained. The userspace Metal/Turnip
libraries are not installed by v94.

## v96 CP and native user client

`PongAdrenoCp.cpp` connects actual gen7-4-0 HWCG/GBIF/protection/restore
facts generated from Nothing's matching source. It uses2MiB GMEM and
uche_gmem_alignment0, not Sheng's3MiB/16MiB window. SQE skips its vendor
header dword. DMS/IFPC/preemption remain disabled; CP init keeps DMS bit11.
GPU SID0/0x400/1/0x401, ACTLR0x32b and bank0 are leased while masters are stopped.
GMU OOB_GPU and START10 require fresh real ACKs; GX power/clock status is
checked before any GX MMIO. The ring then submits CP init, waits for its
real timestamp, authenticates Pong's b01 code/b02 metadata through PAS13,
and submits CP_SET_SECURE_MODE0 with another real fence. No synthetic
workload or content/hash verification runs.

ZAP0x8b91a000/0x2000 is retained before VM allocations when inside the
XNU window; overlap with an existing boot payload refuses authorization.
SCM uses bounded SMCCC64/QCOM A6 resume and real errors; no unconditional
shutdown of an unloaded PAS. HFI bidirectional pages use matching normal
NC/WC CPU attributes, rather than cached volatile reads of stale ACKs.

`PongAdrenoClient.cpp` serves the fixed NativeAdreno1..16 methods on
`NativeAdrenoGpuPublished`: native4KiB BO allocation/import, scoped GPU VA
windows, matching CPU-map descriptors/lease teardown, queues, submission,
real fences/status/counter. Every map/unmap drains actual jobs first;
failed retirement retains ownership. Import pins only the caller's pages.
No arbitrary physical-memory API, AGX ABI, sandbox bypass or mailbox is
included. The first Pong client uses explicit cache maintenance; no
Sheng WC/coherence qualification or per-IB content probes are inherited.

## Thor v272: the cache of prepared pages

A buffer object that is not contiguous is backed by system pages: at BoAlloc `prepareSystem` makes an
IOBufferMemoryDescriptor, the kernel's VM wires and zeroes it page by page, and at BoFree the descriptor is unwired.
On the Xiaomi 12S Ultra (SM8475) that is 8 to 21 ms for 32 to 64 MiB, the render server allocates three such objects
for every frame, and with the one prepared spare of 64 MiB gone its render thread wires them itself. From v272 the pages
of a freed BO are made as good as new where they come back (zeroed, caches published, the walk of segments saved) and
kept in six slots; the next BO of the same size takes them. The rules are in `submit/NativeAdrenoPageCache.h`, a
header the kernel and the host test of the device repository (`thor/tests/pagecache`) compile alike.

- Switch: `/chosen thor-gpu-bo-cache`, the most the cache keeps in MiB. Without it (or 0) every way is as before.
- Limits: a block stays only while the kernel's VM has headroom above its own target; the oldest block goes when a
  newer one needs the slot or the room; a block nobody took for eight seconds returns to the kernel.
- Lines: `PONG GPU PAGE CACHE V272: ...` at the start and every 64 takes; `page_cache=` in `PONG GPU MEM FREE DETAIL`.

Built and checked on the Mac only (the kernel links, the host test passes in three builds). Not yet run on a phone.

## Thor v273: the window of a client and two faults of v272

- **The window of a client** (`submit/NativeAdrenoClientWindow.h`): a process maps its BOs and its imported surfaces
  into its own window of the GPU's address space, and the bridge keeps addresses below 4 GiB. On v269, in the
  wallpaper picker, five leases filled the aperture that the other clients share and the next mounts failed with
  NoSpace (AegirPoster seven times): a process without a device aborts as soon as it asks it for anything. From v273
  a process whose name says Poster or Wallpaper asks for a quarter of what is free (never more than 384 MiB, never
  less than 64 MiB, in whole steps), and the search goes down by 64 MiB until a hole fits. The hole is looked for in
  the upper part of the aperture first (0x90000000 to the end of the 4 GiB space: where every client but the render
  server was put until v272), and SpringBoard's window (0x70000000-0x90000000, used by no client until now) is a
  reserve, taken only when nothing fits above; while another client holds it, SpringBoard's mount is refused, never
  overlapped (SpringBoard is not in the Metal client list and never mounted on v269; if it is ever added while a
  client holds the reserve, its mount stays refused until that client goes). On an empty aperture fourteen windows are given (384, 384, 384, 256, 192, 128, 128, then 64 MiB each):
  one for every client slot there is. The rule is a header that the kernel and the host test of the device repository
  (`thor/tests/clientwindows`) compile alike. Lines: `NativeAdreno: <process> VA lease=<n>MiB start=0x<address> slot=<n>`,
  and at a failure `Pong Adreno: client <process> mount failed: no address window of 64 MiB or more is free (...)` or
  `... every client slot is taken (16)`.
- **The cache of prepared pages** (v272) zeroed a block through an address its descriptor does not have (a system BO's
  descriptor is a pageable object with no kernel address), so it never kept anything: from v273 the pages are found with
  `getPhysicalSegment` and zeroed through the kernel's direct map of each (`phystokv_range`), then published as new
  pages are. A sweep also gives every block back when the kernel's VM has little above its target.

Built and checked on the Mac only (the kernel links, the host tests pass). Not yet run on a phone.

## Remaining hardware qualification

The connected v96 path compiles/links; only actual phone results establish
which stages executed. General asynchronous IRQ/scheduling, reset/resume,
Metal discovery and GPU IOSurface presentation remain unqualified. Current
work uses bounded synchronous completion/fault polling with IRQs masked.
The userspace20G81 bundle is staged privately, with optional Apple heap and
compression assumptions disabled; it is not an automatically exposed Metal
accelerator. No GMU-only success is reported as hardware acceleration.

## 许可

逐文件 SPDX：`PongAdrenoCpProfile.h` 为 GPL-2.0-only（`LICENSE-GPL-2.0-only`）；`AdrenoFirmware.*`、`PongAdrenoClocks.*`、`PongAdrenoGmu.*`、`PongAdrenoHfi.*`、`PongAdrenoPlatform.cpp`、`PongAdrenoPower.*`、`PongAdrenoScanout.*`、`PongAdrenoSmmu.*`、`PongAdrenoZap.*`、`PongScanoutWire.h` 为 BSD-2-Clause-Patent（`LICENSE`）；其余为 MIT，派生自 AdrenoMetal / NativeMetal（Copyright (c) 2026 NativeMetal contributors）。

## Thor v274: the page cache goes on reporting, with an account of sizes

On the first session of v273 the cache of prepared pages reported 24 lines, all in the second minute (1536 takes, 63
served), and nothing was known of the hours after. From v274 a line comes every 64 takes for the first 24, then every
4096 takes (at most 120 more), and a second line follows each: `PONG GPU PAGE CACHE V274: takes=<n> sizes: <MiB>
<takes>/<served>/<offered>, ...` for the eight sizes of the latest asks (`submit/NativeAdrenoPageCache.h`: a size not in
the table takes the place of the one asked for least). That account is what the next tuning of the cache needs.
