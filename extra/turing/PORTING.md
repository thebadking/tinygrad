# Turing (TU116, GTX 1660 SUPER, 10de:21c4) on Apple Silicon through TinyGPU

Goal: compute (inference) only. No display, no Metal, no games.
Base: 33cd373a, the parent of 226556dd ("remove hcq1 remote for now"), the last revision with `APLRemotePCIDevice`.
The TinyGPU driver extension already matches any NVIDIA display device, so no new driver extension is needed.

Status (2026-12-14): **GSP-RM boots on the real card from an M1.** `boot.py fwsec` and `boot.py gsp` both pass: GSP_INIT_DONE,
golden context (channel, compute and copy objects), clean shutdown. No data has been copied or computed yet.

Two things the golden channel needed on Turing (without them GSP-RM asserts "Bus Error" and never replies): USERD
aligned to 512 bytes, and internalFlags 0x16 (no error notifier). Both were changed together, so which one mattered is
not known. The method buffer (system memory, size from CE_GET_FAULT_METHOD_BUFFER_SIZE) and cache attributes follow
nvdriver; the failure happened both with and without that change.

**Copies work (2026-12-15):** `copytest.py` passes host -> VRAM -> VRAM -> host up to 512 MiB through `NVDevice`
(`sm_73`, 6 GPC x 6 TPC), about 1.6 GB/s to the card and 2.4 GB/s back at 64 MiB. User channels needed the same kind
of fix as the golden one (no error notifier, USERD size 0x200). GSP-RM still posts "Bus Error" assert records during
boot and device setup (ids 0x57f1344, 0x52aa0dc, 0x5291754); they did not stop copies and are unexplained.

**Kernel launch works (2026-12-15):** QMD 2.2 is ported (`tinygrad/runtime/support/nv/turing.py`'s `QMD_V22` field
table, offsets from NVIDIA's open-gpu-doc `clc3c0qmd.h`, MIT). `computetest.py` runs real programs on the card and checks
every result against Python: elementwise add, a 1M-int multiply-add, a reduction (needed a shared-memory size fix:
Turing takes it in 256-byte units and its SMs cap out at 64 KiB, not Ampere's 100 KiB), a 256x256 float matmul, and
1024x1024 / 2048x2048 matmuls of ones. The job layout was checked word-for-word against an independent packing built
from NVIDIA's own header macros (nvdriver's test oracle, compiled and run separately).

The compiler needed no Docker: Mesa's NAK compiler for NVIDIA GPUs installs from PyPI (`tinymesa`) and runs natively
on macOS, so it's the renderer used for Turing here.

**A language model answers on the card:** `python -m tinygrad.llm -m llama3.2:1b` (DEV=NV) loads Llama 3.2 1B and
replies correctly, about 3.2 tok/s unoptimized. The per-step kernels are untuned for this card (tinygrad's hand-written
fast kernels target AMD); `BEAM=2` tunes them against the real hardware, in progress, not yet measured.

An LLM runs end to end: `python -m tinygrad.llm -m llama3.2:1b` (DEV=NV) answers correctly. Untuned it's ~3 tok/s;
`BEAM=2` tunes the per-step kernels against the real card and gets Llama 3.2 1B to ~50-58 tok/s, on par with the M1's
own GPU for a model this small (checked three ways against the M1: Ollama's default quant, the identical GGUF file
in Ollama, and a matching-bit-depth MLX conversion — all land within a few tok/s of each other). The eGPU's case has
to be made with a model too big or too compute-heavy for the M1's shared 8 GB, not a 1B model.

## Ampere (GA10x) tensor-core unlock — prepared, UNTESTED, no hardware yet

`tinygrad/runtime/support/nv/ampere_unlock.py` ports https://github.com/Zagitta/gpu-unlock's GA10x speed unlock (a
documented Booter buffer overflow in `GspFwWprMeta`'s own signature fields, used to open the privilege mask on the
two registers that halve GeForce's tensor-core rate, then write them directly). The byte-level payload construction
is checked word-for-word against gpu-unlock's own `payload.c`, compiled and run separately (`TestAmpereUnlock`). The
driver flow (reusing this project's own FWSEC/Booter code, since GA10x already boots through the same `NV_FLCN` path
as Turing) is written but has run on nothing: there is no Ampere card in this project. The user has already run gpu-unlock itself on this exact 3090 Ti on Linux on another machine, successfully. That
confirms the hard, card-specific part -- whether this silicon's Booter firmware revision matches the published GA102
gadget offsets -- for this card. What's still unverified is this port's own plumbing: driving the same exploit
through this project's FWSEC/Booter code and TinyGPU's PCI reset instead of the Linux kernel module's. The PCI reset
step itself is not new or risky here: `pci_dev.reset()` is the same call this project's own boot path already uses
successfully against the real 1660 SUPER through TinyGPU (visible in boot.log as "WPR2 is up. Issuing a full
reset."), so only whether it behaves like a true FLR for keeping SS0/SS1 across it is open, not whether it works at
all. `unlock_tensor_cores()` is not
called from anywhere. Before running it on real hardware: read the module's docstring, watch its log, and treat an
unexpected failure as a reason to stop, not retry.

Next: see how much BEAM tuning helps on a bigger model
Next: see how much BEAM tuning helps; maybe hand-tune the worst kernels for TU11x if it's not enough.

## Done
1. Device match (0x2180 block: TU116) and chip name in `ops_nv.py` / `nvdev.py`; FB size from 0x100ce0.
2. Firmware: linux-firmware 570.144, the version tinygrad already uses, with `.fwsignature_tu11x`.
3. Falcon boot in `support/nv/turing.py` (FWSEC V2 through the generic bootloader, Booter on SEC2), WPR layout.
4. Turing GPFIFO, compute and copy classes.

## Left
- QMD 2.2 (step 5): `NVProgram` raises NotImplementedError for Turing. nvdriver `tests/native-compute/oracle.c`
  fills one in; the field header (clc3c0qmd.h) comes from NVIDIA's open-gpu-doc.
- Compiler (step 6): sm_75 through nvcc in Docker, or NAK. No tensor cores on TU116, so those kernels must be off.
- A second run finds WPR2 up and resets the card through PCI; if TU116 does not come back, power cycle the enclosure.

## Reference: nvdriver (https://github.com/nvdriver/nvdriver, MIT, checkout at e3ad3048 in ../nvdriver)
Linux-only kernel module in Rust, so it is a reference to port from, not something to load. It reports GSP-RM boot and
CUDA kernel checks on a GTX 1660 SUPER (TU116, 10de:21c4) in a VFIO guest (its PR #845); not verified here.
- `src/nvidia/kernel/ga10x_gsp.rs`: `fwsec_frts`, `bootloader_load`, `booter_build`, `tu_booter` (step 3).
- `src/nvidia/src/gpu/ga10x_gsp.rs`: `parse_booter`, `patch_fwsec_dmem`, `parse_riscv_bootloader`.
- `src/nvidia/src/gpu/ucode/`: `booter_load_tu116.bin`, `falcon_bl_tu102.bin`, `gsp_rm_boot_tu10x.bin`, taken from
  NVIDIA's MIT open modules at 580.178.04 (notices in `licenses/`). This is an alternative to linux-firmware 570.144
  in step 2; it means matching GSP image and RPC structs to 580.
- Its NOTICE says parts were reconstructed from NVIDIA's proprietary 580 package. Port from NVIDIA's open modules
  where both cover the same thing.
