"""GeForce Ampere (GA10x) tensor-core speed unlock.

Ported from https://github.com/Zagitta/gpu-unlock (GPL-2.0-only; this file is an independent reimplementation of the
data and algorithm it describes, not a copy of its C source), itself building on Petri Krohn's GA102 gadget chain and
the Consensus-Protocol cmp170hx project's privilege-level-mask research.

What this does, and why it is safe to have in the tree unused: GeForce cards have their tensor cores' FP16/BF16/TF32
rate halved versus the same silicon sold without that cap (A-series, professional cards). Two registers govern the
rate (FEAT_OVR_SM_SPD "SS0", FEAT_OVR_SM_SPD_1 "SS1"); writing them from the host is normally blocked by a privilege
mask (FEAT_OVR_PLM) that only the GPU's own heavy-secure firmware context may open. NVIDIA's signed SEC2 "Booter"
firmware has a buffer overflow in how it reads the GspFwWprMeta signature fields (sysmemAddrOfSignature,
sizeOfSignature: the same fields NV_GSP.init_wpr_meta already fills with a real, small signature) — asking it to
read far more than the small signature it expects overflows its own stack, letting a crafted buffer (this module's
build_payload) run as a chain of return-oriented gadgets already present in the (otherwise completely normal,
unmodified, correctly signed) Booter image. That chain performs privileged register writes (opening FEAT_OVR_PLM),
then halts cleanly. The host then writes SS0/SS1 directly, now that the mask allows it.

THIS HAS NEVER BEEN RUN: there is no Ampere card to test it on in this project (see extra/turing/PORTING.md). It is
not called from anywhere. Call unlock_tensor_cores() yourself, on a GA10x card, only once one is attached, and watch
the log: a wrong gadget offset halts the Booter somewhere unexpected rather than corrupting anything, since all it
can do is the writes it is handed, but an unexpected failure here should be investigated rather than retried blindly.
"""
from __future__ import annotations
import struct, dataclasses, time
from tinygrad.helpers import hi32, lo32

# registers.h (gpu-unlock), BAR0 offsets
FEAT_PLM, WPR_CFG_PLM, FEAT_SS0, FEAT_SS1 = 0x00823804, 0x001fa7cc, 0x0082381c, 0x00823820
SEC2_RESET_PLM, SEC2_CPUCTL = 0x00840000 + 0x000003c4, 0x00840000 + 0x100

SS0_UNLOCK, SS1_UNLOCK = 0x88888888, 0x8  # eight 4-bit fields in SS0 (one per instruction class), one in SS1

@dataclasses.dataclass(frozen=True)
class Payload:
  size: int; fill: int; words: tuple[tuple[int, int], ...]; slots: tuple[tuple[int, int], ...]

# recipes.c ga102_words / ga102_slots: Petri Krohn's six-write ROP chain through the GA102 signed Booter. Each slot
# is (value_offset, address_offset) into the oversized "signature" buffer; each launch performs up to len(slots) writes.
GA102_V67 = Payload(size=0xfa00, fill=0x0000019c, slots=(
    (0xf944, 0xf948), (0xf95c, 0xf960), (0xf974, 0xf978), (0xf98c, 0xf990), (0xf9a4, 0xf9a8), (0xf9bc, 0xf9c0)),
  words=(
    (0x1100, 0x00000007), (0xf93c, 0x00006140), (0xf950, 0x00001110), (0xf954, 0x00006140), (0xf968, 0x00001110),
    (0xf96c, 0x00006140), (0xf980, 0x00001110), (0xf984, 0x00006140), (0xf998, 0x00001110), (0xf99c, 0x00006140),
    (0xf9b0, 0x00001110), (0xf9b4, 0x00006140), (0xf9c8, 0x00001110), (0xf9cc, 0x00006140), (0xf9d8, 0x00000003),
    (0xf9e0, 0x0000576b), (0xf9e4, 0x000084c8), (0xf9f0, 0x00000d52), (0xf9f4, 0x000081ee)))

# recipes.c ga10x_plm: the only two privilege masks the GA10x compute (tensor-core) recipe needs opened.
GA10X_PLM_WRITES = ((WPR_CFG_PLM, 0xfffff0ff), (FEAT_PLM, 0xffffffff))
# recipes.c "selectors": the host-side writes, made directly once the mask above allows them.
SELECTORS = ((FEAT_SS0, SS0_UNLOCK), (FEAT_SS1, SS1_UNLOCK))

def batch_writes(table:tuple[tuple[int, int], ...], per_launch:int) -> list[list[tuple[int, int]]]:
  """unlock_610.c run_privileged_writes: split into groups of per_launch, repeating the last entry of a short group
  to fill it (the chain has a fixed number of write slots; the repeats are writes that just happen twice)."""
  out = []
  for i in range(0, len(table), per_launch):
    group = table[i:i+per_launch]
    out.append(list(group) + [group[-1]] * (per_launch - len(group)))
  return out

def build_payload(payload:Payload, writes:list[tuple[int, int]]) -> bytes:
  """payload.c gu_payload_build: fill the buffer with a repeating dword, bake in the fixed words, then the batch's
  (address, value) pairs at their reserved slots."""
  assert len(writes) == len(payload.slots), f"{len(writes)} writes, {len(payload.slots)} slots"
  image = bytearray((payload.fill).to_bytes(4, "little") * (payload.size // 4))
  for off, val in payload.words: image[off:off+4] = val.to_bytes(4, "little")
  for (value_off, addr_off), (addr, val) in zip(payload.slots, writes):
    image[value_off:value_off+4] = val.to_bytes(4, "little")
    image[addr_off:addr_off+4] = addr.to_bytes(4, "little")
  return bytes(image)

def unlock_tensor_cores(nvdev):
  """Run once, on a freshly reset GA10x card, before the normal boot (NVDev()) that follows. Raises on any check
  that does not match what gpu-unlock's own kernel module verifies after each launch."""
  assert nvdev.chip_name.startswith("GA1") and not nvdev.fmc_boot, f"not a GA10x card: {nvdev.chip_name}"
  flcn, gsp = nvdev.flcn, nvdev.gsp
  print(f"nv {nvdev.devfmt}: unlocking tensor cores (GA10x, untested path) -- this writes firmware-privileged "
        f"registers through a documented Booter overflow, then a function-level reset")

  flcn.reset(flcn.falcon)
  flcn.execute_hs(flcn.falcon, flcn.frts_image_paddr, code_off=0x0, data_off=flcn.desc_v3.IMEMLoadSize,
    imemPa=flcn.desc_v3.IMEMPhysBase, imemVa=flcn.desc_v3.IMEMVirtBase, imemSz=flcn.desc_v3.IMEMLoadSize,
    dmemPa=flcn.desc_v3.DMEMPhysBase, dmemVa=0x0, dmemSz=flcn.desc_v3.DMEMLoadSize,
    pkc_off=flcn.desc_v3.PKCDataOffset, engid=flcn.desc_v3.EngineIdMask, ucodeid=flcn.desc_v3.UcodeId)
  assert nvdev.NV_PFB_PRI_MMU_WPR2_ADDR_HI.read() != 0, "WPR2 is not initialized (FWSEC-FRTS failed)"

  for batch in batch_writes(GA10X_PLM_WRITES, len(GA102_V67.slots)):
    buf = build_payload(GA102_V67, batch)
    _, buf_paddr, _ = nvdev._alloc_boot_mem(len(buf), data=buf, sysmem=False)
    meta = bytearray(bytes(gsp.wpr_meta))
    struct.pack_into("<Q", meta, 72, buf_paddr)       # sysmemAddrOfSignature
    struct.pack_into("<Q", meta, 80, GA102_V67.size)  # sizeOfSignature: real one is 0x1000, this is the overflow
    _, meta_paddr, _ = nvdev._alloc_boot_mem(len(meta), data=bytes(meta), sysmem=False)

    flcn.reset(flcn.sec2)
    mbx = flcn.execute_hs(flcn.sec2, flcn.booter_image_paddr, code_off=flcn.booter_code_off, data_off=flcn.booter_data_off,
      imemPa=0x0, imemVa=flcn.booter_code_off, imemSz=flcn.booter_code_sz, dmemPa=0x0, dmemVa=0x0, dmemSz=flcn.booter_data_sz,
      pkc_off=0x10, engid=1, ucodeid=3, mailbox=meta_paddr)
    cpuctl, reset_plm = nvdev.NV_PFALCON_FALCON_CPUCTL.with_base(flcn.sec2).read(), nvdev.rreg(SEC2_RESET_PLM)
    if not (cpuctl & 0x10) or (reset_plm & 0xff) != 0xff:
      raise RuntimeError(f"unlock launch did not complete as expected: cpuctl={cpuctl:#x} reset_plm={reset_plm:#x} mailbox={mbx}")
    print(f"nv {nvdev.devfmt}: unlock launch ok, wrote {[hex(a) for a,_ in batch[:2]]}")

  for addr, val in SELECTORS: nvdev.wreg(addr, val)
  ss0, ss1 = nvdev.rreg(FEAT_SS0), nvdev.rreg(FEAT_SS1)
  if (ss0, ss1) != (SS0_UNLOCK, SS1_UNLOCK): raise RuntimeError(f"selector writes did not take: SS0={ss0:#x} SS1={ss1:#x}")
  print(f"nv {nvdev.devfmt}: tensor cores unlocked (SS0={ss0:#x} SS1={ss1:#x}); resetting the function")

  nvdev.pci_dev.reset()  # FLR: the selectors survive this (that's the point), but GSP-RM boot state does not
  time.sleep(0.5)
