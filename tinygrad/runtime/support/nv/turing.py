"""
Turing (TU116) GSP boot. Turing falcons have no BROM: IMEM/DMEM are filled by the CPU (PIO), FWSEC is a V2 ucode started by
NVIDIA's generic bootloader, and Booter is loaded on SEC2 directly.

Ported from nvdriver (https://github.com/nvdriver/nvdriver, MIT, Copyright (c) 2026 QuixiAI / Eric Hartford),
src/nvidia/kernel/ga10x_gsp.rs and src/nvidia/src/gpu/ga10x_gsp.rs, which follow NVIDIA's open-gpu-kernel-modules.
"""
from __future__ import annotations
import ctypes, struct, time, dataclasses
from tinygrad.runtime.autogen import nv
from tinygrad.helpers import lo32, hi32, round_up, round_down, fetch_fw, wait_cond
from tinygrad.runtime.support.nv.ip import NV_FLCN

# falcon registers, relative to the engine base
MAILBOX0, MAILBOX1, OS, RM = 0x040, 0x044, 0x080, 0x084
CPUCTL, BOOTVEC, HWCFG, DMACTL = 0x100, 0x104, 0x108, 0x10c
IMEMC, IMEMD, IMEMT, DMEMC, DMEMD = 0x180, 0x184, 0x188, 0x1c0, 0x1c4
ENGINE, FBIF_TRANSCFG, FBIF_CTL = 0x3c0, 0x600, 0x624
RISCV_STATUS = 0x1000 + 0x240 # NV_PRISCV_RISCV_CORE_SWITCH_RISCV_STATUS
BL_CTX_DMA = 4

def is_tu11x(implementation:int) -> bool: return implementation in {7, 8} # TU117, TU116

def local_memory_range(reg:int) -> int:
  """NV_PFB_PRI_MMU_LOCAL_MEMORY_RANGE to bytes of FB. Turing does not report it where GA102 does."""
  if reg & 0xfff00000 == 0xbad00000 or reg == 0xffffffff: raise RuntimeError(f"cannot read FB size: {reg:#x}")
  size = ((reg >> 4) & 0x3f) << ((reg & 0xf) + 20)
  return size // 16 * 15 if reg & (1 << 30) else size

def vga_workspace_offset(fb_size:int, reg:int) -> int:
  base = fb_size - 0x100000
  if not reg & 8: return base
  addr = (reg & 0xffffff00) << 8
  if addr < base: return fb_size - 0x20000
  if addr >= fb_size: raise RuntimeError(f"VGA workspace {addr:#x} is past the end of FB {fb_size:#x}")
  return addr

def frts_offset(fb_size:int, vga_reg:int) -> int: return round_down(vga_workspace_offset(fb_size, vga_reg), 0x20000) - 0x100000

def wpr_layout(fb_size:int, vga_reg:int, boot_size:int, elf_size:int) -> dict[str, int]:
  """The GspFwWprMeta placement fields, with the LibOS2 heap size."""
  vga, frts = vga_workspace_offset(fb_size, vga_reg), frts_offset(fb_size, vga_reg)
  gb = -(-fb_size // (1 << 30))
  heap = max((8 << 20) + round_up((96 << 10) * gb, 1 << 20) + round_up((48 << 10) * 2048, 1 << 20), 64 << 20)
  boot_off = round_down(frts - boot_size, 0x1000)
  elf_off = round_down(boot_off - elf_size, 0x10000)
  # the heap has to fit in the 256MB at the top of FB that the VBIOS has scrubbed
  heap = min(heap, round_down((256 << 20) - (2 << 20) - round_up(fb_size - elf_off, 1 << 20), 1 << 20))
  heap_off = round_down(elf_off - heap, 0x100000)
  wpr_start = round_down(heap_off - 0x100, 0x100000)
  return {'fbSize':fb_size, 'vgaWorkspaceOffset':vga, 'vgaWorkspaceSize':fb_size-vga, 'frtsOffset':frts, 'frtsSize':0x100000,
    'gspFwWprEnd':frts+0x100000, 'bootBinOffset':boot_off, 'gspFwOffset':elf_off, 'gspFwHeapOffset':heap_off,
    'gspFwHeapSize':round_down(elf_off - heap_off, 0x100000), 'gspFwWprStart':wpr_start,
    'nonWprHeapOffset':wpr_start - 0x100000, 'nonWprHeapSize':0x100000, 'gspFwRsvdStart':wpr_start - 0x100000}

@dataclasses.dataclass(frozen=True)
class Booter: image:bytes; ns_off:int; ns_size:int; sec_off:int; sec_size:int; data_off:int; data_size:int # noqa: E702

def parse_booter(blob:bytes) -> Booter:
  magic, _, _, hdr_off, data_off, data_size = struct.unpack_from("<6I", blob)
  assert magic == 0x10de, f"bad booter magic {magic:#x}"
  sig_off, sig_size, patch_loc_ptr, patch_sig_ptr, _, _, num_sig_ptr, load_off, _ = struct.unpack_from("<9I", blob, hdr_off)
  patch_loc, patch_sig, num_sig = [struct.unpack_from("<I", blob, x)[0] for x in (patch_loc_ptr, patch_sig_ptr, num_sig_ptr)]
  ns_off, ns_size, dmem_off, dmem_size, _, sec_off, sec_size = struct.unpack_from("<7I", blob, load_off)
  # Turing's SEC2 ucode fuse version reads 0, so with several signatures it is the last one
  size = sig_size // num_sig
  sig = blob[(at:=sig_off + patch_sig + (num_sig - 1) * size):at + size]
  image = bytearray(blob[data_off:data_off + data_size])
  assert len(sig) == size and len(image) == data_size and patch_loc + size <= data_size, "truncated booter"
  image[patch_loc:patch_loc + size] = sig
  return Booter(bytes(image), ns_off, ns_size, sec_off, sec_size, dmem_off, dmem_size)

def parse_bootloader(blob:bytes) -> tuple[bytes, int]:
  """The generic falcon bootloader: its code and the start tag."""
  magic, _, _, hdr_off, data_off, _ = struct.unpack_from("<6I", blob)
  assert magic == 0x10de, f"bad bootloader magic {magic:#x}"
  start_tag, _, code_off, code_size = struct.unpack_from("<4I", blob, hdr_off)
  code = blob[data_off + code_off:data_off + code_off + code_size]
  assert len(code) == code_size, "truncated bootloader"
  return bytes(code), start_tag

@dataclasses.dataclass(frozen=True)
class FwsecV2:
  code:bytes; data:bytes; ns_pa:int; ns_size:int; sec_pa:int; sec_size:int; dmem_pa:int; interface:int # noqa: E702

def parse_fwsec_v2(vbios:bytes, desc_off:int) -> FwsecV2:
  hdr, = struct.unpack_from("<I", vbios, desc_off)
  assert hdr & 1 and (hdr >> 8) & 0xff == 2 and (desc_size:=hdr >> 16) >= 60, f"not a V2 ucode descriptor: {hdr:#x}"
  interface, imem_pa, imem_load, imem_virt, sec_base, sec_size, dmem_off, dmem_pa, dmem_load = struct.unpack_from("<9I", vbios, desc_off + 16)
  code = bytes(vbios[(code_off:=desc_off + desc_size):code_off + imem_load])
  data = bytes(vbios[code_off + dmem_off:code_off + dmem_off + dmem_load])
  assert len(code) == imem_load and len(data) == dmem_load and interface < dmem_load and sec_size <= imem_load, "bad FWSEC descriptor"
  return FwsecV2(code, data, imem_pa, imem_load - sec_size, sec_base - imem_virt + imem_pa, round_up(sec_size, 256), dmem_pa, interface)

def patch_fwsec_data(data:bytes, interface:int, cmd_id:int, cmd:bytes) -> bytes:
  out = bytearray(data)
  hdr = nv.FALCON_APPLICATION_INTERFACE_HEADER_V1.from_buffer_copy(data[interface:])
  ents = (nv.FALCON_APPLICATION_INTERFACE_ENTRY_V1 * hdr.entryCount).from_buffer_copy(data[interface + ctypes.sizeof(hdr):])
  off = next(e.dmemOffset for e in ents if e.id == nv.FALCON_APPLICATION_INTERFACE_ENTRY_ID_DMEMMAPPER)
  mapper = nv.FALCON_APPLICATION_INTERFACE_DMEM_MAPPER_V3.from_buffer_copy(data[off:])
  mapper.init_cmd = cmd_id
  out[off:off + len(bytes(mapper))] = bytes(mapper)
  at = mapper.cmd_in_buffer_offset
  assert at + len(cmd) <= len(out), "FWSEC command does not fit in DMEM"
  out[at:at + len(cmd)] = cmd
  return bytes(out)

def bl_dmem_desc(code_dma:int, data_dma:int, fw:FwsecV2) -> bytes:
  """RM_FLCN_BL_DMEM_DESC: what the generic bootloader loads."""
  desc = bytearray(0x54)
  struct.pack_into("<IQIIII", desc, 0x20, BL_CTX_DMA, code_dma, fw.ns_pa, fw.ns_size, fw.sec_pa, fw.sec_size)
  struct.pack_into("<QI", desc, 0x40, data_dma, len(fw.data))
  return bytes(desc)

class NV_FLCN_TU(NV_FLCN):
  def init_sw(self):
    for name, arch in [("dev_gsp", "ga102"), ("dev_falcon_v4", "ga102"), ("dev_falcon_second_pri", "ga102"), ("dev_bus", "tu102")]:
      self.nvdev.include(name, arch)
    self.falcon, self.sec2 = 0x00110000, 0x00840000
    self.prep_ucode()
    self.prep_booter()

  def _sysmem(self, data:bytes) -> int:
    view, _, addrs = self.nvdev._alloc_boot_mem(len(data), sysmem=True, contiguous=True)
    view[:len(data)] = data
    assert all(a == addrs[0] + i * 0x1000 for i, a in enumerate(addrs[:round_up(len(data), 0x1000) // 0x1000])), "DMA pages are not contiguous"
    assert addrs[0] >> 40 == 0, f"DMA address {addrs[0]:#x} is past 40 bits"
    return addrs[0]

  def prep_ucode(self):
    vbios, descs = self.read_vbios_fwsec_descs()
    found = [off for _, off in descs if (struct.unpack_from("<I", vbios, off)[0] >> 8) & 0xff == 2]
    assert found, "no V2 FWSEC in the VBIOS"
    fw = parse_fwsec_v2(vbios, found[-1])

    self.frts_offset = frts_offset(self.nvdev.vram_size, self.nvdev.rreg(0x625f04))
    cmd = nv.FWSECLIC_FRTS_CMD(
      readVbiosDesc=nv.FWSECLIC_READ_VBIOS_DESC(version=0x1, size=ctypes.sizeof(nv.FWSECLIC_READ_VBIOS_DESC), flags=2),
      frtsRegionDesc=nv.FWSECLIC_FRTS_REGION_DESC(version=0x1, size=ctypes.sizeof(nv.FWSECLIC_FRTS_REGION_DESC),
        frtsRegionOffset4K=self.frts_offset >> 12, frtsRegionSize=0x100, frtsRegionMediaType=2))
    data = patch_fwsec_data(fw.data, fw.interface, 0x15, bytes(cmd))

    code_size = round_up(len(fw.code), 0x100)
    addr = self._sysmem(fw.code.ljust(code_size, b'\x00') + data)
    self.fwsec_desc = bl_dmem_desc(addr, addr + code_size, dataclasses.replace(fw, data=data))

  def prep_booter(self):
    self.booter = parse_booter(fetch_fw("nvidia/tu116/gsp", "booter_load-570.144.bin",
                                        "9bd01804b4b91d92904e7735b025e07a3c935bc6fb92e3833e85c297546025b9"))
    self.bl_code, self.bl_tag = parse_bootloader(fetch_fw("nvidia/tu102/gsp", "gen_bootloader-570.144.bin",
                                                          "b37776a511b4a00901e4e3ac568db917086d3bf439f85bc9b3e4adc7338a0aff"))
    # sysmem flush page, which Turing needs before falcon DMA from system memory
    self.flush_addr = self._sysmem(bytes(0x1000))

  def reset(self, base:int, riscv=False): # Turing has no core select, so resetting into RISC-V is the same reset
    for val in (1, 0):
      self.nvdev.wreg(base + ENGINE, (self.nvdev.rreg(base + ENGINE) & ~1) | val)
      for _ in range(10): self.nvdev.rreg(base + ENGINE)
    time.sleep(0.001)
    wait_cond(lambda: self.nvdev.rreg(base + DMACTL) & 6, value=0, msg="Scrubbing not completed")
    self.nvdev.wreg(base + RM, self.nvdev.chip_id)

  def disable_ctx_req(self, base:int):
    self.nvdev.wreg(base + FBIF_CTL, self.nvdev.rreg(base + FBIF_CTL) | 0x80)
    self.nvdev.wreg(base + DMACTL, 0)

  def pio_imem(self, base:int, dst:int, data:bytes, secure:bool, tag_addr:int):
    assert dst & 0xff == 0 and len(data) % 4 == 0
    self.nvdev.wreg(base + IMEMC, (dst & 0xfffc) | (1 << 24) | (int(secure) << 28))
    for i, word in enumerate(struct.unpack(f"<{len(data) // 4}I", data)):
      if i % 64 == 0: self.nvdev.wreg(base + IMEMT, ((tag_addr >> 8) + i // 64) & 0xffff)
      self.nvdev.wreg(base + IMEMD, word)

  def pio_dmem(self, base:int, dst:int, data:bytes):
    assert dst & 3 == 0 and len(data) % 4 == 0
    self.nvdev.wreg(base + DMEMC, (dst & 0xfffc) | (1 << 24))
    for word in struct.unpack(f"<{len(data) // 4}I", data): self.nvdev.wreg(base + DMEMD, word)

  def start_and_wait(self, base:int, bootvec:int):
    self.nvdev.wreg(base + BOOTVEC, bootvec)
    self.start_cpu(base)
    self.wait_cpu_halted(base)

  def run_fwsec(self):
    self.reset(self.falcon)
    self.disable_ctx_req(self.falcon)
    transcfg = self.falcon + FBIF_TRANSCFG + 4 * BL_CTX_DMA
    self.nvdev.wreg(transcfg, (self.nvdev.rreg(transcfg) & ~7) | 5) # coherent system memory, physical
    self.pio_dmem(self.falcon, 0, self.fwsec_desc)
    imem_blocks = self.nvdev.rreg(self.falcon + HWCFG) & 0x1ff
    self.pio_imem(self.falcon, (imem_blocks - len(self.bl_code) // 0x100) << 8, self.bl_code, False, self.bl_tag << 8)
    self.start_and_wait(self.falcon, self.bl_tag << 8)

  def run_booter(self, mailbox:int) -> tuple[int, int]:
    b = self.booter
    self.reset(self.sec2)
    self.disable_ctx_req(self.sec2)
    self.pio_imem(self.sec2, 0, b.image[b.ns_off:b.ns_off + b.ns_size], False, b.ns_off)
    self.pio_imem(self.sec2, round_up(b.ns_size, 0x100), b.image[b.sec_off:b.sec_off + b.sec_size], True, b.sec_off)
    self.pio_dmem(self.sec2, 0, b.image[b.data_off:b.data_off + b.data_size])
    self.nvdev.wreg(self.sec2 + MAILBOX0, lo32(mailbox))
    self.nvdev.wreg(self.sec2 + MAILBOX1, hi32(mailbox))
    self.start_and_wait(self.sec2, 0)
    return self.nvdev.rreg(self.sec2 + MAILBOX0), self.nvdev.rreg(self.sec2 + MAILBOX1)

  def init_hw(self):
    self.nvdev.wreg(0x100c10, self.flush_addr >> 8)

    self.run_fwsec()
    err, wpr_lo = self.nvdev.rreg(0x1438) >> 16, self.nvdev.rreg(0x1fa824)
    assert err == 0 and self.nvdev.NV_PFB_PRI_MMU_WPR2_ADDR_HI.read() >> 4 != 0, f"FWSEC-FRTS failed: error {err:#x}, WPR2 is not up"
    assert wpr_lo >> 4 == self.frts_offset >> 12, f"WPR2 starts at {wpr_lo:#x}, not at the FRTS region {self.frts_offset:#x}"

    self.reset(self.falcon, riscv=True)
    self.nvdev.NV_PGSP_FALCON_MAILBOX0.write(lo32(self.nvdev.gsp.libos_args_sysmem))
    self.nvdev.NV_PGSP_FALCON_MAILBOX1.write(hi32(self.nvdev.gsp.libos_args_sysmem))

    mbx = self.run_booter(self.nvdev.gsp.wpr_meta_sysmem)
    assert mbx[0] == 0x0, f"Booter failed to execute, mailbox is {mbx[0]:08x}, {mbx[1]:08x}"

    self.nvdev.wreg(self.falcon + OS, 0x0)
    assert self.nvdev.rreg(self.falcon + RISCV_STATUS) & 1, "GSP Core is not active"

# *** QMD 2.2, the job descriptor Turing launches a kernel from ***
# (hi, lo) bit positions from NVIDIA's clc3c0qmd.h (open-gpu-doc, MIT, Copyright (c) 2016 NVIDIA Corporation). Where ops_nv
# uses another name for the same field (release0_enable, release0_payload_lower), its name is used here.

QMD_V22: dict[str, tuple[int, int]] = {name: (hi, lo) for name, hi, lo in [
  ("QMD_GROUP_ID",133,128), ("SM_GLOBAL_CACHING_ENABLE",134,134), ("RELEASE0_ENABLE",138,138), ("RELEASE1_ENABLE",139,139),
  ("DEPENDENT_QMD_SCHEDULE_ENABLE",141,141), ("DEPENDENT_QMD_TYPE",142,142), ("INVALIDATE_TEXTURE_HEADER_CACHE",186,186),
  ("INVALIDATE_TEXTURE_SAMPLER_CACHE",187,187), ("INVALIDATE_TEXTURE_DATA_CACHE",188,188), ("INVALIDATE_SHADER_DATA_CACHE",189,189),
  ("INVALIDATE_INSTRUCTION_CACHE",190,190), ("INVALIDATE_SHADER_CONSTANT_CACHE",191,191), ("RELEASE_MEMBAR_TYPE",366,366),
  ("CWD_MEMBAR_TYPE",369,368), ("API_VISIBLE_CALL_LIMIT",378,378), ("SAMPLER_INDEX",382,382), ("CTA_RASTER_WIDTH",415,384),
  ("CTA_RASTER_HEIGHT",431,416), ("CTA_RASTER_DEPTH",463,448), ("DEPENDENT_QMD_POINTER",511,480), ("SHARED_MEMORY_SIZE",561,544),
  ("MIN_SM_CONFIG_SHARED_MEM_SIZE",568,562), ("MAX_SM_CONFIG_SHARED_MEM_SIZE",575,569), ("QMD_VERSION",579,576),
  ("QMD_MAJOR_VERSION",583,580), ("CTA_THREAD_DIMENSION0",607,592), ("CTA_THREAD_DIMENSION1",623,608),
  ("CTA_THREAD_DIMENSION2",639,624), ("REGISTER_COUNT_V",656,648), ("TARGET_SM_CONFIG_SHARED_MEM_SIZE",663,657),
  ("SHADER_LOCAL_MEMORY_LOW_SIZE",951,928), ("BARRIER_COUNT",959,955), ("SHADER_LOCAL_MEMORY_HIGH_SIZE",983,960),
  ("PROGRAM_ADDRESS_LOWER",1567,1536), ("PROGRAM_ADDRESS_UPPER",1584,1568),
  *[(f"RELEASE{i}_{n}", hi+i*96, lo+i*96) for i in range(2) for n,hi,lo in
    [("ADDRESS_LOWER",767,736), ("ADDRESS_UPPER",775,768), ("STRUCTURE_SIZE",799,799), ("PAYLOAD_LOWER",831,800)]],
  *[(f"CONSTANT_BUFFER_VALID_{i}", 640+i, 640+i) for i in range(8)],
  *[(f"CONSTANT_BUFFER_{n}_{i}", hi+i*64, lo+i*64) for i in range(8) for n,hi,lo in
    [("ADDR_LOWER",1055,1024), ("ADDR_UPPER",1072,1056), ("INVALIDATE",1074,1074), ("SIZE_SHIFTED4",1087,1075)]]]}

# compute class methods Ampere replaced with PCAS2
SEND_SIGNALING_PCAS_B, PCAS_INVALIDATE_AND_SCHEDULE = 0x02bc, 0x3
