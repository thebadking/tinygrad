import types
"""Offline tests for the Turing boot path. They check parsing, layout and the order of register accesses, not the hardware."""
import ctypes, struct, unittest
from tinygrad.helpers import fetch_fw
from tinygrad.runtime.autogen import nv
from tinygrad.runtime.support.elf import elf_loader
from tinygrad.runtime.support.nv.nvdev import NVDev
from tinygrad.runtime.support.nv import turing as tu

GB = 1 << 30
GSP, SEC2 = 0x110000, 0x840000

class FakeDev:
  """A register bank that answers the way the hardware does when every step succeeds."""
  include = NVDev.include
  def __init__(self):
    self.chip_id, self.vram_size, self.log, self.allocs = 0x168000a1, 6 * GB, [], []
    self.regs = {0x100ce0: 0x6a, 0x625f04: 0, GSP + tu.HWCFG: 0x100, GSP + tu.RISCV_STATUS: 1}
    self.gsp = type("G", (), {"libos_args_sysmem": 0x1234567000, "wpr_meta_sysmem": 0x2345678000})()
    self.include("dev_fb", "tu102") # NVDev loads this before the falcon code runs
  def rreg(self, addr):
    if addr in (GSP + tu.CPUCTL, SEC2 + tu.CPUCTL): return 0x10 # halted
    return self.regs.get(addr, 0)
  def wreg(self, addr, val):
    assert 0 <= val <= 0xffffffff, f"{addr:#x} <- {val:#x}"
    self.log.append((addr, val))
    self.regs[addr] = val
    # Booter reports success by leaving 0 in its first mailbox
    if addr == SEC2 + tu.CPUCTL: self.regs[SEC2 + tu.MAILBOX0] = 0
    # FWSEC finishing brings up WPR2 at the FRTS region
    if addr == GSP + tu.CPUCTL and 0x1fa824 not in self.regs:
      self.regs.update({0x1fa824: (self.flcn.frts_offset >> 12) << 4, 0x1fa828: 0x17fff0})
  def _alloc_boot_mem(self, size, data=None, contiguous=False, sysmem=None):
    addr = 0x80000000 + len(self.allocs) * 0x100000
    self.allocs.append(view:=bytearray(size))
    return view, None, [addr + i * 0x1000 for i in range(-(-size // 0x1000))]

def fake_vbios_fwsec() -> bytes:
  # DMEM: application interface table at 0, the DMEM mapper at 0x40, the command buffer at 0x80
  data = bytearray(0x100)
  struct.pack_into("<4B", data, 0, 1, 4, 8, 1)
  struct.pack_into("<II", data, 4, nv.FALCON_APPLICATION_INTERFACE_ENTRY_ID_DMEMMAPPER, 0x40)
  mapper = nv.FALCON_APPLICATION_INTERFACE_DMEM_MAPPER_V3(cmd_in_buffer_offset=0x80)
  data[0x40:0x40 + len(bytes(mapper))] = bytes(mapper)
  code = bytes([0xab]) * 0x400
  # version 2, 60 bytes: stored/uncompressed/entry, then interface, imem phys/load/virt, secure base/size, dmem offset/phys/load
  desc = struct.pack("<15I", (60 << 16) | (2 << 8) | 1, 0x500, 0x500, 0, 0, 0, 0x400, 0, 0x100, 0x300, 0x400, 0, 0x100, 0, 0)
  return desc + code + bytes(data)

class TestLayout(unittest.TestCase):
  def test_fb_size_of_a_6gb_card(self):
    self.assertEqual(tu.local_memory_range(0x6a), 3 << 31) # 6 << (10+20)
    self.assertEqual(tu.local_memory_range(0x6a | (1 << 30)), (3 << 31) // 16 * 15)
    with self.assertRaises(RuntimeError): tu.local_memory_range(0xbadf1100)

  def test_wpr_regions_are_ordered_and_do_not_overlap(self):
    m = tu.wpr_layout(6 * GB, 0, 0x1000, 0x1b00000)
    order = [m[k] for k in ["nonWprHeapOffset", "gspFwWprStart", "gspFwHeapOffset", "gspFwOffset", "bootBinOffset",
                            "frtsOffset", "gspFwWprEnd", "vgaWorkspaceOffset"]]
    self.assertEqual(order, sorted(order))
    self.assertLessEqual(m["gspFwHeapOffset"] + m["gspFwHeapSize"], m["gspFwOffset"])
    self.assertGreaterEqual(m["gspFwHeapSize"], 64 << 20)
    self.assertGreaterEqual(m["nonWprHeapOffset"], 6 * GB - (256 << 20))
    self.assertEqual(m["frtsOffset"], tu.frts_offset(6 * GB, 0))
    nv.GspFwWprMeta(**m) # every key is a field

class TestFirmware(unittest.TestCase):
  def test_booter(self):
    b = tu.parse_booter(fetch_fw("nvidia/tu116/gsp", "booter_load-570.144.bin",
                                 "9bd01804b4b91d92904e7735b025e07a3c935bc6fb92e3833e85c297546025b9"))
    self.assertEqual((b.ns_off, b.ns_size, b.sec_off, b.sec_size, b.data_off, b.data_size), (0, 0x100, 0x100, 0x8300, 0x8400, 0x6200))
    self.assertEqual(len(b.image), 0xe600)

  def test_generic_bootloader(self):
    code, tag = tu.parse_bootloader(fetch_fw("nvidia/tu102/gsp", "gen_bootloader-570.144.bin",
                                             "b37776a511b4a00901e4e3ac568db917086d3bf439f85bc9b3e4adc7338a0aff"))
    self.assertEqual((len(code), tag), (0x200, 0xfd))

  def test_gsp_image_is_signed_for_tu11x(self):
    _, sections, _ = elf_loader(fetch_fw("nvidia/tu102/gsp", "gsp-570.144.bin",
                                         "3052aee2872182a14d8d7c069e3a14fe4642405894b24692c4aca4101dfb1809"))
    self.assertIn(".fwsignature_tu11x", [s.name for s in sections])

class TestFwsec(unittest.TestCase):
  def test_parse_and_patch(self):
    fw = tu.parse_fwsec_v2(fake_vbios_fwsec(), 0)
    self.assertEqual((fw.ns_pa, fw.ns_size, fw.sec_pa, fw.sec_size, len(fw.data)), (0, 0x100, 0x100, 0x300, 0x100))
    out = tu.patch_fwsec_data(fw.data, fw.interface, 0x15, b"\x11" * 48)
    self.assertEqual(out[0x80:0xb0], b"\x11" * 48)
    self.assertEqual(nv.FALCON_APPLICATION_INTERFACE_DMEM_MAPPER_V3.from_buffer_copy(out[0x40:]).init_cmd, 0x15)

  def test_bootloader_descriptor(self):
    desc = tu.bl_dmem_desc(0x1111000, 0x2222000, tu.parse_fwsec_v2(fake_vbios_fwsec(), 0))
    self.assertEqual(len(desc), 0x54)
    self.assertEqual(struct.unpack_from("<IQIIII", desc, 0x20), (4, 0x1111000, 0, 0x100, 0x100, 0x300))
    self.assertEqual(struct.unpack_from("<QI", desc, 0x40), (0x2222000, 0x100))

class TestBootSequence(unittest.TestCase):
  def test_init_runs_fwsec_then_booter(self):
    dev = FakeDev()
    flcn = dev.flcn = tu.NV_FLCN_TU(dev)
    vbios = fake_vbios_fwsec()
    flcn.read_vbios_fwsec_descs = lambda: (memoryview(vbios), [(0x85, 0)])
    flcn.init_sw()
    flcn.init_hw()

    starts = [a for a, _ in dev.log if a in (GSP + tu.CPUCTL, SEC2 + tu.CPUCTL)]
    self.assertEqual(starts, [GSP + tu.CPUCTL, SEC2 + tu.CPUCTL])
    # the bootloader sits in the last two 256-byte blocks of IMEM, tagged from its start tag
    self.assertIn((GSP + tu.IMEMC, (0xfe00) | (1 << 24)), dev.log)
    self.assertEqual([v for a, v in dev.log if a == GSP + tu.IMEMT], [0xfd, 0xfe])
    # Booter's secure part is marked secure, its mailbox points at the WPR metadata
    self.assertIn((SEC2 + tu.IMEMC, 0x100 | (1 << 24) | (1 << 28)), dev.log)
    self.assertIn((SEC2 + tu.MAILBOX0, 0x45678000), dev.log)
    self.assertIn((SEC2 + tu.MAILBOX1, 0x23), dev.log)

  def test_a_failed_fwsec_stops_before_booter(self):
    dev = FakeDev()
    flcn = dev.flcn = tu.NV_FLCN_TU(dev)
    vbios = fake_vbios_fwsec()
    flcn.read_vbios_fwsec_descs = lambda: (memoryview(vbios), [(0x85, 0)])
    flcn.init_sw()
    dev.regs[0x1438] = 0x10000
    with self.assertRaises(AssertionError): flcn.init_hw()
    self.assertNotIn(SEC2 + tu.CPUCTL, [a for a, _ in dev.log])


class TestTuringQMD(unittest.TestCase):
  def test_qmd_v22_matches_nvidia_header_packing(self):
    # the expected words come from packing the same values with the macros of NVIDIA's clc3c0qmd.h (nvdriver's qmd oracle.c)
    from tinygrad.runtime.ops_nv import QMD
    q = QMD(types.SimpleNamespace(iface=types.SimpleNamespace(compute_class=0xc5c0)), sm_global_caching_enable=1, release0_enable=1,
      invalidate_texture_header_cache=1, invalidate_texture_sampler_cache=1, invalidate_texture_data_cache=1,
      invalidate_shader_data_cache=1, invalidate_instruction_cache=1, invalidate_shader_constant_cache=1, release_membar_type=1,
      cwd_membar_type=1, api_visible_call_limit=1, cta_raster_width=1, cta_raster_height=1, cta_raster_depth=1,
      min_sm_config_shared_mem_size=3, max_sm_config_shared_mem_size=25, target_sm_config_shared_mem_size=3, qmd_version=2,
      qmd_major_version=2, cta_thread_dimension0=64, cta_thread_dimension1=1, cta_thread_dimension2=1, constant_buffer_valid_0=1,
      register_count_v=8, release0_address_lower=0x678900a0, release0_address_upper=0x45, release0_structure_size=1,
      release0_payload_lower=0xcafe, constant_buffer_addr_lower_0=0x45678900, constant_buffer_addr_upper_0=0x23,
      constant_buffer_invalidate_0=1, constant_buffer_size_shifted4_0=23, program_address_lower=0x34567800, program_address_upper=0x12)
    expected = {4:0x440, 5:0xfc000000, 11:0x4014000, 12:0x1, 13:0x1, 14:0x1, 17:0x320c0000, 18:0x400022, 19:0x10001, 20:0x60801, 23:0x678900a0, 24:0x80000045, 25:0xcafe, 32:0x45678900, 33:0xbc0023, 48:0x34567800, 49:0x12}
    self.assertEqual([int.from_bytes(q.mv[i*4:i*4+4], "little") for i in range(64)], [expected.get(i, 0) for i in range(64)])


class TestAmpereUnlock(unittest.TestCase):
  def test_payload_matches_gpu_unlock_oracle(self):
    # expected words come from compiling and running gpu-unlock's own payload.c (gu_payload_build) against the same
    # GA102 V67 words/slots and the same batched GA10x PLM write table, independently of this module's Python
    from tinygrad.runtime.support.nv.ampere_unlock import GA102_V67, GA10X_PLM_WRITES, batch_writes, build_payload
    batches = batch_writes(GA10X_PLM_WRITES, len(GA102_V67.slots))
    self.assertEqual(len(batches), 1) # GA10x needs only 2 PLM writes, which fits in one 6-slot launch
    buf = build_payload(GA102_V67, batches[0])
    expected = {0x1100:0x7, 0xf93c:0x6140, 0xf944:0xfffff0ff, 0xf948:0x1fa7cc, 0xf950:0x1110, 0xf954:0x6140,
      0xf95c:0xffffffff, 0xf960:0x823804, 0xf968:0x1110, 0xf96c:0x6140, 0xf974:0xffffffff, 0xf978:0x823804,
      0xf980:0x1110, 0xf984:0x6140, 0xf98c:0xffffffff, 0xf990:0x823804, 0xf998:0x1110, 0xf99c:0x6140,
      0xf9a4:0xffffffff, 0xf9a8:0x823804, 0xf9b0:0x1110, 0xf9b4:0x6140, 0xf9bc:0xffffffff, 0xf9c0:0x823804,
      0xf9c8:0x1110, 0xf9cc:0x6140, 0xf9d8:0x3, 0xf9e0:0x576b, 0xf9e4:0x84c8, 0xf9f0:0xd52, 0xf9f4:0x81ee}
    for off in range(0, len(buf), 4):
      got = int.from_bytes(buf[off:off+4], "little")
      self.assertEqual(got, expected.get(off, 0x19c), f"offset {off:#x}")

if __name__ == "__main__":
  unittest.main()
