# Read-only check that a Turing card is reachable through TinyGPU. Writes no GPU registers or PCI config, and installs nothing.
# --vbios FILE also saves the video BIOS, so the FWSEC parsing can be checked offline before anything runs on the card.
import os, sys, array
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from tinygrad.runtime.support.system import APLRemotePCIDevice, System
from tinygrad.runtime.support.nv.nvdev import NVReg
from tinygrad.runtime.autogen import nv_regs

if not os.path.exists(APLRemotePCIDevice.APP_PATH): sys.exit("TinyGPU.app is not installed; nothing was done.")

APLRemotePCIDevice.ensure_app = classmethod(lambda cls: None)  # never download or reinstall from here

devs = System.pci_scan_bus(0x10de, ((0xff00, (0x1e00, 0x1f00, 0x2100)),), base_class=0x03)
if not devs: sys.exit("no Turing display device found on the PCI bus")

pci = APLRemotePCIDevice("NV", devs[0])
mmio = pci.map_bar(0, fmt='I')

def read(module:str, arch:str, name:str):
  _, base, off, fields = (None, *getattr(getattr(nv_regs, module), arch)[name])
  val = mmio[(base + off) // 4]
  return val, NVReg(None, base, off, fields=fields).decode(val) if fields else {}

print("PCI device     ", devs[0])
for module, arch, name in [("nv_ref", "regs", "NV_PMC_BOOT_0"), ("nv_ref", "regs", "NV_PMC_BOOT_42"),
                           ("dev_fb", "tu102", "NV_PFB_PRI_MMU_WPR2_ADDR_HI"), ("dev_gc6_island", "ga102", "NV_PGC6_AON_SECURE_SCRATCH_GROUP_42")]:
  val, fields = read(module, arch, name)
  print(f"{name:40s} {val:#010x} {fields}")
print("BAR1 size      ", pci.bar_info(1)[1] >> 20, "MB")

if "--vbios" in sys.argv:
  path = sys.argv[sys.argv.index("--vbios") + 1]
  with open(path, "wb") as f: f.write(array.array('I', [mmio[(0x300000 + i) // 4] for i in range(0, 0x100000, 4)]).tobytes())
  print("VBIOS saved to ", path)
