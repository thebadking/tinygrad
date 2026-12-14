# Staged Turing bring-up. UNLIKE probe.py THIS RUNS FIRMWARE ON THE CARD: it can hang the card or the machine.
#   boot.py fwsec  runs only FWSEC-FRTS on the GSP falcon and checks that WPR2 comes up
#   boot.py gsp    boots GSP-RM, sets up the graphics context, then shuts it down
# Every line is also written to boot.log and synced to disk, so it survives a crash. After a run the card holds WPR2; if
# the next run cannot reset it, power cycle the enclosure.
import os, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from tinygrad.runtime.support.system import APLRemotePCIDevice, System
from tinygrad.runtime.support.nv import turing
from tinygrad.runtime.support.nv.nvdev import NVDev

if len(sys.argv) != 2 or (stage:=sys.argv[1]) not in ("fwsec", "gsp"): sys.exit("usage: boot.py fwsec|gsp")
logf = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "boot.log"), "a")
def log(msg):
  print(msg, flush=True)
  logf.write(msg + "\n")
  logf.flush()
  os.fsync(logf.fileno())

def step(cls, name):
  fn = getattr(cls, name)
  def wrapped(self, *args, **kwargs):
    log(f"-> {cls.__name__}.{name}")
    ret = fn(self, *args, **kwargs)
    log(f"<- {cls.__name__}.{name}")
    return ret
  setattr(cls, name, wrapped)

from tinygrad.runtime.support.nv.ip import NV_GSP
for name in ["run_fwsec", "run_booter"]: step(turing.NV_FLCN_TU, name)
for name in ["init_sw", "init_hw", "init_golden_image"]: step(NV_GSP, name)

def fwsec_only(self):
  d = self.nvdev
  d.wreg(0x100c10, self.flush_addr >> 8)
  self.run_fwsec()
  log(f"error {d.rreg(0x1438) >> 16:#x}, WPR2 lo {d.rreg(0x1fa824):#x} hi {d.rreg(0x1fa828):#x}, expected FRTS at {self.frts_offset:#x}")
  ok = d.rreg(0x1438) >> 16 == 0 and d.rreg(0x1fa828) >> 4 != 0 and d.rreg(0x1fa824) >> 4 == self.frts_offset >> 12
  log("FWSEC-FRTS OK" if ok else "FWSEC-FRTS FAILED")
  sys.exit(0 if ok else 1)
if stage == "fwsec": turing.NV_FLCN_TU.init_hw = fwsec_only

APLRemotePCIDevice.ensure_app = classmethod(lambda cls: None)
devs = System.pci_scan_bus(0x10de, ((0xff80, (0x2180,)),), base_class=0x03)
if not devs: sys.exit("no TU116 on the PCI bus")
log(f"stage {stage}: {devs[0]}")
try:
  dev = NVDev(APLRemotePCIDevice("NV", devs[0]))
  log("GSP-RM IS UP")
  dev.fini()
  log("shut down cleanly")
except Exception:
  import traceback
  log(traceback.format_exc())
  sys.exit(1)
