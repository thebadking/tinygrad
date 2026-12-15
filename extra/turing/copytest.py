# Copies random data host -> VRAM -> VRAM -> host through tinygrad's NVDevice and compares it. THIS RUNS FIRMWARE AND
# DMA ON THE CARD: it can hang the card or the machine. Progress is synced to copytest.log so it survives a crash.
import os, sys, time
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from tinygrad import Device
from tinygrad.runtime.support.system import APLRemotePCIDevice

logf = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "copytest.log"), "a")
def log(msg):
  print(msg, flush=True)
  logf.write(msg + "\n")
  logf.flush()
  os.fsync(logf.fileno())

APLRemotePCIDevice.ensure_app = classmethod(lambda cls: None)
try:
  log("opening the device")
  dev = Device["NV"]
  log(f"device up: {dev.arch}, sm_version {dev.sm_version:#x}, {dev.num_gpcs} GPC x {dev.num_tpc_per_gpc} TPC")
  for size in [4 << 10, 1 << 20, 64 << 20, 512 << 20]:
    data = os.urandom(size)
    a, b = dev.allocator.alloc(size), dev.allocator.alloc(size)
    log(f"copying {size >> 10} KiB")
    st = time.perf_counter()
    dev.allocator._copyin(a, memoryview(bytearray(data)))
    dev.synchronize()
    up = time.perf_counter() - st
    dev.allocator._transfer(b, a, size, dev, dev)
    dev.synchronize()
    out = bytearray(size)
    st = time.perf_counter()
    dev.allocator._copyout(memoryview(out), b)
    down = time.perf_counter() - st
    if out != data:
      bad = next(i for i in range(size) if out[i] != data[i])
      log(f"MISMATCH at byte {bad:#x}")
      sys.exit(1)
    log(f"  OK, to card {size/up/1e9:.2f} GB/s, from card {size/down/1e9:.2f} GB/s")
  log("COPY TEST PASSED")
except Exception:
  import traceback
  log(traceback.format_exc())
  sys.exit(1)
