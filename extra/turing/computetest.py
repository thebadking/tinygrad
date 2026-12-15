# Runs programs on the card with tinygrad's NAK compiler and checks every result against Python. THIS RUNS FIRMWARE AND
# PROGRAMS ON THE CARD: it can hang the card or the machine. Progress is synced to computetest.log so it survives a crash.
import os, sys, time, random
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from tinygrad import Device, Tensor, dtypes
from tinygrad.runtime.support.system import APLRemotePCIDevice

logf = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "computetest.log"), "a")
def log(msg):
  print(msg, flush=True)
  logf.write(msg + "\n")
  logf.flush()
  os.fsync(logf.fileno())

def check(name, got, want):
  if got != want:
    bad = next((i for i, (g, w) in enumerate(zip(got, want)) if g != w), None)
    log(f"FAILED {name}: first difference at {bad}: got {got[bad] if bad is not None else len(got)}, want {want[bad] if bad is not None else len(want)}")
    sys.exit(1)
  log(f"OK {name}")

APLRemotePCIDevice.ensure_app = classmethod(lambda cls: None)
random.seed(0)
try:
  log("opening the device")
  dev = Device["NV"]
  log(f"device up: {dev.arch}, renderer {type(dev.renderer).__name__}")

  log("running: add 4")
  check("add 4", (Tensor([1, 2, 3, 4], device="NV") + Tensor([10, 20, 30, 40], device="NV")).tolist(), [11, 22, 33, 44])

  n = 1 << 20
  a, b = [random.randrange(-1000, 1000) for _ in range(n)], [random.randrange(-1000, 1000) for _ in range(n)]
  ta, tb = Tensor(a, device="NV", dtype=dtypes.int32).realize(), Tensor(b, device="NV", dtype=dtypes.int32).realize()
  log("running: multiply-add 1M ints")
  check("multiply-add 1M ints", (ta * tb + ta).tolist(), [x*y + x for x, y in zip(a, b)])
  log("running: sum 1M ints (reduction, shared memory)")
  check("sum 1M ints", [ta.sum().item()], [sum(a)])

  k = 256
  m1, m2 = [[[random.randrange(-8, 8) for _ in range(k)] for _ in range(k)] for _ in range(2)]
  x, y = [Tensor(m, device="NV", dtype=dtypes.float32).realize() for m in (m1, m2)]
  log("running: 256x256 float matmul")
  cols = list(zip(*m2))
  check("256x256 float matmul", x.matmul(y).flatten().tolist(), [float(sum(p*q for p, q in zip(row, col))) for row in m1 for col in cols])

  for k in [1024, 2048]:
    x, y = (Tensor.ones(k, k, device="NV").contiguous().realize() for _ in range(2))
    for i in range(3):
      st = time.perf_counter()
      out = x.matmul(y).realize()
      dev.synchronize()
      et = time.perf_counter() - st
    check(f"{k}x{k} matmul of ones", [out.sum().item()], [float(k)**3])
    log(f"  {k}x{k} matmul: {et*1000:.1f} ms, {2*k**3/et/1e9:.0f} GFLOPS")
  log("COMPUTE TEST PASSED")
except Exception:
  import traceback
  log(traceback.format_exc())
  sys.exit(1)
