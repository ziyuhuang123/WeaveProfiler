"""HIP VMM run-once backend: compilation, ABI, fixed base, and plan dispatch."""

import json
import re
import shutil
import subprocess

import pytest

from tests.unit.test_runonce import FakeCore
from weaveprof import runonce
from weaveprof.engine.formats import records
from weaveprof.runonce import RunOnceError

_FAKE_HIP_HEADER = """\
#ifndef WP_FAKE_HIP_RUNTIME_API_H
#define WP_FAKE_HIP_RUNTIME_API_H
#include <stddef.h>
typedef int hipError_t;
#define hipSuccess 0
#define hipErrorInvalidValue 1
typedef int hipDevice_t;
typedef struct hipUUID_t { char bytes[16]; } hipUUID;
typedef void* hipDeviceptr_t;
typedef void* hipMemGenericAllocationHandle_t;
typedef enum { hipMemLocationTypeDevice = 1 } hipMemLocationType;
typedef enum { hipMemAllocationTypePinned = 1 } hipMemAllocationType;
typedef struct { hipMemLocationType type; int id; } hipMemLocation;
typedef struct {
  hipMemAllocationType type;
  int requestedHandleTypes;
  hipMemLocation location;
  void* win32HandleMetaData;
  struct { unsigned char compressionType; unsigned char gpuDirectRDMACapable;
           unsigned short usage; } allocFlags;
} hipMemAllocationProp;
typedef enum { hipMemAccessFlagsProtReadWrite = 3 } hipMemAccessFlags;
typedef struct { hipMemLocation location; hipMemAccessFlags flags; } hipMemAccessDesc;
typedef enum { hipMemAllocationGranularityMinimum = 0 } hipMemAllocationGranularity_flags;
hipError_t hipInit(unsigned int);
const char* hipGetErrorName(hipError_t);
hipError_t hipGetDevice(int*);
hipError_t hipDeviceSynchronize(void);
hipError_t hipDeviceGetUuid(hipUUID*, hipDevice_t);
hipError_t hipDeviceGetPCIBusId(char*, int, int);
hipError_t hipMemGetAllocationGranularity(size_t*, const hipMemAllocationProp*,
                                          hipMemAllocationGranularity_flags);
hipError_t hipMemAddressReserve(void**, size_t, size_t, void*, unsigned long long);
hipError_t hipMemAddressFree(void*, size_t);
hipError_t hipMemCreate(hipMemGenericAllocationHandle_t*, size_t,
                        const hipMemAllocationProp*, unsigned long long);
hipError_t hipMemRelease(hipMemGenericAllocationHandle_t);
hipError_t hipMemMap(void*, size_t, size_t, hipMemGenericAllocationHandle_t,
                     unsigned long long);
hipError_t hipMemUnmap(void*, size_t);
hipError_t hipMemSetAccess(void*, size_t, const hipMemAccessDesc*, size_t);
hipError_t hipMemsetD8(hipDeviceptr_t, unsigned char, size_t);
hipError_t hipMemcpyDtoH(void*, hipDeviceptr_t, size_t);
hipError_t hipProfilerStart(void);
hipError_t hipProfilerStop(void);
#endif
"""

_EXPECTED_ABI = {
    "wp_error",
    "wp_base",
    "wp_mapped_size",
    "wp_open",
    "wp_sync",
    "wp_map",
    "wp_zero",
    "wp_read",
    "wp_copy",
    "wp_mark",
    "wp_unmap",
}


def _exported_abi(source: str) -> set[str]:
    return set(re.findall(r"^(?:const char\*|unsigned long long|int) (wp_\w+)\(", source, re.M))


def test_hip_backend_compiles_and_exports_the_same_c_abi(tmp_path, monkeypatch):
    if shutil.which("cc") is None and shutil.which("gcc") is None:
        with pytest.raises(RunOnceError, match="no C compiler"):
            runonce.build(tmp_path / "nocc", "hip")
        return
    header = tmp_path / "include" / "hip" / "hip_runtime_api.h"
    header.parent.mkdir(parents=True)
    header.write_text(_FAKE_HIP_HEADER)
    monkeypatch.setattr(runonce, "_hip_include", lambda: tmp_path / "include")
    library = runonce.build(tmp_path / "lib", "hip")
    assert library.is_file()
    symbols = subprocess.run(
        ["nm", "-D", "--defined-only", str(library)], capture_output=True, text=True, check=True
    ).stdout
    exported = {line.split()[-1] for line in symbols.splitlines() if " T wp_" in line}
    assert exported == _EXPECTED_ABI
    source = runonce._HIP_SOURCE.read_text()
    cuda_source = runonce._SOURCE.read_text()
    assert _exported_abi(source) == _EXPECTED_ABI == _exported_abi(cuda_source)
    # When the real toolkit headers are present, the same source must compile against them.
    real_include = runonce._hip_include()
    if real_include is not None:
        done = subprocess.run(
            [
                shutil.which("cc") or "cc", "-O2", "-std=gnu99", "-shared", "-fPIC",
                "-D__HIP_PLATFORM_AMD__", f"-I{real_include}", str(runonce._HIP_SOURCE),
                "-o", str(tmp_path / "real.so"), "-ldl",
            ],
            capture_output=True,
            text=True,
        )
        assert done.returncode == 0, done.stderr


def test_hip_and_cuda_cores_agree_on_the_fixed_record_base():
    (cuda_base,) = re.findall(
        r"^#define WP_BASE (0x[0-9a-fA-F]+)ULL",
        runonce._SOURCE.read_text(),
        flags=re.MULTILINE,
    )
    (hip_base,) = re.findall(
        r"^#define WP_BASE (0x[0-9a-fA-F]+)ULL",
        runonce._HIP_SOURCE.read_text(),
        flags=re.MULTILINE,
    )
    assert int(cuda_base, 16) == int(hip_base, 16) == records.BASE
    assert runonce._HIP_SOURCE.read_text().count('dlopen("libamdhip64.so"') == 1


def test_unknown_runonce_backend_is_refused(tmp_path):
    with pytest.raises(RunOnceError, match="unknown run-once backend"):
        runonce.build(tmp_path / "lib", "vulkan")
    assert not (tmp_path / "lib").exists()


def test_plan_backend_hip_selects_the_hip_core(tmp_path, monkeypatch):
    seen = {}

    def fake_core(lib_dir, backend="cuda"):
        seen["lib_dir"], seen["backend"] = lib_dir, backend
        return FakeCore()

    (tmp_path / "plan.json").write_text(
        json.dumps({
            "calls": 1,
            "out_dir": str(tmp_path / "out"),
            "lib_dir": str(tmp_path / "lib"),
            "backend": "hip",
        })
    )
    monkeypatch.setenv(runonce.PLAN, str(tmp_path / "plan.json"))
    monkeypatch.setattr(runonce, "_core", fake_core)
    monkeypatch.setattr(runonce, "_ran", False, raising=False)
    runonce.run(lambda: None, outputs={})
    assert seen == {"lib_dir": tmp_path / "lib", "backend": "hip"}
    result = json.loads(next((tmp_path / "out").glob("process-*/result.json")).read_text())
    assert result["device"]["uuid"] == "ab" * 16 and "error" not in result
