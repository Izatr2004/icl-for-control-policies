"""Find a Mesa software device or the NVIDIA EGL device at the reserved PCI bus."""
import ctypes as c
import sys

egl = c.CDLL("libEGL.so.1")
egl.eglGetProcAddress.restype = c.c_void_p


def extension(name, result, *arguments):
    return c.CFUNCTYPE(result, *arguments)(egl.eglGetProcAddress(name.encode()))


query = extension("eglQueryDevicesEXT", c.c_uint, c.c_int, c.POINTER(c.c_void_p), c.POINTER(c.c_int))
devices = (c.c_void_p * 64)()
count = c.c_int()
assert query(len(devices), devices, c.byref(count))
names = extension("eglQueryDeviceStringEXT", c.c_char_p, c.c_void_p, c.c_int)
target = sys.argv[1]
if target != "software":
    cuda = c.CDLL("libcuda.so.1")
    assert cuda.cuInit(0) == 0
    attr = extension("eglQueryDeviceAttribEXT", c.c_uint, c.c_void_p, c.c_int, c.POINTER(c.c_ssize_t))
for index, device in enumerate(devices[:count.value]):
    if target == "software":
        match = b"EGL_MESA_device_software" in (names(device, 0x3055) or b"").split()
    else:
        ordinal = c.c_ssize_t()
        bus = c.create_string_buffer(40)
        if not attr(device, 0x323A, c.byref(ordinal)):
            continue
        assert cuda.cuDeviceGetPCIBusId(bus, len(bus), ordinal.value) == 0
        match = bus.value.decode().lower().lstrip("0") == target.lower().lstrip("0")
        if match and ordinal.value != index:
            raise RuntimeError("The installed dm_control and MuJoCo EGL orderings disagree")
    if match:
        print(index)
        break
else:
    raise RuntimeError(f"Cannot identify EGL device {target}")
