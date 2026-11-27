"""Minimal Vulkan compute through ctypes (no Python Vulkan bindings needed).

Only what the renderer uses: one device and compute queue, storage/uniform
buffers, a compute pipeline built from SPIR-V, and synchronous submission.
Everything talks to the system loader, libvulkan.so.1.
"""

from __future__ import annotations

import ctypes
import os
from ctypes import POINTER, Structure, byref, c_char, c_char_p, c_float, c_int32, c_size_t, c_uint32, c_uint64, c_void_p

# --------------------------------------------------------------------------- constants

VK_SUCCESS = 0
VK_TIMEOUT = 2
API_VERSION_1_1 = (1 << 22) | (1 << 12)
WHOLE_SIZE = 0xFFFFFFFFFFFFFFFF

ST_APPLICATION_INFO = 0
ST_INSTANCE_CREATE_INFO = 1
ST_DEVICE_QUEUE_CREATE_INFO = 2
ST_DEVICE_CREATE_INFO = 3
ST_SUBMIT_INFO = 4
ST_MEMORY_ALLOCATE_INFO = 5
ST_FENCE_CREATE_INFO = 8
ST_BUFFER_CREATE_INFO = 12
ST_SHADER_MODULE_CREATE_INFO = 16
ST_PIPELINE_SHADER_STAGE_CREATE_INFO = 18
ST_COMPUTE_PIPELINE_CREATE_INFO = 29
ST_PIPELINE_LAYOUT_CREATE_INFO = 30
ST_DESCRIPTOR_SET_LAYOUT_CREATE_INFO = 32
ST_DESCRIPTOR_POOL_CREATE_INFO = 33
ST_DESCRIPTOR_SET_ALLOCATE_INFO = 34
ST_WRITE_DESCRIPTOR_SET = 35
ST_COMMAND_POOL_CREATE_INFO = 39
ST_COMMAND_BUFFER_ALLOCATE_INFO = 40
ST_COMMAND_BUFFER_BEGIN_INFO = 42
ST_MEMORY_BARRIER = 46

QUEUE_COMPUTE_BIT = 0x2
BUFFER_USAGE_TRANSFER_SRC = 0x1
BUFFER_USAGE_TRANSFER_DST = 0x2
BUFFER_USAGE_UNIFORM = 0x10
BUFFER_USAGE_STORAGE = 0x20
MEM_DEVICE_LOCAL = 0x1
MEM_HOST_VISIBLE = 0x2
MEM_HOST_COHERENT = 0x4
MEM_HOST_CACHED = 0x8
DESCRIPTOR_UNIFORM_BUFFER = 6
DESCRIPTOR_STORAGE_BUFFER = 7
SHADER_STAGE_COMPUTE = 0x20
BIND_POINT_COMPUTE = 1
STAGE_COMPUTE_SHADER = 0x800
STAGE_TRANSFER = 0x1000
STAGE_HOST = 0x4000
ACCESS_UNIFORM_READ = 0x8
ACCESS_SHADER_READ = 0x20
ACCESS_SHADER_WRITE = 0x40
ACCESS_TRANSFER_READ = 0x800
ACCESS_TRANSFER_WRITE = 0x1000
ACCESS_HOST_READ = 0x2000
ACCESS_HOST_WRITE = 0x4000
DEVICE_TYPE_INTEGRATED = 1
DEVICE_TYPE_DISCRETE = 2
POOL_RESET_COMMAND_BUFFER = 0x2
CMD_ONE_TIME_SUBMIT = 0x1

_RESULTS = {
    -1: "OUT_OF_HOST_MEMORY", -2: "OUT_OF_DEVICE_MEMORY", -3: "INITIALIZATION_FAILED", -4: "DEVICE_LOST",
    -5: "MEMORY_MAP_FAILED", -6: "LAYER_NOT_PRESENT", -7: "EXTENSION_NOT_PRESENT", -8: "FEATURE_NOT_PRESENT",
    -9: "INCOMPATIBLE_DRIVER", -10: "TOO_MANY_OBJECTS", -11: "FORMAT_NOT_SUPPORTED",
}

Handle = c_uint64  # non-dispatchable handles are 64-bit on every 64-bit platform
Dispatchable = c_void_p


class VulkanError(RuntimeError):
    pass


# --------------------------------------------------------------------------- structs


def _struct(name, fields):
    return type(name, (Structure,), {"_fields_": fields})


ApplicationInfo = _struct("ApplicationInfo", [
    ("sType", c_uint32), ("pNext", c_void_p), ("pApplicationName", c_char_p), ("applicationVersion", c_uint32),
    ("pEngineName", c_char_p), ("engineVersion", c_uint32), ("apiVersion", c_uint32)])
InstanceCreateInfo = _struct("InstanceCreateInfo", [
    ("sType", c_uint32), ("pNext", c_void_p), ("flags", c_uint32), ("pApplicationInfo", POINTER(ApplicationInfo)),
    ("enabledLayerCount", c_uint32), ("ppEnabledLayerNames", POINTER(c_char_p)),
    ("enabledExtensionCount", c_uint32), ("ppEnabledExtensionNames", POINTER(c_char_p))])
QueueFamilyProperties = _struct("QueueFamilyProperties", [
    ("queueFlags", c_uint32), ("queueCount", c_uint32), ("timestampValidBits", c_uint32),
    ("width", c_uint32), ("height", c_uint32), ("depth", c_uint32)])
DeviceQueueCreateInfo = _struct("DeviceQueueCreateInfo", [
    ("sType", c_uint32), ("pNext", c_void_p), ("flags", c_uint32), ("queueFamilyIndex", c_uint32),
    ("queueCount", c_uint32), ("pQueuePriorities", POINTER(c_float))])
DeviceCreateInfo = _struct("DeviceCreateInfo", [
    ("sType", c_uint32), ("pNext", c_void_p), ("flags", c_uint32), ("queueCreateInfoCount", c_uint32),
    ("pQueueCreateInfos", POINTER(DeviceQueueCreateInfo)), ("enabledLayerCount", c_uint32),
    ("ppEnabledLayerNames", POINTER(c_char_p)), ("enabledExtensionCount", c_uint32),
    ("ppEnabledExtensionNames", POINTER(c_char_p)), ("pEnabledFeatures", c_void_p)])
MemoryType = _struct("MemoryType", [("propertyFlags", c_uint32), ("heapIndex", c_uint32)])
MemoryHeap = _struct("MemoryHeap", [("size", c_uint64), ("flags", c_uint32)])
PhysicalDeviceMemoryProperties = _struct("PhysicalDeviceMemoryProperties", [
    ("memoryTypeCount", c_uint32), ("memoryTypes", MemoryType * 32),
    ("memoryHeapCount", c_uint32), ("memoryHeaps", MemoryHeap * 16)])
BufferCreateInfo = _struct("BufferCreateInfo", [
    ("sType", c_uint32), ("pNext", c_void_p), ("flags", c_uint32), ("size", c_uint64), ("usage", c_uint32),
    ("sharingMode", c_uint32), ("queueFamilyIndexCount", c_uint32), ("pQueueFamilyIndices", POINTER(c_uint32))])
MemoryRequirements = _struct("MemoryRequirements", [
    ("size", c_uint64), ("alignment", c_uint64), ("memoryTypeBits", c_uint32)])
MemoryAllocateInfo = _struct("MemoryAllocateInfo", [
    ("sType", c_uint32), ("pNext", c_void_p), ("allocationSize", c_uint64), ("memoryTypeIndex", c_uint32)])
ShaderModuleCreateInfo = _struct("ShaderModuleCreateInfo", [
    ("sType", c_uint32), ("pNext", c_void_p), ("flags", c_uint32), ("codeSize", c_size_t),
    ("pCode", POINTER(c_uint32))])
DescriptorSetLayoutBinding = _struct("DescriptorSetLayoutBinding", [
    ("binding", c_uint32), ("descriptorType", c_uint32), ("descriptorCount", c_uint32), ("stageFlags", c_uint32),
    ("pImmutableSamplers", c_void_p)])
DescriptorSetLayoutCreateInfo = _struct("DescriptorSetLayoutCreateInfo", [
    ("sType", c_uint32), ("pNext", c_void_p), ("flags", c_uint32), ("bindingCount", c_uint32),
    ("pBindings", POINTER(DescriptorSetLayoutBinding))])
PipelineLayoutCreateInfo = _struct("PipelineLayoutCreateInfo", [
    ("sType", c_uint32), ("pNext", c_void_p), ("flags", c_uint32), ("setLayoutCount", c_uint32),
    ("pSetLayouts", POINTER(Handle)), ("pushConstantRangeCount", c_uint32), ("pPushConstantRanges", c_void_p)])
PipelineShaderStageCreateInfo = _struct("PipelineShaderStageCreateInfo", [
    ("sType", c_uint32), ("pNext", c_void_p), ("flags", c_uint32), ("stage", c_uint32), ("module", Handle),
    ("pName", c_char_p), ("pSpecializationInfo", c_void_p)])
ComputePipelineCreateInfo = _struct("ComputePipelineCreateInfo", [
    ("sType", c_uint32), ("pNext", c_void_p), ("flags", c_uint32), ("stage", PipelineShaderStageCreateInfo),
    ("layout", Handle), ("basePipelineHandle", Handle), ("basePipelineIndex", c_int32)])
DescriptorPoolSize = _struct("DescriptorPoolSize", [("type", c_uint32), ("descriptorCount", c_uint32)])
DescriptorPoolCreateInfo = _struct("DescriptorPoolCreateInfo", [
    ("sType", c_uint32), ("pNext", c_void_p), ("flags", c_uint32), ("maxSets", c_uint32),
    ("poolSizeCount", c_uint32), ("pPoolSizes", POINTER(DescriptorPoolSize))])
DescriptorSetAllocateInfo = _struct("DescriptorSetAllocateInfo", [
    ("sType", c_uint32), ("pNext", c_void_p), ("descriptorPool", Handle), ("descriptorSetCount", c_uint32),
    ("pSetLayouts", POINTER(Handle))])
DescriptorBufferInfo = _struct("DescriptorBufferInfo", [("buffer", Handle), ("offset", c_uint64), ("range", c_uint64)])
WriteDescriptorSet = _struct("WriteDescriptorSet", [
    ("sType", c_uint32), ("pNext", c_void_p), ("dstSet", Handle), ("dstBinding", c_uint32),
    ("dstArrayElement", c_uint32), ("descriptorCount", c_uint32), ("descriptorType", c_uint32),
    ("pImageInfo", c_void_p), ("pBufferInfo", POINTER(DescriptorBufferInfo)), ("pTexelBufferView", c_void_p)])
CommandPoolCreateInfo = _struct("CommandPoolCreateInfo", [
    ("sType", c_uint32), ("pNext", c_void_p), ("flags", c_uint32), ("queueFamilyIndex", c_uint32)])
CommandBufferAllocateInfo = _struct("CommandBufferAllocateInfo", [
    ("sType", c_uint32), ("pNext", c_void_p), ("commandPool", Handle), ("level", c_uint32),
    ("commandBufferCount", c_uint32)])
CommandBufferBeginInfo = _struct("CommandBufferBeginInfo", [
    ("sType", c_uint32), ("pNext", c_void_p), ("flags", c_uint32), ("pInheritanceInfo", c_void_p)])
BufferCopy = _struct("BufferCopy", [("srcOffset", c_uint64), ("dstOffset", c_uint64), ("size", c_uint64)])
MemoryBarrier = _struct("MemoryBarrier", [
    ("sType", c_uint32), ("pNext", c_void_p), ("srcAccessMask", c_uint32), ("dstAccessMask", c_uint32)])
SubmitInfo = _struct("SubmitInfo", [
    ("sType", c_uint32), ("pNext", c_void_p), ("waitSemaphoreCount", c_uint32), ("pWaitSemaphores", c_void_p),
    ("pWaitDstStageMask", c_void_p), ("commandBufferCount", c_uint32), ("pCommandBuffers", POINTER(Dispatchable)),
    ("signalSemaphoreCount", c_uint32), ("pSignalSemaphores", c_void_p)])
FenceCreateInfo = _struct("FenceCreateInfo", [("sType", c_uint32), ("pNext", c_void_p), ("flags", c_uint32)])

# --------------------------------------------------------------------------- loader

_lib = None


def _load():
    global _lib
    if _lib is None:
        try:
            _lib = ctypes.CDLL("libvulkan.so.1")
        except OSError as e:
            raise VulkanError(f"Vulkan loader (libvulkan.so.1) not found: {e}") from e
        P = POINTER
        sig = {
            "vkCreateInstance": (c_int32, [P(InstanceCreateInfo), c_void_p, P(Dispatchable)]),
            "vkDestroyInstance": (None, [Dispatchable, c_void_p]),
            "vkEnumeratePhysicalDevices": (c_int32, [Dispatchable, P(c_uint32), P(Dispatchable)]),
            "vkGetPhysicalDeviceProperties": (None, [Dispatchable, c_void_p]),
            "vkGetPhysicalDeviceQueueFamilyProperties": (None, [Dispatchable, P(c_uint32), P(QueueFamilyProperties)]),
            "vkGetPhysicalDeviceMemoryProperties": (None, [Dispatchable, P(PhysicalDeviceMemoryProperties)]),
            "vkCreateDevice": (c_int32, [Dispatchable, P(DeviceCreateInfo), c_void_p, P(Dispatchable)]),
            "vkDestroyDevice": (None, [Dispatchable, c_void_p]),
            "vkDeviceWaitIdle": (c_int32, [Dispatchable]),
            "vkGetDeviceQueue": (None, [Dispatchable, c_uint32, c_uint32, P(Dispatchable)]),
            "vkCreateBuffer": (c_int32, [Dispatchable, P(BufferCreateInfo), c_void_p, P(Handle)]),
            "vkDestroyBuffer": (None, [Dispatchable, Handle, c_void_p]),
            "vkGetBufferMemoryRequirements": (None, [Dispatchable, Handle, P(MemoryRequirements)]),
            "vkAllocateMemory": (c_int32, [Dispatchable, P(MemoryAllocateInfo), c_void_p, P(Handle)]),
            "vkFreeMemory": (None, [Dispatchable, Handle, c_void_p]),
            "vkBindBufferMemory": (c_int32, [Dispatchable, Handle, Handle, c_uint64]),
            "vkMapMemory": (c_int32, [Dispatchable, Handle, c_uint64, c_uint64, c_uint32, P(c_void_p)]),
            "vkUnmapMemory": (None, [Dispatchable, Handle]),
            "vkCreateShaderModule": (c_int32, [Dispatchable, P(ShaderModuleCreateInfo), c_void_p, P(Handle)]),
            "vkDestroyShaderModule": (None, [Dispatchable, Handle, c_void_p]),
            "vkCreateDescriptorSetLayout": (c_int32, [Dispatchable, P(DescriptorSetLayoutCreateInfo), c_void_p,
                                                      P(Handle)]),
            "vkDestroyDescriptorSetLayout": (None, [Dispatchable, Handle, c_void_p]),
            "vkCreatePipelineLayout": (c_int32, [Dispatchable, P(PipelineLayoutCreateInfo), c_void_p, P(Handle)]),
            "vkDestroyPipelineLayout": (None, [Dispatchable, Handle, c_void_p]),
            "vkCreateComputePipelines": (c_int32, [Dispatchable, Handle, c_uint32, P(ComputePipelineCreateInfo),
                                                   c_void_p, P(Handle)]),
            "vkDestroyPipeline": (None, [Dispatchable, Handle, c_void_p]),
            "vkCreateDescriptorPool": (c_int32, [Dispatchable, P(DescriptorPoolCreateInfo), c_void_p, P(Handle)]),
            "vkDestroyDescriptorPool": (None, [Dispatchable, Handle, c_void_p]),
            "vkAllocateDescriptorSets": (c_int32, [Dispatchable, P(DescriptorSetAllocateInfo), P(Handle)]),
            "vkUpdateDescriptorSets": (None, [Dispatchable, c_uint32, P(WriteDescriptorSet), c_uint32, c_void_p]),
            "vkCreateCommandPool": (c_int32, [Dispatchable, P(CommandPoolCreateInfo), c_void_p, P(Handle)]),
            "vkDestroyCommandPool": (None, [Dispatchable, Handle, c_void_p]),
            "vkAllocateCommandBuffers": (c_int32, [Dispatchable, P(CommandBufferAllocateInfo), P(Dispatchable)]),
            "vkBeginCommandBuffer": (c_int32, [Dispatchable, P(CommandBufferBeginInfo)]),
            "vkEndCommandBuffer": (c_int32, [Dispatchable]),
            "vkResetCommandBuffer": (c_int32, [Dispatchable, c_uint32]),
            "vkCmdBindPipeline": (None, [Dispatchable, c_uint32, Handle]),
            "vkCmdBindDescriptorSets": (None, [Dispatchable, c_uint32, Handle, c_uint32, c_uint32, P(Handle),
                                               c_uint32, c_void_p]),
            "vkCmdDispatch": (None, [Dispatchable, c_uint32, c_uint32, c_uint32]),
            "vkCmdCopyBuffer": (None, [Dispatchable, Handle, Handle, c_uint32, P(BufferCopy)]),
            "vkCmdPipelineBarrier": (None, [Dispatchable, c_uint32, c_uint32, c_uint32, c_uint32, P(MemoryBarrier),
                                            c_uint32, c_void_p, c_uint32, c_void_p]),
            "vkCreateFence": (c_int32, [Dispatchable, P(FenceCreateInfo), c_void_p, P(Handle)]),
            "vkDestroyFence": (None, [Dispatchable, Handle, c_void_p]),
            "vkWaitForFences": (c_int32, [Dispatchable, c_uint32, P(Handle), c_uint32, c_uint64]),
            "vkResetFences": (c_int32, [Dispatchable, c_uint32, P(Handle)]),
            "vkQueueSubmit": (c_int32, [Dispatchable, c_uint32, P(SubmitInfo), Handle]),
        }
        for name, (res, args) in sig.items():
            fn = getattr(_lib, name)
            fn.restype = res
            fn.argtypes = args
    return _lib


def _check(result: int, what: str) -> None:
    if result != VK_SUCCESS:
        raise VulkanError(f"{what} failed: VK_ERROR_{_RESULTS.get(result, result)}")


# --------------------------------------------------------------------------- objects


class Buffer:
    """A VkBuffer with its own memory allocation (mapped persistently if host-visible)."""

    def __init__(self, ctx: "Context", size: int, usage: int, host: bool):
        self.ctx, self.size = ctx, max(4, (size + 3) & ~3)
        vk, dev = ctx.vk, ctx.device
        info = BufferCreateInfo(sType=ST_BUFFER_CREATE_INFO, size=self.size, usage=usage)
        self.buffer = Handle()
        _check(vk.vkCreateBuffer(dev, byref(info), None, byref(self.buffer)), "vkCreateBuffer")
        req = MemoryRequirements()
        vk.vkGetBufferMemoryRequirements(dev, self.buffer, byref(req))
        if host:
            # Cached host memory makes CPU reads of results fast; coherent avoids flushes.
            mtype = (ctx.memory_type(req.memoryTypeBits, MEM_HOST_VISIBLE | MEM_HOST_COHERENT | MEM_HOST_CACHED)
                     or ctx.memory_type(req.memoryTypeBits, MEM_HOST_VISIBLE | MEM_HOST_COHERENT))
        else:
            mtype = ctx.memory_type(req.memoryTypeBits, MEM_DEVICE_LOCAL)
        if mtype is None:
            raise VulkanError("no suitable Vulkan memory type")
        alloc = MemoryAllocateInfo(sType=ST_MEMORY_ALLOCATE_INFO, allocationSize=req.size, memoryTypeIndex=mtype)
        self.memory = Handle()
        _check(vk.vkAllocateMemory(dev, byref(alloc), None, byref(self.memory)),
               f"vkAllocateMemory({req.size >> 20} MiB)")
        _check(vk.vkBindBufferMemory(dev, self.buffer, self.memory, 0), "vkBindBufferMemory")
        self.ptr = None
        if host:
            p = c_void_p()
            _check(vk.vkMapMemory(dev, self.memory, 0, WHOLE_SIZE, 0, byref(p)), "vkMapMemory")
            self.ptr = p.value

    def write(self, data, offset: int = 0) -> None:
        """Copy bytes/bytearray/memoryview into the mapped memory."""
        mv = memoryview(data).cast("B")
        n = mv.nbytes
        if offset + n > self.size:
            raise ValueError("write beyond buffer")
        src = data if isinstance(data, bytes) else (c_char * n).from_buffer(mv) if not mv.readonly else bytes(mv)
        ctypes.memmove(self.ptr + offset, src, n)

    def view(self, n: int) -> memoryview:
        """Zero-copy view of the first n mapped bytes (valid until the next GPU write)."""
        return memoryview((c_char * n).from_address(self.ptr)).cast("B")

    def destroy(self) -> None:
        vk, dev = self.ctx.vk, self.ctx.device
        if self.ptr:
            vk.vkUnmapMemory(dev, self.memory)
            self.ptr = None
        if self.buffer:
            vk.vkDestroyBuffer(dev, self.buffer, None)
            vk.vkFreeMemory(dev, self.memory, None)
            self.buffer = Handle()


class Context:
    """Vulkan instance + device + compute queue, shared by every renderer in the process."""

    _shared: "Context | None" = None

    @classmethod
    def get(cls) -> "Context":
        if cls._shared is None:
            cls._shared = Context()
        return cls._shared

    def __init__(self, device_index: int | None = None):
        vk = self.vk = _load()
        app = ApplicationInfo(sType=ST_APPLICATION_INFO, pApplicationName=b"360 Extractor", applicationVersion=1,
                              pEngineName=b"ext360", engineVersion=1, apiVersion=API_VERSION_1_1)
        info = InstanceCreateInfo(sType=ST_INSTANCE_CREATE_INFO, pApplicationInfo=ctypes.pointer(app))
        self.instance = Dispatchable()
        _check(vk.vkCreateInstance(byref(info), None, byref(self.instance)), "vkCreateInstance")

        count = c_uint32()
        _check(vk.vkEnumeratePhysicalDevices(self.instance, byref(count), None), "vkEnumeratePhysicalDevices")
        if count.value == 0:
            raise VulkanError("no Vulkan devices found")
        phys = (Dispatchable * count.value)()
        _check(vk.vkEnumeratePhysicalDevices(self.instance, byref(count), phys), "vkEnumeratePhysicalDevices")
        devices = []
        for i, p in enumerate(phys):
            props = (ctypes.c_ubyte * 4096)()  # VkPhysicalDeviceProperties is < 1 KiB; read the header only
            vk.vkGetPhysicalDeviceProperties(p, props)
            dtype = int.from_bytes(bytes(props[16:20]), "little")
            name = bytes(props[20:276]).split(b"\0", 1)[0].decode(errors="replace")
            devices.append((i, p, dtype, name))
        if device_index is None and os.environ.get("EXT360_VULKAN_DEVICE", "").isdigit():
            device_index = int(os.environ["EXT360_VULKAN_DEVICE"])
        if device_index is not None and 0 <= device_index < len(devices):
            chosen = devices[device_index]
        else:  # prefer a discrete GPU, then an integrated one
            rank = {DEVICE_TYPE_DISCRETE: 0, DEVICE_TYPE_INTEGRATED: 1}
            chosen = min(devices, key=lambda d: (rank.get(d[2], 2), d[0]))
        _, self.physical, _, self.device_name = chosen

        qcount = c_uint32()
        vk.vkGetPhysicalDeviceQueueFamilyProperties(self.physical, byref(qcount), None)
        qprops = (QueueFamilyProperties * qcount.value)()
        vk.vkGetPhysicalDeviceQueueFamilyProperties(self.physical, byref(qcount), qprops)
        # Prefer a compute-only (async compute) family: it runs alongside the graphics
        # queue that ffmpeg's Vulkan decode/encode filters also submit to.
        compute = [i for i, q in enumerate(qprops) if q.queueFlags & QUEUE_COMPUTE_BIT]
        dedicated = [i for i in compute if not qprops[i].queueFlags & 0x1]
        if os.environ.get("EXT360_VK_QUEUE") == "graphics":
            dedicated = []
        fam = (dedicated or compute or [None])[0]
        if fam is None:
            raise VulkanError(f"{self.device_name} has no compute queue")
        self.queue_family = fam

        self.memprops = PhysicalDeviceMemoryProperties()
        vk.vkGetPhysicalDeviceMemoryProperties(self.physical, byref(self.memprops))

        prio = (c_float * 1)(1.0)
        qinfo = DeviceQueueCreateInfo(sType=ST_DEVICE_QUEUE_CREATE_INFO, queueFamilyIndex=fam, queueCount=1,
                                      pQueuePriorities=prio)
        dinfo = DeviceCreateInfo(sType=ST_DEVICE_CREATE_INFO, queueCreateInfoCount=1, pQueueCreateInfos=ctypes.pointer(qinfo))
        self.device = Dispatchable()
        _check(vk.vkCreateDevice(self.physical, byref(dinfo), None, byref(self.device)), "vkCreateDevice")
        self.queue = Dispatchable()
        vk.vkGetDeviceQueue(self.device, fam, 0, byref(self.queue))

    def memory_type(self, bits: int, flags: int) -> int | None:
        for i in range(self.memprops.memoryTypeCount):
            if bits & (1 << i) and (self.memprops.memoryTypes[i].propertyFlags & flags) == flags:
                return i
        return None

    def buffer(self, size: int, usage: int, host: bool) -> Buffer:
        return Buffer(self, size, usage, host)


class ComputeKernel:
    """A compute pipeline whose descriptor set binds buffers (binding i = i-th type in `bindings`)."""

    def __init__(self, ctx: Context, spirv: bytes, bindings: list[int]):
        self.ctx = ctx
        vk, dev = ctx.vk, ctx.device
        if len(spirv) % 4:
            raise VulkanError("SPIR-V size must be a multiple of 4")
        code = (c_uint32 * (len(spirv) // 4)).from_buffer_copy(spirv)
        smi = ShaderModuleCreateInfo(sType=ST_SHADER_MODULE_CREATE_INFO, codeSize=len(spirv), pCode=code)
        self.module = Handle()
        _check(vk.vkCreateShaderModule(dev, byref(smi), None, byref(self.module)), "vkCreateShaderModule")

        self.bindings = bindings
        b = (DescriptorSetLayoutBinding * len(bindings))(*[
            DescriptorSetLayoutBinding(binding=i, descriptorType=t, descriptorCount=1, stageFlags=SHADER_STAGE_COMPUTE)
            for i, t in enumerate(bindings)])
        dsl = DescriptorSetLayoutCreateInfo(sType=ST_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, bindingCount=len(bindings),
                                            pBindings=b)
        self.set_layout = Handle()
        _check(vk.vkCreateDescriptorSetLayout(dev, byref(dsl), None, byref(self.set_layout)),
               "vkCreateDescriptorSetLayout")
        pl = PipelineLayoutCreateInfo(sType=ST_PIPELINE_LAYOUT_CREATE_INFO, setLayoutCount=1,
                                      pSetLayouts=ctypes.pointer(self.set_layout))
        self.layout = Handle()
        _check(vk.vkCreatePipelineLayout(dev, byref(pl), None, byref(self.layout)), "vkCreatePipelineLayout")
        stage = PipelineShaderStageCreateInfo(sType=ST_PIPELINE_SHADER_STAGE_CREATE_INFO, stage=SHADER_STAGE_COMPUTE,
                                              module=self.module, pName=b"main")
        cpi = ComputePipelineCreateInfo(sType=ST_COMPUTE_PIPELINE_CREATE_INFO, stage=stage, layout=self.layout,
                                        basePipelineIndex=-1)
        self.pipeline = Handle()
        _check(vk.vkCreateComputePipelines(dev, 0, 1, byref(cpi), None, byref(self.pipeline)),
               "vkCreateComputePipelines")

        counts: dict[int, int] = {}
        for t in bindings:
            counts[t] = counts.get(t, 0) + 1
        sizes = (DescriptorPoolSize * len(counts))(*[DescriptorPoolSize(type=t, descriptorCount=n)
                                                     for t, n in counts.items()])
        dpi = DescriptorPoolCreateInfo(sType=ST_DESCRIPTOR_POOL_CREATE_INFO, maxSets=1, poolSizeCount=len(counts),
                                       pPoolSizes=sizes)
        self.pool = Handle()
        _check(vk.vkCreateDescriptorPool(dev, byref(dpi), None, byref(self.pool)), "vkCreateDescriptorPool")
        dsa = DescriptorSetAllocateInfo(sType=ST_DESCRIPTOR_SET_ALLOCATE_INFO, descriptorPool=self.pool,
                                        descriptorSetCount=1, pSetLayouts=ctypes.pointer(self.set_layout))
        self.set = Handle()
        _check(vk.vkAllocateDescriptorSets(dev, byref(dsa), byref(self.set)), "vkAllocateDescriptorSets")

        cpi2 = CommandPoolCreateInfo(sType=ST_COMMAND_POOL_CREATE_INFO, flags=POOL_RESET_COMMAND_BUFFER,
                                     queueFamilyIndex=ctx.queue_family)
        self.cmd_pool = Handle()
        _check(vk.vkCreateCommandPool(dev, byref(cpi2), None, byref(self.cmd_pool)), "vkCreateCommandPool")
        cba = CommandBufferAllocateInfo(sType=ST_COMMAND_BUFFER_ALLOCATE_INFO, commandPool=self.cmd_pool, level=0,
                                        commandBufferCount=1)
        self.cmd = Dispatchable()
        _check(vk.vkAllocateCommandBuffers(dev, byref(cba), byref(self.cmd)), "vkAllocateCommandBuffers")
        fci = FenceCreateInfo(sType=ST_FENCE_CREATE_INFO)
        self.fence = Handle()
        _check(vk.vkCreateFence(dev, byref(fci), None, byref(self.fence)), "vkCreateFence")

    def bind(self, buffers: list[Buffer]) -> None:
        infos = [DescriptorBufferInfo(buffer=b.buffer, offset=0, range=WHOLE_SIZE) for b in buffers]
        writes = (WriteDescriptorSet * len(buffers))(*[
            WriteDescriptorSet(sType=ST_WRITE_DESCRIPTOR_SET, dstSet=self.set, dstBinding=i, descriptorCount=1,
                               descriptorType=self.bindings[i], pBufferInfo=ctypes.pointer(infos[i]))
            for i in range(len(buffers))])
        self.ctx.vk.vkUpdateDescriptorSets(self.ctx.device, len(buffers), writes, 0, None)

    def run(self, groups: tuple[int, int, int], before: list[tuple[Buffer, Buffer, int]] = (),
            after: list[tuple[Buffer, Buffer, int]] = ()) -> None:
        """Copy `before` (src, dst, bytes), dispatch, copy `after`, and wait for completion."""
        vk, cmd = self.ctx.vk, self.cmd
        _check(vk.vkResetCommandBuffer(cmd, 0), "vkResetCommandBuffer")
        begin = CommandBufferBeginInfo(sType=ST_COMMAND_BUFFER_BEGIN_INFO, flags=CMD_ONE_TIME_SUBMIT)
        _check(vk.vkBeginCommandBuffer(cmd, byref(begin)), "vkBeginCommandBuffer")
        # Host writes (uniforms, staging) must be visible to transfers and shaders.
        self._barrier(STAGE_HOST, STAGE_TRANSFER | STAGE_COMPUTE_SHADER, ACCESS_HOST_WRITE,
                      ACCESS_TRANSFER_READ | ACCESS_UNIFORM_READ | ACCESS_SHADER_READ)
        for src, dst, n in before:
            region = BufferCopy(srcOffset=0, dstOffset=0, size=n)
            vk.vkCmdCopyBuffer(cmd, src.buffer, dst.buffer, 1, byref(region))
        if before:
            self._barrier(STAGE_TRANSFER, STAGE_COMPUTE_SHADER, ACCESS_TRANSFER_WRITE, ACCESS_SHADER_READ)
        vk.vkCmdBindPipeline(cmd, BIND_POINT_COMPUTE, self.pipeline)
        vk.vkCmdBindDescriptorSets(cmd, BIND_POINT_COMPUTE, self.layout, 0, 1, byref(self.set), 0, None)
        vk.vkCmdDispatch(cmd, *groups)
        if after:
            self._barrier(STAGE_COMPUTE_SHADER, STAGE_TRANSFER, ACCESS_SHADER_WRITE, ACCESS_TRANSFER_READ)
            for src, dst, n in after:
                region = BufferCopy(srcOffset=0, dstOffset=0, size=n)
                vk.vkCmdCopyBuffer(cmd, src.buffer, dst.buffer, 1, byref(region))
            self._barrier(STAGE_TRANSFER, STAGE_HOST, ACCESS_TRANSFER_WRITE, ACCESS_HOST_READ)
        else:
            self._barrier(STAGE_COMPUTE_SHADER, STAGE_HOST, ACCESS_SHADER_WRITE, ACCESS_HOST_READ)
        _check(vk.vkEndCommandBuffer(cmd), "vkEndCommandBuffer")
        cmds = (Dispatchable * 1)(cmd)
        submit = SubmitInfo(sType=ST_SUBMIT_INFO, commandBufferCount=1, pCommandBuffers=cmds)
        _check(vk.vkQueueSubmit(self.ctx.queue, 1, byref(submit), self.fence), "vkQueueSubmit")
        while True:
            r = vk.vkWaitForFences(self.ctx.device, 1, byref(self.fence), 1, 5_000_000_000)
            if r != VK_TIMEOUT:
                _check(r, "vkWaitForFences")
                break
        _check(vk.vkResetFences(self.ctx.device, 1, byref(self.fence)), "vkResetFences")

    def _barrier(self, src_stage, dst_stage, src_access, dst_access) -> None:
        mb = MemoryBarrier(sType=ST_MEMORY_BARRIER, srcAccessMask=src_access, dstAccessMask=dst_access)
        self.ctx.vk.vkCmdPipelineBarrier(self.cmd, src_stage, dst_stage, 0, 1, byref(mb), 0, None, 0, None)

    def destroy(self) -> None:
        vk, dev = self.ctx.vk, self.ctx.device
        vk.vkDeviceWaitIdle(dev)
        vk.vkDestroyFence(dev, self.fence, None)
        vk.vkDestroyCommandPool(dev, self.cmd_pool, None)
        vk.vkDestroyDescriptorPool(dev, self.pool, None)
        vk.vkDestroyPipeline(dev, self.pipeline, None)
        vk.vkDestroyPipelineLayout(dev, self.layout, None)
        vk.vkDestroyDescriptorSetLayout(dev, self.set_layout, None)
        vk.vkDestroyShaderModule(dev, self.module, None)
