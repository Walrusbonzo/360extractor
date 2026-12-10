//! Minimal Vulkan compute.
//!
//! Only what the renderer uses: one device and compute queue, storage/uniform
//! buffers, a compute pipeline built from SPIR-V, and synchronous submission.

use std::sync::{Arc, Mutex};

use anyhow::{anyhow, bail, Result};
use ash::vk;

/// Vulkan instance + device + compute queue, shared by every renderer in the process.
///
/// Safe to share across threads: queue submission is serialised by a mutex
/// (Vulkan requires external synchronisation of `vkQueueSubmit`).
pub struct Context {
    /// Whether this context created (and must destroy) the instance and device.
    owned: bool,
    /// For a borrowed device: lock(true)/lock(false) around use of the shared queue.
    queue_lock: Option<QueueLock>,
    _entry: ash::Entry,
    instance: ash::Instance,
    device: ash::Device,
    queue: Mutex<vk::Queue>,
    queue_family: u32,
    memprops: vk::PhysicalDeviceMemoryProperties,
    device_name: String,
}

/// Locks (true) or unlocks (false) a queue that is shared with another library.
pub type QueueLock = Box<dyn Fn(bool) + Send + Sync>;

/// A Vulkan device created elsewhere (e.g. by FFmpeg) that the renderer should use.
pub struct ExternalDevice {
    pub get_instance_proc_addr: vk::PFN_vkGetInstanceProcAddr,
    pub instance: vk::Instance,
    pub physical: vk::PhysicalDevice,
    pub device: vk::Device,
    pub queue_family: u32,
    pub queue_index: u32,
    /// Flags the queue was created with (non-zero needs vkGetDeviceQueue2).
    pub queue_flags: vk::DeviceQueueCreateFlags,
    pub queue_lock: Option<QueueLock>,
}

static SHARED: Mutex<Option<Arc<Context>>> = Mutex::new(None);

fn check(r: vk::Result, what: &str) -> anyhow::Error {
    anyhow!("{what} failed: {r:?}")
}

impl Context {
    /// The process-wide context (created on first use; a failure is not cached).
    pub fn get() -> Result<Arc<Context>> {
        let mut shared = SHARED.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(ctx) = shared.as_ref() {
            return Ok(ctx.clone());
        }
        let ctx = Arc::new(Context::new()?);
        *shared = Some(ctx.clone());
        Ok(ctx)
    }

    /// Make `ctx` the process-wide context returned by [`Context::get`].
    pub fn install(ctx: Arc<Context>) {
        *SHARED.lock().unwrap_or_else(|e| e.into_inner()) = Some(ctx);
    }

    /// The process-wide context if one exists already.
    pub fn current() -> Option<Arc<Context>> {
        SHARED.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }

    /// Wrap a device owned by someone else. It is not destroyed on drop.
    ///
    /// # Safety
    /// The handles must be valid for the lifetime of the returned context, the
    /// device must have the given queue, and `queue_lock` must serialise access
    /// to that queue with its other users.
    pub unsafe fn from_external(ext: ExternalDevice) -> Result<Context> {
        let entry = unsafe { ash::Entry::from_static_fn(ash::StaticFn { get_instance_proc_addr: ext.get_instance_proc_addr }) };
        let instance = unsafe { ash::Instance::load(entry.static_fn(), ext.instance) };
        let device = unsafe { ash::Device::load(instance.fp_v1_0(), ext.device) };
        let qinfo = vk::DeviceQueueInfo2::default()
            .flags(ext.queue_flags)
            .queue_family_index(ext.queue_family)
            .queue_index(ext.queue_index);
        let queue = unsafe { device.get_device_queue2(&qinfo) };
        if queue == vk::Queue::null() {
            bail!("could not get queue {} of family {}", ext.queue_index, ext.queue_family);
        }
        let memprops = unsafe { instance.get_physical_device_memory_properties(ext.physical) };
        let props = unsafe { instance.get_physical_device_properties(ext.physical) };
        let device_name =
            props.device_name_as_c_str().map(|c| c.to_string_lossy().into_owned()).unwrap_or_default();
        Ok(Context {
            owned: false,
            queue_lock: ext.queue_lock,
            _entry: entry,
            instance,
            device,
            queue: Mutex::new(queue),
            queue_family: ext.queue_family,
            memprops,
            device_name,
        })
    }

    /// A new context on the `EXT360_VULKAN_DEVICE` GPU index, or else the first
    /// discrete GPU, then the first integrated one.
    fn new() -> Result<Context> {
        let entry = unsafe { ash::Entry::load() }
            .map_err(|e| anyhow!("Vulkan loader (libvulkan.so.1) not found: {e}"))?;
        let app = vk::ApplicationInfo::default()
            .application_name(c"360 Extractor")
            .application_version(1)
            .engine_name(c"ext360")
            .engine_version(1)
            .api_version(vk::API_VERSION_1_1);
        let info = vk::InstanceCreateInfo::default().application_info(&app);
        let instance =
            unsafe { entry.create_instance(&info, None) }.map_err(|r| check(r, "vkCreateInstance"))?;
        // From here on the instance must be destroyed on error.
        match Self::with_instance(&instance) {
            Ok((device, queue, queue_family, memprops, device_name)) => Ok(Context {
                owned: true,
                queue_lock: None,
                _entry: entry,
                instance,
                device,
                queue: Mutex::new(queue),
                queue_family,
                memprops,
                device_name,
            }),
            Err(e) => {
                unsafe { instance.destroy_instance(None) };
                Err(e)
            }
        }
    }

    #[allow(clippy::type_complexity)]
    fn with_instance(
        instance: &ash::Instance,
    ) -> Result<(ash::Device, vk::Queue, u32, vk::PhysicalDeviceMemoryProperties, String)> {
        let phys = unsafe { instance.enumerate_physical_devices() }
            .map_err(|r| check(r, "vkEnumeratePhysicalDevices"))?;
        if phys.is_empty() {
            bail!("no Vulkan devices found");
        }
        let devices: Vec<(usize, vk::PhysicalDevice, vk::PhysicalDeviceType, String)> = phys
            .iter()
            .enumerate()
            .map(|(i, &p)| {
                let props = unsafe { instance.get_physical_device_properties(p) };
                let name = props
                    .device_name_as_c_str()
                    .map(|c| c.to_string_lossy().into_owned())
                    .unwrap_or_default();
                (i, p, props.device_type, name)
            })
            .collect();
        let device_index: Option<usize> = std::env::var("EXT360_VULKAN_DEVICE").ok().and_then(|s| s.parse().ok());
        let chosen = match device_index {
            Some(i) if i < devices.len() => &devices[i],
            _ => {
                let rank = |t: vk::PhysicalDeviceType| match t {
                    vk::PhysicalDeviceType::DISCRETE_GPU => 0,
                    vk::PhysicalDeviceType::INTEGRATED_GPU => 1,
                    _ => 2,
                };
                devices.iter().min_by_key(|d| (rank(d.2), d.0)).unwrap()
            }
        };
        let (_, physical, _, name) = chosen.clone();

        // Prefer a compute-only (async compute) family: it runs alongside the graphics
        // queue that ffmpeg's Vulkan decode/encode filters also submit to.
        let qprops = unsafe { instance.get_physical_device_queue_family_properties(physical) };
        let compute: Vec<u32> = (0..qprops.len() as u32)
            .filter(|&i| qprops[i as usize].queue_flags.contains(vk::QueueFlags::COMPUTE))
            .collect();
        let dedicated: Vec<u32> = compute
            .iter()
            .copied()
            .filter(|&i| !qprops[i as usize].queue_flags.contains(vk::QueueFlags::GRAPHICS))
            .collect();
        let fam = dedicated
            .first()
            .or(compute.first())
            .copied()
            .ok_or_else(|| anyhow!("{name} has no compute queue"))?;

        let memprops = unsafe { instance.get_physical_device_memory_properties(physical) };
        let prio = [1.0f32];
        let qinfo = [vk::DeviceQueueCreateInfo::default().queue_family_index(fam).queue_priorities(&prio)];
        let dinfo = vk::DeviceCreateInfo::default().queue_create_infos(&qinfo);
        let device = unsafe { instance.create_device(physical, &dinfo, None) }
            .map_err(|r| check(r, "vkCreateDevice"))?;
        let queue = unsafe { device.get_device_queue(fam, 0) };
        Ok((device, queue, fam, memprops, name))
    }

    pub fn device_name(&self) -> &str {
        &self.device_name
    }

    /// Index of the first memory type allowed by `bits` with all of `flags`.
    pub fn memory_type(&self, bits: u32, flags: vk::MemoryPropertyFlags) -> Option<u32> {
        (0..self.memprops.memory_type_count).find(|&i| {
            bits & (1 << i) != 0 && self.memprops.memory_types[i as usize].property_flags.contains(flags)
        })
    }

    /// Submit one command buffer (serialised with every other submission on this
    /// context), waiting on and signalling timeline semaphores.
    fn submit(
        &self,
        cmd: vk::CommandBuffer,
        fence: vk::Fence,
        waits: &[(vk::Semaphore, u64)],
        signals: &[(vk::Semaphore, u64)],
    ) -> Result<()> {
        let cmds = [cmd];
        let wait_sems: Vec<_> = waits.iter().map(|w| w.0).collect();
        let wait_vals: Vec<_> = waits.iter().map(|w| w.1).collect();
        let wait_stages = vec![vk::PipelineStageFlags::ALL_COMMANDS; waits.len()];
        let sig_sems: Vec<_> = signals.iter().map(|w| w.0).collect();
        let sig_vals: Vec<_> = signals.iter().map(|w| w.1).collect();
        let mut timeline =
            vk::TimelineSemaphoreSubmitInfo::default().wait_semaphore_values(&wait_vals).signal_semaphore_values(&sig_vals);
        let mut info = vk::SubmitInfo::default()
            .command_buffers(&cmds)
            .wait_semaphores(&wait_sems)
            .wait_dst_stage_mask(&wait_stages)
            .signal_semaphores(&sig_sems);
        if !waits.is_empty() || !signals.is_empty() {
            info = info.push_next(&mut timeline);
        }
        let queue = self.queue.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(l) = &self.queue_lock {
            l(true);
        }
        let r = unsafe { self.device.queue_submit(*queue, &[info], fence) };
        if let Some(l) = &self.queue_lock {
            l(false);
        }
        r.map_err(|r| check(r, "vkQueueSubmit"))
    }

    /// Wait until the queue is idle (holds the submission lock).
    fn wait_idle(&self) -> Result<()> {
        let queue = self.queue.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(l) = &self.queue_lock {
            l(true);
        }
        let r = unsafe { self.device.queue_wait_idle(*queue) };
        if let Some(l) = &self.queue_lock {
            l(false);
        }
        r.map_err(|r| check(r, "vkQueueWaitIdle"))
    }
}

impl Drop for Context {
    fn drop(&mut self) {
        if !self.owned {
            return;
        }
        unsafe {
            let _ = self.device.device_wait_idle();
            self.device.destroy_device(None);
            self.instance.destroy_instance(None);
        }
    }
}

/// A VkBuffer with its own memory allocation (mapped persistently if host-visible).
pub struct Buffer {
    ctx: Arc<Context>,
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    size: usize,
    ptr: *mut u8,
}

// The mapped pointer is only touched through &self/&mut self.
unsafe impl Send for Buffer {}
unsafe impl Sync for Buffer {}

impl Buffer {
    pub fn new(ctx: &Arc<Context>, size: usize, usage: vk::BufferUsageFlags, host: bool) -> Result<Buffer> {
        let size = ((size + 3) & !3).max(4);
        let dev = &ctx.device;
        let info = vk::BufferCreateInfo::default().size(size as u64).usage(usage);
        let buffer = unsafe { dev.create_buffer(&info, None) }.map_err(|r| check(r, "vkCreateBuffer"))?;
        let mut b = Buffer { ctx: ctx.clone(), buffer, memory: vk::DeviceMemory::null(), size, ptr: std::ptr::null_mut() };
        let req = unsafe { dev.get_buffer_memory_requirements(buffer) };
        type F = vk::MemoryPropertyFlags;
        let mtype = if host {
            // Cached host memory makes CPU reads of results fast; coherent avoids flushes.
            ctx.memory_type(req.memory_type_bits, F::HOST_VISIBLE | F::HOST_COHERENT | F::HOST_CACHED)
                .or_else(|| ctx.memory_type(req.memory_type_bits, F::HOST_VISIBLE | F::HOST_COHERENT))
        } else {
            ctx.memory_type(req.memory_type_bits, F::DEVICE_LOCAL)
        }
        .ok_or_else(|| anyhow!("no suitable Vulkan memory type"))?;
        let alloc = vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(mtype);
        b.memory = unsafe { dev.allocate_memory(&alloc, None) }
            .map_err(|r| check(r, &format!("vkAllocateMemory({} MiB)", req.size >> 20)))?;
        unsafe { dev.bind_buffer_memory(buffer, b.memory, 0) }.map_err(|r| check(r, "vkBindBufferMemory"))?;
        if host {
            b.ptr = unsafe { dev.map_memory(b.memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()) }
                .map_err(|r| check(r, "vkMapMemory"))? as *mut u8;
        }
        Ok(b)
    }

    /// Size in bytes (rounded up to a multiple of 4).
    pub fn size(&self) -> usize {
        self.size
    }

    pub fn handle(&self) -> vk::Buffer {
        self.buffer
    }

    /// Copy bytes into the mapped memory at `offset`.
    pub fn write(&mut self, data: &[u8], offset: usize) -> Result<()> {
        if self.ptr.is_null() {
            bail!("write to a device-local buffer");
        }
        if offset + data.len() > self.size {
            bail!("write beyond buffer");
        }
        unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), self.ptr.add(offset), data.len()) };
        Ok(())
    }

    /// The first `n` mapped bytes (valid until the next GPU write).
    pub fn view(&self, n: usize) -> &[u8] {
        assert!(!self.ptr.is_null(), "view of a device-local buffer");
        assert!(n <= self.size, "view beyond buffer");
        unsafe { std::slice::from_raw_parts(self.ptr, n) }
    }
}

impl Drop for Buffer {
    fn drop(&mut self) {
        let dev = &self.ctx.device;
        unsafe {
            if !self.ptr.is_null() {
                dev.unmap_memory(self.memory);
            }
            dev.destroy_buffer(self.buffer, None);
            if self.memory != vk::DeviceMemory::null() {
                dev.free_memory(self.memory, None);
            }
        }
    }
}

/// A compute pipeline whose descriptor set binds buffers (binding i = i-th type in `bindings`).
pub struct ComputeKernel {
    ctx: Arc<Context>,
    bindings: Vec<vk::DescriptorType>,
    module: vk::ShaderModule,
    set_layout: vk::DescriptorSetLayout,
    layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
    pool: vk::DescriptorPool,
    set: vk::DescriptorSet,
    cmd_pool: vk::CommandPool,
    cmd: vk::CommandBuffer,
    fence: vk::Fence,
    /// A submission whose fence has not been waited for (only after an error).
    pending: bool,
}

/// Records extra commands into a kernel's command buffer.
pub type Recorder<'a> = &'a dyn Fn(&ash::Device, vk::CommandBuffer);

/// A buffer-to-buffer copy of `n` bytes from offset 0 to offset 0.
pub type Copy<'a> = (&'a Buffer, &'a Buffer, usize);

impl ComputeKernel {
    pub fn new(ctx: &Arc<Context>, spirv: &[u8], bindings: &[vk::DescriptorType]) -> Result<ComputeKernel> {
        if !spirv.len().is_multiple_of(4) {
            bail!("SPIR-V size must be a multiple of 4");
        }
        let code: Vec<u32> = spirv.as_chunks::<4>().0.iter().map(|c| u32::from_le_bytes(*c)).collect();
        let dev = &ctx.device;
        let mut k = ComputeKernel {
            ctx: ctx.clone(),
            bindings: bindings.to_vec(),
            module: vk::ShaderModule::null(),
            set_layout: vk::DescriptorSetLayout::null(),
            layout: vk::PipelineLayout::null(),
            pipeline: vk::Pipeline::null(),
            pool: vk::DescriptorPool::null(),
            set: vk::DescriptorSet::null(),
            cmd_pool: vk::CommandPool::null(),
            cmd: vk::CommandBuffer::null(),
            fence: vk::Fence::null(),
            pending: false,
        };
        unsafe {
            k.module = dev
                .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None)
                .map_err(|r| check(r, "vkCreateShaderModule"))?;
            let b: Vec<vk::DescriptorSetLayoutBinding> = bindings
                .iter()
                .enumerate()
                .map(|(i, &t)| {
                    vk::DescriptorSetLayoutBinding::default()
                        .binding(i as u32)
                        .descriptor_type(t)
                        .descriptor_count(1)
                        .stage_flags(vk::ShaderStageFlags::COMPUTE)
                })
                .collect();
            k.set_layout = dev
                .create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&b), None)
                .map_err(|r| check(r, "vkCreateDescriptorSetLayout"))?;
            let set_layouts = [k.set_layout];
            k.layout = dev
                .create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&set_layouts), None)
                .map_err(|r| check(r, "vkCreatePipelineLayout"))?;
            let stage = vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::COMPUTE)
                .module(k.module)
                .name(c"main");
            let cpi = [vk::ComputePipelineCreateInfo::default().stage(stage).layout(k.layout).base_pipeline_index(-1)];
            k.pipeline = dev
                .create_compute_pipelines(vk::PipelineCache::null(), &cpi, None)
                .map_err(|(_, r)| check(r, "vkCreateComputePipelines"))?[0];

            let mut counts: Vec<vk::DescriptorPoolSize> = Vec::new();
            for &t in bindings {
                match counts.iter_mut().find(|s| s.ty == t) {
                    Some(s) => s.descriptor_count += 1,
                    None => counts.push(vk::DescriptorPoolSize { ty: t, descriptor_count: 1 }),
                }
            }
            k.pool = dev
                .create_descriptor_pool(&vk::DescriptorPoolCreateInfo::default().max_sets(1).pool_sizes(&counts), None)
                .map_err(|r| check(r, "vkCreateDescriptorPool"))?;
            k.set = dev
                .allocate_descriptor_sets(
                    &vk::DescriptorSetAllocateInfo::default().descriptor_pool(k.pool).set_layouts(&set_layouts),
                )
                .map_err(|r| check(r, "vkAllocateDescriptorSets"))?[0];
            k.cmd_pool = dev
                .create_command_pool(
                    &vk::CommandPoolCreateInfo::default()
                        .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER)
                        .queue_family_index(ctx.queue_family),
                    None,
                )
                .map_err(|r| check(r, "vkCreateCommandPool"))?;
            k.cmd = dev
                .allocate_command_buffers(
                    &vk::CommandBufferAllocateInfo::default()
                        .command_pool(k.cmd_pool)
                        .level(vk::CommandBufferLevel::PRIMARY)
                        .command_buffer_count(1),
                )
                .map_err(|r| check(r, "vkAllocateCommandBuffers"))?[0];
            k.fence = dev
                .create_fence(&vk::FenceCreateInfo::default(), None)
                .map_err(|r| check(r, "vkCreateFence"))?;
        }
        Ok(k)
    }

    /// Point binding i at `buffers[i]` (whole buffer).
    pub fn bind(&mut self, buffers: &[&Buffer]) -> Result<()> {
        if buffers.len() > self.bindings.len() {
            bail!("{} buffers for {} bindings", buffers.len(), self.bindings.len());
        }
        let infos: Vec<[vk::DescriptorBufferInfo; 1]> = buffers
            .iter()
            .map(|b| [vk::DescriptorBufferInfo { buffer: b.buffer, offset: 0, range: vk::WHOLE_SIZE }])
            .collect();
        let writes: Vec<vk::WriteDescriptorSet> = infos
            .iter()
            .enumerate()
            .map(|(i, info)| {
                vk::WriteDescriptorSet::default()
                    .dst_set(self.set)
                    .dst_binding(i as u32)
                    .descriptor_type(self.bindings[i])
                    .buffer_info(info)
            })
            .collect();
        unsafe { self.ctx.device.update_descriptor_sets(&writes, &[]) };
        Ok(())
    }

    /// Copy `before` (src, dst, bytes), dispatch, copy `after`, and wait for completion.
    pub fn run(&mut self, groups: [u32; 3], before: &[Copy], after: &[Copy]) -> Result<()> {
        self.run_ext(groups, before, after, None, &[], &[])
    }

    /// Like [`run`](Self::run), with extra commands recorded before the dispatch
    /// (`pre`, e.g. image-to-buffer copies) and timeline semaphores to wait on
    /// before and signal after the work.
    pub fn run_ext(
        &mut self,
        groups: [u32; 3],
        before: &[Copy],
        after: &[Copy],
        pre: Option<Recorder>,
        waits: &[(vk::Semaphore, u64)],
        signals: &[(vk::Semaphore, u64)],
    ) -> Result<()> {
        self.wait_pending()?;
        let dev = &self.ctx.device;
        let cmd = self.cmd;
        type S = vk::PipelineStageFlags;
        type A = vk::AccessFlags;
        unsafe {
            dev.reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())
                .map_err(|r| check(r, "vkResetCommandBuffer"))?;
            dev.begin_command_buffer(
                cmd,
                &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )
            .map_err(|r| check(r, "vkBeginCommandBuffer"))?;
            // Host writes (uniforms, staging) must be visible to transfers and shaders.
            self.barrier(
                S::HOST,
                S::TRANSFER | S::COMPUTE_SHADER,
                A::HOST_WRITE,
                A::TRANSFER_READ | A::UNIFORM_READ | A::SHADER_READ,
            );
            for (src, dst, n) in before {
                let region = [vk::BufferCopy { src_offset: 0, dst_offset: 0, size: *n as u64 }];
                dev.cmd_copy_buffer(cmd, src.buffer, dst.buffer, &region);
            }
            if let Some(pre) = pre {
                pre(dev, cmd);
            }
            if !before.is_empty() || pre.is_some() {
                self.barrier(S::TRANSFER, S::COMPUTE_SHADER, A::TRANSFER_WRITE, A::SHADER_READ);
            }
            dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.pipeline);
            dev.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::COMPUTE, self.layout, 0, &[self.set], &[]);
            dev.cmd_dispatch(cmd, groups[0], groups[1], groups[2]);
            if !after.is_empty() {
                self.barrier(S::COMPUTE_SHADER, S::TRANSFER, A::SHADER_WRITE, A::TRANSFER_READ);
                for (src, dst, n) in after {
                    let region = [vk::BufferCopy { src_offset: 0, dst_offset: 0, size: *n as u64 }];
                    dev.cmd_copy_buffer(cmd, src.buffer, dst.buffer, &region);
                }
                self.barrier(S::TRANSFER, S::HOST, A::TRANSFER_WRITE, A::HOST_READ);
            } else {
                self.barrier(S::COMPUTE_SHADER, S::HOST, A::SHADER_WRITE, A::HOST_READ);
            }
            dev.end_command_buffer(cmd).map_err(|r| check(r, "vkEndCommandBuffer"))?;
        }
        self.ctx.submit(cmd, self.fence, waits, signals)?;
        self.pending = true;
        self.wait_pending()
    }

    fn wait_pending(&mut self) -> Result<()> {
        if !self.pending {
            return Ok(());
        }
        let dev = &self.ctx.device;
        loop {
            match unsafe { dev.wait_for_fences(&[self.fence], true, 5_000_000_000) } {
                Ok(()) => break,
                Err(vk::Result::TIMEOUT) => continue,
                Err(r) => return Err(check(r, "vkWaitForFences")),
            }
        }
        unsafe { dev.reset_fences(&[self.fence]) }.map_err(|r| check(r, "vkResetFences"))?;
        self.pending = false;
        Ok(())
    }

    unsafe fn barrier(
        &self,
        src_stage: vk::PipelineStageFlags,
        dst_stage: vk::PipelineStageFlags,
        src_access: vk::AccessFlags,
        dst_access: vk::AccessFlags,
    ) {
        let mb = [vk::MemoryBarrier::default().src_access_mask(src_access).dst_access_mask(dst_access)];
        self.ctx.device.cmd_pipeline_barrier(self.cmd, src_stage, dst_stage, vk::DependencyFlags::empty(), &mb, &[], &[]);
    }
}

impl Drop for ComputeKernel {
    fn drop(&mut self) {
        let dev = &self.ctx.device;
        unsafe {
            if self.pending {
                // Only after a failed wait: make sure the GPU is done with our objects.
                if dev.wait_for_fences(&[self.fence], true, u64::MAX).is_err() {
                    let _ = self.ctx.wait_idle();
                }
            }
            dev.destroy_fence(self.fence, None);
            dev.destroy_command_pool(self.cmd_pool, None);
            dev.destroy_descriptor_pool(self.pool, None);
            dev.destroy_pipeline(self.pipeline, None);
            dev.destroy_pipeline_layout(self.layout, None);
            dev.destroy_descriptor_set_layout(self.set_layout, None);
            dev.destroy_shader_module(self.module, None);
        }
    }
}

#[allow(dead_code)]
fn _assert_thread_safe() {
    fn sync<T: Send + Sync>() {}
    sync::<Context>();
    sync::<Buffer>();
    fn send<T: Send>() {}
    send::<ComputeKernel>();
}

/// Wrap an error from Context creation in a message for users without Vulkan.
pub(crate) fn friendly(e: anyhow::Error) -> anyhow::Error {
    e.context(
        "Vulkan is not available. 360 Extractor renders on the GPU with Vulkan compute: install the Vulkan \
         loader (vulkan-icd-loader) and your GPU's driver (vulkan-radeon, vulkan-intel or the NVIDIA driver), \
         and check that `vulkaninfo --summary` lists a device",
    )
}
