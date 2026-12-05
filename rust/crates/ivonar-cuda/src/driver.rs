use anyhow::{anyhow, bail, Result};
use std::ffi::{c_char, c_int, c_uint, c_void, CStr, CString};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};

pub type Device = c_int;
pub type Context = *mut c_void;
pub type Module = *mut c_void;
pub type Function = *mut c_void;
pub type Stream = *mut c_void;
pub type Graph = *mut c_void;
pub type GraphExec = *mut c_void;
pub type Ptr = u64;
type Status = c_int;

pub const ATTR_MAX_SHARED_PER_BLOCK: c_int = 8;
pub const ATTR_MULTIPROCESSOR_COUNT: c_int = 16;
pub const ATTR_CAPABILITY_MAJOR: c_int = 75;
pub const ATTR_CAPABILITY_MINOR: c_int = 76;
pub const ATTR_MAX_SHARED_PER_BLOCK_OPTIN: c_int = 97;
pub const ATTR_MAX_PERSISTING_L2: c_int = 108;
pub const ATTR_MAX_ACCESS_WINDOW: c_int = 109;
pub const FUNC_MAX_THREADS: c_int = 0;
pub const FUNC_STATIC_SHARED: c_int = 1;
pub const FUNC_MAX_DYNAMIC_SHARED: c_int = 8;
const LIMIT_PERSISTING_L2: c_int = 6;
const STREAM_ATTRIBUTE_ACCESS_WINDOW: c_int = 1;
const CAPTURE_THREAD_LOCAL: c_int = 1;
const JIT_ERROR_LOG_BUFFER: c_int = 5;
const JIT_ERROR_LOG_BUFFER_SIZE: c_int = 6;

struct Library(*mut c_void);

unsafe impl Send for Library {}
unsafe impl Sync for Library {}

#[cfg(unix)]
impl Library {
    fn open(name: &str) -> Option<Self> {
        let cname = CString::new(name).ok()?;
        let handle = unsafe { libc::dlopen(cname.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) };
        if handle.is_null() {
            None
        } else {
            Some(Self(handle))
        }
    }

    fn symbol(&self, name: &str) -> Option<*mut c_void> {
        let cname = CString::new(name).ok()?;
        let symbol = unsafe { libc::dlsym(self.0, cname.as_ptr()) };
        if symbol.is_null() {
            None
        } else {
            Some(symbol)
        }
    }
}

#[cfg(windows)]
#[link(name = "kernel32")]
extern "system" {
    fn LoadLibraryA(name: *const c_char) -> *mut c_void;
    fn GetProcAddress(module: *mut c_void, name: *const c_char) -> *mut c_void;
}

#[cfg(windows)]
impl Library {
    fn open(name: &str) -> Option<Self> {
        let cname = CString::new(name).ok()?;
        let handle = unsafe { LoadLibraryA(cname.as_ptr()) };
        if handle.is_null() {
            None
        } else {
            Some(Self(handle))
        }
    }

    fn symbol(&self, name: &str) -> Option<*mut c_void> {
        let cname = CString::new(name).ok()?;
        let symbol = unsafe { GetProcAddress(self.0, cname.as_ptr()) };
        if symbol.is_null() {
            None
        } else {
            Some(symbol)
        }
    }
}

#[cfg(not(any(unix, windows)))]
impl Library {
    fn open(_name: &str) -> Option<Self> {
        None
    }

    fn symbol(&self, _name: &str) -> Option<*mut c_void> {
        None
    }
}

fn library_names() -> &'static [&'static str] {
    if cfg!(windows) {
        &["nvcuda.dll"]
    } else if cfg!(target_os = "macos") {
        &[]
    } else {
        &["libcuda.so.1", "libcuda.so"]
    }
}

macro_rules! api {
    ($($field:ident = $symbol:literal ($($arg:ty),*);)*) => {
        #[allow(clippy::type_complexity)]
        pub struct Api {
            _library: Library,
            $(pub $field: unsafe extern "C" fn($($arg),*) -> Status,)*
        }

        impl Api {
            fn load(library: Library) -> Result<Self> {
                $(
                    let $field = library.symbol($symbol).ok_or_else(|| anyhow!("the CUDA driver lacks {}", $symbol))?;
                )*
                Ok(Self {
                    $($field: unsafe { std::mem::transmute::<*mut c_void, unsafe extern "C" fn($($arg),*) -> Status>($field) },)*
                    _library: library,
                })
            }
        }
    };
}

api! {
    init = "cuInit"(c_uint);
    device_count = "cuDeviceGetCount"(*mut c_int);
    device_get = "cuDeviceGet"(*mut Device, c_int);
    device_name = "cuDeviceGetName"(*mut c_char, c_int, Device);
    device_attribute = "cuDeviceGetAttribute"(*mut c_int, c_int, Device);
    primary_retain = "cuDevicePrimaryCtxRetain"(*mut Context, Device);
    ctx_set_current = "cuCtxSetCurrent"(Context);
    ctx_set_limit = "cuCtxSetLimit"(c_int, usize);
    module_load = "cuModuleLoadDataEx"(*mut Module, *const c_void, c_uint, *mut c_int, *mut *mut c_void);
    module_function = "cuModuleGetFunction"(*mut Function, Module, *const c_char);
    func_attribute = "cuFuncGetAttribute"(*mut c_int, c_int, Function);
    func_set_attribute = "cuFuncSetAttribute"(Function, c_int, c_int);
    mem_alloc = "cuMemAlloc_v2"(*mut Ptr, usize);
    mem_free = "cuMemFree_v2"(Ptr);
    mem_alloc_host = "cuMemAllocHost_v2"(*mut *mut c_void, usize);
    mem_free_host = "cuMemFreeHost"(*mut c_void);
    mem_info = "cuMemGetInfo_v2"(*mut usize, *mut usize);
    htod_async = "cuMemcpyHtoDAsync_v2"(Ptr, *const c_void, usize, Stream);
    dtoh_async = "cuMemcpyDtoHAsync_v2"(*mut c_void, Ptr, usize, Stream);
    dtod_async = "cuMemcpyDtoDAsync_v2"(Ptr, Ptr, usize, Stream);
    memset8_async = "cuMemsetD8Async"(Ptr, u8, usize, Stream);
    memset32_async = "cuMemsetD32Async"(Ptr, c_uint, usize, Stream);
    stream_create = "cuStreamCreate"(*mut Stream, c_uint);
    stream_destroy = "cuStreamDestroy_v2"(Stream);
    stream_sync = "cuStreamSynchronize"(Stream);
    stream_set_attribute = "cuStreamSetAttribute"(Stream, c_int, *const c_void);
    launch = "cuLaunchKernel"(Function, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, Stream, *mut *mut c_void, *mut *mut c_void);
    begin_capture = "cuStreamBeginCapture_v2"(Stream, c_int);
    end_capture = "cuStreamEndCapture"(Stream, *mut Graph);
    graph_instantiate = "cuGraphInstantiateWithFlags"(*mut GraphExec, Graph, u64);
    graph_launch = "cuGraphLaunch"(GraphExec, Stream);
    graph_exec_destroy = "cuGraphExecDestroy"(GraphExec);
    graph_destroy = "cuGraphDestroy"(Graph);
    error_string = "cuGetErrorString"(Status, *mut *const c_char);
}

static API: OnceLock<Result<Api, String>> = OnceLock::new();

pub fn api() -> Result<&'static Api> {
    let loaded = API.get_or_init(|| {
        let mut tried = Vec::new();
        for name in library_names() {
            match Library::open(name) {
                Some(library) => {
                    let api = Api::load(library).map_err(|e| e.to_string())?;
                    let status = unsafe { (api.init)(0) };
                    if status != 0 {
                        return Err(format!("cuInit failed with CUDA error {status}"));
                    }
                    return Ok(api);
                }
                None => tried.push(*name),
            }
        }
        if tried.is_empty() {
            Err("this platform has no CUDA driver".into())
        } else {
            Err(format!("no CUDA driver library could be loaded ({})", tried.join(", ")))
        }
    });
    loaded.as_ref().map_err(|message| anyhow!("{message}"))
}

pub fn check(status: Status, what: &str) -> Result<()> {
    if status == 0 {
        return Ok(());
    }
    let mut text: *const c_char = std::ptr::null();
    let message = match api() {
        Ok(api) if unsafe { (api.error_string)(status, &mut text) } == 0 && !text.is_null() => {
            unsafe { CStr::from_ptr(text) }.to_string_lossy().into_owned()
        }
        _ => "unknown".into(),
    };
    bail!("{what} failed with CUDA error {status}: {message}")
}

pub struct Gpu {
    pub api: &'static Api,
    pub device: Device,
    pub context: Context,
    pub allocated: AtomicUsize,
}

unsafe impl Send for Gpu {}
unsafe impl Sync for Gpu {}

impl Gpu {
    pub fn open(ordinal: usize) -> Result<Arc<Self>> {
        let api = api()?;
        let mut count = 0;
        check(unsafe { (api.device_count)(&mut count) }, "cuDeviceGetCount")?;
        if ordinal >= count.max(0) as usize {
            bail!("CUDA device {ordinal} does not exist ({count} visible)");
        }
        let mut device = 0;
        check(unsafe { (api.device_get)(&mut device, ordinal as c_int) }, "cuDeviceGet")?;
        let mut context = std::ptr::null_mut();
        check(unsafe { (api.primary_retain)(&mut context, device) }, "cuDevicePrimaryCtxRetain")?;
        let gpu = Arc::new(Self { api, device, context, allocated: AtomicUsize::new(0) });
        gpu.bind()?;
        Ok(gpu)
    }

    pub fn bind(&self) -> Result<()> {
        check(unsafe { (self.api.ctx_set_current)(self.context) }, "cuCtxSetCurrent")
    }

    pub fn attribute(&self, attribute: c_int) -> Result<i32> {
        let mut value = 0;
        check(unsafe { (self.api.device_attribute)(&mut value, attribute, self.device) }, "cuDeviceGetAttribute")?;
        Ok(value)
    }

    pub fn name(&self) -> String {
        let mut buffer = [0 as c_char; 256];
        if unsafe { (self.api.device_name)(buffer.as_mut_ptr(), 255, self.device) } != 0 {
            return "unknown GPU".into();
        }
        unsafe { CStr::from_ptr(buffer.as_ptr()) }.to_string_lossy().into_owned()
    }

    pub fn memory(&self) -> Result<(usize, usize)> {
        let (mut free, mut total) = (0usize, 0usize);
        check(unsafe { (self.api.mem_info)(&mut free, &mut total) }, "cuMemGetInfo")?;
        Ok((free, total))
    }

    pub fn load_module(&self, ptx: &str) -> Result<Module> {
        let mut image = ptx.as_bytes().to_vec();
        image.push(0);
        let mut log = vec![0u8; 16384];
        let mut options = [JIT_ERROR_LOG_BUFFER, JIT_ERROR_LOG_BUFFER_SIZE];
        let mut values = [log.as_mut_ptr() as *mut c_void, log.len() as *mut c_void];
        let mut module = std::ptr::null_mut();
        let status = unsafe {
            (self.api.module_load)(&mut module, image.as_ptr() as *const c_void, 2, options.as_mut_ptr(), values.as_mut_ptr())
        };
        if status != 0 {
            let end = log.iter().position(|b| *b == 0).unwrap_or(log.len());
            let text = String::from_utf8_lossy(&log[..end]).to_string();
            check(status, "cuModuleLoadDataEx").map_err(|e| anyhow!("{e}\n{text}"))?;
        }
        Ok(module)
    }

    pub fn function(&self, module: Module, name: &str) -> Result<Function> {
        let cname = CString::new(name)?;
        let mut function = std::ptr::null_mut();
        check(unsafe { (self.api.module_function)(&mut function, module, cname.as_ptr()) }, &format!("loading kernel {name}"))?;
        Ok(function)
    }

    pub fn function_attribute(&self, function: Function, attribute: c_int) -> Result<i32> {
        let mut value = 0;
        check(unsafe { (self.api.func_attribute)(&mut value, attribute, function) }, "cuFuncGetAttribute")?;
        Ok(value)
    }

    pub fn allow_shared(&self, function: Function, bytes: usize) -> Result<()> {
        check(unsafe { (self.api.func_set_attribute)(function, FUNC_MAX_DYNAMIC_SHARED, bytes as c_int) }, "cuFuncSetAttribute")
    }

    pub fn reserve_persisting(&self, bytes: usize) -> Result<()> {
        check(unsafe { (self.api.ctx_set_limit)(LIMIT_PERSISTING_L2, bytes) }, "cuCtxSetLimit")
    }

    pub fn alloc(self: &Arc<Self>, bytes: usize) -> Result<Buffer> {
        let mut ptr = 0;
        check(unsafe { (self.api.mem_alloc)(&mut ptr, bytes.max(4)) }, &format!("allocating {bytes} bytes"))?;
        self.allocated.fetch_add(bytes.max(4), Ordering::Relaxed);
        Ok(Buffer { gpu: self.clone(), ptr, bytes })
    }

    pub fn upload<T: Copy>(self: &Arc<Self>, values: &[T]) -> Result<Buffer> {
        let bytes = std::mem::size_of_val(values);
        let buffer = self.alloc(bytes)?;
        buffer.write(values)?;
        Ok(buffer)
    }

    pub fn stream(self: &Arc<Self>) -> Result<StreamHandle> {
        let mut stream = std::ptr::null_mut();
        check(unsafe { (self.api.stream_create)(&mut stream, 1) }, "cuStreamCreate")?;
        Ok(StreamHandle { gpu: self.clone(), stream })
    }
}

pub struct Buffer {
    gpu: Arc<Gpu>,
    pub ptr: Ptr,
    pub bytes: usize,
}

unsafe impl Send for Buffer {}
unsafe impl Sync for Buffer {}

impl Buffer {
    pub fn write<T: Copy>(&self, values: &[T]) -> Result<()> {
        self.write_at(0, values)
    }

    pub fn write_at<T: Copy>(&self, offset: usize, values: &[T]) -> Result<()> {
        let bytes = std::mem::size_of_val(values);
        if offset + bytes > self.bytes {
            bail!("write of {bytes} bytes at {offset} overruns a buffer of {}", self.bytes);
        }
        if bytes == 0 {
            return Ok(());
        }
        let api = self.gpu.api;
        check(
            unsafe { (api.htod_async)(self.ptr + offset as u64, values.as_ptr() as *const c_void, bytes, std::ptr::null_mut()) },
            "cuMemcpyHtoD",
        )?;
        check(unsafe { (api.stream_sync)(std::ptr::null_mut()) }, "cuStreamSynchronize")
    }
}

impl Drop for Buffer {
    fn drop(&mut self) {
        unsafe {
            (self.gpu.api.ctx_set_current)(self.gpu.context);
            (self.gpu.api.mem_free)(self.ptr);
        }
        self.gpu.allocated.fetch_sub(self.bytes.max(4), Ordering::Relaxed);
    }
}

pub struct StreamHandle {
    gpu: Arc<Gpu>,
    pub stream: Stream,
}

unsafe impl Send for StreamHandle {}
unsafe impl Sync for StreamHandle {}

impl StreamHandle {
    pub fn sync(&self) -> Result<()> {
        check(unsafe { (self.gpu.api.stream_sync)(self.stream) }, "cuStreamSynchronize")
    }

    pub fn upload<T: Copy>(&self, target: Ptr, values: &[T]) -> Result<()> {
        let bytes = std::mem::size_of_val(values);
        check(
            unsafe { (self.gpu.api.htod_async)(target, values.as_ptr() as *const c_void, bytes, self.stream) },
            "cuMemcpyHtoDAsync",
        )
    }

    pub fn download<T: Copy>(&self, source: Ptr, values: &mut [T]) -> Result<()> {
        let bytes = std::mem::size_of_val(values);
        check(
            unsafe { (self.gpu.api.dtoh_async)(values.as_mut_ptr() as *mut c_void, source, bytes, self.stream) },
            "cuMemcpyDtoHAsync",
        )
    }

    pub fn download_raw(&self, target: *mut c_void, source: Ptr, bytes: usize) -> Result<()> {
        check(unsafe { (self.gpu.api.dtoh_async)(target, source, bytes, self.stream) }, "cuMemcpyDtoHAsync")
    }

    pub fn copy(&self, target: Ptr, source: Ptr, bytes: usize) -> Result<()> {
        check(unsafe { (self.gpu.api.dtod_async)(target, source, bytes, self.stream) }, "cuMemcpyDtoDAsync")
    }

    pub fn fill32(&self, target: Ptr, value: u32, count: usize) -> Result<()> {
        check(unsafe { (self.gpu.api.memset32_async)(target, value, count, self.stream) }, "cuMemsetD32Async")
    }

    pub fn fill8(&self, target: Ptr, value: u8, count: usize) -> Result<()> {
        check(unsafe { (self.gpu.api.memset8_async)(target, value, count, self.stream) }, "cuMemsetD8Async")
    }

    pub fn zero(&self, target: Ptr, bytes: usize) -> Result<()> {
        check(unsafe { (self.gpu.api.memset8_async)(target, 0, bytes, self.stream) }, "cuMemsetD8Async")
    }

    pub fn persist(&self, base: Ptr, bytes: usize) -> Result<()> {
        let mut value = [0u8; 64];
        value[0..8].copy_from_slice(&base.to_le_bytes());
        value[8..16].copy_from_slice(&(bytes as u64).to_le_bytes());
        value[16..20].copy_from_slice(&1.0f32.to_le_bytes());
        value[20..24].copy_from_slice(&2i32.to_le_bytes());
        value[24..28].copy_from_slice(&0i32.to_le_bytes());
        check(
            unsafe { (self.gpu.api.stream_set_attribute)(self.stream, STREAM_ATTRIBUTE_ACCESS_WINDOW, value.as_ptr() as *const c_void) },
            "cuStreamSetAttribute",
        )
    }

    pub fn begin_capture(&self) -> Result<()> {
        check(unsafe { (self.gpu.api.begin_capture)(self.stream, CAPTURE_THREAD_LOCAL) }, "cuStreamBeginCapture")
    }

    pub fn end_capture(&self) -> Result<GraphHandle> {
        let mut graph = std::ptr::null_mut();
        check(unsafe { (self.gpu.api.end_capture)(self.stream, &mut graph) }, "cuStreamEndCapture")?;
        let mut exec = std::ptr::null_mut();
        let status = unsafe { (self.gpu.api.graph_instantiate)(&mut exec, graph, 0) };
        if status != 0 {
            unsafe { (self.gpu.api.graph_destroy)(graph) };
            check(status, "cuGraphInstantiate")?;
        }
        Ok(GraphHandle { gpu: self.gpu.clone(), graph, exec })
    }
}

impl Drop for StreamHandle {
    fn drop(&mut self) {
        unsafe {
            (self.gpu.api.ctx_set_current)(self.gpu.context);
            (self.gpu.api.stream_sync)(self.stream);
            (self.gpu.api.stream_destroy)(self.stream);
        }
    }
}

pub struct GraphHandle {
    gpu: Arc<Gpu>,
    graph: Graph,
    exec: GraphExec,
}

unsafe impl Send for GraphHandle {}
unsafe impl Sync for GraphHandle {}

impl GraphHandle {
    pub fn launch(&self, stream: &StreamHandle) -> Result<()> {
        check(unsafe { (self.gpu.api.graph_launch)(self.exec, stream.stream) }, "cuGraphLaunch")
    }
}

impl Drop for GraphHandle {
    fn drop(&mut self) {
        unsafe {
            (self.gpu.api.ctx_set_current)(self.gpu.context);
            (self.gpu.api.graph_exec_destroy)(self.exec);
            (self.gpu.api.graph_destroy)(self.graph);
        }
    }
}

pub struct HostBuffer {
    gpu: Arc<Gpu>,
    pub ptr: *mut c_void,
    pub bytes: usize,
}

unsafe impl Send for HostBuffer {}
unsafe impl Sync for HostBuffer {}

impl HostBuffer {
    pub fn new(gpu: &Arc<Gpu>, bytes: usize) -> Result<Self> {
        let mut ptr = std::ptr::null_mut();
        check(unsafe { (gpu.api.mem_alloc_host)(&mut ptr, bytes.max(8)) }, "cuMemAllocHost")?;
        Ok(Self { gpu: gpu.clone(), ptr, bytes })
    }

    pub fn as_mut_slice<T: Copy>(&mut self, count: usize) -> &mut [T] {
        assert!(count * std::mem::size_of::<T>() <= self.bytes);
        unsafe { std::slice::from_raw_parts_mut(self.ptr as *mut T, count) }
    }

    pub fn as_slice<T: Copy>(&self, count: usize) -> &[T] {
        assert!(count * std::mem::size_of::<T>() <= self.bytes);
        unsafe { std::slice::from_raw_parts(self.ptr as *const T, count) }
    }
}

impl Drop for HostBuffer {
    fn drop(&mut self) {
        unsafe {
            (self.gpu.api.ctx_set_current)(self.gpu.context);
            (self.gpu.api.mem_free_host)(self.ptr);
        }
    }
}
