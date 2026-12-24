//! NVRTC + cuBLAS sm_61 backend for MAGI-2-preview (single unsafe boundary).
use std::ffi::c_void;
use std::sync::Arc;

use anyhow::{bail, Result};
use candle_core::cuda_backend::cudarc::cublas::{result as cb_res, sys as cb_sys};
use candle_core::cuda_backend::cudarc::driver::sys;
use candle_core::cuda_backend::cudarc::driver::sys::CUevent_flags_enum::CU_EVENT_DISABLE_TIMING;
use candle_core::cuda_backend::cudarc::driver::sys::CUstream_flags_enum::CU_STREAM_NON_BLOCKING;
use candle_core::cuda_backend::cudarc::driver::{CudaContext, CudaFunction, CudaStream};
use candle_core::cuda_backend::cudarc::nvrtc::{compile_ptx_with_opts, CompileOptions};

pub const MAGI2_COMMON_CU: &str = include_str!("magi2/common.cu");
pub const MAGI2_MOE_CU: &str = include_str!("magi2/moe.cu");
pub const MAGI2_MHC_CU: &str = include_str!("magi2/mhc.cu");
pub const MAGI2_ATTN_CU: &str = include_str!("magi2/attn.cu");

#[inline]
pub fn check_cu(res: sys::CUresult, msg: &'static str) -> Result<()> {
    if res != sys::CUresult::CUDA_SUCCESS {
        bail!("CUDA error in {msg}: {res:?}");
    }
    Ok(())
}

pub fn compile_sm61_ptx(src: &str, name: &str) -> Result<String> {
    let opts = CompileOptions {
        use_fast_math: Some(false),
        options: vec![
            "--std=c++17".into(),
            "--gpu-architecture=compute_61".into(),
        ],
        ..Default::default()
    };
    let p = compile_ptx_with_opts(src, opts)
        .map_err(|e| anyhow::anyhow!("nvrtc({name}) compute_61 failed: {e:?}"))?;
    let mut ptx = p.to_src();
    for v in ["9.4", "9.3", "9.2", "9.1", "9.0", "8.9", "8.8", "8.7", "8.6"] {
        let from = format!(".version {v}");
        if ptx.contains(&from) {
            ptx = ptx.replace(&from, ".version 8.5");
        }
    }
    Ok(ptx)
}

pub fn check_sm61_device(ctx: &Arc<CudaContext>, _stream: &Arc<CudaStream>) -> Result<(i32, i32)> {
    let cc = ctx.compute_capability()?;
    if cc.0 < 6 {
        bail!("MAGI-2 sm_61 backend requires compute capability >= 6.0, got {cc:?}");
    }
    Ok(cc)
}

/// Owned raw device buffer allocated with `cuMemAlloc_v2` (zero hot-loop churn).
pub struct DevBuf {
    pub ptr: sys::CUdeviceptr,
    pub bytes: usize,
}

unsafe impl Send for DevBuf {}
unsafe impl Sync for DevBuf {}

impl DevBuf {
    pub fn alloc(bytes: usize) -> Result<Self> {
        let n = bytes.max(16);
        let mut ptr: sys::CUdeviceptr = 0;
        check_cu(unsafe { sys::cuMemAlloc_v2(&mut ptr, n) }, "cuMemAlloc_v2")?;
        Ok(Self { ptr, bytes: n })
    }
    pub fn zero_async(&self, stream: sys::CUstream) -> Result<()> {
        check_cu(
            unsafe { sys::cuMemsetD8Async(self.ptr, 0, self.bytes, stream) },
            "cuMemsetD8Async",
        )
    }
    pub fn zero_bytes_async(&self, nbytes: usize, stream: sys::CUstream) -> Result<()> {
        if nbytes > self.bytes {
            bail!("zero_bytes_async overflow: {nbytes} > {}", self.bytes);
        }
        check_cu(
            unsafe { sys::cuMemsetD8Async(self.ptr, 0, nbytes, stream) },
            "cuMemsetD8Async",
        )
    }
    pub fn h2d_async(&self, dst_off: usize, src: *const u8, nbytes: usize, stream: sys::CUstream) -> Result<()> {
        if dst_off + nbytes > self.bytes {
            bail!("h2d_async overflow: {dst_off}+{nbytes} > {}", self.bytes);
        }
        check_cu(
            unsafe { sys::cuMemcpyHtoDAsync_v2(self.ptr + dst_off as u64, src as *const c_void, nbytes, stream) },
            "cuMemcpyHtoDAsync_v2",
        )
    }
    pub fn d2h_async(&self, dst: *mut u8, src_off: usize, nbytes: usize, stream: sys::CUstream) -> Result<()> {
        if src_off + nbytes > self.bytes {
            bail!("d2h_async overflow: {src_off}+{nbytes} > {}", self.bytes);
        }
        check_cu(
            unsafe { sys::cuMemcpyDtoHAsync_v2(dst as *mut c_void, self.ptr + src_off as u64, nbytes, stream) },
            "cuMemcpyDtoHAsync_v2",
        )
    }
}

impl Drop for DevBuf {
    fn drop(&mut self) {
        if self.ptr != 0 {
            unsafe {
                let _ = sys::cuMemFree_v2(self.ptr);
            }
            self.ptr = 0;
        }
    }
}

pub struct CudaStreamHandle(pub sys::CUstream);
unsafe impl Send for CudaStreamHandle {}
unsafe impl Sync for CudaStreamHandle {}

impl CudaStreamHandle {
    pub fn new_non_blocking() -> Result<Self> {
        let mut s: sys::CUstream = std::ptr::null_mut();
        check_cu(unsafe { sys::cuStreamCreate(&mut s, CU_STREAM_NON_BLOCKING as u32) }, "cuStreamCreate")?;
        Ok(Self(s))
    }
    pub fn sync(&self) -> Result<()> {
        check_cu(unsafe { sys::cuStreamSynchronize(self.0) }, "cuStreamSynchronize")
    }
    pub fn wait_event(&self, ev: sys::CUevent) -> Result<()> {
        check_cu(unsafe { sys::cuStreamWaitEvent(self.0, ev, 0) }, "cuStreamWaitEvent")
    }
}

impl Drop for CudaStreamHandle {
    fn drop(&mut self) {
        if !self.0.is_null() {
            unsafe { let _ = sys::cuStreamDestroy_v2(self.0); }
            self.0 = std::ptr::null_mut();
        }
    }
}

pub struct CudaEventHandle(pub sys::CUevent);
unsafe impl Send for CudaEventHandle {}
unsafe impl Sync for CudaEventHandle {}

impl CudaEventHandle {
    pub fn new() -> Result<Self> {
        let mut e: sys::CUevent = std::ptr::null_mut();
        check_cu(unsafe { sys::cuEventCreate(&mut e, CU_EVENT_DISABLE_TIMING as u32) }, "cuEventCreate")?;
        Ok(Self(e))
    }
    pub fn record(&self, s: sys::CUstream) -> Result<()> {
        check_cu(unsafe { sys::cuEventRecord(self.0, s) }, "cuEventRecord")
    }
}

impl Drop for CudaEventHandle {
    fn drop(&mut self) {
        if !self.0.is_null() {
            unsafe { let _ = sys::cuEventDestroy_v2(self.0); }
            self.0 = std::ptr::null_mut();
        }
    }
}

pub struct Sm61Blas {
    handle: cb_sys::cublasHandle_t,
}

unsafe impl Send for Sm61Blas {}

impl Sm61Blas {
    pub fn new(stream: sys::CUstream) -> Result<Self> {
        let handle = unsafe { cb_res::create_handle() }
            .map_err(|e| anyhow::anyhow!("cublasCreate failed: {e:?}"))?;
        unsafe { cb_res::set_stream(handle, stream as _) }
            .map_err(|e| anyhow::anyhow!("cublasSetStream failed: {e:?}"))?;
        Ok(Self { handle })
    }

    pub fn raw_handle(&self) -> cb_sys::cublasHandle_t { self.handle }

    pub fn set_stream(&self, stream: sys::CUstream) -> Result<()> {
        unsafe { cb_res::set_stream(self.handle, stream as _) }
            .map_err(|e| anyhow::anyhow!("cublasSetStream failed: {e:?}"))
    }

    /// Row-major `C[Mp, N] = A[Mp, K] * W[K, N]` using INT8 DP4A (`OP_N, OP_N`).
    /// Requires N, K, Mp divisible by 4; non-SUCCESS fails hard.
    pub fn gemm_i8_opnn(
        &self,
        w_ptr: sys::CUdeviceptr,
        a_ptr: sys::CUdeviceptr,
        c_ptr: sys::CUdeviceptr,
        mp: i32,
        n: i32,
        k: i32,
    ) -> Result<()> {
        if mp % 4 != 0 || n % 4 != 0 || k % 4 != 0 {
            bail!("gemm_i8_opnn alignment violation: mp={mp} n={n} k={k}");
        }
        let (alpha, beta) = (1i32, 0i32);
        unsafe {
            cb_res::gemm_ex(
                self.handle,
                cb_sys::cublasOperation_t::CUBLAS_OP_N,
                cb_sys::cublasOperation_t::CUBLAS_OP_N,
                n,
                mp,
                k,
                &alpha as *const i32 as *const c_void,
                w_ptr as *const c_void,
                cb_sys::cudaDataType::CUDA_R_8I,
                n,
                a_ptr as *const c_void,
                cb_sys::cudaDataType::CUDA_R_8I,
                k,
                &beta as *const i32 as *const c_void,
                c_ptr as *mut c_void,
                cb_sys::cudaDataType::CUDA_R_32I,
                n,
                cb_sys::cublasComputeType_t::CUBLAS_COMPUTE_32I,
                cb_sys::cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT,
            )
            .map_err(|e| anyhow::anyhow!("gemm_i8_opnn(mp={mp},n={n},k={k}) failed: {e:?}"))
        }
    }

    /// Row-major `C[M, N] = A[M, K] * W[K, N]` in FP32 (`OP_N, OP_N`).
    pub fn gemm_f32_opnn(
        &self,
        w_ptr: sys::CUdeviceptr,
        a_ptr: sys::CUdeviceptr,
        c_ptr: sys::CUdeviceptr,
        m: i32,
        n: i32,
        k: i32,
    ) -> Result<()> {
        let (alpha, beta) = (1.0f32, 0.0f32);
        unsafe {
            cb_res::sgemm(
                self.handle,
                cb_sys::cublasOperation_t::CUBLAS_OP_N,
                cb_sys::cublasOperation_t::CUBLAS_OP_N,
                n,
                m,
                k,
                &alpha,
                w_ptr as *const f32,
                n,
                a_ptr as *const f32,
                k,
                &beta,
                c_ptr as *mut f32,
                n,
            )
            .map_err(|e| anyhow::anyhow!("gemm_f32_opnn(m={m},n={n},k={k}) failed: {e:?}"))
        }
    }

    /// Row-major `C[M, N] = A[M, K] * W[N, K]^T` in FP32 (`OP_T, OP_N`).
    pub fn gemm_f32_optn(
        &self,
        w_ptr: sys::CUdeviceptr,
        a_ptr: sys::CUdeviceptr,
        c_ptr: sys::CUdeviceptr,
        m: i32,
        n: i32,
        k: i32,
    ) -> Result<()> {
        let (alpha, beta) = (1.0f32, 0.0f32);
        unsafe {
            cb_res::sgemm(
                self.handle,
                cb_sys::cublasOperation_t::CUBLAS_OP_T,
                cb_sys::cublasOperation_t::CUBLAS_OP_N,
                n,
                m,
                k,
                &alpha,
                w_ptr as *const f32,
                k,
                a_ptr as *const f32,
                k,
                &beta,
                c_ptr as *mut f32,
                n,
            )
            .map_err(|e| anyhow::anyhow!("gemm_f32_optn(m={m},n={n},k={k}) failed: {e:?}"))
        }
    }
}

impl Drop for Sm61Blas {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe {
                let _ = cb_res::destroy_handle(self.handle);
            }
            self.handle = std::ptr::null_mut();
        }
    }
}

/// Launch raw CUfunction on an explicit `CUstream` (required for `s_comp` / `s_h2d` overlap!).
/// # Safety
/// Caller must ensure `params` pointers stay alive and match kernel signature.
pub unsafe fn launch_on_stream(
    func: &CudaFunction,
    grid: (u32, u32, u32),
    block: (u32, u32, u32),
    smem: u32,
    stream: sys::CUstream,
    params: &mut [*mut c_void],
) -> Result<()> {
    let cu_fn = func.cu_function();
    check_cu(
        sys::cuLaunchKernel(
            cu_fn,
            grid.0,
            grid.1,
            grid.2,
            block.0,
            block.1,
            block.2,
            smem,
            stream,
            params.as_mut_ptr(),
            std::ptr::null_mut(),
        ),
        "cuLaunchKernel",
    )
}

/// Helper to load a module via NVRTC using `cudarc` `CudaContext` and grab functions.
pub fn load_nvrtc_module(
    ctx: &Arc<CudaContext>,
    src: &str,
    name: &str,
    fn_names: &[&str],
) -> Result<Vec<CudaFunction>> {
    let ptx_src = compile_sm61_ptx(src, name)?;
    let ptx = candle_core::cuda_backend::cudarc::nvrtc::Ptx::from_src(ptx_src);
    let module = ctx.load_module(ptx)
        .map_err(|e| anyhow::anyhow!("load_module({name}) failed: {e:?}"))?;
    let mut out = Vec::with_capacity(fn_names.len());
    for &f in fn_names {
        out.push(
            module
                .load_function(f)
                .map_err(|e| anyhow::anyhow!("load_function({name}::{f}) failed: {e:?}"))?,
        );
    }
    Ok(out)
}
