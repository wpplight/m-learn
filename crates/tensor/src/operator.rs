use crate::tensor::Tensor;
use crate::tensor::TensorError;
use optim::GlobalAsyncPool;
use std::ops::{Add, Div, Index, IndexMut, Mul, Sub};
use std::sync::Arc;

fn check_shape_compatible(lhs: &Tensor, rhs: &Tensor) -> Result<(), TensorError> {
    if lhs.shape() == rhs.shape() {
        Ok(())
    } else {
        Err(TensorError::IncompatibleShapes)
    }
}

const PARALLEL_THRESHOLD: usize = 100_000;

/// 矩阵乘法并行阈值 (1000x1000 = 1M 元素)
const MATMUL_PARALLEL_THRESHOLD: usize = 1_000_000;

/// 缓存分块大小 (Macro-tile: L1/L2 缓存，约 32KB–256KB 量级)
const TILE_SIZE: usize = 64;

/// 微块大小 (Micro-tile: 寄存器级，便于后续 SIMD/展开)
const MICRO_TILE: usize = 8;

/// 验证矩阵乘法形状兼容性: lhs: [..., M, K] x rhs: [..., K, N] -> [..., M, N]
fn check_matmul_shape(lhs: &Tensor, rhs: &Tensor) -> Result<(Vec<usize>, usize, usize, usize), TensorError> {
    let lhs_shape = lhs.shape();
    let rhs_shape = rhs.shape();

    if lhs_shape.is_empty() || rhs_shape.is_empty() {
        return Err(TensorError::InvalidShape);
    }

    let lhs_ndim = lhs_shape.len();
    let rhs_ndim = rhs_shape.len();

    if lhs_ndim == 1 && rhs_ndim == 1 {
        if lhs_shape[0] != rhs_shape[0] {
            return Err(TensorError::IncompatibleShapes);
        }
        let k = lhs_shape[0];
        return Ok((vec![], 0, k, 1));
    }

    if lhs_ndim == 1 && rhs_ndim >= 2 {
        let k = lhs_shape[0];
        let n = rhs_shape[rhs_ndim - 1];
        if k != rhs_shape[rhs_ndim - 2] {
            return Err(TensorError::IncompatibleShapes);
        }
        let mut result_shape = rhs_shape.clone();
        result_shape.pop();
        result_shape.pop();
        return Ok((result_shape, 0, k, n));
    }

    if lhs_ndim >= 2 && rhs_ndim == 1 {
        let m = lhs_shape[lhs_ndim - 2];
        let k = lhs_shape[lhs_ndim - 1];
        if k != rhs_shape[0] {
            return Err(TensorError::IncompatibleShapes);
        }
        let result_shape = lhs_shape[..lhs_ndim - 1].to_vec();
        return Ok((result_shape, m, k, 1));
    }

    if lhs_ndim >= 2 && rhs_ndim >= 2 {
        let k_lhs = lhs_shape[lhs_ndim - 1];
        let k_rhs = rhs_shape[rhs_ndim - 2];

        if k_lhs != k_rhs {
            return Err(TensorError::IncompatibleShapes);
        }

        let m = lhs_shape[lhs_ndim - 2];
        let n = rhs_shape[rhs_ndim - 1];

        let batch_lhs: Vec<usize> = lhs_shape[..lhs_ndim - 2].to_vec();
        let batch_rhs: Vec<usize> = rhs_shape[..rhs_ndim - 2].to_vec();

        let batch_shape = if batch_lhs.is_empty() {
            batch_rhs.clone()
        } else if batch_rhs.is_empty() {
            batch_lhs.clone()
        } else if batch_lhs == batch_rhs {
            batch_lhs.clone()
        } else {
            return Err(TensorError::IncompatibleShapes);
        };

        let mut result_shape = batch_shape;
        result_shape.push(m);
        result_shape.push(n);
        return Ok((result_shape, m, k_lhs, n));
    }

    Err(TensorError::IncompatibleShapes)
}

/// 基于缓存命中的分块 + Packing 矩阵乘法 (2D, Serial)
///
/// 流程：
/// 1. 宏分块 (TILE_SIZE)：按 L1/L2 大小切 (i_block, j_block, k_block)。
/// 2. Packing：每块计算前，把 A 的 [i_block..i_end, k_block..k_end] 和 B 的 [k_block..k_end, j_block..j_end]
///    拷贝到连续内存，消除“跨列/大步长”导致的缓存失效。
/// 3. 在打包后的连续块上做乘加，必要时再用 MICRO_TILE 做内层小块。
///
/// C[m, n] = sum_k A[m, k] * B[k, n]
/// 复用打包缓冲区，避免每块分配导致百万级 alloc/free 拖慢大矩阵。
fn matmul_2d_tiled(a: &[f32], m: usize, k_dim: usize, b: &[f32], n: usize) -> Vec<f32> {
    let mut c = vec![0.0f32; m * n];
    // 每块最大 TILE_SIZE*TILE_SIZE，只分配一次，循环内复用
    let mut packed_a = vec![0.0f32; TILE_SIZE * TILE_SIZE];
    let mut packed_b = vec![0.0f32; TILE_SIZE * TILE_SIZE];

    for i_block in (0..m).step_by(TILE_SIZE) {
        for j_block in (0..n).step_by(TILE_SIZE) {
            for k_block in (0..k_dim).step_by(TILE_SIZE) {
                let i_end = (i_block + TILE_SIZE).min(m);
                let j_end = (j_block + TILE_SIZE).min(n);
                let k_end = (k_block + TILE_SIZE).min(k_dim);
                let tile_i = i_end - i_block;
                let tile_j = j_end - j_block;
                let tile_k = k_end - k_block;

                // Packing：只写入本块用到的部分，复用缓冲区
                for local_i in 0..tile_i {
                    for local_k in 0..tile_k {
                        packed_a[local_i * tile_k + local_k] =
                            a[(i_block + local_i) * k_dim + (k_block + local_k)];
                    }
                }
                for local_k in 0..tile_k {
                    for local_j in 0..tile_j {
                        packed_b[local_k * tile_j + local_j] =
                            b[(k_block + local_k) * n + (j_block + local_j)];
                    }
                }

                // 在打包块内再按 Micro-tile (8x8) 分片，利于寄存器/SIMD
                for i_micro in (0..tile_i).step_by(MICRO_TILE) {
                    for j_micro in (0..tile_j).step_by(MICRO_TILE) {
                        for k_micro in (0..tile_k).step_by(MICRO_TILE) {
                            let di = MICRO_TILE.min(tile_i - i_micro);
                            let dj = MICRO_TILE.min(tile_j - j_micro);
                            let dk = MICRO_TILE.min(tile_k - k_micro);
                            for ii in 0..di {
                                for jj in 0..dj {
                                    let mut sum = 0.0f32;
                                    for kk in 0..dk {
                                        sum += packed_a[(i_micro + ii) * tile_k + (k_micro + kk)]
                                            * packed_b[(k_micro + kk) * tile_j + (j_micro + jj)];
                                    }
                                    let ci = i_block + i_micro + ii;
                                    let cj = j_block + j_micro + jj;
                                    c[ci * n + cj] += sum;
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    c
}

/// 批量矩阵乘法 (高维张量)
/// - batch_size > 1：按 batch 维度分片，每线程处理若干 2D 矩阵
/// - batch_size == 1（单矩阵）：按输出行 M 分片，每线程计算若干行 C = A @ B
fn batch_matmul_parallel(
    a_data: &[f32],
    _a_shape: &[usize],
    b_data: &[f32],
    _b_shape: &[usize],
    result_shape: Vec<usize>,
    m: usize,
    k: usize,
    n: usize,
) -> Vec<f32> {
    let batch_size: usize = if result_shape.len() <= 2 {
        1
    } else {
        result_shape[..result_shape.len() - 2].iter().product()
    };

    let n_workers = num_cpus::get().max(1);
    let a_data = Arc::new(a_data.to_vec());
    let b_data = Arc::new(b_data.to_vec());

    if batch_size == 1 {
        // 单矩阵：按输出行 M 分片，多核并行
        let ranges = chunk_ranges(m, n_workers);
        let handles: Vec<_> = ranges
            .into_iter()
            .map(|(m_start, m_end)| {
                let a = Arc::clone(&a_data);
                let b = Arc::clone(&b_data);
                GlobalAsyncPool::spawn_blocking(move || {
                    let rows = m_end - m_start;
                    let a_slice = &a[m_start * k..m_end * k];
                    matmul_2d_tiled(a_slice, rows, k, &b, n)
                })
            })
            .collect();
        let row_results = GlobalAsyncPool::handle().block_on(async {
            GlobalAsyncPool::join_all(handles).await
        });
        row_results.into_iter().flatten().collect()
    } else {
        // 多 batch：按 batch 维度分片
        let ranges = chunk_ranges(batch_size, n_workers);
        let handles: Vec<_> = ranges
            .into_iter()
            .map(|(batch_start, batch_end)| {
                let a = Arc::clone(&a_data);
                let b = Arc::clone(&b_data);
                GlobalAsyncPool::spawn_blocking(move || {
                    let mut batch_result = Vec::with_capacity((batch_end - batch_start) * m * n);
                    for batch_idx in batch_start..batch_end {
                        let a_batch_offset = batch_idx * m * k;
                        let b_batch_offset = batch_idx * k * n;
                        let a_slice = &a[a_batch_offset..a_batch_offset + m * k];
                        let b_slice = &b[b_batch_offset..b_batch_offset + k * n];
                        let c_block = matmul_2d_tiled(a_slice, m, k, b_slice, n);
                        batch_result.extend_from_slice(&c_block);
                    }
                    batch_result
                })
            })
            .collect();
        let batch_results = GlobalAsyncPool::handle().block_on(async {
            GlobalAsyncPool::join_all(handles).await
        });
        batch_results.into_iter().flatten().collect()
    }
}

impl Tensor {
    /// 矩阵乘法 (Matrix Multiplication / GEMM)
    /// 支持高维张量： [..., M, K] x [..., K, N] -> [..., M, N]
    /// - 小矩阵 (< 1000x1000): 串行 + 缓存分块优化
    /// - 大矩阵 (>= 1000x1000): 并行 + 批量分片
    pub fn matmul(&self, other: &Tensor) -> Result<Self, TensorError> {
        let (result_shape, m, k, n) = check_matmul_shape(self, other)?;

        if m == 0 && n == 1 {
            let scalar = self
                .data()
                .iter()
                .zip(other.data().iter())
                .map(|(a, b)| a * b)
                .sum::<f32>();
            return Tensor::build(vec![scalar], result_shape);
        }

        let total_elements = self.data().len() * other.data().len();
        let batch_size: usize = if result_shape.len() <= 2 {
            1
        } else {
            result_shape[..result_shape.len() - 2].iter().product()
        };

        if total_elements < MATMUL_PARALLEL_THRESHOLD {
            let result_data = if batch_size <= 1 {
                matmul_2d_tiled(self.data(), m, k, other.data(), n)
            } else {
                let mut out = Vec::with_capacity(batch_size * m * n);
                for batch_idx in 0..batch_size {
                    let a_off = batch_idx * m * k;
                    let b_off = batch_idx * k * n;
                    let c_block =
                        matmul_2d_tiled(
                            &self.data()[a_off..a_off + m * k],
                            m,
                            k,
                            &other.data()[b_off..b_off + k * n],
                            n,
                        );
                    out.extend(c_block);
                }
                out
            };
            Tensor::build(result_data, result_shape)
        } else {
            let result_data = batch_matmul_parallel(
                self.data(),
                self.shape(),
                other.data(),
                other.shape(),
                result_shape.clone(),
                m,
                k,
                n,
            );
            Tensor::build(result_data, result_shape)
        }
    }
}

/// 将 0..len 划分为约 n 段，返回 (start, end) 列表
fn chunk_ranges(len: usize, n: usize) -> Vec<(usize, usize)> {
    if len == 0 || n == 0 {
        return vec![];
    }
    let n = n.min(len);
    let chunk_size = (len + n - 1) / n;
    (0..n)
        .map(|i| {
            let start = i * chunk_size;
            let end = (start + chunk_size).min(len);
            (start, end)
        })
        .filter(|&(s, e)| s < e)
        .collect()
}

fn parallel_map_op<F>(data: &[f32], shape: &[usize], op: F) -> Vec<f32>
where
    F: Fn(&[usize], f32) -> f32 + Sync + Send + 'static,
{
    let len = data.len();
    let ndim = shape.len();

    if len < PARALLEL_THRESHOLD {
        let mut result = Vec::with_capacity(len);
        let mut indices = vec![0usize; ndim];
        let mut strides = vec![1usize; ndim];

        for i in (0..ndim).rev() {
            if i == ndim - 1 {
                strides[i] = 1;
            } else {
                strides[i] = shape[i + 1..].iter().product::<usize>();
            }
        }

        for linear_idx in 0..len {
            for i in 0..ndim {
                indices[i] = (linear_idx / strides[i]) % shape[i];
            }
            let value = data[linear_idx];
            result.push(op(&indices, value));
        }
        result
    } else {
        let strides_vec: Vec<usize> = (0..ndim)
            .rev()
            .map(|i| {
                if i == ndim - 1 {
                    1
                } else {
                    shape[i + 1..].iter().product::<usize>()
                }
            })
            .collect();

        let data = Arc::new(data.to_vec());
        let shape = Arc::new(shape.to_vec());
        let op = Arc::new(op);
        let n_workers = num_cpus::get().max(1);
        let ranges = chunk_ranges(len, n_workers);

        let handles: Vec<_> = ranges
            .into_iter()
            .map(|(start, end)| {
                let data = Arc::clone(&data);
                let shape = Arc::clone(&shape);
                let strides = strides_vec.clone();
                let op = Arc::clone(&op);
                GlobalAsyncPool::spawn_blocking(move || {
                    let mut result = Vec::with_capacity(end - start);
                    for linear_idx in start..end {
                        let mut indices = vec![0usize; ndim];
                        for i in 0..ndim {
                            indices[i] = (linear_idx / strides[i]) % shape[i];
                        }
                        let value = data[linear_idx];
                        result.push(op(&indices, value));
                    }
                    result
                })
            })
            .collect();

        let chunk_results = GlobalAsyncPool::handle().block_on(async {
            GlobalAsyncPool::join_all(handles).await
        });
        chunk_results.into_iter().flatten().collect()
    }
}

/// 带上下文的 map：闭包通过参数接收 ctx，无需捕获局部变量，避免写 move。
fn parallel_map_op_with<C, F>(data: &[f32], shape: &[usize], ctx: C, f: F) -> Vec<f32>
where
    C: Copy + Send + Sync + 'static,
    F: Fn(&[usize], f32, C) -> f32 + Send + Sync + 'static,
{
    let len = data.len();
    let ndim = shape.len();

    if len < PARALLEL_THRESHOLD {
        let mut result = Vec::with_capacity(len);
        let mut indices = vec![0usize; ndim];
        let mut strides = vec![1usize; ndim];

        for i in (0..ndim).rev() {
            if i == ndim - 1 {
                strides[i] = 1;
            } else {
                strides[i] = shape[i + 1..].iter().product::<usize>();
            }
        }

        for linear_idx in 0..len {
            for i in 0..ndim {
                indices[i] = (linear_idx / strides[i]) % shape[i];
            }
            let value = data[linear_idx];
            result.push(f(&indices, value, ctx));
        }
        result
    } else {
        let strides_vec: Vec<usize> = (0..ndim)
            .rev()
            .map(|i| {
                if i == ndim - 1 {
                    1
                } else {
                    shape[i + 1..].iter().product::<usize>()
                }
            })
            .collect();

        let data = Arc::new(data.to_vec());
        let shape = Arc::new(shape.to_vec());
        let f = Arc::new(f);
        let n_workers = num_cpus::get().max(1);
        let ranges = chunk_ranges(len, n_workers);

        let handles: Vec<_> = ranges
            .into_iter()
            .map(|(start, end)| {
                let data = Arc::clone(&data);
                let shape = Arc::clone(&shape);
                let f = Arc::clone(&f);
                let strides = strides_vec.clone();
                let ctx = ctx;
                GlobalAsyncPool::spawn_blocking(move || {
                    let mut result = Vec::with_capacity(end - start);
                    for linear_idx in start..end {
                        let mut indices = vec![0usize; ndim];
                        for i in 0..ndim {
                            indices[i] = (linear_idx / strides[i]) % shape[i];
                        }
                        let value = data[linear_idx];
                        result.push(f(&indices, value, ctx));
                    }
                    result
                })
            })
            .collect();

        let chunk_results = GlobalAsyncPool::handle().block_on(async {
            GlobalAsyncPool::join_all(handles).await
        });
        chunk_results.into_iter().flatten().collect()
    }
}

/// 分段并行处理两个张量的元素运算（使用 optim 协程接口）
fn parallel_binary_op<F>(lhs_data: &[f32], rhs_data: &[f32], op: F) -> Vec<f32>
where
    F: Fn(f32, f32) -> f32 + Sync + Send + 'static,
{
    let len = lhs_data.len();

    if len < PARALLEL_THRESHOLD {
        lhs_data
            .iter()
            .zip(rhs_data.iter())
            .map(|(&a, &b)| op(a, b))
            .collect()
    } else {
        let lhs = Arc::new(lhs_data.to_vec());
        let rhs = Arc::new(rhs_data.to_vec());
        let op = Arc::new(op);
        let n_workers = num_cpus::get().max(1);
        let ranges = chunk_ranges(len, n_workers);

        let handles: Vec<_> = ranges
            .into_iter()
            .map(|(start, end)| {
                let la = Arc::clone(&lhs);
                let ra = Arc::clone(&rhs);
                let op = Arc::clone(&op);
                GlobalAsyncPool::spawn_blocking(move || {
                    la[start..end]
                        .iter()
                        .zip(ra[start..end].iter())
                        .map(|(&a, &b)| op(a, b))
                        .collect::<Vec<f32>>()
                })
            })
            .collect();

        let chunk_results = GlobalAsyncPool::handle().block_on(async {
            GlobalAsyncPool::join_all(handles).await
        });
        chunk_results.into_iter().flatten().collect()
    }
}

/// 分段并行处理张量和标量的运算（使用 optim 协程接口）
fn parallel_scalar_op<F>(data: &[f32], scalar: f32, op: F) -> Vec<f32>
where
    F: Fn(f32, f32) -> f32 + Sync + Send + 'static,
{
    let len = data.len();

    if len < PARALLEL_THRESHOLD {
        data.iter().map(|&a| op(a, scalar)).collect()
    } else {
        let data = Arc::new(data.to_vec());
        let op = Arc::new(op);
        let n_workers = num_cpus::get().max(1);
        let ranges = chunk_ranges(len, n_workers);

        let handles: Vec<_> = ranges
            .into_iter()
            .map(|(start, end)| {
                let chunk = Arc::clone(&data);
                let op = Arc::clone(&op);
                GlobalAsyncPool::spawn_blocking(move || {
                    chunk[start..end]
                        .iter()
                        .map(|&a| op(a, scalar))
                        .collect::<Vec<f32>>()
                })
            })
            .collect();

        let chunk_results = GlobalAsyncPool::handle().block_on(async {
            GlobalAsyncPool::join_all(handles).await
        });
        chunk_results.into_iter().flatten().collect()
    }
}

impl Add for Tensor {
    type Output = Result<Tensor, TensorError>;

    fn add(self, rhs: Self) -> Self::Output {
        &self + &rhs
    }
}

impl Add for &Tensor {
    type Output = Result<Tensor, TensorError>;

    fn add(self, rhs: Self) -> Self::Output {
        check_shape_compatible(self, rhs)?;
        let data = parallel_binary_op(self.data(), rhs.data(), |a, b| a + b);
        Ok(Tensor::build(data, self.shape().clone())?)
    }
}

impl Sub for Tensor {
    type Output = Result<Tensor, TensorError>;

    fn sub(self, rhs: Self) -> Self::Output {
        &self - &rhs
    }
}

impl Sub for &Tensor {
    type Output = Result<Tensor, TensorError>;

    fn sub(self, rhs: Self) -> Self::Output {
        check_shape_compatible(self, rhs)?;
        let data = parallel_binary_op(self.data(), rhs.data(), |a, b| a - b);
        Ok(Tensor::build(data, self.shape().clone())?)
    }
}

impl Mul for Tensor {
    type Output = Result<Tensor, TensorError>;

    fn mul(self, rhs: Self) -> Self::Output {
        &self * &rhs
    }
}

impl Mul for &Tensor {
    type Output = Result<Tensor, TensorError>;

    fn mul(self, rhs: Self) -> Self::Output {
        check_shape_compatible(self, rhs)?;
        let data = parallel_binary_op(self.data(), rhs.data(), |a, b| a * b);
        Ok(Tensor::build(data, self.shape().clone())?)
    }
}

impl Div for Tensor {
    type Output = Result<Tensor, TensorError>;

    fn div(self, rhs: Self) -> Self::Output {
        &self / &rhs
    }
}

impl Div for &Tensor {
    type Output = Result<Tensor, TensorError>;

    fn div(self, rhs: Self) -> Self::Output {
        check_shape_compatible(self, rhs)?;
        let data = parallel_binary_op(self.data(), rhs.data(), |a, b| a / b);
        Ok(Tensor::build(data, self.shape().clone())?)
    }
}

impl Add<f32> for Tensor {
    type Output = Tensor;

    fn add(self, rhs: f32) -> Self::Output {
        &self + rhs
    }
}

impl Add<f32> for &Tensor {
    type Output = Tensor;

    fn add(self, rhs: f32) -> Self::Output {
        let data = parallel_scalar_op(self.data(), rhs, |a, b| a + b);
        Tensor::build(data, self.shape().clone()).unwrap()
    }
}

impl Sub<f32> for Tensor {
    type Output = Tensor;

    fn sub(self, rhs: f32) -> Self::Output {
        &self - rhs
    }
}

impl Sub<f32> for &Tensor {
    type Output = Tensor;

    fn sub(self, rhs: f32) -> Self::Output {
        let data = parallel_scalar_op(self.data(), rhs, |a, b| a - b);
        Tensor::build(data, self.shape().clone()).unwrap()
    }
}

impl Mul<f32> for Tensor {
    type Output = Tensor;

    fn mul(self, rhs: f32) -> Self::Output {
        &self * rhs
    }
}

impl Mul<f32> for &Tensor {
    type Output = Tensor;

    fn mul(self, rhs: f32) -> Self::Output {
        let data = parallel_scalar_op(self.data(), rhs, |a, b| a * b);
        Tensor::build(data, self.shape().clone()).unwrap()
    }
}

impl Div<f32> for Tensor {
    type Output = Tensor;

    fn div(self, rhs: f32) -> Self::Output {
        &self / rhs
    }
}

impl Div<f32> for &Tensor {
    type Output = Tensor;

    fn div(self, rhs: f32) -> Self::Output {
        let data = parallel_scalar_op(self.data(), rhs, |a, b| a / b);
        Tensor::build(data, self.shape().clone()).unwrap()
    }
}

impl Tensor {
    pub fn pow(&self, exp: f32) -> Self {
        let data: Vec<f32> = self.data().iter().map(|a| a.powf(exp)).collect();
        Tensor::build(data, self.shape().clone()).unwrap()
    }

    pub fn map<F>(&self, f: F) -> Self
    where
        F: Fn(&[usize], f32) -> f32 + Sync + Send + 'static,
    {
        let data = parallel_map_op(self.data(), self.shape(), f);
        Tensor::build(data, self.shape().clone()).unwrap()
    }

    /// 带上下文的 map：通过参数传入 `ctx`，闭包无需捕获局部变量，不用写 `move`。
    /// 要求 `ctx: Copy + Send + Sync + 'static`（如 `(f32, f32)`）。
    pub fn map_with<C, F>(&self, ctx: C, f: F) -> Self
    where
        C: Copy + Send + Sync + 'static,
        F: Fn(&[usize], f32, C) -> f32 + Send + Sync + 'static,
    {
        let data = parallel_map_op_with(self.data(), self.shape(), ctx, f);
        Tensor::build(data, self.shape().clone()).unwrap()
    }

    fn flatten_index(&self, indices: &[usize]) -> usize {
        let shape = self.shape();
        let ndim = shape.len();

        let mut strides = vec![1usize; ndim];
        for i in (0..ndim - 1).rev() {
            strides[i] = shape[i + 1..].iter().product::<usize>();
        }

        indices
            .iter()
            .enumerate()
            .map(|(i, &idx)| idx * strides[i])
            .sum()
    }

    pub fn slice(&self, range: std::ops::Range<usize>) -> Result<Tensor, TensorError> {
        let shape = self.shape();
        if shape.is_empty() {
            return Err(TensorError::InvalidShape);
        }

        let first_dim = shape[0];
        if range.start >= first_dim || range.end > first_dim {
            return Err(TensorError::IndexError {
                dim: 0,
                max: first_dim - 1,
            });
        }

        let new_first_dim = range.end - range.start;
        let row_size = shape[1..].iter().product::<usize>();
        let start = range.start * row_size;
        let end = range.end * row_size;
        let sub_data: Vec<f32> = self.data()[start..end].to_vec();
        let mut new_shape = shape.clone();
        new_shape[0] = new_first_dim;

        Tensor::build(sub_data, new_shape)
    }
}

impl Index<usize> for Tensor {
    type Output = f32;

    fn index(&self, index: usize) -> &Self::Output {
        &self.data()[index]
    }
}

impl Index<[usize; 1]> for Tensor {
    type Output = f32;

    fn index(&self, indices: [usize; 1]) -> &Self::Output {
        &self.data()[indices[0]]
    }
}

impl Index<[usize; 2]> for Tensor {
    type Output = f32;

    fn index(&self, indices: [usize; 2]) -> &Self::Output {
        let flat = self.flatten_index(&indices);
        &self.data()[flat]
    }
}

impl Index<[usize; 3]> for Tensor {
    type Output = f32;

    fn index(&self, indices: [usize; 3]) -> &Self::Output {
        let flat = self.flatten_index(&indices);
        &self.data()[flat]
    }
}

impl Index<[usize; 4]> for Tensor {
    type Output = f32;

    fn index(&self, indices: [usize; 4]) -> &Self::Output {
        let flat = self.flatten_index(&indices);
        &self.data()[flat]
    }
}

impl IndexMut<usize> for Tensor {
    fn index_mut(&mut self, index: usize) -> &mut Self::Output {
        &mut self.get_data_mut()[index]
    }
}

impl IndexMut<[usize; 1]> for Tensor {
    fn index_mut(&mut self, indices: [usize; 1]) -> &mut Self::Output {
        &mut self.get_data_mut()[indices[0]]
    }
}

impl IndexMut<[usize; 2]> for Tensor {
    fn index_mut(&mut self, indices: [usize; 2]) -> &mut Self::Output {
        let flat = self.flatten_index(&indices);
        &mut self.get_data_mut()[flat]
    }
}

impl IndexMut<[usize; 3]> for Tensor {
    fn index_mut(&mut self, indices: [usize; 3]) -> &mut Self::Output {
        let flat = self.flatten_index(&indices);
        &mut self.get_data_mut()[flat]
    }
}

impl IndexMut<[usize; 4]> for Tensor {
    fn index_mut(&mut self, indices: [usize; 4]) -> &mut Self::Output {
        let flat = self.flatten_index(&indices);
        &mut self.get_data_mut()[flat]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_tensor(data: Vec<f32>, shape: Vec<usize>) -> Tensor {
        Tensor::build(data, shape).unwrap()
    }

    #[test]
    fn test_add_tensors() {
        let x = make_tensor(vec![1.0, 2.0, 4.0, 8.0], vec![4]);
        let y = make_tensor(vec![2.0, 2.0, 2.0, 2.0], vec![4]);
        let result = (x + y).unwrap();
        assert_eq!(result.data(), &vec![3.0, 4.0, 6.0, 10.0]);
    }

    #[test]
    fn test_sub_tensors() {
        let x = make_tensor(vec![1.0, 2.0, 4.0, 8.0], vec![4]);
        let y = make_tensor(vec![2.0, 2.0, 2.0, 2.0], vec![4]);
        let result = (x - y).unwrap();
        assert_eq!(result.data(), &vec![-1.0, 0.0, 2.0, 6.0]);
    }

    #[test]
    fn test_mul_tensors() {
        let x = make_tensor(vec![1.0, 2.0, 4.0, 8.0], vec![4]);
        let y = make_tensor(vec![2.0, 2.0, 2.0, 2.0], vec![4]);
        let result = (x * y).unwrap();
        assert_eq!(result.data(), &vec![2.0, 4.0, 8.0, 16.0]);
    }

    #[test]
    fn test_div_tensors() {
        let x = make_tensor(vec![1.0, 2.0, 4.0, 8.0], vec![4]);
        let y = make_tensor(vec![2.0, 2.0, 2.0, 2.0], vec![4]);
        let result = (x / y).unwrap();
        assert_eq!(result.get_data(), &vec![0.5, 1.0, 2.0, 4.0]);
    }

    #[test]
    fn test_pow_tensors() {
        let x = make_tensor(vec![1.0, 2.0, 4.0, 8.0], vec![4]);
        let result = x.pow(2.0);
        assert_eq!(result.get_data(), &vec![1.0, 4.0, 16.0, 64.0]);
    }

    #[test]
    fn test_add_scalar() {
        let x = make_tensor(vec![1.0, 2.0, 4.0, 8.0], vec![4]);
        let result = x + 2.0;
        assert_eq!(result.get_data(), &vec![3.0, 4.0, 6.0, 10.0]);
    }

    #[test]
    fn test_incompatible_shapes() {
        let x = make_tensor(vec![1.0, 2.0], vec![2]);
        let y = make_tensor(vec![1.0, 2.0, 3.0], vec![3]);
        let result = x + y;
        assert!(result.is_err());
    }

    #[test]
    fn test_1d_index() {
        let t = make_tensor(vec![1.0, 2.0, 3.0, 4.0], vec![4]);
        assert_eq!(t[0], 1.0);
        assert_eq!(t[1], 2.0);
        assert_eq!(t[2], 3.0);
        assert_eq!(t[3], 4.0);
    }

    #[test]
    fn test_2d_index() {
        let t = make_tensor(vec![1.0, 2.0, 3.0, 4.0], vec![2, 2]);
        assert_eq!(t[[0, 0]], 1.0);
        assert_eq!(t[[0, 1]], 2.0);
        assert_eq!(t[[1, 0]], 3.0);
        assert_eq!(t[[1, 1]], 4.0);
    }

    #[test]
    fn test_3d_index() {
        let t = make_tensor(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], vec![2, 2, 2]);
        assert_eq!(t[[0, 0, 0]], 1.0);
        assert_eq!(t[[0, 0, 1]], 2.0);
        assert_eq!(t[[0, 1, 0]], 3.0);
        assert_eq!(t[[0, 1, 1]], 4.0);
        assert_eq!(t[[1, 0, 0]], 5.0);
        assert_eq!(t[[1, 0, 1]], 6.0);
        assert_eq!(t[[1, 1, 0]], 7.0);
        assert_eq!(t[[1, 1, 1]], 8.0);
    }

    #[test]
    fn test_4d_index() {
        let data: Vec<f32> = (1..=16).map(|i| i as f32).collect();
        let t = make_tensor(data, vec![2, 2, 2, 2]);
        assert_eq!(t[[0, 0, 0, 0]], 1.0);
        assert_eq!(t[[0, 0, 0, 1]], 2.0);
        assert_eq!(t[[0, 0, 1, 0]], 3.0);
        assert_eq!(t[[0, 0, 1, 1]], 4.0);
        assert_eq!(t[[1, 1, 1, 0]], 15.0);
        assert_eq!(t[[1, 1, 1, 1]], 16.0);
    }

    #[test]
    fn test_1d_mutable_index() {
        let mut t = make_tensor(vec![1.0, 2.0, 3.0], vec![3]);
        t[1] = 10.0;
        assert_eq!(t[1], 10.0);
    }

    #[test]
    fn test_2d_mutable_index() {
        let mut t = make_tensor(vec![1.0, 2.0, 3.0, 4.0], vec![2, 2]);
        t[[1, 0]] = 10.0;
        assert_eq!(t[[1, 0]], 10.0);
    }

    #[test]
    fn test_slice_1d() {
        let t = make_tensor(vec![1.0, 2.0, 3.0, 4.0, 5.0], vec![5]);
        let sliced = t.slice(1..4).unwrap();
        assert_eq!(sliced.shape(), &vec![3]);
        assert_eq!(sliced.get_data(), &vec![2.0, 3.0, 4.0]);
    }

    #[test]
    fn test_slice_2d() {
        let data: Vec<f32> = (1..=12).map(|i| i as f32).collect();
        let t = make_tensor(data, vec![3, 4]);
        let sliced = t.slice(0..2).unwrap();
        assert_eq!(sliced.shape(), &vec![2, 4]);
        assert_eq!(
            sliced.get_data(),
            &vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
        );
    }

    #[test]
    fn test_slice_out_of_bounds() {
        let t = make_tensor(vec![1.0, 2.0, 3.0], vec![3]);
        let result = t.slice(0..10);
        assert!(result.is_err());
    }

    #[test]
    fn test_map_1d() {
        let t = make_tensor(vec![1.0, 2.0, 3.0, 4.0], vec![4]);
        let result = t.map(|indices, value| {
            assert_eq!(indices.len(), 1);
            value * 2.0
        });
        assert_eq!(result.get_data(), &vec![2.0, 4.0, 6.0, 8.0]);
        assert_eq!(result.shape(), &vec![4]);
    }

    #[test]
    fn test_map_2d() {
        let t = make_tensor(vec![1.0, 2.0, 3.0, 4.0], vec![2, 2]);
        let result = t.map(|indices, value| {
            assert_eq!(indices.len(), 2);
            value * 3.0
        });
        assert_eq!(result.get_data(), &vec![3.0, 6.0, 9.0, 12.0]);
        assert_eq!(result.shape(), &vec![2, 2]);
    }

    #[test]
    fn test_map_with_index() {
        let t = make_tensor(vec![1.0, 2.0, 3.0, 4.0], vec![2, 2]);
        let result = t.map(|indices, value| {
            let sum: usize = indices.iter().sum();
            value + sum as f32
        });
        assert_eq!(result.get_data(), &vec![1.0, 3.0, 4.0, 6.0]);
        assert_eq!(result.shape(), &vec![2, 2]);
    }

    #[test]
    fn test_map_3d() {
        let data: Vec<f32> = (0..8).map(|i| i as f32).collect();
        let t = make_tensor(data, vec![2, 2, 2]);
        let result = t.map(|indices, value| {
            let flat = indices[0] * 4 + indices[1] * 2 + indices[2];
            assert!(flat < 8);
            value * 2.0
        });
        assert_eq!(
            result.data(),
            &vec![0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0]
        );
    }

    #[test]
    fn test_map_parallel_large() {
        let data: Vec<f32> = (0..200_000).map(|i| i as f32).collect();
        let t = make_tensor(data, vec![200_000]);
        let result = t.map(|_indices, value| value * 2.0);
        assert_eq!(result.data().len(), 200_000);
        assert_eq!(result.data()[0], 0.0);
        assert_eq!(result.data()[199_999], 399_998.0);
    }

        #[test]
    fn test_matmul_2d_1d() {
        let a = make_tensor(vec![1.0, 2.0, 3.0, 4.0], vec![2, 2]);
        let b = make_tensor(vec![5.0, 6.0], vec![2]);
        let c = a.matmul(&b).unwrap();
        assert_eq!(c.shape(), &vec![2]);
        assert_eq!(c.data(), &vec![17.0, 39.0]);
    }

    #[test]
    fn test_matmul_2d_small() {
        let a = make_tensor(vec![1.0, 2.0, 3.0, 4.0], vec![2, 2]);
        let b = make_tensor(vec![5.0, 6.0, 7.0, 8.0], vec![2, 2]);
        let c = a.matmul(&b).unwrap();
        assert_eq!(c.shape(), &vec![2, 2]);
        assert_eq!(c.data(), &vec![19.0, 22.0, 43.0, 50.0]);
    }

    #[test]
    fn test_matmul_2d_identity() {
        let a = make_tensor(vec![1.0, 0.0, 0.0, 1.0], vec![2, 2]);
        let b = make_tensor(vec![1.0, 0.0, 0.0, 1.0], vec![2, 2]);
        let c = a.matmul(&b).unwrap();
        assert_eq!(c.shape(), &vec![2, 2]);
        assert_eq!(c.data(), &vec![1.0, 0.0, 0.0, 1.0]);
    }

    #[test]
    fn test_matmul_3d_batch() {
        let a = make_tensor(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], vec![2, 2, 2]);
        let b = make_tensor(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], vec![2, 2, 2]);
        let c = a.matmul(&b).unwrap();
        assert_eq!(c.shape(), &vec![2, 2, 2]);
        assert_eq!(
            c.data(),
            &vec![7.0, 10.0, 15.0, 22.0, 67.0, 78.0, 91.0, 106.0]
        );
    }

    #[test]
    fn test_matmul_incompatible_shapes() {
        let a = make_tensor(vec![1.0, 2.0, 3.0, 4.0], vec![2, 2]);
        let b = make_tensor(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], vec![3, 2]);
        let result = a.matmul(&b);
        assert!(result.is_err());
    }

    #[test]
    fn test_matmul_empty_shape() {
        let a = make_tensor(vec![1.0, 2.0], vec![2]);
        let b = make_tensor(vec![1.0], vec![]);
        let result = a.matmul(&b);
        assert!(result.is_err());
    }

    #[test]
    fn test_matmul_2d_large_parallel() {
        let a_data: Vec<f32> = (0..100_000).map(|i| (i as f32) * 0.01).collect();
        let b_data: Vec<f32> = (0..100_000).map(|i| (i as f32) * 0.01).collect();
        let a = make_tensor(a_data, vec![1000, 100]);
        let b = make_tensor(b_data, vec![100, 1000]);
        let c = a.matmul(&b).unwrap();
        assert_eq!(c.shape(), &vec![1000, 1000]);
        assert_eq!(c.data().len(), 1_000_000);
    }

    #[test]
    fn test_matmul_4d_batch_parallel() {
        let a_data: Vec<f32> = (0..24000).map(|i| (i as f32) * 0.01).collect();
        let b_data: Vec<f32> = (0..24000).map(|i| (i as f32) * 0.01).collect();
        let a = make_tensor(a_data, vec![2, 3, 4000]);
        let b = make_tensor(b_data, vec![2, 4000, 3]);
        let c = a.matmul(&b).unwrap();
        assert_eq!(c.shape(), &vec![2, 3, 3]);
        assert_eq!(c.data().len(), 18);
    }
}
