use num_cpus;
use once_cell::sync::Lazy;
use tokio::runtime::{Builder, Handle, Runtime};
use tokio::task::JoinHandle;

/// 线程池配置
#[derive(Debug, Clone)]
pub struct PoolConfig {
    pub worker_threads: Option<usize>,
    pub max_blocking_threads: usize,
    pub thread_name: Option<String>,
    pub thread_stack_size: Option<usize>,
}

impl Default for PoolConfig {
    fn default() -> Self {
        Self {
            worker_threads: None,
            max_blocking_threads: 512,
            thread_name: None,
            thread_stack_size: Some(8 * 1024 * 1024),
        }
    }
}

impl PoolConfig {
    pub fn with_worker_threads(mut self, n: usize) -> Self {
        self.worker_threads = Some(n);
        self
    }

    pub fn with_max_blocking_threads(mut self, n: usize) -> Self {
        self.max_blocking_threads = n;
        self
    }

    pub fn with_thread_name(mut self, name: impl Into<String>) -> Self {
        self.thread_name = Some(name.into());
        self
    }

    pub fn with_thread_stack_size(mut self, size: usize) -> Self {
        self.thread_stack_size = Some(size);
        self
    }
}

/// 线程池信息
#[derive(Debug, Clone)]
pub struct PoolInfo {
    pub worker_threads: usize,
    pub max_blocking_threads: usize,
}

/// 线程池 trait（Tokio 异步运行时）
pub trait ThreadPool: Send + Sync {
    /// 同步执行任务（阻塞等待结果）
    fn execute_sync<F, R>(&self, f: F) -> R
    where
        F: FnOnce() -> R + Send + 'static,
        R: Send + 'static;

    /// 异步执行任务（返回 JoinHandle）
    fn spawn<Fut, T>(&self, future: Fut) -> JoinHandle<Fut::Output>
    where
        Fut: std::future::Future<Output = T> + Send + 'static,
        T: Send + 'static;

    /// 提交阻塞任务到专用线程池（不阻塞工作线程）
    fn spawn_blocking<F, T>(&self, f: F) -> JoinHandle<T>
    where
        F: FnOnce() -> T + Send + 'static,
        T: Send + 'static;

    /// 获取线程池信息
    fn pool_info(&self) -> PoolInfo;

    /// 获取 Tokio runtime handle
    fn handle(&self) -> Handle;
}

/// Tokio 线程池实现
pub struct TokioPool {
    runtime: Runtime,
    handle: Handle,
    config: PoolConfig,
}

impl TokioPool {
    /// 创建新的 Tokio 运行时
    pub fn new(config: PoolConfig) -> Self {
        let worker_threads = config.worker_threads.unwrap_or_else(num_cpus::get);
        let thread_name = config
            .thread_name
            .clone()
            .unwrap_or_else(|| String::from("tokio-worker"));
        let stack_size = config.thread_stack_size.unwrap_or(8 * 1024 * 1024);

        let runtime = Builder::new_multi_thread()
            .worker_threads(worker_threads)
            .max_blocking_threads(config.max_blocking_threads)
            .thread_name(thread_name.clone())
            .thread_stack_size(stack_size)
            .enable_all()
            .build()
            .unwrap();

        let handle = runtime.handle().clone();

        Self { runtime, handle, config }
    }

    /// 从全局配置创建
    pub fn from_global() -> Self {
        Self::new(PoolConfig::default())
    }
}

impl ThreadPool for TokioPool {
    fn execute_sync<F, T>(&self, f: F) -> T
    where
        F: FnOnce() -> T + Send + 'static,
        T: Send + 'static,
    {
        self.runtime.block_on(async move { f() })
    }

    fn spawn<Fut, T>(&self, future: Fut) -> JoinHandle<Fut::Output>
    where
        Fut: std::future::Future<Output = T> + Send + 'static,
        T: Send + 'static,
    {
        self.handle.spawn(future)
    }

    fn spawn_blocking<F, T>(&self, f: F) -> JoinHandle<T>
    where
        F: FnOnce() -> T + Send + 'static,
        T: Send + 'static,
    {
        self.handle.spawn_blocking(f)
    }

    fn pool_info(&self) -> PoolInfo {
        PoolInfo {
            worker_threads: self.config.worker_threads.unwrap_or_else(num_cpus::get),
            max_blocking_threads: self.config.max_blocking_threads,
        }
    }

    fn handle(&self) -> Handle {
        self.handle.clone()
    }
}

/// 全局异步线程池（单例模式）
pub struct GlobalAsyncPool;

static GLOBAL_POOL: Lazy<TokioPool> = Lazy::new(|| TokioPool::from_global());

impl GlobalAsyncPool {
    /// 同步执行单个任务（阻塞等待）
    pub fn execute_sync<F, T>(f: F) -> T
    where
        F: FnOnce() -> T + Send + 'static,
        T: Send + 'static,
    {
        GLOBAL_POOL.execute_sync(f)
    }

    /// 异步执行任务（返回 JoinHandle）
    pub fn spawn<Fut, T>(future: Fut) -> JoinHandle<Fut::Output>
    where
        Fut: std::future::Future<Output = T> + Send + 'static,
        T: Send + 'static,
    {
        GLOBAL_POOL.spawn(future)
    }

    /// 提交阻塞任务（CPU 密集型，不阻塞工作线程）
    pub fn spawn_blocking<F, T>(f: F) -> JoinHandle<T>
    where
        F: FnOnce() -> T + Send + 'static,
        T: Send + 'static,
    {
        GLOBAL_POOL.spawn_blocking(f)
    }

    /// 获取线程池信息
    pub fn pool_info() -> PoolInfo {
        GLOBAL_POOL.pool_info()
    }

    /// 获取 Tokio runtime handle
    pub fn handle() -> Handle {
        GLOBAL_POOL.handle()
    }

    /// 阻塞等待多个 JoinHandle
    pub async fn join_all<T>(handles: Vec<JoinHandle<T>>) -> Vec<T>
    where
        T: Send + 'static,
    {
        futures::future::join_all(handles)
            .await
            .into_iter()
            .map(|r| r.unwrap())
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// execute_sync 内部使用 block_on，不能在已有 runtime 内调用，故用普通 #[test]
    #[test]
    fn test_tokio_pool_sync() {
        let pool = TokioPool::new(PoolConfig::default());
        let result = pool.execute_sync(|| 42);
        assert_eq!(result, 42);
    }

    /// execute_sync 内部使用 block_on，不能在已有 runtime 内调用，故用普通 #[test]
    #[test]
    fn test_global_pool_sync() {
        let result = GlobalAsyncPool::execute_sync(|| 10);
        assert_eq!(result, 10);
    }

    #[tokio::test]
    async fn test_pool_info() {
        let info = GlobalAsyncPool::pool_info();
        assert!(info.worker_threads > 0);
        assert_eq!(info.max_blocking_threads, 512);
    }

    #[tokio::test]
    async fn test_spawn_await_result() {
        let handle = GlobalAsyncPool::spawn(async { 42 });
        let result = handle.await.unwrap();
        assert_eq!(result, 42);
    }

    #[tokio::test]
    async fn test_spawn_blocking() {
        let handle = GlobalAsyncPool::spawn_blocking(|| 24i32);
        let result = handle.await.unwrap();
        assert_eq!(result, 24);
    }

    #[tokio::test]
    async fn test_join_all() {
        let handles: Vec<_> = (0..5)
            .map(|i| GlobalAsyncPool::spawn(async move { i * 2 }))
            .collect();

        let results = GlobalAsyncPool::join_all(handles).await;
        assert_eq!(results, vec![0, 2, 4, 6, 8]);
    }

    #[tokio::test]
    async fn test_nested_spawn_no_deadlock() {
        use tokio::sync::mpsc;
        let (tx, mut rx) = mpsc::channel(10);

        for i in 0..5 {
            let tx = tx.clone();
            GlobalAsyncPool::spawn(async move {
                let result = i * 2;
                let _ = tx.send(result).await;
            });
        }
        drop(tx);

        let mut results = Vec::new();
        while let Some(v) = rx.recv().await {
            results.push(v);
        }
        results.sort();
        assert_eq!(results, vec![0, 2, 4, 6, 8]);
    }
}
