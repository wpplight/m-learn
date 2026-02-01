pub mod pool;
pub mod task;

#[cfg(test)]
mod tokio_tests;

/// 异步执行器（推荐用于有依赖的任务、IO 操作）
pub use task::{AsyncTask, AsyncFnTask, AsyncClosureTask, TaskError, TaskResult};

/// 线程池配置
pub use pool::{PoolConfig, PoolInfo};

/// 公共 API（统一使用异步执行）
pub use pool::GlobalAsyncPool;
