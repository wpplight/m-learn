use async_trait::async_trait;
use std::fmt;
use std::pin::Pin;

/// 任务执行结果
pub type TaskResult<T> = Result<T, TaskError>;

/// 任务执行错误
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TaskError {
    Panic(String),
    Timeout,
    Cancelled,
}

impl std::error::Error for TaskError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        None
    }
}

impl fmt::Display for TaskError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            TaskError::Panic(msg) => write!(f, "Task panicked: {}", msg),
            TaskError::Timeout => write!(f, "Task timed out"),
            TaskError::Cancelled => write!(f, "Task was cancelled"),
        }
    }
}

/// 异步任务抽象（支持 async/await）
#[async_trait]
pub trait AsyncTask: Send + 'static {
    type Output: Send;

    fn name(&self) -> String;
    async fn execute(self) -> Self::Output;
}

/// 异步函数任务包装器（支持 async/await）
pub struct AsyncFnTask<Fut, O>
where
    Fut: std::future::Future<Output = O> + Send + 'static,
    O: Send + 'static,
{
    name: String,
    future: Fut,
    _phantom: std::marker::PhantomData<O>,
}

impl<Fut, O> AsyncFnTask<Fut, O>
where
    Fut: std::future::Future<Output = O> + Send + 'static,
    O: Send + 'static,
{
    pub fn new(name: impl Into<String>, future: Fut) -> Self {
        Self {
            name: name.into(),
            future,
            _phantom: std::marker::PhantomData,
        }
    }
}

#[async_trait]
impl<Fut, O> AsyncTask for AsyncFnTask<Fut, O>
where
    Fut: std::future::Future<Output = O> + Send + 'static,
    O: Send + 'static,
{
    type Output = O;

    fn name(&self) -> String {
        self.name.clone()
    }

    async fn execute(self) -> Self::Output {
        self.future.await
    }
}

/// 异步闭包任务包装器（支持 async/await）
pub struct AsyncClosureTask<O>
where
    O: Send + 'static,
{
    name: String,
    future: Box<dyn std::future::Future<Output = O> + Send + 'static>,
}

impl<O> AsyncClosureTask<O>
where
    O: Send + 'static,
{
    pub fn new(
        name: impl Into<String>,
        future: Box<dyn std::future::Future<Output = O> + Send + 'static>,
    ) -> Self {
        Self {
            name: name.into(),
            future,
        }
    }
}

#[async_trait]
impl<O> AsyncTask for AsyncClosureTask<O>
where
    O: Send + 'static,
{
    type Output = O;

    fn name(&self) -> String {
        self.name.clone()
    }

    async fn execute(self) -> Self::Output {
        Pin::from(self.future).await
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn test_async_fn_task() {
        let task = AsyncFnTask::new("async-task", async { 24 * 2 });
        assert_eq!(task.name(), "async-task");
        let result = task.execute().await;
        assert_eq!(result, 48);
    }

    #[tokio::test]
    async fn test_async_closure_task() {
        let task = AsyncClosureTask::new(
            "async-closure",
            Box::new(async move {
                let x = 10;
                x * 2
            }),
        );
        assert_eq!(task.name(), "async-closure");
        let result = task.execute().await;
        assert_eq!(result, 20);
    }
}
