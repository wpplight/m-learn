# M-Learn - Rust 机器学习库

模块化的 Rust 机器学习库，包含张量运算、神经网络、并行计算和可视化功能。

## 🚀 快速开始

### 神经网络训练（一键训练）

```rust
use nn::{Sequential, Linear, ReLU, Loss, Module};
use tensor::Tensor;

fn main() {
    // 创建模型
    let mut model = Sequential::new();
    model.add(Linear::new(1, 64));
    model.add(ReLU::new());
    model.add(Linear::new(64, 64));
    model.add(ReLU::new());
    model.add(Linear::new(64, 1));

    // 创建损失函数
    let mut loss_fn = Loss::mse();

    // 训练循环
    for epoch in 0..1000 {
        let input = Tensor::build(vec![x], vec![1, 1]).unwrap();
        let target = Tensor::build(vec![y], vec![1, 1]).unwrap();

        let pred = model.forward(&input);
        let loss_result = loss_fn.criterion(&pred, &target);
        model.backward(&loss_result);
        model.update(0.001); // 学习率
    }
}
```

运行示例：
```bash
cargo run -p nn-example
```

## 📦 项目结构

```
m-learn/
├── crates/
│   ├── tensor/       # 张量运算和数据结构
│   ├── optim/       # 全局线程池和并行计算
│   ├── draw/        # 绘图和可视化
│   ├── formula/     # 数学公式（分布等）
│   └── nn/          # 神经网络层和训练
├── example/
│   ├── tensor-example/           # 张量使用示例
│   ├── draw-example/             # 绘图示例
│   ├── formula-draw-example/      # 公式+张量+绘图示例
│   └── nn-example/              # 神经网络训练示例
└── learn/                       # 学习示例
```

## 🧠 神经网络（nn crate）

### 架构设计

神经网络 crate 实现了类似 PyTorch 的 API：

**1. Module Trait** - 所有神经网络组件的统一接口
```rust
pub trait Module: Send + Sync {
    fn forward(&mut self, x: &Tensor) -> Tensor;
    fn backward(&mut self, grad: &LossResult) -> Tensor;
    fn update(&mut self, lr: f32);
    fn parameters(&self) -> Vec<Tensor>;
    fn parameters_mut(&mut self) -> Vec<&mut Tensor>;
}
```

**2. 网络层**
- **Linear**: 全连接层，使用 Xavier 初始化
- **ReLU**: 线性整流单元激活函数
- **Tanh**: 双曲正切激活函数
- **Sequential**: 容器，用于链式组合各层

**3. 损失函数**
- **LossFunction trait**: 所有损失函数的标准接口
- **LossResult**: 结果对象，包含损失值和梯度
- **MSE Loss**: 均方误差损失实现

### 使用示例：拟合 sin(x)

```rust
use nn::{Sequential, Linear, Tanh, Loss, Module};
use tensor::Tensor;

fn main() {
    let mut model = Sequential::new();
    model.add(Linear::new(1, 16));
    model.add(Tanh::new());
    model.add(Linear::new(16, 1));

    let mut loss_fn = Loss::mse();

    for epoch in 0..500 {
        let x = (epoch as f32) * 0.01;
        let y = x.sin();

        let input = Tensor::build(vec![x], vec![1, 1]).unwrap();
        let target = Tensor::build(vec![y], vec![1, 1]).unwrap();

        let pred = model.forward(&input);
        let loss_result = loss_fn.criterion(&pred, &target);
        model.backward(&loss_result);
        model.update(0.01);
    }
}
```

### 训练 API 设计

**LossFunction Trait**
```rust
pub trait LossFunction: Send + Sync {
    fn criterion(&mut self, pred: &Tensor, target: &Tensor) -> LossResult;
}
```

**LossResult 结构体**
```rust
pub struct LossResult {
    pub loss: f32,      // 损失值
    grad: Tensor,      // 反向传播的梯度
}
```

**示例：计算损失和反向传播**
```rust
// 单次前向传播 + 损失计算
let loss_result = loss_fn.criterion(&pred, &target);

// 获取损失值
let loss = loss_result.loss;

// 反向传播（直接接收 LossResult）
model.backward(&loss_result);
```

### 设计原则

1. **统一接口**：所有层都实现 Module trait
2. **自动求导**：反向传播时自动计算梯度
3. **职责分离**：损失计算和反向传播分离
4. **类型安全**：Rust 所有权系统保证安全
5. **PyTorch 风格 API**：对机器学习从业者友好

## 🔢 张量（tensor crate）

**功能**：用于 ML 和科学计算的多维数组运算

**主要特性：**
- 从数据或宏创建张量
- 元素级数学运算（+、-、*、/、pow）
- 多维索引（1D、2D、3D、4D）
- 切片和修改
- 带位置感知的元素映射（`map()`）
- 工具函数（zeros、arange、rand、randn、sum、reshape、display）

**文档**：[crates/tensor/README.md](crates/tensor/README.md)

## ⚡ 优化（optim crate）

**功能**：高性能并行执行和线程池管理

**主要特性：**
- 全局单例 Rayon 线程池
- 并行迭代器操作（par_iter、par_iter_mut）
- 批处理（par_batches）
- 任务执行（execute）
- 线程池信息（pool_info）

**性能**：对 >=100,000 元素的操作自动加速 3-5 倍

**文档**：[crates/optim/README.md](crates/optim/README.md)

## 📊 绘图（draw crate）

**功能**：张量数据可视化和绘图

**主要特性：**
- SVG 导出（可缩放矢量图形）
- 交互式窗口显示（minifb）
- 单系列绘图
- 多系列绘图（同 X，多 Y）
- 多（X，Y）对绘图
- 可配置：标题、标签、范围、刻度、颜色

**示例：绘制训练结果**
```rust
use draw::{plot_series_array, PlotConfig, ExportConfig, ImageType};

let config = PlotConfig {
    title: "训练结果".to_string(),
    legends: vec!["真实值".to_string(), "预测值".to_string()],
    export_config: Some(ExportConfig {
        filepath: "output/result.svg".to_string(),
        image_type: ImageType::Svg,
    }),
    ..Default::default()
};

plot_series_array(&config, &x_values, vec![&y_true, &y_pred])?;
```

**文档**：[crates/draw/README.md](crates/draw/README.md)

## 📐 公式（formula crate）

**功能**：数据分析和机器学习的数学函数

**主要特性：**
- 正态分布（概率密度函数）
- 可扩展设计，易于添加新公式
- f32 精度，符合 IEEE 754 标准
- 与张量运算无缝集成

**当前函数：**
- `normal_distribution(x, mu, sigma)` - 标准正态分布 PDF

**数学公式：**
```
f(x) = (1 / (σ * √(2π))) * e^(-0.5 * ((x - μ) / σ)^2)
```

**文档**：[crates/formula/README.md](crates/formula/README.md)

---

## 🛠️ 快速开始

### 构建和测试

```bash
# 构建所有 crate
cargo build

# 运行测试
cargo test

# 运行特定示例
cargo run -p tensor-example
cargo run -p draw-example
cargo run -p nn-example
```

### 依赖项

项目使用以下关键依赖：
- **rayon**：并行迭代器库
- **plotters**：图表渲染
- **minifb**：窗口显示
- **dejavu**：字体渲染
- **once_cell**：延迟静态初始化
- **num_cpus**：CPU 核心检测

所有依赖都在 `Cargo.lock` 中。

---

## 💡 快速示例

### 张量运算

```rust
use tensor::{tensor, Tensor};

// 创建和计算
let x = tensor!([1.0, 2.0, 3.0]);
let y = x + 1.0;           // [2.0, 3.0, 4.0]
let squared = x.pow(2.0);  // [1.0, 4.0, 9.0]

// 索引
let t = tensor!([[1.0, 2.0], [3.0, 4.0]]);
let val = t[[0, 1]];  // = 2.0

// 元素级映射
let doubled = x.map(|_indices, v| v * 2.0);
```

### 数学公式

```rust
use tensor::Tensor;
use formula;

let x = tensor!([-2.0, -1.0, 0.0, 1.0, 2.0])?;
let pdf = x.map(|_indices, x_val| {
    formula::normal_distribution(x_val, 0.0, 1.0)
});
```

### 绘图

```rust
use tensor::Tensor;
use draw::{plot, PlotConfig, ImageType};

let x = tensor!([0.0, 1.0, 2.0, 3.0]);
let y = x * 2.0;

let config = PlotConfig::new()
    .title("线性增长")
    .xlabel("时间")
    .ylabel("值")
    .export("output/plot.svg", ImageType::Svg);

plot(&config, &x, &y)?;
```

### 公式 + 张量 + 绘图

```rust
use tensor::Tensor;
use draw::{plot, PlotConfig, ImageType};
use formula;

let x = tensor!([-5.0, -4.9, ..., 5.0])?;
let y = x.map(|_indices, x_val| {
    formula::normal_distribution(x_val, 0.0, 1.0)
});

let config = PlotConfig::new()
    .title("正态分布 N(0, 1)")
    .export("output/normal.svg", ImageType::Svg);

plot(&config, &x, &y)?;
```

### 神经网络训练

```rust
use nn::{Sequential, Linear, ReLU, Loss, Module};
use tensor::Tensor;

// 拟合 y = x²
let mut model = Sequential::new();
model.add(Linear::new(1, 64));
model.add(ReLU::new());
model.add(Linear::new(64, 64));
model.add(ReLU::new());
model.add(Linear::new(64, 1));

let mut loss_fn = Loss::mse();

for epoch in 0..5000 {
    let x = (epoch as f32) * 0.01;
    let y = x * x;

    let input = Tensor::build(vec![x], vec![1, 1]).unwrap();
    let target = Tensor::build(vec![y], vec![1, 1]).unwrap();

    let pred = model.forward(&input);
    let loss_result = loss_fn.criterion(&pred, &target);
    model.backward(&loss_result);
    model.update(0.0001);
}
```

---

## ⚙️ 性能特性

- **自动并行化**：张量运算对 >=100,000 元素使用线程池
- **线程池**：使用所有可用 CPU 核心
- **加速比**：大型数据集上通常 3-5 倍加速
- **开销**：小操作（<100,000 元素）串行执行以避免线程创建开销
- **神经网络训练**：每次迭代约 0.45ms（前向+反向+更新）

---

## 🎯 设计原则

### 神经网络架构

1. **模块化设计**：每个层都实现 Module trait
2. **自动求导**：反向传播时自动计算梯度
3. **Sequential 容器**：使用 `Sequential::new()` 轻松堆叠层
4. **损失函数**：标准化的 LossFunction trait 和 `criterion()` 方法
5. **结果对象**：LossResult 封装损失值和梯度

### 关键特性

- **PyTorch 风格 API**：对机器学习从业者友好
- **类型安全**：Rust 所有权系统防止错误
- **高性能**：通过 Rayon 实现高效并行执行
- **可视化**：内置绘图展示结果
- **可扩展**：易于添加新层和损失函数

---

## 📚 开发

### 添加新功能

1. **Tensor crate**：添加新运算、索引类型、切片变体
2. **Optim crate**：添加新的并行模式、任务调度器
3. **Draw crate**：添加新的绘图类型、导出格式、样式选项
4. **Formula crate**：添加新的分布、统计函数
5. **NN crate**：添加新层（Conv2d、LSTM 等）、优化器（Adam、SGD）、损失函数

### 代码风格

- 使用 clippy 进行额外检查
- 使用 `cargo fmt` 格式化代码
- 为新功能添加测试
- 更新文档

---

## 📄 许可证

MIT 许可证 - 详见各 crate 的 LICENSE 文件

---

## 🔗 参考资源

- [Rust](https://www.rust-lang.org/)
- [Rayon 文档](https://docs.rs/rayon/rayon/)
- [Plotters 文档](https://plotters-rs.github.io/)
- [PyTorch](https://pytorch.org/) - 神经网络 API 设计参考
