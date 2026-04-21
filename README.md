# M-Learn - Machine Learning Library in Rust

A modular Rust library for machine learning with tensor operations, neural networks, parallel computation, and visualization.

## 🚀 Quick Start

### Neural Network Training (One-Click Training)

```rust
use nn::{Sequential, Linear, ReLU, Loss, Module};
use tensor::Tensor;

fn main() {
    // Create model
    let mut model = Sequential::new();
    model.add(Linear::new(1, 64));
    model.add(ReLU::new());
    model.add(Linear::new(64, 64));
    model.add(ReLU::new());
    model.add(Linear::new(64, 1));

    // Create loss function
    let mut loss_fn = Loss::mse();

    // Training loop
    for epoch in 0..1000 {
        let input = Tensor::build(vec![x], vec![1, 1]).unwrap();
        let target = Tensor::build(vec![y], vec![1, 1]).unwrap();

        let pred = model.forward(&input);
        let loss_result = loss_fn.criterion(&pred, &target);
        model.backward(&loss_result);
        model.update(0.001); // learning rate
    }
}
```

Run example:
```bash
cargo run -p nn-example
```

## 📦 Project Structure

```
m-learn/
├── crates/
│   ├── tensor/       # Tensor operations and data structures
│   ├── optim/       # Global thread pool and parallel execution
│   ├── draw/        # Plotting and visualization
│   ├── formula/     # Mathematical formulas (distributions, etc.)
│   └── nn/          # Neural network layers and training
├── example/
│   ├── tensor-example/           # Tensor usage examples
│   ├── draw-example/             # Plotting examples
│   ├── formula-draw-example/      # Formula + Tensor + Plot examples
│   └── nn-example/              # Neural network training examples
└── learn/                       # Learning examples
```

## 🧠 Neural Network (nn crate)

### Architecture Design

The neural network crate implements a PyTorch-like API with:

**1. Module Trait** - Unified interface for all neural network components
```rust
pub trait Module: Send + Sync {
    fn forward(&mut self, x: &Tensor) -> Tensor;
    fn backward(&mut self, grad: &LossResult) -> Tensor;
    fn update(&mut self, lr: f32);
    fn parameters(&self) -> Vec<Tensor>;
    fn parameters_mut(&mut self) -> Vec<&mut Tensor>;
}
```

**2. Layers**
- **Linear**: Fully connected layer with Xavier initialization
- **ReLU**: Rectified Linear Unit activation
- **Tanh**: Hyperbolic tangent activation
- **Sequential**: Container for chaining layers

**3. Loss Functions**
- **LossFunction trait**: Standard interface for all loss functions
- **LossResult**: Result object containing loss value and gradient
- **MSE Loss**: Mean Squared Error implementation

### Usage Example: Fitting sin(x)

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

### Training API Design

**LossFunction Trait**
```rust
pub trait LossFunction: Send + Sync {
    fn criterion(&mut self, pred: &Tensor, target: &Tensor) -> LossResult;
}
```

**LossResult Structure**
```rust
pub struct LossResult {
    pub loss: f32,      // Loss value
    grad: Tensor,      // Gradient for backpropagation
}
```

**Example: Computing Loss and Backpropagation**
```rust
// Single forward + loss computation
let loss_result = loss_fn.criterion(&pred, &target);

// Access loss value
let loss = loss_result.loss;

// Backpropagation (receives LossResult directly)
model.backward(&loss_result);
```

### Design Principles

1. **Unified Interface**: All layers implement the `Module` trait
2. **Automatic Backpropagation**: Gradients computed automatically
3. **Clean Separation**: Loss computation and backpropagation are separate
4. **Type Safety**: Strong typing with Rust's ownership system
5. **PyTorch-like API**: Familiar interface for machine learning practitioners

## 🔢 Tensor (`crates/tensor/`)

**Purpose**: Multi-dimensional array operations for ML and scientific computing

**Key Features:**
- Create tensors from data or using macros
- Element-wise mathematical operations (+, -, *, /, pow)
- Multi-dimensional indexing (1D, 2D, 3D, 4D)
- Slicing and mutation
- Element-wise mapping with position awareness (`map()`)
- Utility functions (zeros, arange, rand, randn, sum, reshape, display)

**Documentation**: [crates/tensor/README.md](crates/tensor/README.md)

## ⚡ Optim (`crates/optim/`)

**Purpose**: High-performance parallel execution with thread pool management

**Key Features:**
- Global singleton Rayon thread pool
- Parallel iterator operations (par_iter, par_iter_mut)
- Batch processing (par_batches)
- Task execution (execute)
- Thread pool information (pool_info)

**Performance**: Automatic speedup (3-5x) for operations on >=100,000 elements

**Documentation**: [crates/optim/README.md](crates/optim/README.md)

## 📊 Draw (`crates/draw/`)

**Purpose**: Tensor data visualization and plotting

**Key Features:**
- SVG export (scalable vector graphics)
- Interactive window display (minifb)
- Single series plotting
- Multiple series plotting (same X, multiple Y)
- Multiple (X, Y) pairs plotting
- Configurable: titles, labels, ranges, ticks, colors

**Example: Plotting Training Results**
```rust
use draw::{plot_series_array, PlotConfig, ExportConfig, ImageType};

let config = PlotConfig {
    title: "Training Results".to_string(),
    legends: vec!["Ground Truth".to_string(), "Prediction".to_string()],
    export_config: Some(ExportConfig {
        filepath: "output/result.svg".to_string(),
        image_type: ImageType::Svg,
    }),
    ..Default::default()
};

plot_series_array(&config, &x_values, vec![&y_true, &y_pred])?;
```

**Documentation**: [crates/draw/README.md](crates/draw/README.md)

## 📐 Formula (`crates/formula/`)

**Purpose**: Mathematical functions for data analysis and ML

**Key Features:**
- Normal distribution (probability density function)
- Extensible design for adding new formulas
- f32 precision with IEEE 754 compliance
- Seamless integration with tensor operations

**Current Functions:**
- `normal_distribution(x, mu, sigma)` - Standard normal distribution PDF

**Mathematical Formula:**
```
f(x) = (1 / (σ * √(2π))) * e^(-0.5 * ((x - μ) / σ)^2)
```

**Documentation**: [crates/formula/README.md](crates/formula/README.md)

---

## 🛠️ Getting Started

### Build and Test

```bash
# Build all crates
cargo build

# Run tests
cargo test

# Run specific examples
cargo run -p tensor-example
cargo run -p draw-example
cargo run -p nn-example
```

### Dependencies

The project uses these key dependencies:
- **rayon**: Parallel iterator library
- **plotters**: Chart rendering
- **minifb**: Window display
- **dejavu**: Font rendering
- **once_cell**: Lazy static initialization
- **num_cpus**: CPU core detection

All dependencies are in `Cargo.lock`.

---

## 💡 Quick Examples

### Tensor Operations

```rust
use tensor::{tensor, Tensor};

// Create and compute
let x = tensor!([1.0, 2.0, 3.0]);
let y = x + 1.0;           // [2.0, 3.0, 4.0]
let squared = x.pow(2.0);  // [1.0, 4.0, 9.0]

// Indexing
let t = tensor!([[1.0, 2.0], [3.0, 4.0]]);
let val = t[[0, 1]];  // = 2.0

// Element-wise mapping
let doubled = x.map(|_indices, v| v * 2.0);
```

### Mathematical Formulas

```rust
use tensor::Tensor;
use formula;

let x = tensor!([-2.0, -1.0, 0.0, 1.0, 2.0])?;
let pdf = x.map(|_indices, x_val| {
    formula::normal_distribution(x_val, 0.0, 1.0)
});
```

### Plotting

```rust
use tensor::Tensor;
use draw::{plot, PlotConfig, ImageType};

let x = tensor!([0.0, 1.0, 2.0, 3.0]);
let y = x * 2.0;

let config = PlotConfig::new()
    .title("Linear Growth")
    .xlabel("Time")
    .ylabel("Value")
    .export("output/plot.svg", ImageType::Svg);

plot(&config, &x, &y)?;
```

### Formula + Tensor + Plot

```rust
use tensor::Tensor;
use draw::{plot, PlotConfig, ImageType};
use formula;

let x = tensor!([-5.0, -4.9, ..., 5.0])?;
let y = x.map(|_indices, x_val| {
    formula::normal_distribution(x_val, 0.0, 1.0)
});

let config = PlotConfig::new()
    .title("Normal Distribution N(0, 1)")
    .export("output/normal.svg", ImageType::Svg);

plot(&config, &x, &y)?;
```

### Neural Network Training

```rust
use nn::{Sequential, Linear, ReLU, Loss, Module};
use tensor::Tensor;

// Fit y = x^2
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

## ⚙️ Performance Characteristics

- **Automatic parallelization**: Tensor operations use thread pool for >=100,000 elements
- **Thread pool**: Uses all available CPU cores
- **Speedup**: Typically 3-5x for CPU-bound operations on large datasets
- **Overhead**: Small operations (<100,000 elements) run serially to avoid thread creation cost
- **Neural Network Training**: ~0.45ms per iteration (forward + backward + update)

---

## 🎯 Design Principles

### Neural Network Architecture

1. **Modular Design**: Each layer implements the `Module` trait
2. **Automatic Differentiation**: Gradients computed automatically during backpropagation
3. **Sequential Container**: Easy layer stacking with `Sequential::new()`
4. **Loss Functions**: Standardized `LossFunction` trait with `criterion()` method
5. **Result Objects**: `LossResult` encapsulates loss value and gradients

### Key Features

- **PyTorch-like API**: Familiar interface for ML practitioners
- **Type Safety**: Rust's ownership system prevents errors
- **Performance**: Efficient parallel execution via Rayon
- **Visualization**: Built-in plotting for results
- **Extensible**: Easy to add new layers and loss functions

---

## 📚 Development

### Adding New Features

1. **Tensor crate**: Add new operations, index types, slicing variants
2. **Optim crate**: Add new parallel patterns, task schedulers
3. **Draw crate**: Add new plot types, export formats, styling options
4. **Formula crate**: Add new distributions, statistical functions
5. **NN crate**: Add new layers (Conv2d, LSTM, etc.), optimizers (Adam, SGD), loss functions

### Code Style

- Use clippy for additional linting
- Format code with `cargo fmt`
- Add tests for new functionality
- Update documentation

---

## 📄 License

MIT License - See individual crate LICENSE files for details

---

## 🔗 Resources

- [Rust](https://www.rust-lang.org/)
- [Rayon Documentation](https://docs.rs/rayon/rayon/)
- [Plotters Documentation](https://plotters-rs.github.io/)
- [PyTorch](https://pytorch.org/) - Reference for neural network API design
