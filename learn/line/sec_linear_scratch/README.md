# 线性回归合成数据生成

这个示例展示了如何使用 `m-learn` tensor 库生成线性回归的合成数据。

## 数据生成公式

```rust
y = X @ w + b + noise
```

其中：
- `X`: 从标准正态分布生成的特征矩阵 (num_examples, len(w))
- `w`: 真实权重向量
- `b`: 真实偏置
- `noise`: 从正态分布生成的噪声 (mean=0, std=0.01)

## 示例代码

```rust
use tensor::{tensor, Tensor};

fn synthetic_data(w: &Tensor, b: f32, num_examples: usize) -> (Tensor, Tensor) {
    let w_len = w.shape()[0];
    let x = Tensor::randn(vec![num_examples, w_len]).unwrap();
    let y = x.matmul(w).unwrap();
    let y_with_bias = &y + b;
    let noise = Tensor::randn(vec![num_examples]).unwrap() * 0.01;
    let y_noisy = (y_with_bias + noise).unwrap();
    let mut y_final = y_noisy;
    y_final.reshape(vec![num_examples, 1]).unwrap();
    (x, y_final)
}

fn main() {
    let true_w = tensor!([2.0, -3.4]).unwrap();
    let true_b = 4.2;

    let (features, labels) = synthetic_data(&true_w, true_b, 1000);

    println!("Features shape: {:?}", features.shape());
    println!("Labels shape: {:?}", labels.shape());
}
```

## 运行示例

```bash
cargo run -p sec_linear_scratch
```

## 输出示例

```
Features shape: [1000, 2]
Labels shape: [1000, 1]
First 5 features:
  X[0]: [-0.05, 0.96]
  X[1]: [-0.61, 0.66]
  ...
First 5 labels:
  y[0]: 0.83
  y[1]: 0.75
  ...
```

## 使用的 tensor API

- `tensor![]` - 创建字面量张量
- `Tensor::randn(shape)` - 从标准正态分布生成张量
- `tensor.matmul(other)` - 矩阵乘法
- `tensor + scalar` - 标量加法
- `tensor + tensor` - 张量加法
- `tensor * scalar` - 标量乘法
- `tensor.reshape(shape)` - 重塑张量形状
