use nn::{Sequential, Linear, ReLULayer, Module};
use tensor::Tensor;

fn main() {
    println!("=== Neural Network Example: y = x1 + x2 ===\n");

    println!("Step 1: Create a simple MLP");
    println!("  - Input layer: 2 neurons");
    println!("  - Hidden layer: 10 neurons with ReLU");
    println!("  - Output layer: 1 neuron\n");

    let model = Sequential::new()
        .add("fc1".to_string(), Linear::new(2, 10))
        .add("relu1".to_string(), ReLULayer::new())
        .add("fc2".to_string(), Linear::new(10, 1));

    println!("Model: {}", model.name());

    let params = model.parameters();
    println!("\nParameters: {} total", params.len());
    for (i, p) in params.iter().enumerate() {
        let preview: Vec<f32> = p.data().iter().take(3).cloned().collect();
        println!("  Param {}: shape={:?}, first_3={:?}", i, p.shape(), preview);
    }

    println!("\nStep 2: Forward pass with x = [3.0, 4.0]");
    let x = Tensor::build(vec![3.0, 4.0], vec![2]).unwrap();
    println!("Input: {:?}", x.data());

    let y = model.forward(&x);
    println!("Output (untrained): {:?}", y.data());
    println!("Expected: ~7.0 (but untrained, so different)");

    println!("\nStep 3: Batch forward pass");
    let batch_x = Tensor::build(
        vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        vec![3, 2]
    ).unwrap();
    println!("Batch input shape: {:?}", batch_x.shape());

    let batch_y = model.forward(&batch_x);
    println!("Batch output shape: {:?}", batch_y.shape());
    println!("Batch output: {:?}", batch_y.data());

    println!("\n=== Done ===");
}
