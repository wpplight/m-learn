use tensor::{tensor, Tensor};
use draw::{plot,  ImageType, PlotConfig};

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
    println!("First 5 features:");
    for i in 0..5 {
        println!(
            "  X[{:?}]: {:?}",
            i,
            features.data()[i * 2..(i + 1) * 2].to_vec()
        );
    }
    println!("First 5 labels:");
    for i in 0..5 {
        println!("  y[{}]: {}", i, labels.data()[i]);
    }

    let config = PlotConfig::new()
        .title("Synthetic Data")
        .xlabel("Feature 1")
        .ylabel("Feature 2")
        .dot(true)
        .show_window(true)
        .export("output/synthetic_data.svg", ImageType::Svg);
    plot(&config, &features, &labels).unwrap();

}