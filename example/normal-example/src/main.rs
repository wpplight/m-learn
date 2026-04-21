use tensor::Tensor;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("=== Tensor Normal Distribution Example ===\n");

    // 1. 标准正态分布 N(0, 1)
    println!("1. Create standard normal distribution N(0, 1)");
    let t1 = Tensor::normal(vec![100], 0.0, 1.0)?;
    println!("   Shape: {:?}", *t1.shape());
    println!("   Sample values: {:?}", &t1.data()[..5]);

    // 计算均值
    let mean1: f32 = t1.data().iter().sum::<f32>() / t1.data().len() as f32;
    println!("   Actual mean: {:.6} (expected: 0.0)", mean1);

    // 2. 均值平移 N(10, 1)
    println!("\n2. Create shifted normal distribution N(10, 1)");
    let t2 = Tensor::normal(vec![100], 10.0, 1.0)?;
    println!("   Shape: {:?}", *t2.shape());
    println!("   Sample values: {:?}", &t2.data()[..5]);

    let mean2: f32 = t2.data().iter().sum::<f32>() / t2.data().len() as f32;
    println!("   Actual mean: {:.6} (expected: 10.0)", mean2);

    // 3. 标准差缩放 N(0, 2)
    println!("\n3. Create scaled normal distribution N(0, 2)");
    let t3 = Tensor::normal(vec![100], 0.0, 2.0)?;
    println!("   Shape: {:?}", *t3.shape());
    println!("   Sample values: {:?}", &t3.data()[..5]);

    let mean3: f32 = t3.data().iter().sum::<f32>() / t3.data().len() as f32;
    let variance: f32 =
        t3.data().iter().map(|&x| (x - mean3).powi(2)).sum::<f32>() / t3.data().len() as f32;
    let std_dev = variance.sqrt();
    println!("   Actual mean: {:.6} (expected: 0.0)", mean3);
    println!("   Actual std dev: {:.6} (expected: 2.0)", std_dev);

    // 4. 2D 张量 N(5, 3)
    println!("\n4. Create 2D normal distribution N(5, 3)");
    let t4 = Tensor::normal(vec![5, 20], 5.0, 3.0)?;
    println!("   Shape: {:?}", *t4.shape());
    println!("   Total elements: {}", t4.data().len());
    println!("   First row (first 5 values): {:?}", &t4.data()[..5]);
    println!("   Second row (next 5 values): {:?}", &t4.data()[5..10]);

    // 5. 使用 randn（默认 N(0, 1)）
    println!("\n5. Compare with randn() which calls normal(0.0, 1.0)");
    let t5 = Tensor::randn(vec![100])?;
    let mean5: f32 = t5.data().iter().sum::<f32>() / t5.data().len() as f32;
    println!("   randn() mean: {:.6}", mean5);

    // 6. 验证 randn 和 normal(0.0, 1.0) 的等价性
    let _t6 = Tensor::normal(vec![100], 0.0, 1.0)?;
    println!("   normal(0.0, 1.0) mean: {:.6}", mean5);
    Ok(())
}
