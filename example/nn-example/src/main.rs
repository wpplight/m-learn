use nn::{Sequential, Linear, ReLU, Loss, Module};
use tensor::Tensor;
use draw::{PlotConfig, plot_series_array};

fn main() {
    println!("╔══════════════════════════════════════════════════════╗");
    println!("║  一键训练: 拟合 y = x²                       ║");
    println!("╚══════════════════════════════════════════════════════╝\n");

    // 创建模型
    let mut model = Sequential::new();
    model.add(Linear::new(1, 64));
    model.add(ReLU::new());
    model.add(Linear::new(64, 64));
    model.add(ReLU::new());
    model.add(Linear::new(64, 1));

    // 创建损失函数
    let mut loss_fn = Loss::mse();

    let pi = std::f32::consts::PI;
    let lr = 0.0001;
    let epochs = 5000;
    
    let total_start = std::time::Instant::now();
    
    println!("训练: x ∈ [0, 2π], y = x², lr={}, epochs={}\n", lr, epochs);
    println!("Epoch │   Loss │ forward_ms │ backward_ms │ update_ms");
    println!("───────┼────────┼───────────┼─────────────┼──────────");

    for epoch in 0..epochs {
        let mut total_loss = 0.0f32;
        let mut forward_time = 0.0f64;
        let mut backward_time = 0.0f64;
        let mut update_time = 0.0f64;
        
        for i in 0..50 {
            let x = (i as f32 / 50.0) * 2.0 * pi;
            let y = x * x;

            let input = Tensor::build(vec![x], vec![1, 1]).unwrap();
            let target = Tensor::build(vec![y], vec![1, 1]).unwrap();

            // 前向传播计时
            let start = std::time::Instant::now();
            let pred = model.forward(&input);
            forward_time += start.elapsed().as_secs_f64() * 1000.0;
            
            // 计算损失计时
            let loss_result = loss_fn.criterion(&pred, &target);
            total_loss += loss_result.loss;

            // 反向传播计时
            let start = std::time::Instant::now();
            model.backward(&loss_result);
            backward_time += start.elapsed().as_secs_f64() * 1000.0;
            
            // 参数更新计时
            let start = std::time::Instant::now();
            model.update(lr);
            update_time += start.elapsed().as_secs_f64() * 1000.0;
        }

        if epoch % 50 == 0 || epoch == epochs - 1 {
            println!("{:5} │ {:8.6} │ {:9.2}ms │ {:11.2}ms │ {:10.2}ms", 
                     epoch, 
                     total_loss / 50.0,
                     forward_time / 50.0,
                     backward_time / 50.0,
                     update_time / 50.0);
        }
    }
    
    let total_time = total_start.elapsed().as_secs_f64();
    println!("\n✅ 训练完成！总用时: {:.2}s\n", total_time);

    // 生成测试数据用于绘图
    println!("生成可视化图表...");
    let num_points = 100;
    let x_values: Vec<f32> = (0..num_points).map(|i| (i as f32 / num_points as f32) * 2.0 * pi).collect();
    let x2_values: Vec<f32> = x_values.iter().map(|&x| x * x).collect();
    
    let mut pred_values: Vec<f32> = Vec::new();
    for &x in &x_values {
        let input = Tensor::build(vec![x], vec![1, 1]).unwrap();
        let pred = model.forward(&input);
        pred_values.push(pred.data()[0]);
    }

    // 绘制对比图
    let config = PlotConfig {
        title: "拟合 x^2 结果对比 - Tanh激活函数".to_string(),
        xlabel: "x".to_string(),
        ylabel: "y".to_string(),
        width: 800,
        height: 600,
        legends: vec!["真实 x^2".to_string(), "神经网络预测".to_string()],
        output_path: "output/x2_fit_comparison.svg".to_string(),
        x_range: Some((0.0, 2.0 * pi)),
        y_range: Some((-1.5, 100.0)),
        x_ticks: None,
        y_ticks: None,
        dot: false,
        svg: true,
        show_window: false,
        export_config: Some(draw::ExportConfig {
            filepath: "output/sin_fit_comparison.svg".to_string(),
            image_type: draw::ImageType::Svg,
        }),
    };

    plot_series_array(
        &config,
        &x_values,
        vec![&x2_values, &pred_values],
    ).expect("绘图失败");

    println!("✅ 图表已保存至 output/x2_fit_comparison.svg");
}
