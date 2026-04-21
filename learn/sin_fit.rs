use nn::{Sequential, Linear, ReLU, mse_loss, mse_loss_grad};
use tensor::Tensor;

fn main() {
    // 生成训练数据
    let x_data: Vec<f32> = (0..100).map(|i| i as f32 * 0.05).collect();
    let y_data: Vec<f32> = x_data.iter().map(|&x| x.sin()).collect();
    
    let x = Tensor::build(x_data, vec![100, 1]).unwrap();
    let y = Tensor::build(y_data, vec![100, 1]).unwrap();
    
    // 创建模型
    let mut model = Sequential::new();
    model.add(Linear::new(1, 10));
    model.add(ReLU::new());
    model.add(Linear::new(10, 1));
    
    // 训练参数
    let learning_rate = 0.01;
    let epochs = 1000;
    
    println!("开始训练...");
    for epoch in 0..epochs {
        // 前向传播
        let pred = model.forward(&x);
        
        // 计算损失
        let loss = mse_loss(&pred, &y);
        
        // 计算梯度
        let grad = mse_loss_grad(&pred, &y);
        
        // 反向传播
        model.backward(&grad);
        
        // 更新参数
        model.update(learning_rate);
        
        // 每100个epoch打印一次损失
        if (epoch + 1) % 100 == 0 {
            println!("Epoch {}: Loss = {:.4}", epoch + 1, loss);
        }
    }
    
    println!("训练完成！");
    
    // 测试模型
    let test_x = Tensor::build(vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0], vec![6, 1]).unwrap();
    let test_y = test_x.map(|_, v| v.sin());
    let pred_y = model.forward(&test_x);
    
    println!("\n测试结果：");
    println!("x\t真实值\t预测值");
    for i in 0..6 {
        let x_val = test_x.data()[i];
        let real_val = test_y.data()[i];
        let pred_val = pred_y.data()[i];
        println!("{:.2}\t{:.4}\t{:.4}", x_val, real_val, pred_val);
    }
}
