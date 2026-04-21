use tensor::Tensor;
use std::ops::Deref;

pub struct LossResult {
    pub loss: f32,
    grad: Tensor,
}

impl LossResult {
    pub fn new(loss: f32, grad: Tensor) -> Self {
        Self { loss, grad }
    }
    
    pub fn grad(&self) -> &Tensor {
        &self.grad
    }
}

impl Deref for LossResult {
    type Target = Tensor;
    
    fn deref(&self) -> &Self::Target {
        &self.grad
    }
}

pub trait LossFunction: Send + Sync {
    fn criterion(&mut self, pred: &Tensor, target: &Tensor) -> LossResult;
}

pub struct MSELoss {
    output_cache: Option<Tensor>,
    target_cache: Option<Tensor>,
}

impl MSELoss {
    pub fn new() -> Self {
        Self {
            output_cache: None,
            target_cache: None,
        }
    }
}

impl Default for MSELoss {
    fn default() -> Self {
        Self::new()
    }
}

impl LossFunction for MSELoss {
    fn criterion(&mut self, pred: &Tensor, target: &Tensor) -> LossResult {
        self.output_cache = Some(pred.clone());
        self.target_cache = Some(target.clone());
        
        let diff = (pred - target).unwrap();
        let squared = diff.map(|_, x| x * x);
        let loss = squared.sum() / pred.data().len() as f32;
        
        let n = pred.data().len() as f32;
        let grad = diff.map(move |_, x| 2.0 * x / n);
        
        LossResult::new(loss, grad)
    }
}

pub enum Loss {
    MSE(MSELoss),
}

impl Loss {
    pub fn mse() -> Self {
        Loss::MSE(MSELoss::new())
    }
    
    pub fn criterion(&mut self, pred: &Tensor, target: &Tensor) -> LossResult {
        match self {
            Loss::MSE(loss) => loss.criterion(pred, target),
        }
    }
}

impl LossFunction for Loss {
    fn criterion(&mut self, pred: &Tensor, target: &Tensor) -> LossResult {
        match self {
            Loss::MSE(loss) => loss.criterion(pred, target),
        }
    }
}
