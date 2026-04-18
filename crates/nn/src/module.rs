use tensor::Tensor;
use std::collections::HashMap;

pub trait Module: Send + Sync {
    fn forward(&self, input: &Tensor) -> Tensor;
    
    fn parameters(&self) -> Vec<Tensor> {
        Vec::new()
    }
    
    fn named_parameters(&self) -> HashMap<String, Tensor> {
        HashMap::new()
    }
    
    fn name(&self) -> String {
        "Module".to_string()
    }
}
