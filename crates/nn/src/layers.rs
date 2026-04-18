use crate::module::Module;
use tensor::Tensor;
use std::collections::HashMap;

pub struct Linear {
    weight: Tensor,
    bias: Option<Tensor>,
    in_features: usize,
    out_features: usize,
}

impl Linear {
    pub fn new(in_features: usize, out_features: usize) -> Self {
        let scale = (6.0 / (in_features + out_features) as f32).sqrt();
        
        let weight = Tensor::normal(
            vec![in_features, out_features],  // [in, out] - 与 input 相乘不需要转置
            0.0,
            scale,
        ).unwrap();

        let bias = Some(Tensor::zeros(vec![out_features]).unwrap());

        Self {
            weight,
            bias,
            in_features,
            out_features,
        }
    }

    pub fn new_no_bias(in_features: usize, out_features: usize) -> Self {
        let scale = (6.0 / (in_features + out_features) as f32).sqrt();
        
        let weight = Tensor::normal(
            vec![in_features, out_features],  // [in, out]
            0.0,
            scale,
        ).unwrap();

        Self {
            weight,
            bias: None,
            in_features,
            out_features,
        }
    }

    pub fn weight(&self) -> &Tensor {
        &self.weight
    }

    pub fn bias(&self) -> Option<&Tensor> {
        self.bias.as_ref()
    }
}

impl Module for Linear {
    fn forward(&self, input: &Tensor) -> Tensor {
        let output = input.matmul(&self.weight).unwrap();
        
        if let Some(bias) = &self.bias {
            let out_shape = output.shape();
            let ndim = out_shape.len();
            
            if ndim == 1 {
                (&output + bias).unwrap()
            } else {
                let batch_size: usize = out_shape[..ndim - 1].iter().product();
                let out_features = out_shape[ndim - 1];
                
                let bias_broadcast = Tensor::build(
                    bias.data().iter().cloned().cycle().take(batch_size * out_features).collect(),
                    vec![batch_size, out_features]
                ).unwrap();
                
                (&output + &bias_broadcast).unwrap()
            }
        } else {
            output
        }
    }

    fn parameters(&self) -> Vec<Tensor> {
        match &self.bias {
            Some(bias) => vec![self.weight.clone(), bias.clone()],
            None => vec![self.weight.clone()],
        }
    }

    fn named_parameters(&self) -> HashMap<String, Tensor> {
        let mut params = HashMap::new();
        params.insert("weight".to_string(), self.weight.clone());
        if let Some(ref bias) = self.bias {
            params.insert("bias".to_string(), bias.clone());
        }
        params
    }

    fn name(&self) -> String {
        format!("Linear({}, {})", self.in_features, self.out_features)
    }
}

pub struct Dropout {
    p: f32,
    training: bool,
}

impl Dropout {
    pub fn new(p: f32) -> Self {
        assert!(p >= 0.0 && p <= 1.0, "Dropout probability must be in [0, 1]");
        Self {
            p,
            training: true,
        }
    }

    pub fn eval(&mut self) {
        self.training = false;
    }

    pub fn train(&mut self) {
        self.training = true;
    }
}

impl Module for Dropout {
    fn forward(&self, input: &Tensor) -> Tensor {
        if !self.training || self.p == 0.0 {
            return input.clone();
        }

        let p_keep = 1.0 - self.p;
        
        input.map(move |_, x| {
            if rand::random::<f32>() < p_keep {
                x / p_keep
            } else {
                0.0
            }
        })
    }

    fn name(&self) -> String {
        format!("Dropout(p={})", self.p)
    }
}

pub struct LayerNorm {
    normalized_shape: Vec<usize>,
    weight: Option<Tensor>,
    bias: Option<Tensor>,
    eps: f32,
}

impl LayerNorm {
    pub fn new(normalized_shape: Vec<usize>) -> Self {
        let weight = Some(Tensor::ones(normalized_shape.clone()).unwrap());
        let bias = Some(Tensor::zeros(normalized_shape.clone()).unwrap());
        
        Self {
            normalized_shape,
            weight,
            bias,
            eps: 1e-5,
        }
    }

    pub fn eps(mut self, eps: f32) -> Self {
        self.eps = eps;
        self
    }
}

impl Module for LayerNorm {
    fn forward(&self, input: &Tensor) -> Tensor {
        let shape = input.shape();
        let ndim = shape.len();
        let norm_ndim = self.normalized_shape.len();
        
        if norm_ndim > ndim {
            panic!("LayerNorm normalized_shape {:?} exceeds input dimensions {}", self.normalized_shape, ndim);
        }

        let inner_size: usize = shape[ndim - norm_ndim..].iter().product();
        let outer_size: usize = shape[..ndim - norm_ndim].iter().product();

        let input_data = input.data();
        let mut result = Vec::with_capacity(input_data.len());
        let n = inner_size as f32;

        let weight = self.weight.as_ref();
        let bias = self.bias.as_ref();
        let eps = self.eps;

        for outer_idx in 0..outer_size {
            let base = outer_idx * inner_size;
            
            let mut mean = 0.0f32;
            for inner_idx in 0..inner_size {
                mean += input_data[base + inner_idx];
            }
            mean /= n;

            let mut variance = 0.0f32;
            for inner_idx in 0..inner_size {
                let diff = input_data[base + inner_idx] - mean;
                variance += diff * diff;
            }
            variance /= n;

            let std = (variance + eps).sqrt();
            
            for inner_idx in 0..inner_size {
                let mut val = (input_data[base + inner_idx] - mean) / std;
                if let Some(w) = weight {
                    val *= w[[inner_idx]];
                }
                if let Some(b) = bias {
                    val += b[[inner_idx]];
                }
                result.push(val);
            }
        }

        Tensor::build(result, shape.to_vec()).unwrap()
    }

    fn parameters(&self) -> Vec<Tensor> {
        let mut params = Vec::new();
        if let Some(ref w) = self.weight {
            params.push(w.clone());
        }
        if let Some(ref b) = self.bias {
            params.push(b.clone());
        }
        params
    }

    fn named_parameters(&self) -> HashMap<String, Tensor> {
        let mut params = HashMap::new();
        if let Some(ref w) = self.weight {
            params.insert("weight".to_string(), w.clone());
        }
        if let Some(ref b) = self.bias {
            params.insert("bias".to_string(), b.clone());
        }
        params
    }

    fn name(&self) -> String {
        format!("LayerNorm({:?})", self.normalized_shape)
    }
}

pub struct ReLULayer;

impl ReLULayer {
    pub fn new() -> Self {
        Self
    }
}

impl Default for ReLULayer {
    fn default() -> Self {
        Self::new()
    }
}

impl Module for ReLULayer {
    fn forward(&self, input: &Tensor) -> Tensor {
        input.map(|_, x| x.max(0.0))
    }

    fn name(&self) -> String {
        "ReLU".to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_linear_forward() {
        let linear = Linear::new(4, 2);
        let input = Tensor::build(vec![1.0, 2.0, 3.0, 4.0], vec![4]).unwrap();
        let output = linear.forward(&input);
        
        assert_eq!(output.shape(), &vec![2]);
        assert_eq!(output.data().len(), 2);
    }

    #[test]
    fn test_linear_with_bias() {
        let linear = Linear::new(3, 2);
        let params = linear.parameters();
        assert_eq!(params.len(), 2);
    }

    #[test]
    fn test_linear_no_bias() {
        let linear = Linear::new_no_bias(3, 2);
        let params = linear.parameters();
        assert_eq!(params.len(), 1);
    }

    #[test]
    fn test_linear_2d_input() {
        let linear = Linear::new(4, 2);
        let input = Tensor::build(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], vec![2, 4]).unwrap();
        let output = linear.forward(&input);
        
        assert_eq!(output.shape(), &vec![2, 2]);
    }

    #[test]
    fn test_dropout_eval() {
        let mut dropout = Dropout::new(0.5);
        dropout.eval();
        
        let input = Tensor::build(vec![1.0, 2.0, 3.0], vec![3]).unwrap();
        let output = dropout.forward(&input);
        
        assert_eq!(output.data(), input.data());
    }

    #[test]
    fn test_layer_norm_1d() {
        let ln = LayerNorm::new(vec![4]);
        let input = Tensor::build(vec![1.0, 2.0, 3.0, 4.0], vec![4]).unwrap();
        let output = ln.forward(&input);
        
        assert_eq!(output.shape(), &vec![4]);
    }

    #[test]
    fn test_layer_norm_2d() {
        let ln = LayerNorm::new(vec![3]);
        let input = Tensor::build(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], vec![2, 3]).unwrap();
        let output = ln.forward(&input);
        
        assert_eq!(output.shape(), &vec![2, 3]);
    }
}
