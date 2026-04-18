use crate::module::Module;
use tensor::Tensor;
use std::collections::HashMap;

pub struct Sequential {
    layers: Vec<Box<dyn Module>>,
    names: Vec<String>,
}

impl Sequential {
    pub fn new() -> Self {
        Self {
            layers: Vec::new(),
            names: Vec::new(),
        }
    }

    pub fn add<M: Module + 'static>(mut self, name: impl Into<String>, layer: M) -> Self {
        self.names.push(name.into());
        self.layers.push(Box::new(layer));
        self
    }

    pub fn push<M: Module + 'static>(&mut self, layer: M) {
        self.layers.push(Box::new(layer));
        self.names.push(format!("layer_{}", self.layers.len()));
    }

    pub fn get(&self, name: &str) -> Option<&dyn Module> {
        let idx = self.names.iter().position(|n| n == name)?;
        Some(self.layers[idx].as_ref())
    }

    pub fn len(&self) -> usize {
        self.layers.len()
    }

    pub fn is_empty(&self) -> bool {
        self.layers.is_empty()
    }
}

impl Default for Sequential {
    fn default() -> Self {
        Self::new()
    }
}

impl Module for Sequential {
    fn forward(&self, input: &Tensor) -> Tensor {
        self.layers.iter().fold(input.clone(), |x, layer| {
            layer.forward(&x)
        })
    }

    fn parameters(&self) -> Vec<Tensor> {
        self.layers.iter()
            .flat_map(|layer| layer.parameters())
            .collect()
    }

    fn named_parameters(&self) -> HashMap<String, Tensor> {
        let mut result = HashMap::new();
        for (name, layer) in self.names.iter().zip(self.layers.iter()) {
            for (param_name, param) in layer.named_parameters() {
                result.insert(format!("{}.{}", name, param_name), param);
            }
        }
        result
    }

    fn name(&self) -> String {
        "Sequential".to_string()
    }
}

pub struct SequentialBuilder {
    layers: Vec<Box<dyn Module>>,
    names: Vec<String>,
}

impl SequentialBuilder {
    pub fn new() -> Self {
        Self {
            layers: Vec::new(),
            names: Vec::new(),
        }
    }

    pub fn layer<M: Module + 'static>(mut self, name: impl Into<String>, layer: M) -> Self {
        self.names.push(name.into());
        self.layers.push(Box::new(layer));
        self
    }

    pub fn linear(in_features: usize, out_features: usize) -> SequentialBuilder {
        let mut builder = Self::new();
        builder.names.push(format!("linear_{}", builder.layers.len()));
        builder.layers.push(Box::new(crate::layers::Linear::new(in_features, out_features)));
        builder
    }

    pub fn build(self) -> Sequential {
        Sequential {
            layers: self.layers,
            names: self.names,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_sequential_basic() {
        let model = Sequential::new()
            .add("linear1", crate::layers::Linear::new(4, 8))
            .add("linear2", crate::layers::Linear::new(8, 2));

        let input = Tensor::build(vec![1.0, 2.0, 3.0, 4.0], vec![4]).unwrap();
        let output = model.forward(&input);
        
        assert_eq!(output.shape(), &vec![2]);
    }

    #[test]
    fn test_sequential_builder() {
        let model = SequentialBuilder::linear(4, 8)
            .layer("linear_1", crate::layers::Linear::new(8, 2))
            .build();

        let input = Tensor::build(vec![1.0, 2.0, 3.0, 4.0], vec![4]).unwrap();
        let output = model.forward(&input);
        
        assert_eq!(output.shape(), &vec![2]);
    }

    #[test]
    fn test_sequential_parameters() {
        let model = Sequential::new()
            .add("linear1", crate::layers::Linear::new(4, 8))
            .add("linear2", crate::layers::Linear::new(8, 2));

        let params = model.parameters();
        assert_eq!(params.len(), 4);
    }

    #[test]
    fn test_sequential_named_parameters() {
        let model = Sequential::new()
            .add("fc1", crate::layers::Linear::new(4, 8));

        let named_params = model.named_parameters();
        assert!(named_params.contains_key("fc1.weight"));
        assert!(named_params.contains_key("fc1.bias"));
    }
}
