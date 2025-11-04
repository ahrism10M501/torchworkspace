import numpy as np

np.random.seed(2025)

inputs = [[1, 2, 3, 2.5],
          [2.0, 5.0, -1.0, 2.0],
          [-1.5, 2.7, 3.3, -0.8]]

class Layer_Dense:
    def __init__(self, input_size, output_size, bias=True):
        self.weights = np.random.randn(input_size, output_size)
        if bias:
            self.bias = np.zeros((1, output_size))
        
    def forward(self, inputs):
        self.output = np.dot(inputs, self.weights) + self.bias
        return self.output
    
layer1 = Layer_Dense(4, 5)
layer2 = Layer_Dense(5, 2)
layer1.forward(inputs)
layer2.forward(layer1.output)
print(layer2.output)