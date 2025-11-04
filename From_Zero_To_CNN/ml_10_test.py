import numpy as np
import ml_8_moreActivationFn as ActiveFn
from ml_9_makeData import make_spiral

np.random.seed(2025)

class Layer_Dense:
    def __init__(self, input_size, output_size, bias=True):
        self.weights = np.random.randn(input_size, output_size)
        if bias:
            self.bias = np.zeros((1, output_size))
        else:
            self.bias = 0
        
    def forward(self, inputs):
        self.output = np.dot(inputs, self.weights) + self.bias
        return self.output

X, y = make_spiral(100, 3)

print(X.shape, y.shape)

layer1 = Layer_Dense(2, 5)
ReLU1 = ActiveFn.ReLU()
layer2 = Layer_Dense(5, 3)

layer1.forward(X)
ReLU1.forward(layer1.output)
layer2.forward(ReLU1.output)
print(layer2.output)