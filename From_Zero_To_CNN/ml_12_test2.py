import numpy as np
import abc

from ml_9_makeData import make_spiral

np.random.seed(2025)

class ActivationFn(abc.ABC):
    @abc.abstractmethod
    def forward(self, inputs): pass
    
class ReLU(ActivationFn):
    def forward(self, inputs):
        self.output = np.maximum(0, inputs)
        
class Sigmoid(ActivationFn):
    def forward(self, inputs):
        self.output = 1 / (1 + np.exp(-inputs))
        
class Tanh(ActivationFn):
    def forward(self, inputs):
        self.outputs = (np.exp(inputs) - np.exp(-inputs)) / (np.exp(inputs) + np.exp(-inputs))

class Softmax(ActivationFn):
    def forward(self, inputs):
        exp_values = np.exp(inputs-np.max(inputs, axis=1, keepdims=True))
        self.output = exp_values / np.sum(exp_values, axis=1, keepdims=True)
        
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

layer1 = Layer_Dense(2, 3)
ReLU1 = ReLU()
layer2 = Layer_Dense(3, 3)
Softmax1 = Softmax()

layer1.forward(X)
ReLU1.forward(layer1.output)
layer2.forward(ReLU1.output)
Softmax1.forward(layer2.output)

print(Softmax1.output)