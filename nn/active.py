import abc
import numpy as np

class ActivationFn(abc.ABC):
    @abc.abstractmethod
    def forward(self, inputs): pass
    @abc.abstractmethod
    def backward(self, dvalues): pass
    
class ReLU(ActivationFn):
    def forward(self, inputs):
        self.inputs = inputs
        self.output = np.maximum(0, inputs)
        
    def backward(self, dvalues):
        self.dinputs = dvalues.copy()
        self.dinputs[self.inputs <= 0] = 0 # ReLU의 미분은 0보다 작거나 같으면 0이고 크면 1이다.
        
class Sigmoid(ActivationFn):
    def forward(self, inputs):
        self.output = 1 / (1 + np.exp(-inputs))
    
    def backward(self, dvalues):
        grad = self.output * (1 - self.output)
        self.dinputs = dvalues * grad
        
class Tanh(ActivationFn):
    def forward(self, inputs):
        self.outputs = (np.exp(inputs) - np.exp(-inputs)) / (np.exp(inputs) + np.exp(-inputs))
        
    def backward(self, dvalues): pass

class Softmax(ActivationFn):
    def forward(self, inputs):
        exp_values = np.exp(inputs-np.max(inputs, axis=1, keepdims=True))
        self.output = exp_values / np.sum(exp_values, axis=1, keepdims=True)
        
    def backward(self, dvalues): pass