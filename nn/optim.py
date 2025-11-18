import abc
import numpy as np

class Optimizer(abc.ABC):
    def __init__(self, params, lr):
        self.params = params
        self.lr = lr
    
    @abc.abstractmethod
    def step(self):
        pass
    
    @abc.abstractmethod
    def zero_grad(self):
        pass

class SGD(Optimizer):
    def __init__(self, params, lr):
        super().__init__(params, lr)
    
    def step(self):
        for layer in self.params:
            if hasattr(layer, 'weights'):
                layer.weights -= self.lr * layer.dweights
            if hasattr(layer, 'bias'):
                layer.bias -= self.lr * layer.dbiases
    
    def zero_grad(self):
        for layer in self.params:
            if hasattr(layer, 'dweights'):
                layer.dweights = np.zeros_like(layer.weights)
            if hasattr(layer, 'dbiases'):
                layer.dbiases = np.zeros_like(layer.bias)
                
class momentum(Optimizer):
    def __init__(self, params, lr, momentum):
        super().__init__(params, lr)
        self.momentum = momentum
        self.velocities = {}
        self._init_vel()
        
    def _init_vel(self):
        for i, layer in enumerate(self.params):
            self.velocities[i] = {}
            if hasattr(layer, 'weights'):
                self.velocities[i]['weights'] = np.zeros_like(layer.weights)
            if hasattr(layer, 'bias'):
                self.velocities[i]['bias'] = np.zeros_like(layer.weights)
        
    def step(self):
        for i, layer in enumerate(self.params):
            if hasattr(layer, 'weights'):
                vel = self.velocities[i]['weights']
                vel = self.momentum * vel + self.lr * layer.dweights
                
                self.velocities[i]['weights'] = vel
                
                layer.weights -= vel
                
            if hasattr(layer, 'bias'):
                vel = self.velocities[i]['bias']
                vel = self.momentum * vel + self.lr * layer.dbiases
                
                self.velocities[i]['bias'] = vel
                
                layer.bias -= vel

    def zero_grad(self):
        for layer in self.params:
            if hasattr(layer, 'dweights'):
                layer.dweights = np.zeros_like(layer.weights)
            if hasattr(layer, 'dbiases'):
                layer.dbiases = np.zeros_like(layer.bias)