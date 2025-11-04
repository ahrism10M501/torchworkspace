import numpy as np
import abc

class ActivationFn(abc.ABC):
    @abc.abstractmethod
    def forward(self, inputs):
        pass
    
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
        self.outputs = np.exp(inputs)/np.sum(np.exp(inputs))