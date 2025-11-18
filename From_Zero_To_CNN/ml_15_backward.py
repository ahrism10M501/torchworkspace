import numpy as np
import abc
np.random.seed(2025)

# Making datasets
def make_spiral(N_points=100, N_classes=3, noise=0.5):
    X = np.zeros((N_points * N_classes, 2))
    y = np.zeros(N_points * N_classes, dtype='uint8')

    for j in range(N_classes):
        ix = range(N_points * j, N_points * (j + 1))
        r = np.linspace(0.0, 1, N_points) 
        t = np.linspace(j * 4, (j + 1) * 4, N_points) + np.random.randn(N_points) * noise
        
        X[ix] = np.c_[r * np.sin(t), r * np.cos(t)]
        y[ix] = j
        
    return X, y

# Making Neural Parameters
class Layer_Dense:
    def __init__(self, input_size, output_size, bias=True):
        self.weights = np.random.randn(input_size, output_size)
        if bias:
            self.bias = np.zeros((1, output_size))
        else:
            self.bias = 0
        
    def forward(self, inputs):
        self.inputs = inputs
        self.output = np.dot(inputs, self.weights) + self.bias
        return self.output
    
    def backward(self, dvalues):
        self.dweights = self.inputs.T @ dvalues
        self.dbiases = np.sum(dvalues, axis=0, keepdims=True)
        self.dinputs = dvalues @ self.weights.T

# Implementing activation functions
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

# Implementing loss functions
class LossFn(abc.ABC):
    @abc.abstractmethod
    def forward(self, inputs, labels) -> np.ndarray: pass
    
    @abc.abstractmethod
    def backward(self, inputs, labels):
        if self.data_loss is None:
            raise ValueError("Loss must call calculate() before backward")
        pass
        
    def calculate(self, output, y):
        sample_losses = self.forward(output, y)
        self.data_loss = np.mean(sample_losses)
        return self.data_loss
        
class BCELoss(LossFn):
    def forward(self, inputs, labels):
        epsilon = 1e-12
        inputs = np.clip(inputs, epsilon, 1.0 - epsilon)
        
        term1 = labels* np.log(inputs)
        term2 = (1-labels)* np.log(1-inputs)
        
        loss_total = -(term1 + term2)
        return loss_total.flatten()
    
    def backward(self, inputs, labels):
        pass
    
class MSELoss(LossFn):
    def forward(self, inputs, labels):
        return np.square(inputs-labels).flatten()
    
    def backward(self, inputs, labels):
        pass
        
class RMSELoss(LossFn):
    def forward(self, inputs, labels):
        mse_loss = MSELoss()
        return np.sqrt(mse_loss.forward(inputs, labels)).flatten()
    
    def backward(self, inputs, labels):
        pass
        
class CrossEntropyLoss(LossFn):
    def forward(self, inputs, labels):
        samples = len(inputs)
        max_logit = np.max(inputs, axis=1, keepdims=True)
        
        log_sum_exp = max_logit + np.log(np.sum(np.exp(inputs - max_logit), axis=1, keepdims=True))
        log_softmax = inputs - log_sum_exp
        
        if len(labels.shape) == 1:
            correct_logit = log_softmax[range(samples), labels]
        elif len(labels.shape) == 2:
            correct_logit = np.sum(log_softmax*labels, axis=1)
        else: raise
        
        negative_log_likelihoods = -correct_logit
        return negative_log_likelihoods.flatten()
    
    def backward(self, inputs, labels):
        samples = len(inputs)
        if len(labels.shape) == 1:
            Y = np.zeros_like(inputs)
            Y[range(samples), labels] = 1
        else:
            Y = labels
        
        self.dinputs = inputs - Y
        self.dinputs = self.dinputs / samples

# Implementing optimizers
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

# Let's training

X, y = make_spiral(100, 3)

print(X.shape, y.shape)

layer1 = Layer_Dense(2, 64)
ReLU1 = ReLU()
layer2 = Layer_Dense(64, 128)
ReLU2 = ReLU()
layer3 = Layer_Dense(128, 3)
softmax1 = Softmax()
lossFn = CrossEntropyLoss()
optimizer = SGD(params=[layer1, layer2, layer3], lr=1e-4)

epochs = 10000
best_loss = float('inf')

for epoch in range(epochs):
    layer1.forward(X)
    ReLU1.forward(layer1.output)
    layer2.forward(ReLU1.output)
    ReLU2.forward(layer2.output)
    layer3.forward(ReLU2.output)
    
    loss = lossFn.calculate(layer3.output, y)
    
    softmax1.forward(layer3.output)
    pred = np.argmax(softmax1.output, axis=1)
    acc = np.mean(pred == y)
    
    optimizer.zero_grad()
    
    lossFn.backward(softmax1.output, y)
    layer3.backward(lossFn.dinputs)
    ReLU2.backward(layer3.dinputs)
    layer2.backward(ReLU2.dinputs)
    ReLU1.backward(layer2.dinputs)
    layer1.backward(ReLU1.dinputs)
    
    optimizer.step()
    
    if epoch % 1000 == 0:
        print(f"Epoch: {epoch}, Loss: {loss:.4f}, Accuracy: {acc:.4f}")

print(f"\n최종 Loss: {loss:.4f}, 최종 Accuracy: {acc:.4f}")

import matplotlib.pyplot as plt

h = 0.02
x_min, x_max = X[:, 0].min() - 0.5, X[:, 0].max() + 0.5
y_min, y_max = X[:, 1].min() - 0.5, X[:, 1].max() + 0.5

xx, yy = np.meshgrid(np.arange(x_min, x_max, h),
                     np.arange(y_min, y_max, h))

grid_points = np.c_[xx.ravel(), yy.ravel()]

layer1.forward(grid_points)
ReLU1.forward(layer1.output)
layer2.forward(ReLU1.output)
softmax1.forward(layer2.output)

Z = np.argmax(softmax1.output, axis=1)
Z = Z.reshape(xx.shape)

plt.figure(figsize=(10, 7))
plt.contourf(xx, yy, Z, cmap='Spectral', alpha=0.8)

plt.scatter(X[:, 0], X[:, 1], c=y, s=40, cmap='Spectral', edgecolors='k')

plt.title("Neural Network Decision Boundary")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.show()