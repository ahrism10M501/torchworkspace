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
        else:
            self.bias = 0
        
    def forward(self, inputs):
        self.output = np.dot(inputs, self.weights) + self.bias
        return self.output
    
# 행렬의 각 요소를 순환하면서 0보다 작다면 0, 크다면 자신을 반환
# for i in data:
# 	output.append(max(0, i))
# 위 코드의 역할을 np.maximum 이 수행합니다.

# ReLU = lambda matrix: np.maximum(0, matrix)

class ReLU_Fn:
    def forward(self, matrix):
        self.output = np.maximum(0, matrix)

layer1 = Layer_Dense(4, 5)
layer2 = Layer_Dense(5, 2)
ReLU1 = ReLU_Fn()
layer1.forward(inputs)
ReLU1.forward(layer1.output)
layer2.forward(ReLU1.output)
print(layer2.output)