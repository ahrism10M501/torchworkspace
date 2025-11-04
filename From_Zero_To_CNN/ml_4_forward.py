import numpy as np

inputs = [1, 2, 3, 2.5] # 입력층 1x4

# 은닉층 3x4
weights = [[0.2, 0.8, -0.5, 1.0],
			[0.5, -0.91, 0.26, -0.5],
			[-0.26, -0.27, 0.17, 0.87]]

biases = [2, 3, 0.5]

# outputs = np.dot(inputs, weights) + biases
"""
outputs = np.dot(inputs, weights) + biases
ValueError: shapes (4,) and (3,4) not aligned: 4 (dim 0) != 3 (dim 0)
"""
# outputs = np.dot(inputs, np.transpose(weights)) + biases
outputs = np.dot(weights, inputs) + biases
print(outputs)