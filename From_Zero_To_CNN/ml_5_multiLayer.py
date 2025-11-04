import numpy as np

inputs = [[1, 2, 3, 2.5],
          [2.0, 5.0, -1.0, 2.0],
          [-1.5, 2.7, 3.3, -0.8]] # 입력층 3x4

# 은닉층 3x4
weights = [[0.2, 0.8, -0.5, 1.0],
			[0.5, -0.91, 0.26, -0.5],
			[-0.26, -0.27, 0.17, 0.87]]
biases = [2, 3, 0.5]

layer1_outputs = np.dot(weights, np.transpose(inputs)) + biases # 3x3 출력

weights2 = [[0.48789064, 0.24623084, 0.86051531, 0.31557652],
       [0.59714474, 0.58694089, 0.5176955 , 0.42377769],
       [0.46649698, 0.57938212, 0.98543915, 0.31784067]] # 3x4

biases2 = [-1, 2, -0.5, 1.5]

layer2_output = np.dot(layer1_outputs, weights2) + biases2 # 내적 결과 3x4가 되므로, 더하는 벡터도 4의 크기를 가져야한다

print(layer2_output)