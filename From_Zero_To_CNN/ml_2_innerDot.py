inputs = [1, 2, 3, 2.5] # 입력층

# 은닉층 3x4의 행렬이 되었습니다.
weights = [[0.2, 0.8, -0.5, 1.0],
			[0.5, -0.91, 0.26, -0.5],
			[-0.26, -0.27, 0.17, 0.87]]

biases = [2, 3, 0.5]

outputs = []
for weight, bias in zip(weights, biases ):
	output = 0
	for i, w in zip(inputs, weight):
		output += i*w
	output += bias
	outputs.append(output)
	
print(outputs)