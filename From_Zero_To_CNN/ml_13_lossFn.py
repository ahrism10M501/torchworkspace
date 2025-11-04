import numpy as np
import abc

class LossFn(abc.ABC):
    @abc.abstractmethod
    def forward(self, inputs, labels) -> np.ndarray: pass
    
    def calculate(self, output, y):
        sample_losses = self.forward(output, y)
        data_loss = np.mean(sample_losses)
        return data_loss

class BCELoss(LossFn):
    def forward(self, inputs, labels):
        epsilon = 1e-12
        inputs = np.clip(inputs, epsilon, 1.0 - epsilon)
        
        term1 = labels* np.log(inputs)
        term2 = (1-labels)* np.log(1-inputs)
        
        loss_total = -(term1 + term2)
        return loss_total.flatten()
    
class MSELoss(LossFn):
    def forward(self, inputs, labels):
        return np.square(inputs-labels).flatten()
        
class RMSELoss(LossFn):
    def forward(self, inputs, labels):
        mse_loss = MSELoss()
        return np.sqrt(mse_loss.forward(inputs, labels)).flatten()
        
class CCELoss(LossFn):
    def forward(self, inputs, labels):
        samples = len(inputs)
        pred_clip = np.clip(inputs, 1e-7, 1-1e-7)
        
        if len(labels.shape) == 1:
            correct_conf = pred_clip[range(samples), labels]
        elif len(labels.shape) == 2:
            correct_conf = np.sum(pred_clip*labels, axis=1)
        else: raise
        
        negative_log_likelihoods = -correct_conf
        return negative_log_likelihoods
        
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