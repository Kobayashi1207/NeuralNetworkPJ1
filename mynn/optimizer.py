from abc import abstractmethod
import numpy as np


class Optimizer:
    def __init__(self, init_lr, model) -> None:
        self.init_lr = init_lr
        self.model = model

    @abstractmethod
    def step(self):
        pass


class SGD(Optimizer):
    def __init__(self, init_lr, model):
        super().__init__(init_lr, model)

    def step(self):
        for layer in self.model.layers:
            if layer.optimizable:
                for key in layer.params.keys():
                    if layer.weight_decay and key == 'W':
                        layer.params[key] *= (1 - self.init_lr * layer.weight_decay_lambda)
                    layer.params[key] -= self.init_lr * layer.grads[key]


class MomentGD(Optimizer):
    """Momentum gradient descent: v = mu*v - lr*g, theta += v."""
    def __init__(self, init_lr, model, mu=0.9):
        super().__init__(init_lr, model)
        self.mu = mu
        self.velocity = {}
        for li, layer in enumerate(self.model.layers):
            if layer.optimizable:
                for key, value in layer.params.items():
                    self.velocity[(li, key)] = np.zeros_like(value)

    def step(self):
        for li, layer in enumerate(self.model.layers):
            if layer.optimizable:
                for key in layer.params.keys():
                    grad = layer.grads[key]
                    if layer.weight_decay and key == 'W':
                        grad = grad + layer.weight_decay_lambda * layer.params[key]
                    self.velocity[(li, key)] = self.mu * self.velocity[(li, key)] - self.init_lr * grad
                    layer.params[key] += self.velocity[(li, key)]
