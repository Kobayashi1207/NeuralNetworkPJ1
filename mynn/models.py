from .op import *
import pickle


class SequentialMixin:
    def __call__(self, X):
        return self.forward(X)

    def forward(self, X):
        outputs = X
        for layer in self.layers:
            outputs = layer(outputs)
        return outputs

    def backward(self, loss_grad):
        grads = loss_grad
        for layer in reversed(self.layers):
            grads = layer.backward(grads)
        return grads

    def train(self):
        for layer in self.layers:
            if isinstance(layer, Dropout):
                layer.training = True

    def eval(self):
        for layer in self.layers:
            if isinstance(layer, Dropout):
                layer.training = False


class Model_MLP(SequentialMixin, Layer):
    """Baseline MLP for flattened MNIST images."""
    def __init__(self, size_list=None, act_func='ReLU', lambda_list=None, dropout_p=0.0):
        super().__init__()
        self.size_list = size_list
        self.act_func = act_func
        self.dropout_p = dropout_p
        self.layers = []
        if size_list is not None:
            for i in range(len(size_list) - 1):
                decay = False
                lam = 1e-8
                if lambda_list is not None:
                    decay = True
                    lam = lambda_list[i]
                self.layers.append(Linear(size_list[i], size_list[i + 1], weight_decay=decay, weight_decay_lambda=lam))
                if i < len(size_list) - 2:
                    if act_func == 'ReLU':
                        self.layers.append(ReLU())
                    else:
                        raise NotImplementedError('Only ReLU is implemented in this project code.')
                    if dropout_p > 0:
                        self.layers.append(Dropout(dropout_p))

    def save_model(self, save_path):
        param_list = {
            'type': 'Model_MLP',
            'size_list': self.size_list,
            'act_func': self.act_func,
            'dropout_p': self.dropout_p,
            'layers': []
        }
        for layer in self.layers:
            if layer.optimizable:
                param_list['layers'].append({
                    'class': layer.__class__.__name__,
                    'W': layer.params['W'],
                    'b': layer.params['b'],
                    'weight_decay': layer.weight_decay,
                    'lambda': layer.weight_decay_lambda
                })
        with open(save_path, 'wb') as f:
            pickle.dump(param_list, f)

    def load_model(self, save_path):
        with open(save_path, 'rb') as f:
            obj = pickle.load(f)
        # Compatibility with original starter-code save format.
        if isinstance(obj, list):
            self.size_list = obj[0]
            self.act_func = obj[1]
            self.dropout_p = 0.0
            self.__init__(self.size_list, self.act_func)
            trainable = [layer for layer in self.layers if layer.optimizable]
            for layer, param in zip(trainable, obj[2:]):
                layer.params['W'][...] = param['W']
                layer.params['b'][...] = param['b']
                layer.weight_decay = param.get('weight_decay', False)
                layer.weight_decay_lambda = param.get('lambda', 1e-8)
            return
        self.size_list = obj['size_list']
        self.act_func = obj.get('act_func', 'ReLU')
        self.dropout_p = obj.get('dropout_p', 0.0)
        self.__init__(self.size_list, self.act_func, dropout_p=self.dropout_p)
        trainable = [layer for layer in self.layers if layer.optimizable]
        for layer, param in zip(trainable, obj['layers']):
            layer.params['W'][...] = param['W']
            layer.params['b'][...] = param['b']
            layer.weight_decay = param.get('weight_decay', False)
            layer.weight_decay_lambda = param.get('lambda', 1e-8)


class Model_CNN(SequentialMixin, Layer):
    """Simple CNN for MNIST.

    Default architecture:
    Conv(1->8, 3x3, pad=1) - ReLU - MaxPool
    Conv(8->16, 3x3, pad=1) - ReLU - MaxPool
    Flatten - Linear(16*7*7 -> 128) - ReLU - Linear(128 -> 10)
    """
    def __init__(self, num_classes=10, lambda_list=None):
        super().__init__()
        if lambda_list is None:
            lambda_list = [1e-4, 1e-4, 1e-4, 1e-4]
        self.num_classes = num_classes
        self.lambda_list = lambda_list
        self.layers = [
            conv2D(1, 8, kernel_size=3, stride=1, padding=1, weight_decay=True, weight_decay_lambda=lambda_list[0]),
            ReLU(),
            MaxPool2D(kernel_size=2, stride=2),
            conv2D(8, 16, kernel_size=3, stride=1, padding=1, weight_decay=True, weight_decay_lambda=lambda_list[1]),
            ReLU(),
            MaxPool2D(kernel_size=2, stride=2),
            Flatten(),
            Linear(16 * 7 * 7, 128, weight_decay=True, weight_decay_lambda=lambda_list[2]),
            ReLU(),
            Linear(128, num_classes, weight_decay=True, weight_decay_lambda=lambda_list[3]),
        ]

    def save_model(self, save_path):
        param_list = {
            'type': 'Model_CNN',
            'num_classes': self.num_classes,
            'lambda_list': self.lambda_list,
            'layers': []
        }
        for layer in self.layers:
            if layer.optimizable:
                param_list['layers'].append({
                    'class': layer.__class__.__name__,
                    'W': layer.params['W'],
                    'b': layer.params['b'],
                    'weight_decay': layer.weight_decay,
                    'lambda': layer.weight_decay_lambda
                })
        with open(save_path, 'wb') as f:
            pickle.dump(param_list, f)

    def load_model(self, save_path):
        with open(save_path, 'rb') as f:
            obj = pickle.load(f)
        self.__init__(num_classes=obj.get('num_classes', 10), lambda_list=obj.get('lambda_list', None))
        trainable = [layer for layer in self.layers if layer.optimizable]
        for layer, param in zip(trainable, obj['layers']):
            layer.params['W'][...] = param['W']
            layer.params['b'][...] = param['b']
            layer.weight_decay = param.get('weight_decay', False)
            layer.weight_decay_lambda = param.get('lambda', 1e-8)
