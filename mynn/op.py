from abc import abstractmethod
import numpy as np


class Layer:
    def __init__(self) -> None:
        self.optimizable = True

    @abstractmethod
    def forward(self, *args, **kwargs):
        pass

    @abstractmethod
    def backward(self, *args, **kwargs):
        pass


class Linear(Layer):
    """Fully-connected layer: Y = XW + b."""
    def __init__(self, in_dim, out_dim, initialize_method=None,
                 weight_decay=False, weight_decay_lambda=1e-8) -> None:
        super().__init__()
        if initialize_method is None:
            # He initialization works well with ReLU and is much stabler than N(0,1).
            scale = np.sqrt(2.0 / in_dim)
            self.W = np.random.randn(in_dim, out_dim) * scale
            self.b = np.zeros((1, out_dim), dtype=np.float64)
        else:
            self.W = initialize_method(size=(in_dim, out_dim))
            self.b = initialize_method(size=(1, out_dim))

        self.params = {'W': self.W, 'b': self.b}
        self.grads = {'W': np.zeros_like(self.W), 'b': np.zeros_like(self.b)}
        self.input = None
        self.weight_decay = weight_decay
        self.weight_decay_lambda = weight_decay_lambda

    def __call__(self, X) -> np.ndarray:
        return self.forward(X)

    def forward(self, X):
        self.input = X
        return X @ self.params['W'] + self.params['b']

    def backward(self, grad: np.ndarray):
        assert self.input is not None, 'Linear.forward must be called before backward.'
        # grad from MultiCrossEntropyLoss is already averaged by batch size.
        self.grads['W'] = self.input.T @ grad
        self.grads['b'] = np.sum(grad, axis=0, keepdims=True)
        return grad @ self.params['W'].T

    def clear_grad(self):
        self.grads = {'W': np.zeros_like(self.params['W']), 'b': np.zeros_like(self.params['b'])}


class conv2D(Layer):
    """Naive NumPy 2D convolution layer.

    Input:  X with shape [N, C_in, H, W]
    Weight: W with shape [C_out, C_in, K, K]
    Bias:   b with shape [1, C_out, 1, 1]
    Output: Y with shape [N, C_out, H_out, W_out]
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0,
                 initialize_method=None, weight_decay=False, weight_decay_lambda=1e-8) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size if isinstance(kernel_size, int) else kernel_size[0]
        self.stride = stride
        self.padding = padding
        fan_in = in_channels * self.kernel_size * self.kernel_size
        if initialize_method is None:
            self.W = np.random.randn(out_channels, in_channels, self.kernel_size, self.kernel_size) * np.sqrt(2.0 / fan_in)
            self.b = np.zeros((1, out_channels, 1, 1), dtype=np.float64)
        else:
            self.W = initialize_method(size=(out_channels, in_channels, self.kernel_size, self.kernel_size))
            self.b = initialize_method(size=(1, out_channels, 1, 1))
        self.params = {'W': self.W, 'b': self.b}
        self.grads = {'W': np.zeros_like(self.W), 'b': np.zeros_like(self.b)}
        self.input = None
        self.input_padded = None
        self.weight_decay = weight_decay
        self.weight_decay_lambda = weight_decay_lambda

    def __call__(self, X) -> np.ndarray:
        return self.forward(X)

    def _pad(self, X):
        if self.padding == 0:
            return X
        return np.pad(X, ((0, 0), (0, 0), (self.padding, self.padding), (self.padding, self.padding)), mode='constant')

    def forward(self, X):
        assert X.ndim == 4, 'conv2D expects input shape [N, C, H, W].'
        N, C, H, W = X.shape
        assert C == self.in_channels
        K, S = self.kernel_size, self.stride
        X_pad = self._pad(X)
        H_pad, W_pad = X_pad.shape[2], X_pad.shape[3]
        H_out = (H_pad - K) // S + 1
        W_out = (W_pad - K) // S + 1
        out = np.zeros((N, self.out_channels, H_out, W_out), dtype=X.dtype)

        for i in range(H_out):
            h0 = i * S
            h1 = h0 + K
            for j in range(W_out):
                w0 = j * S
                w1 = w0 + K
                window = X_pad[:, :, h0:h1, w0:w1]  # [N, C, K, K]
                out[:, :, i, j] = np.tensordot(window, self.params['W'], axes=([1, 2, 3], [1, 2, 3]))
        out += self.params['b']
        self.input = X
        self.input_padded = X_pad
        return out

    def backward(self, grads):
        assert self.input is not None, 'conv2D.forward must be called before backward.'
        X_pad = self.input_padded
        N, C, H_pad, W_pad = X_pad.shape
        K, S = self.kernel_size, self.stride
        _, _, H_out, W_out = grads.shape

        dX_pad = np.zeros_like(X_pad)
        dW = np.zeros_like(self.params['W'])
        db = np.sum(grads, axis=(0, 2, 3), keepdims=True).transpose(0, 1, 2, 3)

        for i in range(H_out):
            h0 = i * S
            h1 = h0 + K
            for j in range(W_out):
                w0 = j * S
                w1 = w0 + K
                window = X_pad[:, :, h0:h1, w0:w1]
                # dW[oc] += sum_n grad[n, oc, i, j] * window[n]
                dW += np.tensordot(grads[:, :, i, j], window, axes=([0], [0]))
                # dX += sum_oc grad[n, oc, i, j] * W[oc]
                dX_pad[:, :, h0:h1, w0:w1] += np.tensordot(grads[:, :, i, j], self.params['W'], axes=([1], [0]))

        # grads from the loss are already averaged by batch size.
        self.grads['W'] = dW
        self.grads['b'] = db
        if self.padding == 0:
            return dX_pad
        p = self.padding
        return dX_pad[:, :, p:-p, p:-p]

    def clear_grad(self):
        self.grads = {'W': np.zeros_like(self.params['W']), 'b': np.zeros_like(self.params['b'])}


class MaxPool2D(Layer):
    """2D max pooling for CNN downsampling."""
    def __init__(self, kernel_size=2, stride=2) -> None:
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = stride
        self.input = None
        self.argmax = None
        self.optimizable = False

    def __call__(self, X):
        return self.forward(X)

    def forward(self, X):
        N, C, H, W = X.shape
        K, S = self.kernel_size, self.stride
        H_out = (H - K) // S + 1
        W_out = (W - K) // S + 1
        out = np.zeros((N, C, H_out, W_out), dtype=X.dtype)
        self.argmax = {}
        for i in range(H_out):
            h0, h1 = i * S, i * S + K
            for j in range(W_out):
                w0, w1 = j * S, j * S + K
                window = X[:, :, h0:h1, w0:w1]
                flat = window.reshape(N, C, -1)
                out[:, :, i, j] = np.max(flat, axis=2)
                self.argmax[(i, j)] = np.argmax(flat, axis=2)
        self.input = X
        return out

    def backward(self, grads):
        N, C, H, W = self.input.shape
        K, S = self.kernel_size, self.stride
        _, _, H_out, W_out = grads.shape
        dX = np.zeros_like(self.input)
        for i in range(H_out):
            h0, h1 = i * S, i * S + K
            for j in range(W_out):
                w0, w1 = j * S, j * S + K
                idx = self.argmax[(i, j)]
                for n in range(N):
                    for c in range(C):
                        r = idx[n, c] // K
                        col = idx[n, c] % K
                        dX[n, c, h0 + r, w0 + col] += grads[n, c, i, j]
        return dX


class Flatten(Layer):
    def __init__(self) -> None:
        super().__init__()
        self.input_shape = None
        self.optimizable = False

    def __call__(self, X):
        return self.forward(X)

    def forward(self, X):
        self.input_shape = X.shape
        return X.reshape(X.shape[0], -1)

    def backward(self, grads):
        return grads.reshape(self.input_shape)


class Dropout(Layer):
    """Inverted dropout. Used as optional regularization."""
    def __init__(self, p=0.5) -> None:
        super().__init__()
        self.p = p
        self.training = True
        self.mask = None
        self.optimizable = False

    def __call__(self, X):
        return self.forward(X)

    def forward(self, X):
        if (not self.training) or self.p <= 0:
            return X
        keep_prob = 1.0 - self.p
        self.mask = (np.random.rand(*X.shape) < keep_prob) / keep_prob
        return X * self.mask

    def backward(self, grads):
        if (not self.training) or self.p <= 0:
            return grads
        return grads * self.mask


class ReLU(Layer):
    def __init__(self) -> None:
        super().__init__()
        self.input = None
        self.optimizable = False

    def __call__(self, X):
        return self.forward(X)

    def forward(self, X):
        self.input = X
        return np.maximum(0, X)

    def backward(self, grads):
        assert self.input.shape == grads.shape
        return grads * (self.input > 0)


class MultiCrossEntropyLoss(Layer):
    """Softmax + multi-class cross entropy.

    The backward method calls model.backward, matching the starter Runner design.
    """
    def __init__(self, model=None, max_classes=10) -> None:
        super().__init__()
        self.model = model
        self.max_classes = max_classes
        self.has_softmax = True
        self.predicts = None
        self.labels = None
        self.probs = None
        self.grads = None
        self.optimizable = False

    def __call__(self, predicts, labels):
        return self.forward(predicts, labels)

    def forward(self, predicts, labels):
        labels = labels.astype(np.int64)
        self.predicts = predicts
        self.labels = labels
        N = predicts.shape[0]
        if self.has_softmax:
            self.probs = softmax(predicts)
            chosen = self.probs[np.arange(N), labels]
            loss = -np.mean(np.log(chosen + 1e-12))
        else:
            # Expects predicts to be probabilities if softmax is disabled.
            self.probs = predicts
            chosen = predicts[np.arange(N), labels]
            loss = -np.mean(np.log(chosen + 1e-12))
        return float(loss)

    def backward(self):
        N = self.predicts.shape[0]
        self.grads = self.probs.copy()
        self.grads[np.arange(N), self.labels] -= 1.0
        # Cross-entropy gradient is averaged here; layer grads also average their parameter grads.
        self.grads /= N
        if self.model is not None:
            self.model.backward(self.grads)
        return self.grads

    def cancel_soft_max(self):
        self.has_softmax = False
        return self


class L2Regularization(Layer):
    pass


def softmax(X):
    x_max = np.max(X, axis=1, keepdims=True)
    x_exp = np.exp(X - x_max)
    partition = np.sum(x_exp, axis=1, keepdims=True)
    return x_exp / partition
