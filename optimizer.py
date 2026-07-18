
from typing import List, Dict
from tensor import Tensor
import numpy as np

class SGD:
    def __init__(self, params: List[Tensor], lr: float = 0.01, momentum: float = 0.0, nesterov: bool = False):
        if not isinstance(params, list) or not all(isinstance(p, Tensor) for p in params):
            raise TypeError("`params` must be a list of `Tensor` objects")
        if momentum < 0.0:
            raise ValueError("momentum must be >= 0.0")
        if nesterov and momentum == 0.0:
            raise ValueError("Nesterov requires momentum > 0.0")

        self.params = params
        self.lr = float(lr)
        self.momentum = float(momentum)
        self.nesterov = bool(nesterov)
        self._velocity: Dict[int, np.ndarray] = {}

    def step(self):
        for p in self.params:
            if p.grad is None:
                continue
            g = p.grad.astype(p.data.dtype)
            if self.momentum > 0.0:
                vid = id(p)
                v = self._velocity.get(vid)
                if v is None:
                    v = np.zeros_like(p.data)
                v = self.momentum * v + g
                self._velocity[vid] = v
                if self.nesterov:
                    update = self.momentum * v + g
                else:
                    update = v
                p.data -= self.lr * update
            else:
                p.data -= self.lr * g

    def zero_grad(self):
        for p in self.params:
            if p.grad is None:
                continue
            p.grad[:] = 0.0


class Adam:
    def __init__(
        self,
        params: List[Tensor],
        lr: float = 1e-3,
        betas = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
        amsgrad: bool = False,
    ):
        if not isinstance(params, list) or not all(isinstance(p, Tensor) for p in params):
            raise TypeError("`params` must be a list of `Tensor` objects")
        b1, b2 = betas
        if not (0.0 <= b1 < 1.0 and 0.0 <= b2 < 1.0):
            raise ValueError("betas must be in [0, 1)")
        if eps <= 0.0:
            raise ValueError("eps must be > 0")
        if weight_decay < 0.0:
            raise ValueError("weight_decay must be >= 0")

        self.params = params
        self.lr = float(lr)
        self.b1 = float(b1)
        self.b2 = float(b2)
        self.eps = float(eps)
        self.weight_decay = float(weight_decay)
        self.amsgrad = bool(amsgrad)

        self._m: Dict[int, np.ndarray] = {}
        self._v: Dict[int, np.ndarray] = {}
        self._vhat: Dict[int, np.ndarray] = {}
        self._t: int = 0 

    def step(self):
        self._t += 1
        b1t = 1.0 - self.b1 ** self._t 
        b2t = 1.0 - self.b2 ** self._t 

        for p in self.params:
            if p.grad is None:
                continue
            g = p.grad.astype(p.data.dtype)
            if self.weight_decay > 0.0:
                g = g + self.weight_decay * p.data

            pid = id(p)

            m = self._m.get(pid)
            v = self._v.get(pid)
            if m is None:
                m = np.zeros_like(p.data)
                v = np.zeros_like(p.data)

            m = self.b1 * m + (1.0 - self.b1) * g
            v = self.b2 * v + (1.0 - self.b2) * (g * g)

            self._m[pid] = m
            self._v[pid] = v

            if self.amsgrad:
                vhat = self._vhat.get(pid)
                if vhat is None:
                    vhat = np.zeros_like(p.data)
                vhat = np.maximum(vhat, v)
                self._vhat[pid] = vhat
                denom = np.sqrt(vhat) + self.eps
                m_hat = m / b1t
                step = m_hat / denom
            else:
                m_hat = m / b1t
                v_hat = v / b2t
                step = m_hat / (np.sqrt(v_hat) + self.eps)

            p.data -= self.lr * step

    def zero_grad(self):
        for p in self.params:
            if p.grad is None:
                continue
            p.grad[:] = 0.0
