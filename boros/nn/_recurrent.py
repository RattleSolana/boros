# SPDX-License-Identifier: Apache-2.0
"""Dense recurrent cells and sequences unrolled into the checked graph."""

import math
from warnings import warn

from boros_run.records import require
from .._graph import MAX_NODES, no_grad
from .._layout import MAX_CELLS
from ..data import integer, number
from ..tensor import Tensor, _join, _options, _random, _RNG, cat, zeros
from . import Module, Parameter
from . import functional as F


class _Recurrent(Module):
    """Shared gate layout and equations for one step or a whole sequence."""

    def __init__(self, input_size, hidden_size, bias, device, dtype, proj_size=0):
        super().__init__()
        _options(dtype, device)
        gates = {"RNN": 1, "GRU": 3, "LSTM": 4}[self._kind]
        self.input_size = integer("input size", input_size, 1, 4096)
        self.hidden_size = integer("hidden size", hidden_size, 1, 4096//gates)
        self._gate_size = gates * hidden_size
        require(type(bias) is bool, "bias must be boolean")
        self.bias = bias
        self._output_size = integer("projection size", proj_size, 0, hidden_size-1) or hidden_size

    def _initial(self, shape):
        bound = 1 / math.sqrt(self.hidden_size)
        return _random(shape, lambda: _RNG.uniform(-bound, bound))

    def reset_parameters(self):
        """Reinitialize the same leaves so existing optimizer references remain valid."""
        with no_grad():
            for parameter in self.parameters(recurse=False):
                parameter.copy_(self._initial(parameter.shape))

    def _weights(self, width, suffix):
        # Keep a flat set of public names in input, recurrent, bias, projection
        # order. Look up each parameter by name again on every forward call.
        g = self._gate_size
        shapes = [("weight_ih", (g, width)), ("weight_hh", (g, self._output_size))]
        if self.bias:
            shapes.extend([("bias_ih", (g,)), ("bias_hh", (g,))])
        if self._output_size != self.hidden_size:
            shapes.append(("weight_hr", (self._output_size, self.hidden_size)))
        for name, shape in shapes:
            setattr(self, name + suffix, Parameter(self._initial(shape)))
        return tuple(name + suffix for name, _ in shapes)

    def _state(self, hx, leading):
        h_shape = (*leading, self._output_size)
        c_shape = (*leading, self.hidden_size)
        if hx is None:
            return zeros(h_shape), zeros(c_shape) if self._kind == "LSTM" else None
        if self._kind == "LSTM":
            require(isinstance(hx, tuple) and len(hx) == 2, "LSTM expects a (hidden, cell) tuple")
            h, c = hx
            require(isinstance(c, Tensor) and c.shape == c_shape, f"expected cell state {c_shape}")
        else:
            h, c = hx, None
        require(isinstance(h, Tensor) and h.shape == h_shape, f"expected hidden state {h_shape}")
        return h, c

    def _project(self, x, names, *, packed=False):
        weights = [getattr(self, k) for k in names]
        wi, wh = weights[:2]
        bi, bh = weights[2:4] if self.bias else (None, None)
        projection = weights[-1].T if self._output_size != self.hidden_size else None
        # Project all time steps together. Reuse the recurrent transpose and
        # the expanded bias instead of recording them once per time step.
        if x.ndim == 3 and x.shape[0]*x.shape[1] <= 4096:
            flat = F.linear(x.reshape(-1, x.shape[-1]), wi, bi)
            inputs = flat.reshape(*x.shape[:2], self._gate_size)
        else:
            inputs = F.linear(x, wi, bi)
        if bh is not None and x.ndim > 1 and not packed:
            bh = bh.expand(x.shape[-2], self._gate_size)
        return inputs, (wh.T, bh, projection)

    def _step(self, x, h, c, recurrent):
        weight, bias, projection = recurrent
        y = h @ weight
        if bias is not None:
            y = y + bias
        if self._kind == "GRU":
            # Reset multiplies the recurrent candidate including its bias.
            x_reset, x_update, x_new = x.chunk(3, -1)
            h_reset, h_update, h_new = y.chunk(3, -1)
            reset = (x_reset + h_reset).sigmoid()
            update = (x_update + h_update).sigmoid()
            candidate = (x_new + reset * h_new).tanh()
            return candidate + update * (h - candidate), None
        gates = x + y
        if self._kind == "RNN":
            return (gates.tanh() if self.nonlinearity == "tanh" else gates.relu()), None
        i, f, g, o = gates.chunk(4, -1)
        c = f.sigmoid() * c + i.sigmoid() * g.tanh()
        h = o.sigmoid() * c.tanh()
        return (h if projection is None else h @ projection), c

    def extra_repr(self):
        parts = [str(self.input_size), str(self.hidden_size)]
        for name, default in (("proj_size", 0), ("num_layers", 1), ("nonlinearity", "tanh"),
                              ("bias", True), ("batch_first", False), ("dropout", 0.),
                              ("bidirectional", False)):
            value = getattr(self, name, default)
            if value != default:
                parts.append(f"{name}={value!r}")
        return ", ".join(parts)


class _Cell(_Recurrent):
    def __init__(self, input_size, hidden_size, bias=True, device=None, dtype=None):
        super().__init__(input_size, hidden_size, bias, device, dtype)
        require(self._gate_size*(input_size + hidden_size + 2*bias) < MAX_CELLS,
                "cell parameters exceed graph limit")
        self._names = self._weights(input_size, "")
        if not bias:
            self.bias_ih = self.bias_hh = None

    def forward(self, input, hx=None):
        require(isinstance(input, Tensor) and input.ndim in (1, 2)
                and input.shape[-1] == self.input_size,
                f"expected a vector or batch of vectors of width {self.input_size}")
        h, c = self._state(hx, input.shape[:-1])
        projected, recurrent = self._project(input, self._names)
        h, c = self._step(projected, h, c, recurrent)
        return h if c is None else (h, c)


class RNNCell(_Cell):
    """One recurrent step with tanh or ReLU activation."""

    _kind = "RNN"

    def __init__(self, input_size, hidden_size, bias=True, nonlinearity="tanh",
                 device=None, dtype=None):
        require(nonlinearity in ("tanh", "relu"), "expected tanh or relu")
        super().__init__(input_size, hidden_size, bias, device, dtype)
        self.nonlinearity = nonlinearity


class GRUCell(_Cell):
    """One gated recurrent step with reset, update and candidate gates."""

    _kind = "GRU"


class LSTMCell(_Cell):
    """One LSTM step. Accept and return (hidden, cell) pairs."""

    _kind = "LSTM"


class _Sequence(_Recurrent):
    def __init__(self, input_size, hidden_size, num_layers, bias, batch_first,
                 dropout, bidirectional, device, dtype, proj_size=0):
        super().__init__(input_size, hidden_size, bias, device, dtype, proj_size)
        require(type(batch_first) is bool and type(bidirectional) is bool,
                "batch_first and bidirectional must be boolean")
        self.batch_first, self.bidirectional = batch_first, bidirectional
        self._directions = 2 if bidirectional else 1
        self.num_layers = integer("number of layers", num_layers, 1, 4096//self._directions)
        self.proj_size = proj_size
        self.dropout = number("dropout probability", dropout, 0, 1)
        if self.dropout and num_layers == 1:
            warn("dropout acts between recurrent layers and has no effect with num_layers=1",
                 stacklevel=3)
        width = self._directions * self._output_size
        require(width <= 4096, "bidirectional output width exceeds 4,096")
        groups = self._directions * self.num_layers
        inputs = self._directions * (input_size + (num_layers-1)*width)
        cells = self._gate_size*(inputs + groups*(self._output_size + 2*bias))
        require(cells + groups*proj_size*hidden_size < MAX_CELLS
                and groups*(2 + 2*bias + bool(proj_size)) < MAX_NODES,
                "recurrent parameters exceed graph limit")
        self._names = []
        for layer in range(num_layers):
            for direction in range(self._directions):
                suffix = f"_l{layer}" + ("_reverse" if direction else "")
                self._names.append(self._weights(input_size if layer == 0 else width, suffix))

    @property
    def all_weights(self):
        """Parameter groups ordered by layer and then by direction."""
        return [[getattr(self, k) for k in names] for names in self._names]

    def _packed_steps(self, projected, h, c, recurrent, sizes, reverse):
        # Forward steps retire the shortest rows from the end. Reverse steps
        # bring them back at their own last valid position, using their own hx.
        h0, c0 = h, c
        weight, bias, projection = recurrent
        done_h, done_c = [], []
        states = [None]*len(sizes)
        offset = projected.shape[0] if reverse else 0
        order = reversed(range(len(sizes))) if reverse else range(len(sizes))
        for t in order:
            n, old = sizes[t], h.shape[0]
            if n < old:
                if not reverse:
                    done_h.append(h[n:])
                    if c is not None:
                        done_c.append(c[n:])
                h = h[:n]
                if c is not None:
                    c = c[:n]
            elif n > old:
                h = cat((h, h0[old:n]))
                if c is not None:
                    c = cat((c, c0[old:n]))
            # Reuse a single bias expansion while the active batch is unchanged.
            if bias is not None and recurrent[1].shape != (n, self._gate_size):
                recurrent = weight, bias.expand(n, self._gate_size), projection
            start = offset-n if reverse else offset
            offset = start if reverse else start+n
            h, c = self._step(projected[start:start+n], h, c, recurrent)
            states[t] = h
        if done_h:
            h = cat([h, *reversed(done_h)])
        if done_c:
            c = cat([c, *reversed(done_c)])
        return _join(states, (projected.shape[0], self._output_size)), h, c

    def forward(self, input, hx=None):
        from .utils.rnn import PackedSequence

        packed = isinstance(input, PackedSequence)
        x = input.data if packed else input
        require(isinstance(x, Tensor) and x.ndim in (2, 3),
                "expected a dense rank-2 or rank-3 tensor or a PackedSequence")
        require(x.shape[-1] == self.input_size, f"expected input width {self.input_size}")
        single = not packed and x.ndim == 2
        if packed:
            require(x.ndim == 2, "expected packed rows of input vectors")
            length, batch, rows = len(input._sizes), input._sizes[0], x.shape[0]
        else:
            if single:
                x = x.unsqueeze(1)
            elif self.batch_first:
                x = x.transpose(0, 1)
            length, batch, _ = x.shape
            rows = length*batch
        groups = self.num_layers*self._directions
        # Cheap lower bounds before building the unrolled graph. The normal
        # executor checks the exact totals including the surrounding model.
        steps = length*groups
        require(steps*(3 if self._kind == "RNN" else 10) <= MAX_NODES
                and rows*groups*self._gate_size <= MAX_CELLS,
                "recurrent sequence exceeds graph limit. Use shorter chunks")
        h0, c0 = self._state(hx, (groups,) if single else (groups, batch))
        if packed and input._order is not None and hx is not None:
            h0 = h0.index_select(1, input._order)
            if c0 is not None:
                c0 = c0.index_select(1, input._order)
        if single:
            h0 = h0.unsqueeze(1)
            if c0 is not None:
                c0 = c0.unsqueeze(1)

        hidden, memory = [], []
        for layer in range(self.num_layers):
            outputs = []
            for direction in range(self._directions):
                index = layer*self._directions + direction
                h, c = h0[index], c0[index] if c0 is not None else None
                projected, recurrent = self._project(x, self._names[index], packed=packed)
                if packed:
                    output, h, c = self._packed_steps(projected, h, c, recurrent,
                                                      input._sizes, direction)
                else:
                    states = [None] * length
                    order = range(length-1, -1, -1) if direction else range(length)
                    for t in order:
                        h, c = self._step(projected[t], h, c, recurrent)
                        states[t] = h
                    output = _join(states, (length, batch, self._output_size))
                hidden.append(h)
                if c is not None:
                    memory.append(c)
                outputs.append(output)
            x = cat(outputs, -1) if self.bidirectional else outputs[0]
            if layer + 1 < self.num_layers:
                x = F.dropout(x, self.dropout, self.training)

        leading = (groups,) if single else (groups, batch)
        h = _join(hidden, (*leading, self._output_size))
        c = _join(memory, (*leading, self.hidden_size)) if memory else None
        if packed:
            x = input.with_data(x)
            if input._inverse is not None:
                h = h.index_select(1, input._inverse)
                if c is not None:
                    c = c.index_select(1, input._inverse)
        elif single:
            x = x.squeeze(1)
        elif self.batch_first:
            x = x.transpose(0, 1)
        return x, h if c is None else (h, c)


class RNN(_Sequence):
    """Stacked Elman recurrence. Output is (sequence, hidden)."""

    _kind = "RNN"

    def __init__(self, input_size, hidden_size, num_layers=1, nonlinearity="tanh",
                 bias=True, batch_first=False, dropout=0., bidirectional=False,
                 device=None, dtype=None):
        require(nonlinearity in ("tanh", "relu"), "expected tanh or relu")
        super().__init__(input_size, hidden_size, num_layers, bias, batch_first,
                         dropout, bidirectional, device, dtype)
        self.nonlinearity = nonlinearity
        self.mode = "RNN_" + nonlinearity.upper()


class GRU(_Sequence):
    """Stacked gated recurrent units. Output is (sequence, hidden)."""

    _kind = "GRU"
    mode = "GRU"

    def __init__(self, input_size, hidden_size, num_layers=1, bias=True, batch_first=False,
                 dropout=0., bidirectional=False, device=None, dtype=None):
        super().__init__(input_size, hidden_size, num_layers, bias, batch_first,
                         dropout, bidirectional, device, dtype)


class LSTM(_Sequence):
    """Stacked LSTM, optionally projected. Output is (sequence, (hidden, cell))."""

    _kind = "LSTM"
    mode = "LSTM"

    def __init__(self, input_size, hidden_size, num_layers=1, bias=True, batch_first=False,
                 dropout=0., bidirectional=False, proj_size=0, device=None, dtype=None):
        super().__init__(input_size, hidden_size, num_layers, bias, batch_first,
                         dropout, bidirectional, device, dtype, proj_size)
