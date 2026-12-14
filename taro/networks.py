"""Implement the networks.

A solution is represented by one of two networks. Both are built from sine
layers with the initialisation of Sitzmann et al. (2020), and both normalise
every input to [-1, 1] over the domain of the problem. Each hidden layer has
one more parameter, a scale on its bias. It adds nothing to what a network
can represent, but it gives the optimiser a single direction along which a
whole layer shifts in phase.

SineNetwork passes all the inputs through the same layers. It is the network
for a few dimensions, and for time subdomains.

SeparableNetwork gives each input a small network of its own and multiplies
their outputs, so its size grows linearly with the number of inputs. It is
the network for many dimensions, where the solution is close to a short sum
of products of functions of one variable.

Any Equinox module can be trained in their place. Its JAX arrays are the
parameters, and its NumPy arrays are held constant.
"""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

# The longest step of a model, unless one of its networks names a shorter one
MAX_RADIUS = 10.0

# The slopes of the first layer of a branch are drawn up to this
FIRST_SLOPE = 3.0
# A branch starts as one plus this multiple of a random function
BRANCH_START = 0.1
# The head starts as this multiple of a random function
HEAD_START = 0.01


def uniform(key, shape, bound):
    """Draw an array uniformly from [-bound, bound]."""
    return jax.random.uniform(key, shape, minval=-bound, maxval=bound)


def sine_layers(key, sizes):
    """Draw the weights and biases of a stack of sine layers.

    sizes holds the width of the input, of each hidden layer and of the
    output. The last layer is linear.
    """
    weights, biases = [], []
    for i, layer_key in enumerate(jax.random.split(key, len(sizes) - 1)):
        k_weight, k_bias = jax.random.split(layer_key)
        n_in, n_out = sizes[i], sizes[i + 1]
        if i == 0:
            bound, bias = 1.0 / n_in, uniform(k_bias, (n_out,), 1.0)
        elif i < len(sizes) - 2:
            bound = (6.0 / n_in) ** 0.5
            bias = 0.001 * jax.random.normal(k_bias, (n_out,))
        else:
            bound, bias = (3.0 / n_in) ** 0.5, jnp.zeros((n_out,))
        weights.append(uniform(k_weight, (n_out, n_in), bound))
        biases.append(bias)
    return tuple(weights), tuple(biases)


def sine_stack(h, weights, biases, log_bias_scales):
    """Apply a stack of sine layers to h: W_n sin(... sin(W_1 h + b_1) ...) + b_n."""
    for weight, bias, log_scale in zip(weights, biases, log_bias_scales):
        h = jnp.sin(weight @ h + jnp.exp(log_scale) * bias)
    return weights[-1] @ h + biases[-1]


class SineNetwork(eqx.Module):
    """A sine network, u(x) = W_n sin(... sin(W_1 e(x) + b_1) ...) + b_n.

    e(x) is the normalised point. Time is normalised over each time subdomain
    on its own. Where the problem is periodic, or multiscale, each spatial
    input x is replaced in e(x) by cos(m pi x) and sin(m pi x) for a set of
    modes m.
    """
    weights: tuple
    biases: tuple
    log_bias_scales: tuple
    lower: np.ndarray
    upper: np.ndarray
    modes: np.ndarray | None
    timed: bool = eqx.field(static=True)

    def __init__(self, key, problem, hidden, outputs=1, periodic=False, modes=(1,)):
        """Draw a network for a problem.

        hidden holds the width of each hidden layer. With periodic, the
        spatial inputs are embedded in the given modes.
        """
        self.lower, self.upper = problem.lower, problem.upper
        self.timed = problem.time is not None
        self.modes = np.asarray(modes, float) if periodic else None

        space = problem.dim - self.timed
        features = 2 * len(modes) * space + self.timed if periodic else problem.dim
        self.weights, self.biases = sine_layers(key, (features, *hidden, outputs))
        self.log_bias_scales = tuple(jnp.zeros(()) for _ in hidden)

    def embed(self, x):
        """Normalise a point to [-1, 1], and embed its periodic coordinates."""
        x = 2.0 * (x - self.lower) / (self.upper - self.lower) - 1.0
        if self.modes is None:
            return x
        space = x.shape[0] - self.timed
        angles = jnp.pi * x[:space, None] * self.modes
        waves = jnp.stack([jnp.cos(angles), jnp.sin(angles)], axis=-1)
        return jnp.concatenate([waves.reshape(-1), x[space:]])

    def __call__(self, x):
        """Evaluate the network at one point x."""
        return sine_stack(self.embed(x), self.weights, self.biases,
                          self.log_bias_scales)

    def on_subdomain(self, t0, t1, keep_function=False):
        """Return this network with time normalised over the subdomain [t0, t1].

        With keep_function the first layer is changed so that the network
        stays the same function of time: time enters it linearly, so a change
        of the interval is a scaling of one column and a shift of the bias.
        """
        if not self.timed:
            return self
        old0, old1 = self.lower[-1], self.upper[-1]
        new = eqx.tree_at(lambda net: (net.lower, net.upper), self, (
            np.append(self.lower[:-1], t0), np.append(self.upper[:-1], t1)))
        if not keep_function:
            return new
        scale = (t1 - t0) / (old1 - old0)
        shift = (t0 + t1 - old0 - old1) / (old1 - old0)
        column = self.weights[0][:, -1]
        bias = self.biases[0] + shift * column / jnp.exp(self.log_bias_scales[0])
        return eqx.tree_at(
            lambda net: (net.weights[0], net.biases[0]), new,
            (self.weights[0].at[:, -1].set(scale * column), bias))


def leave_one_out(values):
    """Return, for each row, the product of every other row.

    The full product is not divided by the row: a branch may pass through
    zero.
    """
    ones = jnp.ones_like(values[:1])
    before = jnp.concatenate([ones, jnp.cumprod(values[:-1], axis=0)])
    after = jnp.concatenate([jnp.cumprod(values[:0:-1], axis=0)[::-1], ones])
    return before * after


class SeparableNetwork(eqx.Module):
    """A separable network, u(x) = W z + b + g(z - 1) with z = prod_i f_i(x_i).

    Each input x_i has a branch f_i of its own, a sine network from one
    number to rank numbers. The branches are multiplied across the inputs,
    and the products z are combined by a linear layer and by the head g, a
    sine network that starts near zero. Without a head, u is a sum of rank
    products of functions of one variable (Cho et al., 2023).

    Every branch starts close to one, so that a product over many inputs is
    neither negligible nor enormous, and u starts close to a sum of functions
    of one variable. Each unit of a first layer reads a single number, so it
    is drawn as a slope and a point of the interval at which it turns: drawn
    the usual way, it would mostly turn outside the interval.

    Time, if the problem has it, is one more input. The network is trained
    on the whole time interval and not on time subdomains.
    """
    weights: tuple          # per layer, the branches stacked: (inputs, out, in)
    biases: tuple           # per layer, (inputs, out)
    log_bias_scales: tuple  # per hidden layer, (inputs,)
    out_weight: jax.Array   # W, (outputs, rank)
    out_bias: jax.Array     # b, (outputs,)
    head: tuple | None      # the weights, biases and bias scales of g
    lower: np.ndarray
    upper: np.ndarray

    # The longest step the optimiser takes with this network. After a longer
    # one early in a run, the network can collapse to a constant.
    max_radius = 3.0

    def __init__(self, key, problem, rank, hidden, head=(), outputs=1):
        """Draw a network for a problem.

        hidden holds the width of each hidden layer of a branch, and head
        that of each hidden layer of g. Without head there is no g.
        """
        self.lower, self.upper = problem.lower, problem.upper
        inputs, sizes = problem.dim, (*hidden, rank)
        k_slope, k_turn, k_layers, k_out, k_head = jax.random.split(key, 5)

        # First layer: each unit has a slope, and a point of [-1, 1] where it turns
        slope = uniform(k_slope, (inputs, hidden[0], 1), FIRST_SLOPE)
        weights = [slope]
        biases = [-uniform(k_turn, (inputs, hidden[0]), 1.0) * jnp.abs(slope[..., 0])]

        orthogonal = jax.nn.initializers.orthogonal()
        for i, layer_key in enumerate(jax.random.split(k_layers, len(hidden))):
            k_weight, k_bias = jax.random.split(layer_key)
            n_in, n_out = sizes[i], sizes[i + 1]
            if i < len(hidden) - 1:
                weights.append(jax.vmap(lambda k: orthogonal(k, (n_out, n_in)))(
                    jax.random.split(k_weight, inputs)))
                biases.append(0.01 * jax.random.normal(k_bias, (inputs, n_out)))
            else:
                # Last layer: small weights about a bias of one. They are not
                # zero, which would leave the layers before without gradient.
                weights.append(BRANCH_START * uniform(
                    k_weight, (inputs, n_out, n_in), (3.0 / n_in) ** 0.5))
                biases.append(jnp.ones((inputs, n_out)))
        self.weights, self.biases = tuple(weights), tuple(biases)
        self.log_bias_scales = tuple(jnp.zeros((inputs,)) for _ in hidden)

        self.out_weight = uniform(k_out, (outputs, rank), (3.0 / rank) ** 0.5)
        self.out_bias = jnp.zeros((outputs,))
        self.head = None
        if head:
            weights, biases = sine_layers(k_head, (rank, *head, outputs))
            self.head = ((*weights[:-1], HEAD_START * weights[-1]), biases,
                         tuple(jnp.zeros(()) for _ in head))

    def branches(self, x):
        """Return the branch of every input at a normalised point, (inputs, rank)."""
        h = x[:, None]
        for weight, bias, log_scale in zip(self.weights, self.biases,
                                           self.log_bias_scales):
            h = jnp.sin(jnp.einsum("aoi,ai->ao", weight, h)
                        + jnp.exp(log_scale)[:, None] * bias)
        return jnp.einsum("aoi,ai->ao", self.weights[-1], h) + self.biases[-1]

    def combine(self, z):
        """Return u from the products z of the branches."""
        u = self.out_weight @ z + self.out_bias
        return u if self.head is None else u + sine_stack(z - 1.0, *self.head)

    def __call__(self, x):
        """Evaluate the network at one point x."""
        x = 2.0 * (x - self.lower) / (self.upper - self.lower) - 1.0
        return self.combine(jnp.prod(self.branches(x), axis=0))

    def laplacian(self, x, axes=None):
        """Return the sum of the second derivatives of u over the given axes.

        Automatic differentiation of u would pass through every branch once
        per axis. Each branch depends on its own input alone, so one pass
        along the direction of all ones gives every f_i' and f_i'' at once,
        and with L_i the product of the other branches,

            dz / dx_i = a_i = f_i' L_i,    d^2 z / dx_i^2 = b_i = f_i'' L_i.

        With u = c(z), the sum over the axes is then c'(z) applied to the sum
        of the b_i, plus the second derivative of c along each a_i. operators
        .laplacian calls this for a separable network.
        """
        scale = 2.0 / (self.upper - self.lower)
        ones = jnp.ones(x.shape)
        first = lambda x: jax.jvp(self.branches, (x,), (ones,))
        (f, df), (_, d2f) = jax.jvp(first, (scale * (x - self.lower) - 1.0,), (ones,))

        rows = jnp.arange(x.shape[0]) if axes is None else jnp.asarray(axes)
        others, z = leave_one_out(f), jnp.prod(f, axis=0)
        a = (scale[:, None] * df * others)[rows]
        b = jnp.sum((scale[:, None] ** 2 * d2f * others)[rows], axis=0)

        along = lambda a: (lambda z: jax.jvp(self.combine, (z,), (a,))[1])
        if self.head is None:
            return along(b)(z)
        curvature = jax.vmap(lambda a: jax.jvp(along(a), (z,), (a,))[1])(a)
        return along(b)(z) + jnp.sum(curvature, axis=0)

    def on_subdomain(self, t0, t1, keep_function=False):
        """Refuse a time subdomain.

        A subdomain starts from the network of the subdomain before plus a
        small fresh one, and a product of branches turns that small change
        into a large one.
        """
        if t0 is not None and (t0, t1) != (self.lower[-1], self.upper[-1]):
            raise ValueError("a separable network is trained on the whole "
                             "time interval: leave dt unset")
        return self


def is_parameter(x):
    """Report whether a leaf of a model is trained."""
    return isinstance(x, jax.Array)


def n_parameters(network):
    """Return the number of parameters of a network: the entries of the arrays it trains."""
    return sum(x.size for x in jax.tree_util.tree_leaves(eqx.filter(network, is_parameter)))


def is_network(x):
    """Report whether a part of a model is one of the networks above."""
    return isinstance(x, (SineNetwork, SeparableNetwork))


def max_radius(model):
    """Return the longest step the optimiser may take with a model.

    The linear model of a network holds only near the current parameters,
    and a network can name the step beyond which it fails. A model with
    parameters of its own takes the general limit.
    """
    parts = jax.tree_util.tree_leaves(model, is_leaf=is_network)
    outside = [x for x in parts if is_parameter(x) and x.size]
    limits = [getattr(x, "max_radius", MAX_RADIUS) for x in parts if is_network(x)]
    return min(limits) if limits and not outside else MAX_RADIUS


def on_subdomain(model, t0, t1, keep_function=False):
    """Return a model with every network in it moved to a time subdomain."""
    return jax.tree_util.tree_map(
        lambda x: x.on_subdomain(t0, t1, keep_function) if is_network(x) else x,
        model, is_leaf=is_network)


def perturb(model, fresh, amount):
    """Return model with amount * fresh added to the parameters of its networks.

    The next time subdomain does not start exactly from the network of the
    subdomain before. That network is a stationary point of the old objective,
    where the model of the new one mispredicts and the first step fails.
    Parameters of the model outside its networks are left as they are.
    """
    def kicked(network, new):
        """Return one network, moved towards a fresh one."""
        params, static = eqx.partition(network, is_parameter)
        kick, _ = eqx.partition(new, is_parameter)
        return eqx.combine(jax.tree_util.tree_map(
            lambda p, k: p + amount * k, params, kick), static)

    return jax.tree_util.tree_map(
        lambda x, new: kicked(x, new) if is_network(x) else x,
        model, fresh, is_leaf=is_network)
