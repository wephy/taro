"""Test the two networks."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import taro
from taro import laplacian, sampling
from taro.networks import max_radius

KEY = jax.random.PRNGKey(0)


def box(dim, time=None, outputs=("u",)):
    """A problem without conditions on [-1, 2]^dim, to draw networks for."""
    return taro.Problem(name="box", space=[(-1.0, 2.0)] * dim, time=time,
                        outputs=outputs, conditions={})


@pytest.mark.parametrize("head", [(), (12,)])
def test_the_separable_laplacian_is_that_of_automatic_differentiation(head):
    """With and without a head, over all the axes and over some of them."""
    problem = box(3, time=(0.0, 0.5), outputs=("u", "v"))
    network = taro.SeparableNetwork(KEY, problem, rank=6, hidden=(10, 10),
                                    head=head, outputs=2)
    x = jax.random.uniform(KEY, (16, 4), minval=problem.lower, maxval=problem.upper)
    plain = lambda x: network(x)    # hides the Laplacian of the network
    for axes in (None, (0, 1, 2)):
        own = jax.vmap(lambda x: laplacian(network, x, axes))(x)
        generic = jax.vmap(lambda x: laplacian(plain, x, axes))(x)
        assert own.shape == (16, 2)
        assert np.allclose(own, generic, rtol=1e-11, atol=1e-11)


def test_a_separable_network_starts_as_a_sum():
    """Over twenty inputs every product is near one, and u is of order one."""
    network = taro.SeparableNetwork(KEY, box(20), rank=16, hidden=(12, 12), head=(8,))
    x = jax.random.uniform(KEY, (64, 20), minval=-1.0, maxval=2.0)
    products = jax.vmap(lambda x: jnp.prod(network.branches(x), axis=0))(x)
    assert 0.1 < products.min() and products.max() < 10.0
    assert jnp.abs(jax.vmap(network)(x)).max() < 10.0
    assert {leaf.dtype for leaf in jax.tree_util.tree_leaves(network)} == {
        jnp.dtype("float64")}


def test_each_network_names_its_longest_step():
    """A separable network takes shorter steps, and refuses time subdomains."""
    problem = box(2, time=(0.0, 1.0))
    separable = taro.SeparableNetwork(KEY, problem, rank=4, hidden=(8,))
    assert max_radius(separable) == 3.0
    assert max_radius(taro.SineNetwork(KEY, problem, hidden=(8,))) == 10.0
    assert max_radius({"u": separable, "viscosity": jnp.ones(())}) == 10.0
    assert separable.on_subdomain(0.0, 1.0) is separable
    with pytest.raises(ValueError):
        separable.on_subdomain(0.0, 0.5)


def test_a_separable_network_trains(tmp_path):
    """The Poisson equation in four dimensions, small enough for a processor."""
    exact = lambda x: jnp.sum(jnp.cos(jnp.pi * x))
    problem = taro.Problem(
        name="poisson-4d", space=[(0.0, 1.0)] * 4, exact=exact,
        conditions={
            "pde": taro.Condition(
                lambda u, x: laplacian(u, x) + jnp.pi ** 2 * exact(x),
                sampling.interior, n=1024),
            "bc": taro.Condition(lambda u, x: u(x)[0] - exact(x),
                                 sampling.boundary, n=256),
        })
    config = taro.Config(
        network=lambda key: taro.SeparableNetwork(
            key, problem, rank=6, hidden=(10,), head=(6,)),
        batch_size=256, max_steps=30, cache=None)
    run = taro.train(problem, config, out=tmp_path / "poisson")
    assert run.info["max_radius"] == 3.0
    assert np.all(run.series("accepted"))
    assert run.series("loss")[-1] < 0.1 * run.series("loss")[0]
