import functools
import glob
import os
import pickle
from typing import Any, Dict, Mapping, Sequence

import flax
import flax.linen as nn
import jax
import jax.numpy as jnp
import optax

nonpytree_field = functools.partial(flax.struct.field, pytree_node=False)


class ModuleDict(nn.Module):
    """A dictionary of modules.

    This allows sharing parameters between modules and provides a convenient way to access them.

    Attributes:
        modules: Dictionary of modules.
    """

    modules: Dict[str, nn.Module]

    @nn.compact
    def __call__(self, *args, name=None, **kwargs):
        """Forward pass.

        For initialization, call with `name=None` and provide the arguments for each module in `kwargs`.
        Otherwise, call with `name=<module_name>` and provide the arguments for that module.
        """
        if name is None:
            if kwargs.keys() != self.modules.keys():
                raise ValueError(
                    f'When `name` is not specified, kwargs must contain the arguments for each module. '
                    f'Got kwargs keys {kwargs.keys()} but module keys {self.modules.keys()}'
                )
            out = {}
            for key, value in kwargs.items():
                if isinstance(value, Mapping):
                    out[key] = self.modules[key](**value)
                elif isinstance(value, Sequence):
                    out[key] = self.modules[key](*value)
                else:
                    out[key] = self.modules[key](value)
            return out

        return self.modules[name](*args, **kwargs)


class TrainState(flax.struct.PyTreeNode):
    """Custom train state for models.

    Attributes:
        step: Counter to keep track of the training steps. It is incremented by 1 after each `apply_gradients` call.
        apply_fn: Apply function of the model.
        model_def: Model definition.
        params: Parameters of the model.
        tx: optax optimizer.
        opt_state: Optimizer state.
    """

    step: int
    apply_fn: Any = nonpytree_field()
    model_def: Any = nonpytree_field()
    params: Any
    tx: Any = nonpytree_field()
    opt_state: Any

    @classmethod
    def create(cls, model_def, params, tx=None, **kwargs):
        """Create a new train state."""
        if tx is not None:
            opt_state = tx.init(params)
        else:
            opt_state = None

        return cls(
            step=1,
            apply_fn=model_def.apply,
            model_def=model_def,
            params=params,
            tx=tx,
            opt_state=opt_state,
            **kwargs,
        )

    def __call__(self, *args, params=None, method=None, **kwargs):
        """Forward pass.

        When `params` is not provided, it uses the stored parameters.

        The typical use case is to set `params` to `None` when you want to *stop* the gradients, and to pass the current
        traced parameters when you want to flow the gradients. In other words, the default behavior is to stop the
        gradients, and you need to explicitly provide the parameters to flow the gradients.

        Args:
            *args: Arguments to pass to the model.
            params: Parameters to use for the forward pass. If `None`, it uses the stored parameters, without flowing
                the gradients.
            method: Method to call in the model. If `None`, it uses the default `apply` method.
            **kwargs: Keyword arguments to pass to the model.
        """
        if params is None:
            params = self.params
        variables = {'params': params}
        if method is not None:
            method_name = getattr(self.model_def, method)
        else:
            method_name = None

        return self.apply_fn(variables, *args, method=method_name, **kwargs)

    def select(self, name):
        """Helper function to select a module from a `ModuleDict`."""
        return functools.partial(self, name=name)

    def apply_gradients(self, grads, **kwargs):
        """Apply the gradients and return the updated state."""
        updates, new_opt_state = self.tx.update(grads, self.opt_state, self.params)
        new_params = optax.apply_updates(self.params, updates)

        return self.replace(
            step=self.step + 1,
            params=new_params,
            opt_state=new_opt_state,
            **kwargs,
        )

    def apply_loss_fn(self, loss_fn):
        """Apply the loss function and return the updated state and info.

        It additionally computes the gradient statistics and adds them to the dictionary.
        """
        grads, info = jax.grad(loss_fn, has_aux=True)(self.params)

        grad_max = jax.tree_util.tree_map(jnp.max, grads)
        grad_min = jax.tree_util.tree_map(jnp.min, grads)
        grad_norm = jax.tree_util.tree_map(jnp.linalg.norm, grads)

        grad_max_flat = jnp.concatenate([jnp.reshape(x, -1) for x in jax.tree_util.tree_leaves(grad_max)], axis=0)
        grad_min_flat = jnp.concatenate([jnp.reshape(x, -1) for x in jax.tree_util.tree_leaves(grad_min)], axis=0)
        grad_norm_flat = jnp.concatenate([jnp.reshape(x, -1) for x in jax.tree_util.tree_leaves(grad_norm)], axis=0)

        final_grad_max = jnp.max(grad_max_flat)
        final_grad_min = jnp.min(grad_min_flat)
        final_grad_norm = jnp.linalg.norm(grad_norm_flat, ord=1)

        info.update(
            {
                'grad/max': final_grad_max,
                'grad/min': final_grad_min,
                'grad/norm': final_grad_norm,
            }
        )

        return self.apply_gradients(grads=grads), info


def save_agent(agent, save_dir, epoch):
    """Save the agent to a file.

    Args:
        agent: Agent.
        save_dir: Directory to save the agent.
        epoch: Epoch number.
    """

    save_dict = dict(
        agent=flax.serialization.to_state_dict(agent),
    )
    save_path = os.path.join(save_dir, f'params_{epoch}.pkl')
    with open(save_path, 'wb') as f:
        pickle.dump(save_dict, f)

    print(f'Saved to {save_path}')


def fill_missing_modules(pretrained_agent_dict, agent_dict):
    for key, value in agent_dict.items():
        if key not in pretrained_agent_dict:
            pretrained_agent_dict[key] = value
        else:
            if isinstance(pretrained_agent_dict[key], dict) and isinstance(value, dict):
                fill_missing_modules(pretrained_agent_dict[key], value)
    return pretrained_agent_dict


def _restore_params_only(agent, load_dict):
    params = flax.serialization.from_state_dict(agent.network.params, load_dict['agent']['network']['params'])
    return agent.replace(network=agent.network.replace(params=params))


def restore_agent(agent, restore_path, restore_epoch, params_only=False):
    """Restore the agent from a file.

    Args:
        agent: Agent.
        restore_path: Path to the directory containing the saved agent.
        restore_epoch: Epoch number.
        params_only: Restore network parameters only (no optimizer state, step or rng).  Also used automatically
            when the saved optimizer state has a different structure, e.g. a checkpoint written by a
            ``--trainable_modules`` run (masked optimizer) loaded into an agent with the default optimizer.
    """
    candidates = glob.glob(restore_path)

    assert len(candidates) == 1, f'Found {len(candidates)} candidates: {candidates}'

    restore_path = candidates[0] + f'/params_{restore_epoch}.pkl'

    with open(restore_path, 'rb') as f:
        load_dict = pickle.load(f)

    # append the low-level modules to the pretrained model
    load_dict = fill_missing_modules(load_dict.copy(), dict(agent=flax.serialization.to_state_dict(agent),))

    if params_only:
        agent = _restore_params_only(agent, load_dict)
    else:
        try:
            agent = flax.serialization.from_state_dict(agent, load_dict['agent'])
        except ValueError as e:
            print(f'Full restore failed ({str(e)[:80]}...); restoring network parameters only.')
            agent = _restore_params_only(agent, load_dict)

    print(f'Restored from {restore_path}')

    return agent


def set_trainable_modules(network, module_names, learning_rate):
    """Return `network` with an optimizer that updates only the given modules.

    Frozen subtrees receive exactly zero updates (``optax.set_to_zero``), which is not the case for a plain
    shared Adam with restored moments: there, zero gradients still move parameters while the first-moment
    estimate decays.  The optimizer state is re-initialised, so the trainable part starts with fresh moments.

    Args:
        network: TrainState whose params are a dict keyed by ``modules_<name>``.
        module_names: Iterable of module names (without the ``modules_`` prefix) to keep trainable.
        learning_rate: Adam learning rate for the trainable part.
    """
    trainable = {f'modules_{m}' for m in module_names}
    missing = trainable - set(network.params.keys())
    if missing:
        raise ValueError(f'Unknown modules {sorted(missing)}; available: {sorted(network.params.keys())}')
    labels = jax.tree_util.tree_map(lambda _: 'freeze', network.params)
    for key in trainable:
        labels[key] = jax.tree_util.tree_map(lambda _: 'train', network.params[key])
    tx = optax.multi_transform({'train': optax.adam(learning_rate=learning_rate), 'freeze': optax.set_to_zero()}, labels)
    return network.replace(tx=tx, opt_state=tx.init(network.params))


def param_drift(params_before, params_after):
    """Max absolute parameter change per top-level module (host floats)."""
    out = {}
    for key in params_before:
        diffs = jax.tree_util.tree_map(
            lambda a, b: float(jnp.max(jnp.abs(jnp.asarray(a) - jnp.asarray(b)))) if jnp.size(a) else 0.0,
            params_before[key], params_after[key])
        out[key] = max(jax.tree_util.tree_leaves(diffs), default=0.0)
    return out
