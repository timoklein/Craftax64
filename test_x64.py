"""Verify that Craftax produces no float64/int64 values under jax_enable_x64.

Usage:
    python test_x64.py                  # test all 4 variants
    python test_x64.py --variant craftax          # extended only (symbolic + pixels)
    python test_x64.py --variant classic          # classic only (symbolic + pixels)
    python test_x64.py --steps 200                # custom step count
"""

import argparse

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp

from craftax.craftax_env import make_craftax_env_from_name

ALLOWED_DTYPES = {
    jnp.dtype("float32"),
    jnp.dtype("int32"),
    jnp.dtype("bool"),
    jnp.dtype("uint32"),  # JAX PRNG state
}

ENV_GROUPS = {
    "craftax": [
        "Craftax-Symbolic-v1",
        "Craftax-Pixels-v1",
    ],
    "classic": [
        "Craftax-Classic-Symbolic-v1",
        "Craftax-Classic-Pixels-v1",
    ],
}


def check_dtype(value, path: str, errors: list[str]):
    """Assert a single leaf has an allowed dtype."""
    if hasattr(value, "dtype"):
        if value.dtype not in ALLOWED_DTYPES:
            errors.append(f"  {path}: dtype={value.dtype}")


def check_pytree(pytree, name: str, errors: list[str]):
    """Walk a pytree and check every leaf dtype."""
    flat, _ = jax.tree.flatten_with_path(pytree)
    for key_path, leaf in flat:
        path_str = "/".join(str(k) for k in key_path)
        check_dtype(leaf, f"{name}/{path_str}", errors)


def test_env(env_name: str, num_steps: int, auto_reset: bool) -> list[str]:
    """Run an environment for num_steps inside jit and check all dtypes."""
    env = make_craftax_env_from_name(env_name, auto_reset=auto_reset)
    env_params = env.default_params

    def rollout(rng):
        rng, rng_reset = jax.random.split(rng)
        obs, state = env.reset(rng_reset, env_params)

        def step_fn(carry, _):
            state, rng = carry
            rng, rng_step, rng_act = jax.random.split(rng, 3)
            action = env.action_space(env_params).sample(rng_act)
            obs, next_state, reward, done, info = env.step(rng_step, state, action, env_params)
            return (next_state, rng), (obs, reward, done, info)

        (final_state, _), (all_obs, all_rewards, all_dones, all_infos) = jax.lax.scan(
            step_fn, (state, rng), None, length=num_steps
        )
        return final_state, all_obs, all_rewards, all_dones, all_infos

    jitted_rollout = jax.jit(rollout)

    rng = jax.random.PRNGKey(42)
    final_state, all_obs, all_rewards, all_dones, all_infos = jitted_rollout(rng)

    errors: list[str] = []

    # Check observations
    check_dtype(all_obs, "obs", errors)

    # Check rewards and dones
    check_dtype(all_rewards, "reward", errors)
    check_dtype(all_dones, "done", errors)

    # Check info dict
    check_pytree(all_infos, "info", errors)

    # Check every leaf in the final state
    check_pytree(final_state, "state", errors)

    return errors


def main():
    parser = argparse.ArgumentParser(description="Verify Craftax x64 compatibility")
    parser.add_argument(
        "--variant",
        choices=["craftax", "classic", "all"],
        default="all",
        help="Which environment group to test (default: all)",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=500,
        help="Number of environment steps per variant (default: 500)",
    )
    args = parser.parse_args()

    if args.variant == "all":
        env_names = ENV_GROUPS["craftax"] + ENV_GROUPS["classic"]
    else:
        env_names = ENV_GROUPS[args.variant]

    print(f"Testing with jax_enable_x64={jax.config.jax_enable_x64}")
    print(f"Steps per variant: {args.steps}\n")

    all_passed = True

    for env_name in env_names:
        for auto_reset in [True, False]:
            tag = f"{env_name} (auto_reset={auto_reset})"
            print(f"Testing {tag} ...", end=" ", flush=True)
            errors = test_env(env_name, args.steps, auto_reset)
            if errors:
                print("FAILED")
                for e in errors:
                    print(e)
                all_passed = False
            else:
                print("OK")

    print()
    if all_passed:
        print("All tests passed.")
    else:
        print("Some tests FAILED.")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
