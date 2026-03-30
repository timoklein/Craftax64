# Contributing to Craftax

Thank you for considering contributing to open-source software in the form of Craftax!

We welcome
- Bug reports and fixes
- Refactoring suggestions
- Maintenance work
- Proposals for changes/extensions to the core game in limited circumstances (a loophole has been discovered, some technique has been found to be extremely overpowered etc.)

## Issues / Pull Requests
If you would like to contribute please open a PR and create and link to the associated issue (if there is one).

### Black
We use <a href="https://github.com/psf/black">black</a> to format our code.  If you are contributing we recommend setting it up as a pre-commit hook for ease of use.

### x64 Compatibility Conventions
This fork guarantees that the environment produces no float64/int64 values even when `jax_enable_x64` is globally enabled. All new code **must** follow these rules:

- **`jax.random.*` calls**: Always pass an explicit `dtype=` argument. Use `dtype=jnp.float32` for `uniform`/`normal` and `dtype=jnp.int32` for `randint`.
- **`jax.random.choice` with bool masks**: Cast the probability array to float32 first (`.astype(jnp.float32)`) before passing as `p=`. Bool/int arrays trigger float64 promotion in the internal cumsum.
- **Array constructors**: Use explicit `dtype=jnp.float32` or `dtype=jnp.int32` on `jnp.array()`, `jnp.zeros()`, `jnp.ones()`, `jnp.arange()`, etc.
- **Python float literals in JAX arithmetic**: Wrap with `jnp.float32(...)` when used as arguments to `jnp.clip`, `jnp.where`, or similar. In regular arithmetic (`float32_array * 0.5`), JAX weak-type rules keep the result float32, but explicit wrapping is preferred for clarity.
- **`jnp.arange()`**: Always include `dtype=jnp.int32` — bare `jnp.arange(n)` produces int64 under x64.
- **`jax.lax.select`**: Use `jnp.where` instead. `lax.select` does not promote branch dtypes and can produce unexpected types.

Run `python test_x64.py` to verify that your changes don't introduce float64/int64 values.

## License
By contributing, you agree that your contributions will be licensed under the MIT License present in the root folder.