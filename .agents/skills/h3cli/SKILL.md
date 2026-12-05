---
name: h3cli
description: Use h3cli to generate videos or stills, work with media references, and write, validate, or run multi-shot --render scripts.
---

# Use h3cli

From a source checkout, run `./bin/h3cli` from the repository root. For a packaged release, use the downloaded executable. Check `--help` for the options supported by that build. For single-shot generation, model selection, media references, and backend-specific limits, consult the [CLI usage guide](../../../docs/usage.md).

## Write and check a render script

Use `### NAME` for a new shot. Use `###> NAME` to start an independent shot that inherits omitted prompt sections, or `###>> NAME` to continue the preceding video. Put segment settings before the prompt. Resolve media paths in the script relative to the script file.

For directive scope, reference lists, seed sets, and merging, follow the [render syntax reference](../../../docs/features/sequence-rendering.md). The [worked example](../../../samples/render-example.txt) shows a complete multi-shot sequence.

Run the dry run from the checkout root to see the expanded prompts and worker commands.

```sh
./bin/h3cli --render samples/render-example.txt --dry-run-text
```

Substitute the user's script path when validating their sequence. Use `--dry-run` for a machine-readable JSON plan. To render the sequence, omit the dry-run flag and use `--output-dir DIR` to choose a fresh destination.
