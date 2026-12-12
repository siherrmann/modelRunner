# modelrunner e2e tests

Black-box end-to-end checks that need a real backend and real checkpoints.

- `tests/api/`: every model kind of the API on the checkpoints of the repository's `.cache`
  folder (gitignored), through `modelrunner.Open`: one test per `Create<Result>` method, one
  subtest per cached checkpoint. A subtest whose checkpoint is not in `.cache` skips; a subtest
  that hits a known defect skips with `BUG: ...` (TESTING.md rule 7).
- `tests/modalities/`: per-modality end-to-end checks (`llm/textGeneration_test.go`: Gemma 4 E4B
  answers "What is the capital of France?" with "Paris"; diffusion and vision checks).
- The in-package suites directly under `tests/`, `tests/audio`, `tests/closeleak` and `tests/mlp`:
  engine-level checks on real checkpoints and the real GPU, plus `Benchmark` functions for the
  measurements (generation throughput, driver copy bandwidth), which run only with `-bench`.

Every checkpoint is a fixed name in the repository's `.cache` folder; a test whose checkpoint is
missing skips.

Guard: everything skips unless `CODER_E2E=1` (checked before touching the GPU).

Run (`make e2e`):

    CODER_E2E=1 go test -p 1 -count=1 -v -timeout 3000s ./tests/...
