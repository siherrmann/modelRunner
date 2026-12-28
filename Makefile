.PHONY: e2e build test test-modalities test-integration cover cover-html lint vuln fmt vet tidy example runner clean

# Mirrors .github/workflows/coverage.yml's "go build -v ./..." step.
# Needs a sibling ../gpuer checkout -- go.mod's replace directive points
# there for local development (see go.mod's comment).
build:
	go build -v ./...

# The hardware-independent core: core/formats, core/graph, core/media, core/templates,
# core/pipeline, core, cmd. Mirrors the CI coverage job exactly --
# core/modalities/... and tests/... need real GPU hardware and multi-GB GGUF
# weights from .cache/, neither of which CI has.
test:
	go test -v $$(go list ./... | grep -v modelrunner/core/modalities | grep -v modelrunner/tests)

# core/modalities/...: real GPU hardware + a local .cache/ of GGUF weights
# required today. This target shrinks package-by-package as the ongoing
# test restructuring (see TESTING.md) moves each modality onto mockery
# mocks / platform/cpu instead of real hardware -- once core/modalities/... no
# longer needs real hardware, fold it back into `test` and delete this
# target. Not run in CI -- see AGENTS.md's fluent-English verification
# requirement for what "passing" means here beyond green tests.
test-modalities:
	go test ./core/modalities/...

# tests/...: the long-running integration/scenario suite (real GPU hardware,
# multi-GB checkpoints from .cache/, full pipeline runs). Gated behind the
# `integration` build tag (see TESTING.md) so a plain `go test ./...` skips
# it entirely. This one stays a local/manual gate permanently -- unlike
# test-modalities above, it doesn't shrink as core/modalities/... gets mocked,
# since these are deliberately real end-to-end checks.
test-integration:
	go test -tags=integration ./tests/...

# Coverage profile for the same package set CI measures, with onnx.pb.go's
# generated code stripped (see .github/workflows/coverage.yml's comment).
#
# The per-package numbers `go test` prints inline are computed BEFORE that
# strip, so core/formats/onnx reads ~23% there while CI publishes a much higher
# figure for the hand-written half of the package. To avoid two different
# "the" coverage numbers, this target suppresses go test's inline percentages
# and recomputes the per-package breakdown from the stripped profile -- the
# same bytes CI reports on.
cover:
	go test -coverprofile=coverage.out $$(go list ./... | grep -v modelrunner/core/modalities | grep -v modelrunner/tests) | sed 's/[[:space:]]*coverage:.*//'
	grep -v -e 'onnx.pb.go' -e '/mocks/' coverage.out > coverage.out.tmp && mv coverage.out.tmp coverage.out
	@echo
	@echo "per-package coverage (generated code excluded, as CI reports it):"
	@awk 'NR>1 { \
		split($$1, a, ":"); n = split(a[1], p, "/"); dir = ""; \
		for (i = 1; i < n; i++) dir = dir (i > 1 ? "/" : "") p[i]; \
		tot[dir] += $$2; if ($$3 > 0) hit[dir] += $$2 } \
		END { for (d in tot) printf "  %-58s %6.1f%%\n", d, 100 * hit[d] / tot[d] }' coverage.out | sort
	@echo
	@go tool cover -func=coverage.out | tail -1

# Same profile as an HTML report you can open in a browser.
cover-html: cover
	go tool cover -html=coverage.out -o coverage.html

# golangci-lint with .golangci.yml; go run pins the version, so nothing has to be installed.
lint:
	go run github.com/golangci/golangci-lint/v2/cmd/golangci-lint@v2.16.0 run ./...

# Known vulnerabilities of the dependencies and the Go version that the code reaches.
vuln:
	go run golang.org/x/vuln/cmd/govulncheck@v1.11.0 ./...

vet:
	go vet ./...

fmt:
	gofmt -l .

tidy:
	go mod tidy

# Runs the getting-started example against a real model path, e.g.:
#   make example MODEL=.cache/gemma-4-E4B-it-Q4_K_M.gguf PROMPT="What is the capital of France?"
example:
	go run ./example/t2t $(MODEL) "$(PROMPT)"

# Builds the CLI binary the same way the README's Installation section does.
runner:
	CGO_ENABLED=0 go build -o modelrunner ./cmd/runner

clean:
	rm -f coverage.out coverage.out.tmp coverage.html modelrunner

# Real-checkpoint e2e: every suite of tests/ on what .cache holds (a missing
# checkpoint skips its subtest).
e2e:
	CODER_E2E=1 go test -p 1 -count=1 -v -timeout 3000s ./tests/...
