// Package training holds modelrunner's training engine; this file only checks its import boundaries.
//
// The engine is layered. A package imports only packages of a LOWER layer (and the standard library, gpuer/**, modelrunner/model and
// modelrunner/formats/** and the standard library leaves modelrunner/intconv and modelrunner/membytes); it never imports modalities, cmd, memory or any other part of modelrunner:
//
//	0  tensor                          dense host tensors
//	1  ops                             differentiable ops
//	2  autograd optim data             graph builder + executor; optimizers; examples and packing
//	3  arch                            model families -> autograd graph
//	4  lora weights                    adapters; GGUF weights for arch
//	5  device                          gpuer executor of the graph
//	6  fit                             training loop, evaluation, gated online learning
//	-  mlp                             tabular MLPs (independent of the LLM stack)
//	-  internal/*, weights/weightstest test helpers (imported by tests only)
//
// Outside training/** only the modalities that wrap it (modalities/llm/finetune, modalities/tabular) and the integration tests (tests/**)
// import it; callers use ModelRunner.NewFineTuner / NewTabularTrainer and the types of modelrunner/model.
package training

import (
	"go/parser"
	"go/token"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

const mrModule = "github.com/siherrmann/modelrunner"

var layers = map[string]int{
	"tensor": 0, "ops": 1, "autograd": 2, "optim": 2, "data": 2, "arch": 3, "lora": 4, "weights": 4, "device": 5, "fit": 6,
	"mlp": 0, "internal/gradcheck": 2, "internal/torchtest": 0, "weights/weightstest": 4,
}

// testOnly are helper packages only test files may import.
var testOnly = map[string]bool{"internal/gradcheck": true, "internal/torchtest": true, "weights/weightstest": true}

// wrappers are the packages outside core/training/** that may import it.
var wrappers = []string{"core/modalities/llm/finetune", "core/modalities/tabular", "tests/"}

type goFile struct {
	dir     string // module-relative, slash separated
	test    bool
	imports []string
}

func moduleFiles(t *testing.T) []goFile {
	t.Helper()
	root, err := filepath.Abs("../..")
	if err != nil {
		t.Fatal(err)
	}
	var out []goFile
	fset := token.NewFileSet()
	err = filepath.WalkDir(root, func(p string, d os.DirEntry, err error) error {
		if err != nil {
			return err
		}
		name := d.Name()
		if d.IsDir() {
			if p != root && (strings.HasPrefix(name, ".") || name == "bin" || name == "testdata") {
				return filepath.SkipDir
			}
			return nil
		}
		if !strings.HasSuffix(name, ".go") || strings.HasPrefix(name, "._") {
			return nil
		}
		f, perr := parser.ParseFile(fset, p, nil, parser.ImportsOnly)
		if perr != nil {
			return perr
		}
		rel, _ := filepath.Rel(root, filepath.Dir(p))
		gf := goFile{dir: filepath.ToSlash(rel), test: strings.HasSuffix(name, "_test.go")}
		for _, im := range f.Imports {
			gf.imports = append(gf.imports, strings.Trim(im.Path.Value, `"`))
		}
		out = append(out, gf)
		return nil
	})
	if err != nil {
		t.Fatal(err)
	}
	return out
}

// trainingPkg returns the training package an import path names ("" when it is none).
func trainingPkg(ip string) string {
	if !strings.HasPrefix(ip, mrModule+"/core/training/") {
		return ""
	}
	return strings.TrimPrefix(ip, mrModule+"/core/training/")
}

func TestDepguardTrainingLayers(t *testing.T) {
	for _, f := range moduleFiles(t) {
		if !strings.HasPrefix(f.dir, "core/training/") {
			continue
		}
		pkg := strings.TrimPrefix(f.dir, "core/training/")
		layer, ok := layers[pkg]
		if !ok {
			t.Errorf("training/%s has no layer: add it to the table in depguard_test.go", pkg)
			continue
		}
		for _, ip := range f.imports {
			if dep := trainingPkg(ip); dep != "" {
				if f.test || dep == pkg {
					continue // tests may use every training package (and the external test package its own)
				}
				if testOnly[dep] {
					t.Errorf("training/%s imports the test helper training/%s outside a test", pkg, dep)
				} else if dl, known := layers[dep]; !known || dl >= layer {
					t.Errorf("training/%s (layer %d) imports training/%s (layer %d): import only lower layers", pkg, layer, dep, dl)
				}
				continue
			}
			if strings.HasPrefix(ip, mrModule) && ip != mrModule+"/model" && ip != mrModule+"/core/formats" && ip != mrModule+"/core/intconv" && ip != mrModule+"/core/membytes" && !strings.HasPrefix(ip, mrModule+"/core/formats/") {
				t.Errorf("training/%s imports %s: the engine imports only model, formats, intconv and membytes of modelrunner", pkg, ip)
			}
		}
	}
}

func TestDepguardTrainingWrappers(t *testing.T) {
	for _, f := range moduleFiles(t) {
		if f.dir == "core/training" || strings.HasPrefix(f.dir, "core/training/") {
			continue
		}
		allowed := false
		for _, w := range wrappers {
			if f.dir == strings.TrimSuffix(w, "/") || strings.HasPrefix(f.dir, w) {
				allowed = true
			}
		}
		for _, ip := range f.imports {
			if trainingPkg(ip) != "" && !allowed {
				t.Errorf("%s imports %s: outside training/** only %v do; use ModelRunner.NewFineTuner / NewTabularTrainer", f.dir, ip, wrappers)
			}
		}
	}
}
