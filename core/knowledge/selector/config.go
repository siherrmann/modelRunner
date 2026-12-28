package selector

import (
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"sort"

	"github.com/siherrmann/modelrunner/core/modalities/llm"
)

// ConfigPathFor is where the head configuration of a model file lives: next to the model.
func ConfigPathFor(model string) string { return model + ".attn.json" }

// LoadConfig reads and checks a head configuration file.
func LoadConfig(path string) (*Config, error) {
	b, err := os.ReadFile(path) // #nosec G304 -- the profile next to the model file the caller names
	if err != nil {
		return nil, err
	}
	var c Config
	if err := json.Unmarshal(b, &c); err != nil {
		return nil, fmt.Errorf("selector: %s: %w", path, err)
	}
	if err := c.Validate(); err != nil {
		return nil, fmt.Errorf("selector: %s: %w", path, err)
	}
	return &c, nil
}

// Save writes the configuration.
func (c *Config) Save(path string) error {
	b, err := json.MarshalIndent(c, "", " ")
	if err != nil {
		return err
	}
	return os.WriteFile(path, b, 0o600)
}

// Validate checks what can be checked without the model: one prefill in the given order, at least one weighted head, Group 0 or 1.
func (c *Config) Validate() error {
	if len(c.Orders) > 1 || (len(c.Orders) == 1 && c.Orders[0] != "orig") {
		return fmt.Errorf("the config measures the arrangements %v; the selection runs one prefill in the given order (orders [\"orig\"] or empty): write a config for it", c.Orders)
	}
	if c.Group != 0 && c.Group != 1 {
		return fmt.Errorf("group %d: want 0 (all question rows) or 1 (the last rows)", c.Group)
	}
	weighted := false
	for _, row := range c.Weight {
		for _, w := range row {
			if w != 0 {
				weighted = true
			}
		}
	}
	if !weighted {
		return fmt.Errorf("the config weights no (layer, head)")
	}
	return nil
}

// resolveConfig finds the head configuration of a model: Options.Config, else the explicit path, else <model>.attn.json, else the automatic choice of a head profile
// (<model>.rheads.json, ConfigFromProfile). Nothing found is ErrNotCalibrated (wrapped) naming what to provide.
func resolveConfig(o Options) (*Config, string, error) {
	if o.Config != nil {
		return o.Config, "Options.Config", o.Config.Validate()
	}
	if o.ConfigPath != "" {
		c, err := LoadConfig(o.ConfigPath)
		return c, o.ConfigPath, err
	}
	p := ConfigPathFor(o.Model)
	c, err := LoadConfig(p)
	if err == nil {
		return c, p, nil
	}
	if !errors.Is(err, os.ErrNotExist) {
		return nil, p, err
	}
	prof, perr := llm.LoadHeadProfile(o.Model, nil)
	if perr == nil {
		c, err := ConfigFromProfile(prof, ProfileSelectOptions)
		if err != nil {
			return nil, p, fmt.Errorf("selector: the head profile %s: %w", llm.HeadProfilePath(o.Model), err)
		}
		return c, llm.HeadProfilePath(o.Model), nil
	}
	if !errors.Is(perr, os.ErrNotExist) {
		return nil, p, fmt.Errorf("%w: %s: %v", ErrNotCalibrated, o.Model, perr)
	}
	return nil, p, fmt.Errorf("%w: %s: put a config (JSON of selector.Config) at %s, give Options.ConfigPath, or calibrate it (selector.NewCalibrator; the profile is stored at %s)",
		ErrNotCalibrated, o.Model, p, llm.HeadProfilePath(o.Model))
}

// OrderOfScores is the candidate order for the block scores s: best first, ties in input order, after the optional fusion with the input rank (RRF k=60).
func (c *Config) OrderOfScores(s []float64) []int {
	ord := rankOrder(s)
	if !c.FuseR0 {
		return ord
	}
	fused := make([]float64, len(s))
	for r, ci := range ord {
		fused[ci] = 1/float64(60+r+1) + 1/float64(60+ci+1)
	}
	return rankOrder(fused)
}

func rankOrder(s []float64) []int {
	idx := make([]int, len(s))
	for i := range idx {
		idx[i] = i
	}
	sort.SliceStable(idx, func(a, b int) bool { return s[idx[a]] > s[idx[b]] })
	return idx
}
