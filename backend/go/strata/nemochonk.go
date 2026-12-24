package main

// Mistral's NemoChonk-Nano-95B-A7B. Strata runs it on its own engine program,
// strata-nemochonk, which is neither the program that runs the Qwen models nor
// strata-hy4 nor strata-inkling. Facts this file relies on (all from the Strata
// sources at the pinned commit and the engine's own usage text):
//
//   - The program speaks the same `--serve` line protocol as the other engines
//     (`INFO engine=ncx-serve-0 arch=nemochonk ...`, `READY <ctx> stop`, GEN, T,
//     DONE, STOP, QUIT) and ignores a flag it does not know, so the Qwen
//     engine's flags are never sent to it. The package that runs a `.strata`
//     pack uses ncx on CUDA/HIP and Metal on Apple Silicon; upstream packages
//     both under the name strata-nemochonk.
//   - The model is one file: a Strata pack (`NemoChonk-Nano-95B-A7B-Ultra.strata`
//     or `-Compact.strata`, `.strata` v3.1). There is no pack directory and no
//     `--pack`: the start line is `--model <file> --ctx <n>`. The engine plans
//     its own tiers, KV cache and expert placement, so nothing else is written:
//     not --tier, not --kv, not --promote, not --gpus.
//   - Two companion files sit beside the pack: the image reader (`Vision.strata`,
//     `--vision <file> [--vision-mode cpu|gpu]`) and the draft layer
//     (`DMTP5.strata`, `--dmtp5 <file>`; on Apple Silicon it is `--spec-pack`).
//     Neither is asked for by default: Strata measures drafting net slower on
//     every device it has tested, and the image reader costs VRAM.
//   - The pack carries no tokenizer: its manifest has no tokenizer section. The
//     tokenizer and the chat template come from the tokenizer.json and
//     chat_template.jinja files Strata publishes beside the packs, which Strata's
//     own nemochonk_tokenizer.py turns into the directory this backend reads.
//   - Pictures are read by the engine itself: one `image=<path>` key per picture
//     in prompt order, and one `[IMG]` placeholder per picture in the prompt.
//     There is no separate encoder program and no GENI request. The Apple Silicon
//     engine has no image reader at all.
//   - The model thinks by default (the chat template writes its thinking block):
//     the levels are `low`, `high` and `max`, `high` unless the request says
//     otherwise, and none/off turns it off. Its output is a stream of channel
//     tokens that Strata's NemochonkOutputParser turns into thinking, content
//     and tool calls. The token that ends a reply is `</s>` (id 2).
//   - The engine returns no logprobs and takes no logit bias, and it has no
//     repetition, frequency or presence penalty (the model card: never use one,
//     it crushes the structural tokens). It does take the small min_p its own
//     sampling uses, temperature 1.0 and top_p 1.0.
//   - The engine has no `--gpu` flag: it runs on the first visible CUDA or ROCm
//     device, so the card is picked with CUDA_VISIBLE_DEVICES or HIP_VISIBLE_DEVICES.

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
	"time"

	"github.com/mudler/xlog"

	pb "github.com/mudler/LocalAI/pkg/grpc/proto"
)

const (
	nemochonkVisionFile    = "Vision.strata"
	nemochonkDrafterFile   = "DMTP5.strata"
	nemochonkTokenizerFile = "tokenizer/tokenizer.json"
	nemochonkTemplateFile  = "tokenizer/chat_template.jinja"

	// nemochonkDefaultContext is the context Strata starts a NemoChonk pack with
	// when the model config names none: 128K, the value its family module
	// (strata_control/nemochonk_family.py) gives DEFAULT_CONTEXT. The packs read
	// up to 1M tokens and the engine plans the KV cache from the VRAM it finds at
	// the start, so a large context does not mean a large allocation up front.
	// Raise or lower it with ctx_size.
	nemochonkDefaultContext = 131072

	// nemochonkImageText is what NemoChonk's chat template writes for each
	// picture, and what this backend must put in the prompt per picture.
	nemochonkImageText = "[IMG]"
)

// nemochonkEOSTexts is the token that ends a NemoChonk reply.
var nemochonkEOSTexts = []string{"</s>"}

// defaultNemochonkEOSIDs is that token's id, for a tokenizer that cannot name it.
var defaultNemochonkEOSIDs = []int{2}

// nemochonkConfig is what the NemoChonk family needs beyond the shared load
// options.
type nemochonkConfig struct {
	native  string // the pack file: a .strata v3.1 build
	vision  string // the image reader file, or empty
	drafter string // the draft layer file, or empty

	tokenizerJSON string // tokenizer.json beside the pack
	chatTemplate  string // chat_template.jinja beside the pack

	visionDevice string // --vision-mode cpu|gpu, or empty for the engine's own rule
	wantDrafter  bool   // draft option: off unless asked for, as Strata's default is

	// Memory sizing for a 35-47 GiB model. All optional: empty leaves the
	// engine's own plan (it reads VRAM and RAM at the start).
	vramGib    string // --vram-gib, what the card may spend on this model
	ramGib     string // --ram-gib, what the machine may spend
	cpuExperts string // --cpu-experts, how many CPU threads place experts
	peerDevice string // --peer-device, the second card that holds the expert tier

	// Set while parsing: what to ask for. The engine reports the same facts in
	// its serve banner (`mtp=<0|1> images=<0|1>`), which this backend does not
	// read, and it has no separate `--info` answer about them.
	useDrafter bool
	useVision  bool
}

// parseNemochonk reads the options of a NemoChonk model. It finds no pack: the
// model is the file named by native, looked up in the model directory, and so
// are its companion files.
func parseNemochonk(c loadConfig, kv map[string]string, opts *pb.ModelOptions) (loadConfig, error) {
	dir := opts.GetModelFile()
	if dir == "" {
		dir = filepath.Join(opts.GetModelPath(), opts.GetModel())
	}
	dirs := []string{dir, opts.GetModelPath(), filepath.Dir(dir)}

	parseRuntime(&c, kv)
	if err := parseTimeouts(&c, kv); err != nil {
		return c, err
	}
	if c.ctxSize <= 0 {
		c.ctxSize = nemochonkDefaultContext
	}

	h := &nemochonkConfig{}
	if kv["native"] == "" {
		return c, errors.New("strata: family:nemochonk needs the native option: the pack file, for example native:NemoChonk-Nano-95B-A7B-Ultra.strata")
	}
	native, err := resolve(kv["native"], dirs...)
	if err != nil {
		return c, fmt.Errorf("strata: native option: %w", err)
	}
	h.native = native
	// The engine reads its own pack format only: unlike the other families there
	// is no GGUF to convert or run.
	if strings.EqualFold(filepath.Ext(native), ".gguf") {
		return c, fmt.Errorf("strata: native names %s, and the NemoChonk engine runs no GGUF file: use one of the published .strata packs", filepath.Base(native))
	}
	// The companion files are not models: naming one as the pack starts an engine
	// that cannot load it.
	for _, comp := range []struct {
		name string
		file string
	}{{"the image reader", nemochonkVisionFile}, {"the draft layer", nemochonkDrafterFile}} {
		if strings.EqualFold(filepath.Base(native), comp.file) {
			return c, fmt.Errorf("strata: native names %s, which is %s of a NemoChonk model and not a model: name the .strata pack file", filepath.Base(native), comp.name)
		}
	}
	// The other files sit next to the pack, or in the model directory.
	near := append([]string{filepath.Dir(native)}, dirs...)

	switch v := kv["vision"]; v {
	case "off":
	case "", "on":
		p, rerr := resolve(nemochonkVisionFile, near...)
		switch {
		case rerr == nil:
			h.vision = p
		case v == "on":
			return c, fmt.Errorf("strata: vision is on but the image reader file is missing: %w", rerr)
		}
	default:
		p, rerr := resolve(v, near...)
		if rerr != nil {
			return c, fmt.Errorf("strata: vision option: %w", rerr)
		}
		h.vision = p
	}
	switch v := kv["vision_device"]; v {
	case "":
	case "cpu", "gpu":
		h.visionDevice = v
	default:
		return c, fmt.Errorf("strata: vision_device %q must be cpu or gpu", v)
	}

	// Drafting is off unless asked for, which is Strata's own default: measuring
	// the draft layer on every device it has made it net slower everywhere.
	switch v := kv["drafter"]; v {
	case "", "off":
	case "auto", "dmtp5":
		h.wantDrafter = true
	default:
		return c, fmt.Errorf("strata: drafter %q must be dmtp5, auto or off", v)
	}
	if h.wantDrafter {
		name := kv["dmtp5"]
		if name == "" {
			name = nemochonkDrafterFile
		}
		p, rerr := resolve(name, near...)
		switch {
		case rerr == nil:
			h.drafter = p
		case kv["dmtp5"] != "":
			return c, fmt.Errorf("strata: dmtp5 option: %w", rerr)
		default:
			h.wantDrafter = false
			xlog.Info("strata: no draft layer file next to the model, so it starts without speculative decoding", "file", nemochonkDrafterFile)
		}
	}

	for _, o := range []struct {
		name string
		dst  *string
	}{{"tokenizer_json", &h.tokenizerJSON}, {"chat_template", &h.chatTemplate}} {
		name := kv[o.name]
		explicit := name != ""
		if !explicit {
			name = map[string]string{"tokenizer_json": nemochonkTokenizerFile, "chat_template": nemochonkTemplateFile}[o.name]
		}
		p, rerr := resolve(name, near...)
		switch {
		case rerr == nil:
			*o.dst = p
		case explicit:
			return c, fmt.Errorf("strata: %s option: %w", o.name, rerr)
		}
	}

	// Memory sizing for a 35-47 GiB model. All optional: an empty value leaves
	// the engine's own plan, which reads the VRAM and RAM it has at the start.
	for _, o := range []struct {
		name string
		dst  *string
	}{{"vram_gib", &h.vramGib}, {"ram_gib", &h.ramGib}} {
		v := kv[o.name]
		if v == "" {
			continue
		}
		f, ferr := strconv.ParseFloat(v, 64)
		if ferr != nil || f < 0 {
			return c, fmt.Errorf("strata: bad %s %q", o.name, v)
		}
		*o.dst = strconv.FormatFloat(f, 'f', -1, 64)
	}
	for _, o := range []struct {
		name string
		dst  *string
	}{{"cpu_experts", &h.cpuExperts}, {"peer_device", &h.peerDevice}} {
		v := kv[o.name]
		if v == "" {
			continue
		}
		n, ferr := strconv.Atoi(v)
		if ferr != nil || n < 0 {
			return c, fmt.Errorf("strata: bad %s %q", o.name, v)
		}
		*o.dst = strconv.Itoa(n)
	}

	h.useVision = h.vision != ""
	h.useDrafter = h.drafter != ""
	if c.mainGPU != "" {
		xlog.Warn("strata: the NemoChonk engine has no GPU flag, so the gpu setting does nothing: pick the card with CUDA_VISIBLE_DEVICES or HIP_VISIBLE_DEVICES", "gpu", c.mainGPU)
	}

	// The launcher picks the engine package by this variable; a user who runs
	// strata-nemochonk directly through engine_path is not affected by it.
	hasFamily := false
	for _, e := range c.env {
		hasFamily = hasFamily || strings.HasPrefix(e, engineFamilyEnv+"=")
	}
	if !hasFamily {
		c.env = append(c.env, engineFamilyEnv+"="+familyNemochonk)
	}

	c.nemochonk = h
	return c, nil
}

// nemochonkEngineArgs is the command line before --serve. Engine arguments given
// by the user come last so they can override what the options chose. Only these
// flags are written: ncx plans the rest itself and ignores anything else. The
// Metal engine names its draft pack --spec-pack instead of ncx's --dmtp5.
func (c loadConfig) nemochonkEngineArgs() []string {
	return c.nemochonkEngineArgsFor(runtime.GOOS)
}

// nemochonkEngineArgsFor takes the GOOS explicitly so both engine contracts can
// be tested without cross-compiling the backend.
func (c loadConfig) nemochonkEngineArgsFor(goos string) []string {
	h := c.nemochonk
	args := []string{"--model", h.native, "--ctx", strconv.Itoa(c.ctxSize)}
	if h.useVision && h.vision != "" {
		args = append(args, "--vision", h.vision)
		if h.visionDevice != "" {
			args = append(args, "--vision-mode", h.visionDevice)
		}
	}
	if h.drafter != "" {
		drafterFlag := "--dmtp5"
		if goos == "darwin" {
			drafterFlag = "--spec-pack"
		}
		args = append(args, drafterFlag, h.drafter)
	}
	if h.vramGib != "" {
		args = append(args, "--vram-gib", h.vramGib)
	}
	if h.ramGib != "" {
		args = append(args, "--ram-gib", h.ramGib)
	}
	if h.cpuExperts != "" {
		args = append(args, "--cpu-experts", h.cpuExperts)
	}
	if h.peerDevice != "" {
		args = append(args, "--peer-device", h.peerDevice)
	}
	return append(args, c.extraArgs...)
}

// --- tokenizer ---------------------------------------------------------------

// nemochonkTokenizerScript turns the published tokenizer.json and chat_template.jinja
// into the tokenizer directory with Strata's own tool. The pack has no manifest
// to read, so this is the only mode there is.
const nemochonkTokenizerScript = `import sys
sys.path.insert(0, sys.argv[1])
sys.path.insert(0, sys.argv[1] + "/tools")
import nemochonk_tokenizer
out = sys.argv[2] + "/tokenizer"
cfg = nemochonk_tokenizer.convert_files(sys.argv[3], sys.argv[4], out)
print("tokenizer: vocab %d, merges %d" % (cfg["vocab_size"], cfg["n_merges"]))
`

// nemochonkTokenizerJob asks for the tokenizer directory of one pack.
type nemochonkTokenizerJob struct {
	native        string
	tokenizerJSON string
	chatTemplate  string
	pack          string // the directory that gets a tokenizer/ subdirectory
	python        string
	strataRoot    string
	timeout       time.Duration
}

// nemochonkPackDir is where the tokenizer of a model file is kept: next to it,
// named after it.
func nemochonkPackDir(native string) string {
	return hy4PackDir(native)
}

// nemochonkStamp says which files a tokenizer directory was made from: their
// names and sizes. A replaced file makes the directory stale.
func nemochonkStamp(j nemochonkTokenizerJob) (string, error) {
	var b strings.Builder
	for _, p := range []string{j.native, j.tokenizerJSON, j.chatTemplate} {
		if p == "" {
			continue
		}
		st, err := os.Stat(p)
		if err != nil {
			return "", err
		}
		fmt.Fprintf(&b, "%s %d\n", filepath.Base(p), st.Size())
	}
	return b.String(), nil
}

var nemochonkTokenizerFiles = hy4TokenizerFiles

func nemochonkTokenizerComplete(pack, stamp string) bool {
	for _, f := range nemochonkTokenizerFiles {
		if !fileExists(filepath.Join(pack, "tokenizer", f)) {
			return false
		}
	}
	b, err := os.ReadFile(filepath.Join(pack, "source.txt")) // #nosec G304 -- a file this backend wrote next to the model
	return err == nil && string(b) == stamp
}

// prepareNemochonkTokenizer makes the tokenizer directory when it is not there
// yet. It builds in a staging directory that is renamed when it is done, so a
// stop part-way leaves nothing that looks finished.
func prepareNemochonkTokenizer(j nemochonkTokenizerJob) error {
	stamp, err := nemochonkStamp(j)
	if err != nil {
		return err
	}
	if nemochonkTokenizerComplete(j.pack, stamp) {
		return nil
	}
	script := filepath.Join(j.strataRoot, "tools", "nemochonk_tokenizer.py")
	if !fileExists(script) {
		return fmt.Errorf("the tokenizer tool %s is missing: this backend image carries an older Strata source tree, or strata_root points at a tree without it", script)
	}
	if j.tokenizerJSON == "" || j.chatTemplate == "" {
		return fmt.Errorf("no tokenizer: put %s and %s next to the pack (Strata publishes them with its packs), or name them with the tokenizer_json and chat_template options", nemochonkTokenizerFile, nemochonkTemplateFile)
	}
	python, err := resolveInterpreter(j.python)
	if err != nil {
		return fmt.Errorf("python: %w", err)
	}

	stage := j.pack + ".partial"
	if err := os.RemoveAll(stage); err != nil { // an earlier stop; only this backend makes this name
		return err
	}
	if err := os.MkdirAll(stage, 0o750); err != nil {
		return err
	}
	ok := false
	defer func() {
		if !ok {
			_ = os.RemoveAll(stage)
		}
	}()

	timeout := j.timeout
	if timeout <= 0 {
		timeout = 5 * time.Minute
	}
	ctx, cancel := context.WithTimeout(context.Background(), timeout)
	defer cancel()
	argv := []string{"-I", "-c", nemochonkTokenizerScript, j.strataRoot, stage, j.tokenizerJSON, j.chatTemplate}
	cmd := exec.CommandContext(ctx, python, argv...) // #nosec G204 -- interpreter from the python option, fixed script, paths as argv
	cmd.Env = append(os.Environ(), "PYTHONUTF8=1", "PYTHONIOENCODING=utf-8")
	var tail bytes.Buffer
	cmd.Stdout, cmd.Stderr = &tail, &tail
	xlog.Info("strata: making the NemoChonk tokenizer (first load only)", "model", filepath.Base(j.native))
	if err := cmd.Run(); err != nil {
		return fmt.Errorf("the tokenizer tool failed: %w\n%s", err, lastLines(tail.String(), 20))
	}
	if err := os.WriteFile(filepath.Join(stage, "source.txt"), []byte(stamp), 0o600); err != nil {
		return err
	}
	if !nemochonkTokenizerComplete(stage, stamp) {
		return fmt.Errorf("the tokenizer tool ended without a finished tokenizer in %s\n%s", stage, lastLines(tail.String(), 20))
	}
	if err := os.RemoveAll(j.pack); err != nil { // a stale one
		return err
	}
	if err := os.Rename(stage, j.pack); err != nil {
		return err
	}
	ok = true
	return nil
}

// prepareNemochonk makes the tokenizer directory from the tokenizer.json and the
// chat template beside the pack and sets the pack the tokenizer helper reads.
// Unlike Hy4 and Inkling there is nothing to ask the engine: ncx's --info prints
// the pack's own sections and no facts about itself, so the file names decide what
// the model can do. The tokenizer directory is never read by the engine, which
// takes its token ids from the pack, and it is written with mode 0750, so a host
// that runs the engine as another user can still read it.
func (s *Strata) prepareNemochonk(c *loadConfig) error {
	h := c.nemochonk
	if c.strataRoot == "" {
		return errors.New("strata: strata_root option (a Strata source checkout, used for its tokenizer and chat template) is required")
	}
	pack := nemochonkPackDir(h.native)
	if err := s.prepareNemochonkTokenizer(nemochonkTokenizerJob{
		native: h.native, tokenizerJSON: h.tokenizerJSON, chatTemplate: h.chatTemplate,
		pack: pack, python: c.python, strataRoot: c.strataRoot, timeout: c.readyTimeout,
	}); err != nil {
		return fmt.Errorf("strata: cannot make the tokenizer from %s and %s: %w",
			filepath.Base(h.tokenizerJSON), filepath.Base(h.chatTemplate), err)
	}
	c.pack = pack
	return nil
}

// nemochonkPenaltyRefusal names a sampling request ncx has no key for, or "" when
// there is none. Its serve protocol reads temperature, top_p, min_p, top_k and
// seed: it never penalises a token that was already used, so the only thing that
// controls how often the model repeats itself is its own habits, and a request
// that asks for a penalty would quietly be answered without one.
func nemochonkPenaltyRefusal(opts *pb.PredictOptions) string {
	if p := opts.GetPenalty(); p > 0 && p != 1 {
		return "repetition_penalty"
	}
	if opts.GetFrequencyPenalty() != 0 {
		return "frequency_penalty"
	}
	if opts.GetPresencePenalty() != 0 {
		return "presence_penalty"
	}
	return ""
}
