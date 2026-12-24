package main

import (
	"os"
	"os/exec"
	"path/filepath"

	. "github.com/onsi/ginkgo/v2"
	. "github.com/onsi/gomega"
)

// The guard is a shell script that runs while the image is built, so the specs run
// it the way the Makefile does: on a Strata checkout and a strata-src built in a
// temporary directory. No engine package and no network are involved.
var _ = Describe("check-modules", func() {
	type tree struct{ src, pkg string }

	// build writes a checkout holding the given tools/ modules, and a strata-src
	// holding the given files (paths relative to strata-src).
	build := func(upstreamTools []string, files map[string]string) tree {
		root := GinkgoT().TempDir()
		src := filepath.Join(root, "sources", "strata")
		pkg := filepath.Join(root, "strata-src")
		Expect(os.MkdirAll(filepath.Join(src, "tools"), 0o755)).To(Succeed())
		Expect(os.MkdirAll(filepath.Join(pkg, "serve"), 0o755)).To(Succeed())
		Expect(os.MkdirAll(filepath.Join(pkg, "tools"), 0o755)).To(Succeed())
		Expect(os.MkdirAll(filepath.Join(pkg, "strata_control"), 0o755)).To(Succeed())
		// Every checkout ships the tokenizer module, and a serve package has a
		// marker; the specs add what they are about on top.
		for _, name := range append([]string{"strata_tokenizer"}, upstreamTools...) {
			Expect(os.WriteFile(filepath.Join(src, "tools", name+".py"), nil, 0o644)).To(Succeed())
		}
		Expect(os.WriteFile(filepath.Join(src, "LICENSE"), nil, 0o644)).To(Succeed())
		if _, ok := files["serve/__init__.py"]; !ok {
			Expect(os.WriteFile(filepath.Join(pkg, "serve", "__init__.py"), nil, 0o644)).To(Succeed())
		}
		for rel, body := range files {
			full := filepath.Join(pkg, rel)
			Expect(os.MkdirAll(filepath.Dir(full), 0o755)).To(Succeed())
			Expect(os.WriteFile(full, []byte(body), 0o644)).To(Succeed())
		}
		// The tools check lists the tree's tools/ folder with git ls-tree, as the
		// sparse checkout does not materialise the files the package skips.
		git(src, "init", "-q")
		git(src, "add", "-A")
		git(src, "-c", "user.name=strata", "-c", "user.email=strata@example.com",
			"commit", "-q", "--no-gpg-sign", "-m", "fixture")
		return tree{src: src, pkg: pkg}
	}

	run := func(t tree) (string, error) {
		out, err := exec.Command("sh", "check-modules.sh", t.src, t.pkg).CombinedOutput()
		return string(out), err
	}

	// The five ways upstream writes the import of a serve module.
	forms := map[string]string{
		"from serve import x":   "from serve import qwen4_dialect\n",
		"from serve.x import y": "from serve.qwen4_dialect import is_qwen4_template\n",
		"import serve.x":        "import serve.qwen4_dialect\n",
		"from . import x":       "from . import qwen4_dialect\n",
		"from .x import y":      "from .qwen4_dialect import is_qwen4_template\n",
	}

	for name, line := range forms {
		It("flags a missing serve module imported as "+name, func() {
			t := build(nil, map[string]string{"serve/__init__.py": line})
			out, err := run(t)
			Expect(err).To(HaveOccurred(), out)
			Expect(out).To(ContainSubstring("serve/qwen4_dialect.py"))
		})

		It("passes a shipped serve module imported as "+name, func() {
			t := build(nil, map[string]string{
				"serve/__init__.py":      line,
				"serve/qwen4_dialect.py": "",
			})
			out, err := run(t)
			Expect(err).NotTo(HaveOccurred(), out)
			Expect(out).To(ContainSubstring("every Strata module that is imported is shipped"))
		})
	}

	It("passes a serve module that ships as a package", func() {
		t := build(nil, map[string]string{
			"serve/__init__.py":                   "from serve.server_parts.opencc_filter import f\n",
			"serve/server_parts/__init__.py":      "",
			"serve/server_parts/opencc_filter.py": "",
		})
		out, err := run(t)
		Expect(err).NotTo(HaveOccurred(), out)
	})

	It("flags a serve package that is not shipped", func() {
		t := build(nil, map[string]string{"serve/__init__.py": "from serve.server_parts.opencc_filter import f\n"})
		out, err := run(t)
		Expect(err).To(HaveOccurred(), out)
		Expect(out).To(ContainSubstring("serve/server_parts.py"))
	})

	It("reads a multi-name import and its aliases", func() {
		t := build(nil, map[string]string{
			"serve/__init__.py":   "from serve import toolformat as _toolformat, qwen4_dialect\n",
			"serve/toolformat.py": "",
		})
		out, err := run(t)
		Expect(err).To(HaveOccurred(), out)
		Expect(out).To(ContainSubstring("serve/qwen4_dialect.py"))
		Expect(out).NotTo(ContainSubstring("serve/toolformat.py"))
	})

	It("flags a tools module the checkout has and the package does not", func() {
		t := build([]string{"iq_pack"}, map[string]string{"tools/helper.py": "import iq_pack\n"})
		out, err := run(t)
		Expect(err).To(HaveOccurred(), out)
		Expect(out).To(ContainSubstring("tools/iq_pack.py"))
	})

	It("passes a tools module both have", func() {
		t := build([]string{"iq_pack"}, map[string]string{
			"tools/helper.py":  "from iq_pack import main\n",
			"tools/iq_pack.py": "",
		})
		out, err := run(t)
		Expect(err).NotTo(HaveOccurred(), out)
	})

	It("leaves a standard library import alone", func() {
		t := build([]string{"iq_pack"}, map[string]string{"tools/helper.py": "import json\nimport os\n"})
		out, err := run(t)
		Expect(err).NotTo(HaveOccurred(), out)
	})

	// The NemoChonk family imports strata_control.nemochonk_family from
	// serve/frontend.py, serve/nemochonk_dialect.py and
	// tools/nemochonk_tokenizer.py; the shipped package must carry it.
	It("flags a missing strata_control module imported as `from strata_control import x`", func() {
		t := build(nil, map[string]string{"serve/__init__.py": "from strata_control import nemochonk_family\n"})
		out, err := run(t)
		Expect(err).To(HaveOccurred(), out)
		Expect(out).To(ContainSubstring("strata_control/nemochonk_family.py"))
	})

	It("flags a missing strata_control module imported as `from strata_control.x import y`", func() {
		t := build(nil, map[string]string{"tools/helper.py": "from strata_control.nemochonk_family import REASONING_ALIASES\n"})
		out, err := run(t)
		Expect(err).To(HaveOccurred(), out)
		Expect(out).To(ContainSubstring("strata_control/nemochonk_family.py"))
	})

	It("passes a shipped strata_control module", func() {
		t := build(nil, map[string]string{
			"serve/__init__.py":                  "from strata_control import nemochonk_family\n",
			"strata_control/nemochonk_family.py": "",
		})
		out, err := run(t)
		Expect(err).NotTo(HaveOccurred(), out)
		Expect(out).To(ContainSubstring("every Strata module that is imported is shipped"))
	})

	// The checker scans serve/ and tools/, not strata_control/. The shipped
	// family module's lazy imports are in companion/run-config helpers the
	// backend never calls, so they must not make the guard demand the control
	// package.
	It("does not scan strata_control files for further imports", func() {
		t := build(nil, map[string]string{
			"serve/__init__.py":                  "from strata_control import nemochonk_family\n",
			"strata_control/nemochonk_family.py": "from strata_control import nemochonk_fit\n",
		})
		out, err := run(t)
		Expect(err).NotTo(HaveOccurred(), out)
	})

	// tools/_paths.py imports strata_control.discovery inside a try/except
	// that swallows the failure, so a missing discovery is not a load error.
	It("leaves the best-effort strata_control.discovery import alone", func() {
		t := build(nil, map[string]string{"tools/_paths.py": "from strata_control import discovery\n"})
		out, err := run(t)
		Expect(err).NotTo(HaveOccurred(), out)
	})

	It("refuses a package without a serve directory", func() {
		t := build(nil, nil)
		Expect(os.RemoveAll(filepath.Join(t.pkg, "serve"))).To(Succeed())
		out, err := run(t)
		Expect(err).To(HaveOccurred(), out)
		Expect(out).To(ContainSubstring("serve is missing"))
	})
})

func git(dir string, args ...string) {
	cmd := exec.Command("git", append([]string{"-C", dir}, args...)...)
	out, err := cmd.CombinedOutput()
	ExpectWithOffset(1, err).NotTo(HaveOccurred(), string(out))
}
