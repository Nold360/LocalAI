package main

import (
	. "github.com/onsi/ginkgo/v2"
	. "github.com/onsi/gomega"
)

var _ = Describe("nemochonk engine args", func() {
	config := func() loadConfig {
		return loadConfig{
			ctxSize:   nemochonkDefaultContext,
			extraArgs: []string{"--trace"},
			nemochonk: &nemochonkConfig{
				native:     "/models/NemoChonk-Nano-95B-A7B-Compact.strata",
				drafter:    "/models/NemoChonk-Nano-95B-A7B-DMTP5.strata",
				useDrafter: true,
			},
		}
	}

	It("uses the Metal draft-pack flag on Apple Silicon", func() {
		Expect(config().nemochonkEngineArgsFor("darwin")).To(Equal([]string{
			"--model", "/models/NemoChonk-Nano-95B-A7B-Compact.strata",
			"--ctx", "131072",
			"--spec-pack", "/models/NemoChonk-Nano-95B-A7B-DMTP5.strata",
			"--trace",
		}))
	})

	It("keeps the ncx draft flag on other targets", func() {
		Expect(config().nemochonkEngineArgsFor("linux")).To(Equal([]string{
			"--model", "/models/NemoChonk-Nano-95B-A7B-Compact.strata",
			"--ctx", "131072",
			"--dmtp5", "/models/NemoChonk-Nano-95B-A7B-DMTP5.strata",
			"--trace",
		}))
	})
})
