THEROCK  ?= $HOME/therock-7.12
CXX      ?= $(THEROCK)/llvm/bin/clang++
HIPCC    ?= $(THEROCK)/bin/hipcc
BUNDLER  ?= $(THEROCK)/llvm/bin/clang-offload-bundler
OBJDUMP  ?= $(THEROCK)/llvm/bin/llvm-objdump

CXXFLAGS := -O3 -std=c++17 -Wall -Wextra -Iinclude -pthread

all: build/mi50_megakernel.hsaco build/test_gguf_sharder build/mi50_kfd_bench build/tier2_logit_runner

build:
	mkdir -p build benchmarks

build/mi50_megakernel.hsaco: kernels/mi50_megakernel.hip | build
	$(HIPCC) --genco --offload-arch=gfx906 -O3 -o build/mi50_megakernel.bundle kernels/mi50_megakernel.hip
	$(BUNDLER) --type=o --targets=hipv4-amdgcn-amd-amdhsa--gfx906 \
		--input=build/mi50_megakernel.bundle --output=build/mi50_megakernel.hsaco --unbundle

build/test_gguf_sharder: tests/test_gguf_sharder.cpp src/gguf_sharder.cpp include/gguf_sharder.hpp | build
	$(CXX) $(CXXFLAGS) tests/test_gguf_sharder.cpp src/gguf_sharder.cpp -o $@

build/mi50_kfd_bench: src/main_bench.cpp src/kfd_runtime.cpp src/gguf_sharder.cpp include/kfd_runtime.hpp include/gguf_sharder.hpp | build
	$(CXX) $(CXXFLAGS) src/main_bench.cpp src/kfd_runtime.cpp src/gguf_sharder.cpp -o $@

build/tier2_logit_runner: src/tier2_logit_runner.cpp src/kfd_runtime.cpp src/gguf_sharder.cpp include/kfd_runtime.hpp include/gguf_sharder.hpp | build
	$(CXX) $(CXXFLAGS) src/tier2_logit_runner.cpp src/kfd_runtime.cpp src/gguf_sharder.cpp -o $@

test-cpu: build/test_gguf_sharder
	./build/test_gguf_sharder

isa-audit: build/mi50_megakernel.hsaco
	@echo "=== GFX906 ELF KERNEL VGPR / SGPR / OCCUPANCY AUDIT ==="
	@$(OBJDUMP) --syms build/mi50_megakernel.hsaco | grep -E '\.(num_vgpr|numbered_sgpr|private_seg_size)$$' | sort
	@echo "=== KEY GFX906 INSTRUCTIONS (v_dot4_i32_i8, v_dot8_i32_i4, glc slc, readfirstlane) ==="
	@$(OBJDUMP) -d --mcpu=gfx906 build/mi50_megakernel.hsaco | grep -E '<(decode_gemv|prefill_|hbm2_stream|allreduce_)|v_dot4_i32_i8|v_dot8_i32_i4|global_load_dwordx4.*glc slc|v_readfirstlane_b32' | head -n 60

clean:
	rm -rf build

.PHONY: all test-cpu isa-audit clean
