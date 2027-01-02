THEROCK  ?= $MNT/coding/opt/therock-7.12
CXX      ?= $(THEROCK)/llvm/bin/clang++
HIPCC    ?= $(THEROCK)/bin/hipcc
BUNDLER  ?= $(THEROCK)/llvm/bin/clang-offload-bundler
OBJDUMP  ?= $(THEROCK)/llvm/bin/llvm-objdump

CXXFLAGS := -O3 -std=c++17 -Wall -Wextra -Iinclude -pthread -fopenmp

all: build/mi50_megakernel.hsaco build/qwen4exp_kernels.hsaco build/vj_quant_ops.hsaco build/vj_kv_flash_ops.hsaco build/vj_ssm_neumann_ops.hsaco build/vegajet_megakernel_vm.hsaco build/test_gguf_sharder build/test_quant_repacker build/test_vj_quant_gpu build/test_grid_planner build/test_spec_engine build/test_asymmetric_tp build/test_kv_controller build/test_ssm_state build/test_graph_compiler build/mi50_kfd_bench build/tier2_logit_runner build/qwen4exp_runner

build:
	mkdir -p build benchmarks

build/mi50_megakernel.hsaco: kernels/mi50_megakernel.hip | build
	$(HIPCC) --genco --offload-arch=gfx906 -O3 -o build/mi50_megakernel.bundle kernels/mi50_megakernel.hip
	$(BUNDLER) --type=o --targets=hipv4-amdgcn-amd-amdhsa--gfx906 \
		--input=build/mi50_megakernel.bundle --output=build/mi50_megakernel.hsaco --unbundle

build/vj_quant_ops.hsaco: kernels/vj_quant_ops.hiph | build
	$(HIPCC) --genco --offload-arch=gfx906 -O3 -Wno-pragma-once-outside-header -x hip -Iinclude -o build/vj_quant_ops.bundle kernels/vj_quant_ops.hiph
	$(BUNDLER) --type=o --targets=hipv4-amdgcn-amd-amdhsa--gfx906 \
		--input=build/vj_quant_ops.bundle --output=build/vj_quant_ops.hsaco --unbundle
	@if $(OBJDUMP) --syms build/vj_quant_ops.hsaco | grep '\.private_seg_size$$' | grep -qv '^0000000000000000'; then \
		echo "FATAL: non-zero private_seg_size spill detected in vj_quant_ops.hsaco!"; \
		$(OBJDUMP) --syms build/vj_quant_ops.hsaco | grep '\.private_seg_size$$' | grep -v '^0000000000000000'; \
		exit 1; \
	fi

build/qwen4exp_kernels.hsaco: kernels/qwen4exp_kernels.hip kernels/qwen4exp_batch_mtp.hiph kernels/vj_quant_ops.hiph kernels/vj_prefill_ops.hiph include/ggml_iq_tables.hpp include/qwen4exp_super_desc.hpp | build
	$(HIPCC) --genco --offload-arch=gfx906 -O3 -Iinclude -o build/qwen4exp_kernels.bundle kernels/qwen4exp_kernels.hip
	$(BUNDLER) --type=o --targets=hipv4-amdgcn-amd-amdhsa--gfx906 \
		--input=build/qwen4exp_kernels.bundle --output=build/qwen4exp_kernels.hsaco --unbundle
	@if $(OBJDUMP) --syms build/qwen4exp_kernels.hsaco | grep '\.private_seg_size$$' | grep -qv '^0000000000000000'; then \
		echo "FATAL: non-zero private_seg_size spill detected!"; \
		$(OBJDUMP) --syms build/qwen4exp_kernels.hsaco | grep '\.private_seg_size$$' | grep -v '^0000000000000000'; \
		exit 1; \
	fi

build/test_gguf_sharder: tests/test_gguf_sharder.cpp src/gguf_sharder.cpp include/gguf_sharder.hpp | build
	$(CXX) $(CXXFLAGS) tests/test_gguf_sharder.cpp src/gguf_sharder.cpp -o $@

build/test_quant_repacker: tests/test_quant_repacker.cpp src/quant_repacker.cpp include/quant_repacker.hpp include/ggml_iq_tables.hpp | build
	$(CXX) $(CXXFLAGS) tests/test_quant_repacker.cpp src/quant_repacker.cpp -o $@

build/test_vj_quant_gpu: tests/test_vj_quant_gpu.cpp src/quant_repacker.cpp src/kfd_runtime.cpp include/quant_repacker.hpp include/kfd_runtime.hpp | build
	$(CXX) $(CXXFLAGS) tests/test_vj_quant_gpu.cpp src/quant_repacker.cpp src/kfd_runtime.cpp -o $@

build/test_grid_planner: tests/test_grid_planner.cpp src/grid_planner.cpp src/quant_repacker.cpp src/kfd_runtime.cpp include/grid_planner.hpp include/quant_repacker.hpp include/kfd_runtime.hpp | build
	$(CXX) $(CXXFLAGS) tests/test_grid_planner.cpp src/grid_planner.cpp src/quant_repacker.cpp src/kfd_runtime.cpp -o $@

build/test_spec_engine: tests/test_spec_engine.cpp src/spec_engine.cpp include/spec_engine.hpp | build
	$(CXX) $(CXXFLAGS) tests/test_spec_engine.cpp src/spec_engine.cpp -o $@

build/test_asymmetric_tp: tests/test_asymmetric_tp.cpp src/asymmetric_tp.cpp src/quant_repacker.cpp src/kfd_runtime.cpp include/asymmetric_tp.hpp include/quant_repacker.hpp include/kfd_runtime.hpp | build
	$(CXX) $(CXXFLAGS) tests/test_asymmetric_tp.cpp src/asymmetric_tp.cpp src/quant_repacker.cpp src/kfd_runtime.cpp -o $@

build/vj_kv_flash_ops.hsaco: kernels/vj_kv_flash_ops.hiph | build
	$(HIPCC) --genco --offload-arch=gfx906 -O3 -Wno-pragma-once-outside-header -x hip -Iinclude -o build/vj_kv_flash_ops.bundle kernels/vj_kv_flash_ops.hiph
	$(BUNDLER) --type=o --targets=hipv4-amdgcn-amd-amdhsa--gfx906 \
		--input=build/vj_kv_flash_ops.bundle --output=build/vj_kv_flash_ops.hsaco --unbundle
	@if $(OBJDUMP) --syms build/vj_kv_flash_ops.hsaco | grep '\.private_seg_size$$' | grep -qv '^0000000000000000'; then \
		echo "FATAL: non-zero private_seg_size spill detected in vj_kv_flash_ops.hsaco!"; \
		$(OBJDUMP) --syms build/vj_kv_flash_ops.hsaco | grep '\.private_seg_size$$' | grep -v '^0000000000000000'; \
		exit 1; \
	fi

build/test_kv_controller: tests/test_kv_controller.cpp src/kv_controller.cpp src/quant_repacker.cpp src/kfd_runtime.cpp include/kv_controller.hpp include/quant_repacker.hpp include/kfd_runtime.hpp | build
	$(CXX) $(CXXFLAGS) tests/test_kv_controller.cpp src/kv_controller.cpp src/quant_repacker.cpp src/kfd_runtime.cpp -o $@

build/vj_ssm_neumann_ops.hsaco: kernels/vj_ssm_neumann_ops.hiph | build
	$(HIPCC) --genco --offload-arch=gfx906 -O3 -Wno-pragma-once-outside-header -x hip -Iinclude -o build/vj_ssm_neumann_ops.bundle kernels/vj_ssm_neumann_ops.hiph
	$(BUNDLER) --type=o --targets=hipv4-amdgcn-amd-amdhsa--gfx906 \
		--input=build/vj_ssm_neumann_ops.bundle --output=build/vj_ssm_neumann_ops.hsaco --unbundle
	@if $(OBJDUMP) --syms build/vj_ssm_neumann_ops.hsaco | grep '\.private_seg_size$$' | grep -qv '^0000000000000000'; then \
		echo "FATAL: non-zero private_seg_size spill detected in vj_ssm_neumann_ops.hsaco!"; \
		$(OBJDUMP) --syms build/vj_ssm_neumann_ops.hsaco | grep '\.private_seg_size$$' | grep -v '^0000000000000000'; \
		exit 1; \
	fi

build/test_ssm_state: tests/test_ssm_state.cpp src/ssm_state.cpp src/kfd_runtime.cpp include/ssm_state.hpp include/kfd_runtime.hpp | build
	$(CXX) $(CXXFLAGS) tests/test_ssm_state.cpp src/ssm_state.cpp src/kfd_runtime.cpp -o $@

build/vegajet_megakernel_vm.hsaco: kernels/vegajet_megakernel_vm.hip | build
	$(HIPCC) --genco --offload-arch=gfx906 -O3 -Iinclude -o build/vegajet_megakernel_vm.bundle kernels/vegajet_megakernel_vm.hip
	$(BUNDLER) --type=o --targets=hipv4-amdgcn-amd-amdhsa--gfx906 \
		--input=build/vegajet_megakernel_vm.bundle --output=build/vegajet_megakernel_vm.hsaco --unbundle
	@if $(OBJDUMP) --syms build/vegajet_megakernel_vm.hsaco | grep '\.private_seg_size$$' | grep -qv '^0000000000000000'; then \
		echo "FATAL: non-zero private_seg_size spill detected in vegajet_megakernel_vm.hsaco!"; \
		$(OBJDUMP) --syms build/vegajet_megakernel_vm.hsaco | grep '\.private_seg_size$$' | grep -v '^0000000000000000'; \
		exit 1; \
	fi

build/test_graph_compiler: tests/test_graph_compiler.cpp src/graph_compiler.cpp src/quant_repacker.cpp src/kfd_runtime.cpp include/graph_compiler.hpp include/quant_repacker.hpp include/kfd_runtime.hpp | build
	$(CXX) $(CXXFLAGS) tests/test_graph_compiler.cpp src/graph_compiler.cpp src/quant_repacker.cpp src/kfd_runtime.cpp -o $@

build/mi50_kfd_bench: src/main_bench.cpp src/kfd_runtime.cpp src/gguf_sharder.cpp include/kfd_runtime.hpp include/gguf_sharder.hpp | build
	$(CXX) $(CXXFLAGS) src/main_bench.cpp src/kfd_runtime.cpp src/gguf_sharder.cpp -o $@

build/tier2_logit_runner: src/tier2_logit_runner.cpp src/kfd_runtime.cpp src/gguf_sharder.cpp include/kfd_runtime.hpp include/gguf_sharder.hpp | build
	$(CXX) $(CXXFLAGS) src/tier2_logit_runner.cpp src/kfd_runtime.cpp src/gguf_sharder.cpp -o $@

build/qwen4exp_runner: src/qwen4exp_runner.cpp src/qwen4exp_loader.cpp src/quant_repacker.cpp src/spec_engine.cpp src/kfd_runtime.cpp include/qwen4exp_model.hpp include/quant_repacker.hpp include/spec_engine.hpp include/kfd_runtime.hpp include/ggml_iq_tables.hpp | build
	$(CXX) $(CXXFLAGS) src/qwen4exp_runner.cpp src/qwen4exp_loader.cpp src/quant_repacker.cpp src/spec_engine.cpp src/kfd_runtime.cpp -o $@

build/hbm2_arena_soak: tests/hbm2_arena_soak.cpp src/kfd_runtime.cpp include/kfd_runtime.hpp | build
	$(CXX) $(CXXFLAGS) tests/hbm2_arena_soak.cpp src/kfd_runtime.cpp -o $@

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
