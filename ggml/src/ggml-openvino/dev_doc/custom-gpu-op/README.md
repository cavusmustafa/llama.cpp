# Custom GPU Kernels in ggml-openvino: a Minimal Guide

This guide shows how to run a llama.cpp (ggml) op with your own GPU kernel through the OpenVINO backend.
The kernel and its XML file are explained in the OpenVINO guide [Custom GPU Kernels in OpenVINO](https://github.com/cavusmustafa/openvino/tree/gpu-custom-op-sample/src/plugins/intel_gpu/docs/custom_op_sample). This guide adds the backend side: translating a ggml op into the custom op and passing the kernel to the GPU.

The example runs the ggml op `GLU` of type `SWIGLU` (gated linear unit with SiLU, the activation in the feed-forward layers of Llama, Qwen and most other LLMs) with the custom op `CustomSwiGLU`:

```
out = silu(gate) * up,   silu(x) = x * sigmoid(x)
```

It is off by default and switched on with one environment variable. Tested on an Intel Core Ultra 7 356H (Arc iGPU) with Llama-3.2-1B and Qwen3.5-0.8B, on OpenVINO 2026.5 and master (commit `de814b235b`).

## Terms

| Term | Meaning |
|---|---|
| ggml op, ggml graph | The operations llama.cpp builds for each batch of tokens, such as `MUL_MAT` or `GLU`. |
| Backend | The part of llama.cpp that runs a ggml graph on a device. ggml-openvino converts each ggml graph into an OpenVINO model and runs it. |
| Translator | A function in ggml-openvino that turns one ggml op into OpenVINO ops. The op table maps each ggml op to its translator. |
| GPU plugin | The part of OpenVINO that compiles and runs models on Intel GPUs. |
| Custom op | An OpenVINO op class that you define. The GPU plugin runs it with your OpenCL kernel, named in an XML file. |
| Kernel, work-item | A function that runs on the GPU (OpenCL C). Each work-item is one GPU thread running it. |
| View | A tensor that is a part of a larger tensor, without a copy. Its *pitches* are the steps between neighbouring elements in each dimension. |
| Prefill, decode | Prefill processes the prompt (many tokens at once). Decode then generates one token at a time. |

## How it works

![From a ggml op to the custom kernel](flow.svg)

The op table sends `GGML_GLU_OP_SWIGLU` to `translate_glu_swiglu()`. With `GGML_OPENVINO_CUSTOM_SWIGLU` set, the translator builds one `CustomSwiGLU` node instead of `Swish` and `Multiply`, and the backend compiles the model with the GPU option `CONFIG_FILE=<the XML file>`. The GPU plugin then runs your kernel for every `CustomSwiGLU` node.

## Steps to add your own kernel

**1. Write the kernel and the XML file** ([custom_swiglu.cl](custom_swiglu.cl), [custom_swiglu.xml](custom_swiglu.xml)). They work as in the [OpenVINO guide](https://github.com/cavusmustafa/openvino/tree/gpu-custom-op-sample/src/plugins/intel_gpu/docs/custom_op_sample#steps-to-add-your-own-kernel), with one difference: in ggml-openvino an input is often a view (for example the `gate` half of one `gate|up` tensor), and the GPU plugin may keep it as an offset into the larger tensor. The kernel therefore reads each element through `INPUTn_OFFSET` and `INPUTn_PITCHES` instead of a plain index:

```c
#define INDEX(T, b, f, y, x) \
    (T##_OFFSET + (b) * T##_PITCHES[0] + (f) * T##_PITCHES[1] + (y) * T##_PITCHES[2] + (x) * T##_PITCHES[3])

const float g = convert_float(gate[INDEX(INPUT0, b, f, y, x)]);
```

The GPU runs in f16 by default, so the kernel gets `half` inputs; it computes in `float`.

**2. Add the op class** ([openvino/op/custom_swiglu.hpp](../../openvino/op/custom_swiglu.hpp)). The same class as in the OpenVINO guide: it gives the output shape and type, and its `beta` attribute becomes `#define BETA` in the kernel.

**3. Change the translator** ([openvino/op/glu_swiglu.cpp](../../openvino/op/glu_swiglu.cpp)). Include `custom_swiglu.hpp` and `ggml-openvino/ggml-openvino-extra.h`. The existing code already prepares `gate` and `up` (views, one-input split, swapped order). Only the last step changes:

```cpp
OutputVector translate_glu_swiglu(const NodeContext & context) {
    auto [src0, src1] = get_glu_inputs(context);

    // GGML_OPENVINO_CUSTOM_SWIGLU: run the op with the custom GPU kernel instead of Swish and Multiply.
    // GPU custom kernels do not take bf16, so other types keep the built-in ops.
    const auto type = src0.get_element_type();
    if (ggml_openvino_custom_swiglu_config() != nullptr && (type == ov::element::f32 || type == ov::element::f16)) {
        auto res = std::make_shared<CustomSwiGLU>(src0, src1);
        return rename_outputs_with_suffix({res}, context.get_name());
    }

    auto silu = std::make_shared<ov::op::v4::Swish>(src0);  // built-in path, unchanged
    ...
```

![How the translator maps the ggml op to the custom op and the kernel](translation.svg)

**4. Add the switch.** A new backend option needs these small changes:

| Where | Change | Why |
|---|---|---|
| `ggml-openvino-extra.cpp`, `env_vars[]` | Register `GGML_OPENVINO_CUSTOM_SWIGLU` as a string | The backend reads only registered variables. |
| `ggml-openvino-extra.h/.cpp` | `ggml_openvino_custom_swiglu_config()`: the path, or `nullptr` if unset or the device is not a GPU | One check for the translator. Only the GPU plugin has custom kernels. |
| `ggml-openvino-extra.cpp`, GPU compile options | `CONFIG_FILE=<path>` | Tells the GPU plugin where the kernel is. |
| `ggml-openvino-extra.cpp`, `ov_singleton_core()` | `core.add_extension(OpExtension<CustomSwiGLU>)` | OpenVINO must know the op class to load a cached compiled model that contains it. |
| `model-cache.cpp`, `cache_settings[]` | Add the variable | The compiled model cache must not reuse a model built with the other translation. |

**Another ggml op.** Repeat the steps with that op's translator (see `openvino/op_table.cpp`). `CONFIG_FILE` takes one XML file, so put each kernel's `<CustomLayer>` into the same file, register each op class with `add_extension`, and use one switch for all of them.

## Reproduce

Build llama.cpp with the OpenVINO backend as described in [docs/backend/OPENVINO.md](../../../../../docs/backend/OPENVINO.md). From the repository root, set the variable to the XML file of this folder and run a model (`-no-cnv`: plain completion, no chat mode; `--temp 0`: greedy, so the output can be compared):

```sh
export GGML_OPENVINO_DEVICE=GPU
export GGML_OPENVINO_CUSTOM_SWIGLU=$PWD/ggml/src/ggml-openvino/dev_doc/custom-gpu-op/custom_swiglu.xml

./build/bin/llama-completion -m Llama-3.2-1B-Instruct-Q4_K_M.gguf -p "The three most important inventions are" -n 64 --temp 0 -no-cnv
```

Check the op against the CPU backend (`OPENVINO1` is the GPU device of the OpenVINO backend):

```sh
./build/bin/test-backend-ops test -b OPENVINO1 -o SWIGLU    # expected: 24/24 tests passed
```

Check that the GPU runs your kernel. With profiling on, the backend writes one CSV file per inference (`openvino_profile_N.csv`); the custom op is listed with the type `CustomSwiGLU` and the kernel `custom_swiglu`:

```sh
GGML_OPENVINO_PROFILING=2 ./build/bin/llama-completion -m Llama-3.2-1B-Instruct-Q4_K_M.gguf -p "Hello" -n 4 -no-cnv
grep -c '"CustomSwiGLU"' openvino_profile_3.csv             # expected for Llama-3.2-1B: 16 (one per layer)
```

**Debugging.** If the kernel does not compile, the error has no compiler message. Compile the `.cl` file with `ocloc` as shown in the [OpenVINO guide](https://github.com/cavusmustafa/openvino/tree/gpu-custom-op-sample/src/plugins/intel_gpu/docs/custom_op_sample#reproduce).

## Results

| Check | Result |
|---|---|
| Greedy output, Llama-3.2-1B and Qwen3.5-0.8B (700-token prompt) | Same text as with the built-in ops |
| Llama-3.2-1B speed, 512-token prefill / decode (means of 3-4 runs; prefill varies about 10% from run to run) | 6007 / 79.9 tokens/s, built-in ops 6209 / 80.1 tokens/s |

## Limitations

The limitations of GPU custom ops in the [OpenVINO guide](https://github.com/cavusmustafa/openvino/tree/gpu-custom-op-sample/src/plugins/intel_gpu/docs/custom_op_sample#limitations) apply. These matter most in ggml-openvino:

| Limitation | Details |
|---|---|
| GPU only | The CPU and NPU plugins have no kernel for the op, so the translator builds it only on the GPU. |
| New token count means new compile | Shapes are compiled into the kernel. Decode (1 token) compiles once. Prefill compiles once for each new batch size: 130-160 ms the first time, measured in the OpenVINO guide. |
| No bf16 | GPU custom kernels support f32, f16, i32, i64, i8 and u8. Other types keep the built-in ops. |
| Compiled model cache with OpenVINO 2026.5 | Loading a cached model that contains the custom op crashes (segmentation fault). Fixed on OpenVINO master by [openvinotoolkit/openvino#39217](https://github.com/openvinotoolkit/openvino/pull/39217), where the second run loads the cached model with the same output. With 2026.5, do not combine the variable with `GGML_OPENVINO_COMPILED_MODEL_CACHE_DIR`. |
| One kernel, no fusion | The op runs as one kernel and is never merged with its neighbours. |

## Where the code is

| Part | File (under `ggml/src/ggml-openvino/`) |
|---|---|
| Op table (ggml op to translator) | `openvino/op_table.cpp` |
| SwiGLU translator | `openvino/op/glu_swiglu.cpp` |
| Custom op class | `openvino/op/custom_swiglu.hpp` |
| Switch, compile options, `ov::Core` | `ggml-openvino-extra.h/.cpp` |
| Compiled model cache key | `model-cache.cpp` |
| Kernel and XML | `dev_doc/custom-gpu-op/` |
