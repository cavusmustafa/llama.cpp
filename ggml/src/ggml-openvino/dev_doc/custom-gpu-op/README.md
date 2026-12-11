# Custom GPU Kernels in ggml-openvino: a Minimal Guide

This guide shows how to run a llama.cpp (ggml) op with your own GPU kernel through the OpenVINO backend.
The kernel and its XML file are explained in the OpenVINO guide [Custom GPU Kernels in OpenVINO](https://github.com/cavusmustafa/openvino/tree/gpu-custom-op-sample/src/plugins/intel_gpu/docs/custom_op_sample). This guide adds the backend side: translating a ggml op into the custom op and passing the kernel to the GPU.

Two examples cover the two cases:

| Example | Case | What changes |
|---|---|---|
| `SWIGLU` (the feed-forward activation of Llama, Qwen and most other LLMs): `silu(gate) * up` | The op already has a translator. | The translator builds the custom op `CustomSwiGLU` instead of `Swish` and `Multiply`. |
| `XIELU` (the activation of the Apertus models) | The op has no translator, so today llama.cpp runs it on the CPU backend. | A new translator builds the custom op `CustomXIELU`, so the op runs on the GPU. |

Tested on an Intel Core Ultra 7 356H (Arc iGPU) with Llama-3.2-1B, Qwen3.5-0.8B and a small Apertus test model, on OpenVINO 2026.5 and master (commit `de814b235b`).

## Terms

| Term | Meaning |
|---|---|
| ggml op, ggml graph | The operations llama.cpp builds for each batch of tokens, such as `MUL_MAT` or `GLU`. |
| Backend | The part of llama.cpp that runs a ggml graph on a device. ggml-openvino converts each ggml graph into an OpenVINO model and runs it. |
| `supports_op()`, graph split | Each backend tells llama.cpp which ops it can run. An op it cannot run goes to another backend (usually the CPU), which splits the graph into parts. |
| Translator | A function in ggml-openvino that turns one ggml op into OpenVINO ops. The op table maps each ggml op to its translator. |
| GPU plugin | The part of OpenVINO that compiles and runs models on Intel GPUs. |
| Custom op | An OpenVINO op class that you define. The GPU plugin runs it with your OpenCL kernel, named in an XML file. |
| Kernel, work-item | A function that runs on the GPU (OpenCL C). Each work-item is one GPU thread running it. |
| View | A tensor that is a part of a larger tensor, without a copy. Its *pitches* are the steps between neighbouring elements in each dimension. |
| Prefill, decode | Prefill processes the prompt (many tokens at once). Decode then generates one token at a time. |

## How it works

![From a ggml op to the custom kernel](flow.svg)

Everything is switched on by one environment variable, `GGML_OPENVINO_CUSTOM_KERNELS=<XML file>`: translators build custom ops for the kernels in the file, and the GPU plugin gets the file as the compile option `CONFIG_FILE`.

## Steps to add your own kernel

**1. Write the kernel and add it to the XML file** ([custom_swiglu.cl](custom_swiglu.cl), [custom_xielu.cl](custom_xielu.cl), [custom_kernels.xml](custom_kernels.xml)). They work as in the [OpenVINO guide](https://github.com/cavusmustafa/openvino/tree/gpu-custom-op-sample/src/plugins/intel_gpu/docs/custom_op_sample#steps-to-add-your-own-kernel), with two differences:

- The GPU plugin takes one XML file, so every kernel gets its own `<CustomLayer>` in `custom_kernels.xml`.
- In ggml-openvino an input is often a view (for example the `gate` half of one `gate|up` tensor), and the GPU plugin may keep it as an offset into the larger tensor. The kernels therefore read each element through `INPUTn_OFFSET` and `INPUTn_PITCHES` instead of a plain index:

```c
#define INDEX(T, b, f, y, x) \
    (T##_OFFSET + (b) * T##_PITCHES[0] + (f) * T##_PITCHES[1] + (y) * T##_PITCHES[2] + (x) * T##_PITCHES[3])

const float g = convert_float(gate[INDEX(INPUT0, b, f, y, x)]);
```

The GPU runs in f16 by default, so the kernels get `half` inputs; they compute in `float`.

**2. Add the op class** ([custom_swiglu.hpp](../../openvino/op/custom_swiglu.hpp), [custom_xielu.hpp](../../openvino/op/custom_xielu.hpp)). As in the OpenVINO guide: it gives the output shape and type, and each attribute in `visit_attributes()` becomes a `#define` in the kernel. The name in `visit_attributes()` must match `param=` of the `<Define>` in the XML file (for example `alpha_n` -> `ALPHA_N`).

**3. Write or change the translator.**

*Op with a translator* ([glu_swiglu.cpp](../../openvino/op/glu_swiglu.cpp)): the existing code already prepares `gate` and `up` (views, one-input split, swapped order). Only the last step changes:

```cpp
    // With a CustomSwiGLU kernel in GGML_OPENVINO_CUSTOM_KERNELS, run the op with it instead of Swish and Multiply.
    // GPU custom kernels do not take bf16, so other types keep the built-in ops.
    const auto type = src0.get_element_type();
    if (ggml_openvino_has_custom_kernel("CustomSwiGLU") && (type == ov::element::f32 || type == ov::element::f16)) {
        auto res = std::make_shared<CustomSwiGLU>(src0, src1);
        return rename_outputs_with_suffix({res}, context.get_name());
    }
```

![How the translator maps the ggml op to the custom op and the kernel](translation.svg)

*Op without a translator* ([unary_xielu.cpp](../../openvino/op/unary_xielu.cpp)): write the function. `process_view_input_new()` returns an input, resolving a view to its real shape; the `op_params` layout is in the op's ggml function, here `ggml_xielu()` in `ggml/src/ggml.c`:

```cpp
OutputVector translate_unary_xielu(const NodeContext & context) {
    num_inputs_check(context, 1, 1);

    auto x = process_view_input_new(context, 0);

    // op_params of ggml_xielu(): [0] unary op, [1] alpha_n, [2] alpha_p, [3] beta, [4] eps
    const float * params = reinterpret_cast<const float *>(context.get_output_op_params());
    auto res = std::make_shared<CustomXIELU>(x, params[1], params[2], params[3], params[4]);

    return rename_outputs_with_suffix({res}, context.get_name());
}
```

Then register it in the op table, under the ggml name (`GGML_OP_<NAME>`, or `GGML_UNARY_OP_<NAME>` and `GGML_GLU_OP_<NAME>` for the sub-ops). Without this entry the backend never calls the translator, and it also reports the op as unsupported:

```cpp
// openvino/op_table.h
GGML_OP_CONVERTER(translate_unary_xielu);

// openvino/op_table.cpp, in get_supported_ops()
        {"GGML_UNARY_OP_XIELU",     op::translate_unary_xielu                      },
```

**4. New op only: check for the kernel in `supports_op()`** (`ggml_backend_openvino_device_supports_op_impl()` in `ggml-openvino.cpp`). The op table entry makes `supports_op()` accept the op everywhere. Put a check under the op's `case` in its `switch` (`case GGML_OP_UNARY` here, `case GGML_OP_<NAME>` for a plain op). Without it, llama.cpp sends the op to OpenVINO even when the kernel is missing, and the compile fails:

```cpp
        // XIELU runs only as a custom GPU kernel (dev_doc/custom-gpu-op), which takes f32 and f16
        if (ggml_get_unary_op(op) == GGML_UNARY_OP_XIELU &&
            (!ggml_openvino_has_custom_kernel("CustomXIELU") ||
             (op->type != GGML_TYPE_F32 && op->type != GGML_TYPE_F16))) {
            return {false, "UNARY_XIELU needs a CustomXIELU kernel in GGML_OPENVINO_CUSTOM_KERNELS, and f32 or f16"};
        }
```

![supports_op decides where the op runs](new_op.svg)

**5. Add the switch.** Done once and shared by all custom kernels, except `add_extension`, which needs one line per op class:

| Where | Change | Why |
|---|---|---|
| `ggml-openvino-extra.cpp`, `env_vars[]` | Register `GGML_OPENVINO_CUSTOM_KERNELS` as a string | The backend reads only registered variables. |
| `ggml-openvino-extra.h/.cpp` | `ggml_openvino_has_custom_kernel(type)`: true on a GPU if the XML file has `<CustomLayer name="<type>">` | One check for translators and `supports_op()`. Only the GPU plugin has custom kernels. |
| `ggml-openvino-extra.cpp`, GPU compile options | `CONFIG_FILE=<path>` | Tells the GPU plugin where the kernels are. |
| `ggml-openvino-extra.cpp`, `ov_singleton_core()` | `core.add_extension(OpExtension<...>)` for each op class | Registers the op classes with OpenVINO, which needs them to load a cached compiled model that contains them. |
| `model-cache.cpp`, `cache_settings[]` | Add the variable | The compiled model cache must not reuse a model built with the other translation. |

## Reproduce

Build llama.cpp with the OpenVINO backend as described in [docs/backend/OPENVINO.md](../../../../../docs/backend/OPENVINO.md), also with the target `test-llama-archs`. Run from the repository root with:

```sh
export GGML_OPENVINO_DEVICE=GPU
export GGML_OPENVINO_CUSTOM_KERNELS=$PWD/ggml/src/ggml-openvino/dev_doc/custom-gpu-op/custom_kernels.xml
```

**SWIGLU.** Run a model (`--temp 0`: greedy, so the output can be compared; `-no-cnv`: plain completion, no chat mode), test the op against the CPU backend (`OPENVINO1` is the GPU device of the OpenVINO backend), and check that the GPU runs your kernel. With profiling on, the backend writes one CSV file per inference (`openvino_profile_N.csv`; every file lists the same nodes), where the custom op has the type `CustomSwiGLU`:

```sh
./build/bin/llama-completion -m Llama-3.2-1B-Instruct-Q4_K_M.gguf -p "The three most important inventions are" -n 64 --temp 0 -no-cnv
./build/bin/test-backend-ops test -b OPENVINO1 -o SWIGLU    # expected: 24/24 tests passed

GGML_OPENVINO_PROFILING=2 ./build/bin/llama-completion -m Llama-3.2-1B-Instruct-Q4_K_M.gguf -p "Hello" -n 4 -no-cnv
grep -c '"CustomSwiGLU"' openvino_profile_3.csv             # expected for Llama-3.2-1B: 16 (one per layer)
```

**XIELU.** Test the op, then build a small Apertus model with random weights and check it as a whole:

```sh
./build/bin/test-backend-ops test -b OPENVINO1 -o XIELU     # expected: 6/6 tests passed (bf16: not supported)

mkdir -p /tmp/apertus
./build/bin/test-llama-archs -a "^apertus$" -o /tmp/apertus  # writes /tmp/apertus/apertus-dense.gguf
./build/bin/test-llama-archs -a "^apertus$" -b OPENVINO1     # expected: all 1 test(s) passed

# graph splits: with the kernel, every graph is one OpenVINO part (SPLIT #0)
GGML_SCHED_DEBUG=2 ./build/bin/llama-completion -m /tmp/apertus/apertus-dense.gguf -p "The quick brown fox" -n 8 --temp 0 -no-cnv -c 256 -v 2>&1 | grep "## SPLIT"
```

**Debugging.** If a kernel does not compile, the error has no compiler message. Compile the `.cl` file with `ocloc` as shown in the [OpenVINO guide](https://github.com/cavusmustafa/openvino/tree/gpu-custom-op-sample/src/plugins/intel_gpu/docs/custom_op_sample#reproduce).

## Results

| Check | Result |
|---|---|
| SWIGLU: greedy output, Llama-3.2-1B and Qwen3.5-0.8B (700-token prompt) | Same text as with the built-in ops |
| SWIGLU: Llama-3.2-1B speed, 512-token prefill / decode (means of 3-4 runs; prefill varies about 10% from run to run) | 6007 / 79.9 tokens/s, built-in ops 6209 / 80.1 tokens/s |
| XIELU: Apertus test model | `test-llama-archs` passes (difference to the CPU: 7.7e-07); greedy output is the same as with XIELU on the CPU backend. Without the kernel, the graph is split and runs only with `GGML_OPENVINO_ENABLE_FALLBACK=1` (the backend's switch for split graphs) |

## Limitations

The limitations of GPU custom ops in the [OpenVINO guide](https://github.com/cavusmustafa/openvino/tree/gpu-custom-op-sample/src/plugins/intel_gpu/docs/custom_op_sample#limitations) apply. These matter most in ggml-openvino:

| Limitation | Details |
|---|---|
| New token count means new compile | Shapes are compiled into the kernel. Decode (1 token) compiles once. Prefill compiles once for each new batch size: 130-160 ms the first time, measured in the OpenVINO guide. |
| Each attribute value is a new kernel | Attributes are `#define`s, so each different set of values is compiled separately. Apertus has different XIELU values in every layer, so it compiles one XIELU kernel per layer. To share one kernel, pass such values as an input tensor instead. |
| Attribute precision | The GPU plugin writes float attributes with 6 decimal places (`std::to_string`): `1e-7` becomes `0.000000`. Pass values that need more digits as an input tensor. |
| No bf16 | GPU custom kernels support f32, f16, i32, i64, i8 and u8 only. |
| Compiled model cache with OpenVINO 2026.5 | Loading a cached model that contains a custom op crashes (segmentation fault). Fixed on OpenVINO master by [openvinotoolkit/openvino#39217](https://github.com/openvinotoolkit/openvino/pull/39217), where the second run loads the cached model with the same output. With 2026.5, do not combine the variable with `GGML_OPENVINO_COMPILED_MODEL_CACHE_DIR`. After changing a kernel or the XML file, clear the cache directory. |
| One kernel, no fusion | Each op runs as one kernel and is never merged with its neighbours. |

## Where the code is

| Part | File (under `ggml/src/ggml-openvino/`) |
|---|---|
| Op table (ggml op to translator) | `openvino/op_table.h`, `openvino/op_table.cpp` |
| Translators | `openvino/op/glu_swiglu.cpp`, `openvino/op/unary_xielu.cpp` |
| Custom op classes | `openvino/op/custom_swiglu.hpp`, `openvino/op/custom_xielu.hpp` |
| Op support check | `ggml-openvino.cpp`, `ggml_backend_openvino_device_supports_op_impl()` |
| Switch, compile options, `ov::Core` | `ggml-openvino-extra.h/.cpp` |
| Compiled model cache key | `model-cache.cpp` |
| Kernels and XML | `dev_doc/custom-gpu-op/` |
