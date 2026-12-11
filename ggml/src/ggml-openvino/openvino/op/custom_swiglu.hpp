#pragma once

#include <memory>
#include <openvino/op/op.hpp>

namespace ov {
namespace frontend {
namespace ggml {
namespace op {

// out = silu(gate) * up. OpenVINO has no kernel for this op: the GPU plugin runs the OpenCL kernel that the
// GGML_OPENVINO_CUSTOM_KERNELS XML file names for the type "CustomSwiGLU" (see dev_doc/custom-gpu-op).
class CustomSwiGLU : public ov::op::Op {
public:
    OPENVINO_OP("CustomSwiGLU")

    CustomSwiGLU() = default;

    CustomSwiGLU(const ov::Output<ov::Node> & gate, const ov::Output<ov::Node> & up, float beta = 1.0f) :
        Op({gate, up}),
        m_beta(beta) {
        constructor_validate_and_infer_types();
    }

    void validate_and_infer_types() override {
        set_output_type(0, get_input_element_type(0), get_input_partial_shape(0));
    }

    std::shared_ptr<ov::Node> clone_with_new_inputs(const ov::OutputVector & inputs) const override {
        return std::make_shared<CustomSwiGLU>(inputs[0], inputs[1], m_beta);
    }

    // The GPU plugin turns each visited attribute into a #define for the kernel (BETA in the XML file).
    bool visit_attributes(ov::AttributeVisitor & visitor) override {
        visitor.on_attribute("beta", m_beta);
        return true;
    }

private:
    float m_beta = 1.0f;
};

}  // namespace op
}  // namespace ggml
}  // namespace frontend
}  // namespace ov
