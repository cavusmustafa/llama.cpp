#pragma once

#include <memory>
#include <openvino/op/op.hpp>

namespace ov {
namespace frontend {
namespace ggml {
namespace op {

// xIELU activation (ggml_xielu). OpenVINO has no kernel for this op: the GPU plugin runs the OpenCL kernel that the
// GGML_OPENVINO_CUSTOM_KERNELS XML file names for the type "CustomXIELU" (see dev_doc/custom-gpu-op).
class CustomXIELU : public ov::op::Op {
public:
    OPENVINO_OP("CustomXIELU")

    CustomXIELU() = default;

    CustomXIELU(const ov::Output<ov::Node> & x, float alpha_n, float alpha_p, float beta, float eps) :
        Op({x}),
        m_alpha_n(alpha_n),
        m_alpha_p(alpha_p),
        m_beta(beta),
        m_eps(eps) {
        constructor_validate_and_infer_types();
    }

    void validate_and_infer_types() override {
        set_output_type(0, get_input_element_type(0), get_input_partial_shape(0));
    }

    std::shared_ptr<ov::Node> clone_with_new_inputs(const ov::OutputVector & inputs) const override {
        return std::make_shared<CustomXIELU>(inputs[0], m_alpha_n, m_alpha_p, m_beta, m_eps);
    }

    // The GPU plugin turns each visited attribute into a #define for the kernel (see the XML file).
    bool visit_attributes(ov::AttributeVisitor & visitor) override {
        visitor.on_attribute("alpha_n", m_alpha_n);
        visitor.on_attribute("alpha_p", m_alpha_p);
        visitor.on_attribute("beta", m_beta);
        visitor.on_attribute("eps", m_eps);
        return true;
    }

private:
    float m_alpha_n = 0.0f;
    float m_alpha_p = 0.0f;
    float m_beta = 0.0f;
    float m_eps = 0.0f;
};

}  // namespace op
}  // namespace ggml
}  // namespace frontend
}  // namespace ov
