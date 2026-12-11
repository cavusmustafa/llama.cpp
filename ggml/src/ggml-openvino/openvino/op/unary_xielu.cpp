#include "../node_context.h"
#include "../op_table.h"
#include "../utils.h"
#include "custom_xielu.hpp"

#include <memory>

namespace ov {
namespace frontend {
namespace ggml {
namespace op {

// XIELU has no OpenVINO equivalent: it runs only as the custom GPU op CustomXIELU. supports_op() keeps the op on
// another backend when that kernel is not available.
OutputVector translate_unary_xielu(const NodeContext & context) {
    num_inputs_check(context, 1, 1);

    auto x = process_view_input_new(context, 0);

    // op_params of ggml_xielu(): [0] unary op, [1] alpha_n, [2] alpha_p, [3] beta, [4] eps
    const float * params = reinterpret_cast<const float *>(context.get_output_op_params());
    auto res = std::make_shared<CustomXIELU>(x, params[1], params[2], params[3], params[4]);

    return rename_outputs_with_suffix({res}, context.get_name());
}

}  // namespace op
}  // namespace ggml
}  // namespace frontend
}  // namespace ov
