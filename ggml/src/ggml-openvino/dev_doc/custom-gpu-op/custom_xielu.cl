// xIELU activation, as ggml_xielu():
//   v > 0:  ALPHA_P * v * v + BETA * v
//   v <= 0: (expm1(min(v, EPS)) - v) * ALPHA_N + BETA * v
//
// The GPU plugin defines INPUT0_* / OUTPUT0_* (type, dims, pitches, offset) and ALPHA_N, ALPHA_P, BETA, EPS
// (from custom_kernels.xml). The input can be a view of a larger tensor, so it is read through its offset and pitches.

#define INDEX(T, b, f, y, x) \
    (T##_OFFSET + (b) * T##_PITCHES[0] + (f) * T##_PITCHES[1] + (y) * T##_PITCHES[2] + (x) * T##_PITCHES[3])

__kernel void custom_xielu(const __global INPUT0_TYPE* in, __global OUTPUT0_TYPE* out) {
    // One work-item per output element: split its index into the 4 output dimensions (b, f, y, x).
    uint i = get_global_id(0);
    const uint x = i % OUTPUT0_DIMS[3]; i /= OUTPUT0_DIMS[3];
    const uint y = i % OUTPUT0_DIMS[2]; i /= OUTPUT0_DIMS[2];
    const uint f = i % OUTPUT0_DIMS[1]; i /= OUTPUT0_DIMS[1];
    const uint b = i;

    const float v = convert_float(in[INDEX(INPUT0, b, f, y, x)]);
    const float r = v > 0.0f ? (float)ALPHA_P * v * v + (float)BETA * v
                             : (expm1(fmin(v, (float)EPS)) - v) * (float)ALPHA_N + (float)BETA * v;
    out[INDEX(OUTPUT0, b, f, y, x)] = (OUTPUT0_TYPE)r;
}
