// out = silu(gate) * up, where silu(x) = x * sigmoid(BETA * x)
//
// The GPU plugin defines INPUTn_* / OUTPUT0_* (type, dims, pitches, offset) and BETA (from custom_kernels.xml).
// gate and up can be views of one larger tensor, so they are read through their offset and pitches.

#define INDEX(T, b, f, y, x) \
    (T##_OFFSET + (b) * T##_PITCHES[0] + (f) * T##_PITCHES[1] + (y) * T##_PITCHES[2] + (x) * T##_PITCHES[3])

__kernel void custom_swiglu(const __global INPUT0_TYPE* gate,
                            const __global INPUT1_TYPE* up,
                            __global OUTPUT0_TYPE* out) {
    // One work-item per output element: split its index into the 4 output dimensions (b, f, y, x).
    uint i = get_global_id(0);
    const uint x = i % OUTPUT0_DIMS[3]; i /= OUTPUT0_DIMS[3];
    const uint y = i % OUTPUT0_DIMS[2]; i /= OUTPUT0_DIMS[2];
    const uint f = i % OUTPUT0_DIMS[1]; i /= OUTPUT0_DIMS[1];
    const uint b = i;

    const float g = convert_float(gate[INDEX(INPUT0, b, f, y, x)]);
    const float u = convert_float(up[INDEX(INPUT1, b, f, y, x)]);
    out[INDEX(OUTPUT0, b, f, y, x)] = (OUTPUT0_TYPE)(g / (1.0f + exp(-(float)BETA * g)) * u);
}
