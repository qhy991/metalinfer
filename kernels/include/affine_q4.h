// Each lane owns 16 BF16 values and two packed words from one group
// of 64 weights. Reuse the input and bias sum across output rows.
struct MIAffineVector {
    float4 x[4];
    float total;

    explicit MIAffineVector(const device bfloat* src) : total(0.0f) {
        for (uint i = 0; i < 4; ++i) {
            const uint j = 4 * i;
            const float4 v(src[j], src[j+1], src[j+2], src[j+3]);
            total += v.x + v.y + v.z + v.w;
            // Align the input with the four nibbles once for all dot products.
            x[i] = v * float4(1.0f, 0x1p-4f, 0x1p-8f, 0x1p-12f);
        }
    }

    inline float project(const device uint* w, bfloat scale, bfloat bias) const {
        #pragma clang fp contract(off)
        float sum = 0.0f;
        for (uint i = 0; i < 4; ++i) {
            const uint bits = w[i / 2] >> ((i % 2) * 16);
            const float4 q = float4(uint4(bits) & uint4(15, 240, 3840, 61440));
            const float4 terms = x[i] * q;
            sum += terms.x + terms.y + terms.z + terms.w;
        }
        // MLX rounds the bias contribution before multiplying by scale.
        return fma(float(scale), sum, float(bias) * total);
    }
};
