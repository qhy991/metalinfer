inline float et_mix_elem_no_fma(float g_in, float f_in, float xv, float mv) {
#pragma clang fp contract(off)
    const float gain = metal::precise::tanh(g_in);
    const float forget = metal::precise::tanh(f_in);
    const float a = 1.0f - forget;
    const float b = a * xv;
    const float c = gain * mv;
    return b + c;
}
