#include "../../ggml/src/ggml-opt-lowbit.h"

extern "C" int bada_reference(float * weights, const float * gradients, uint8_t * momentum, uint8_t * statistic, int64_t n, int steps, int64_t start, float lr, float wd, float beta1, float beta2, float eps) {
    auto params = ggml_opt_get_default_optimizer_params(nullptr);
    params.adamw.alpha = lr;
    params.adamw.wd = wd;
    params.adamw.beta1 = beta1;
    params.adamw.beta2 = beta2;
    params.adamw.eps = eps;
    params.adamw.gclip = 0;
    const auto layout = ggml_opt_lowbit_get_layout(n);
    for (int t = 0; t < steps; ++t) {
        ggml_opt_lowbit_step(layout, n, start + t, params, weights, gradients + int64_t(t) * n, momentum, statistic);
    }
    return 0;
}
