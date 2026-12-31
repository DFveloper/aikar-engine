#pragma once

#include "ggml-backend.h"
#include "ggml-opt.h"

using ggml_opt_bada_device_step = bool (*)(ggml_backend_t, ggml_tensor *, const ggml_tensor *, ggml_tensor *, ggml_tensor *, int64_t, const ggml_opt_optimizer_params *);
