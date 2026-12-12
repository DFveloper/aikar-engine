#include "llama.h"
#include "ggml-cuda/common.cuh"
#include "ggml-cuda.h"
#include "ggml-backend-impl.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

static void require(bool ok, const char * message) {
    if (!ok) {
        throw std::runtime_error(message);
    }
}

struct tensor_image {
    int32_t type = -1;
    int64_t ne[4] = {};
    uint64_t nb[4] = {};
    uint64_t bytes = 0;
    std::vector<char> data;
};

static void write_tensor(std::ofstream & file, const ggml_tensor * tensor) {
    tensor_image image;
    if (tensor) {
        image.type = tensor->type;
        std::copy(tensor->ne, tensor->ne + 4, image.ne);
        std::copy(tensor->nb, tensor->nb + 4, image.nb);
        image.bytes = ggml_nbytes(tensor);
        image.data.resize(image.bytes);
        ggml_backend_tensor_get(tensor, image.data.data(), 0, image.bytes);
    }
    file.write(reinterpret_cast<const char *>(&image.type), sizeof(image.type));
    file.write(reinterpret_cast<const char *>(image.ne), sizeof(image.ne));
    file.write(reinterpret_cast<const char *>(image.nb), sizeof(image.nb));
    file.write(reinterpret_cast<const char *>(&image.bytes), sizeof(image.bytes));
    file.write(image.data.data(), image.bytes);
    require(bool(file), "snapshot write failed");
}

static tensor_image read_tensor(std::ifstream & file) {
    tensor_image image;
    file.read(reinterpret_cast<char *>(&image.type), sizeof(image.type));
    file.read(reinterpret_cast<char *>(image.ne), sizeof(image.ne));
    file.read(reinterpret_cast<char *>(image.nb), sizeof(image.nb));
    file.read(reinterpret_cast<char *>(&image.bytes), sizeof(image.bytes));
    require(bool(file) && image.bytes <= (uint64_t(1) << 31), "invalid snapshot tensor header");
    if (image.type >= 0) {
        require(image.type < GGML_TYPE_COUNT && image.ne[0] > 0 && image.ne[1] > 0 && image.ne[2] > 0 && image.ne[3] == 1,
            "invalid snapshot tensor shape");
    } else {
        require(image.type == -1 && image.bytes == 0, "invalid absent tensor");
    }
    image.data.resize(image.bytes);
    file.read(image.data.data(), image.bytes);
    require(bool(file), "truncated snapshot tensor");
    return image;
}

static bool capture_node(ggml_tensor * tensor, bool ask, void * user) {
    const bool projection = tensor->op == GGML_OP_MUL_MAT_ID;
    int layer = -1;
    if (projection) {
        std::sscanf(tensor->src[0]->name, "blk.%d.", &layer);
    }
    const bool selected = projection && (layer == 0 || layer == 5 || layer == 15 || layer == 28);
    if (ask || !selected) {
        return selected;
    }
    const std::string path = *static_cast<const std::string *>(user) + "/" + tensor->src[0]->name + ".snapshot";
    std::ofstream file(path, std::ios::binary | std::ios::trunc);
    const uint64_t magic = 0x4558504552540001ull;
    file.write(reinterpret_cast<const char *>(&magic), sizeof(magic));
    for (int i = 0; i < 5; ++i) {
        write_tensor(file, tensor->src[i]);
    }
    write_tensor(file, tensor);
    std::printf("CAPTURE %s\n", path.c_str());
    return true;
}

static void capture(const char * model_path, const std::string & directory) {
    std::filesystem::create_directories(directory);
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 99;
    mp.split_mode = LLAMA_SPLIT_MODE_NONE;
    ggml_backend_dev_t devices[] = { ggml_backend_dev_by_name("CUDA0"), nullptr };
    require(devices[0] != nullptr, "CUDA0 unavailable");
    mp.devices = devices;
    auto * model = llama_model_load_from_file(model_path, mp);
    require(model != nullptr, "model load failed");
    auto cp = llama_context_default_params();
    cp.n_ctx = 1024;
    cp.n_batch = 2048;
    cp.n_ubatch = 1024;
    cp.n_threads = 18;
    cp.n_threads_batch = 18;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.cb_eval = capture_node;
    cp.cb_eval_user_data = const_cast<std::string *>(&directory);
    auto * context = llama_init_from_model(model, cp);
    require(context != nullptr, "context creation failed");
    auto batch = llama_batch_init(1024, 0, 1);
    batch.n_tokens = 1024;
    const auto * vocab = llama_model_get_vocab(model);
    std::srand(1);
    for (int i = 0; i < 1024; ++i) {
        batch.token[i] = i == 0 && llama_vocab_get_add_bos(vocab) ? llama_vocab_bos(vocab) : std::rand()%llama_vocab_n_tokens(vocab);
        batch.pos[i] = i;
        batch.n_seq_id[i] = 1;
        batch.seq_id[i][0] = 0;
        batch.logits[i] = i == 1023;
    }
    require(llama_decode(context, batch) == 0, "capture decode failed");
    llama_batch_free(batch);
    llama_free(context);
    llama_model_free(model);
    llama_backend_free();
}

static ggml_tensor * restore(ggml_context * context, const tensor_image & image, ggml_tensor * & storage) {
    if (image.type < 0) {
        storage = nullptr;
        return nullptr;
    }
    const auto type = ggml_type(image.type);
    auto * tensor = ggml_new_tensor(context, type, 4, image.ne);
    bool packed = true;
    for (int i = 0; i < 4; ++i) {
        packed &= tensor->nb[i] == image.nb[i];
    }
    if (packed) {
        storage = tensor;
    } else {
        require(image.bytes%ggml_type_size(type) == 0, "invalid strided storage size");
        storage = ggml_new_tensor_1d(context, type, image.bytes/ggml_type_size(type)*ggml_blck_size(type));
        tensor = ggml_view_4d(context, storage, image.ne[0], image.ne[1], image.ne[2], image.ne[3], image.nb[1], image.nb[2], image.nb[3], 0);
    }
    require(ggml_nbytes(tensor) == image.bytes && ggml_nbytes(storage) >= image.bytes, "snapshot layout mismatch");
    return tensor;
}

static void replay(const std::filesystem::path & path, bool nvfp4) {
    std::ifstream file(path, std::ios::binary);
    uint64_t magic;
    file.read(reinterpret_cast<char *>(&magic), sizeof(magic));
    require(bool(file) && magic == 0x4558504552540001ull, "invalid snapshot header");
    tensor_image images[6];
    for (auto & image : images) {
        image = read_tensor(file);
    }
    require(file.peek() == std::char_traits<char>::eof(), "extra snapshot data");
    auto * context = ggml_init({ggml_tensor_overhead()*32 + ggml_graph_overhead(), nullptr, true});
    require(context != nullptr, "tensor context allocation failed");
    if (nvfp4) {
        auto & weight = images[0];
        require(weight.type == GGML_TYPE_Q4_0 && weight.ne[0]%64 == 0, "NVFP4 conversion needs Q4_0 K divisible by 64");
        auto * probe = ggml_new_tensor(context, GGML_TYPE_NVFP4, 4, weight.ne);
        std::vector<char> converted(ggml_nbytes(probe));
        std::vector<float> row(weight.ne[0]);
        for (int64_t e = 0; e < weight.ne[2]; ++e) {
            for (int64_t n = 0; n < weight.ne[1]; ++n) {
                ggml_get_type_traits(GGML_TYPE_Q4_0)->to_float(weight.data.data() + e*weight.nb[2] + n*weight.nb[1], row.data(), weight.ne[0]);
                ggml_get_type_traits(GGML_TYPE_NVFP4)->from_float_ref(row.data(), converted.data() + e*probe->nb[2] + n*probe->nb[1], weight.ne[0]);
            }
        }
        weight.type = GGML_TYPE_NVFP4;
        std::copy(probe->nb, probe->nb + 4, weight.nb);
        weight.bytes = converted.size();
        weight.data = std::move(converted);
        if (images[3].type < 0) {
            auto & scale = images[3];
            auto * unit = ggml_new_tensor_1d(context, GGML_TYPE_F32, weight.ne[2]);
            scale.type = GGML_TYPE_F32;
            std::copy(unit->ne, unit->ne + 4, scale.ne);
            std::copy(unit->nb, unit->nb + 4, scale.nb);
            scale.bytes = ggml_nbytes(unit);
            std::vector<float> ones(weight.ne[2], 1.0f);
            scale.data.resize(scale.bytes);
            std::memcpy(scale.data.data(), ones.data(), scale.bytes);
        }
    }
    ggml_tensor * tensors[5];
    ggml_tensor * storage[5];
    for (int i = 0; i < 5; ++i) {
        tensors[i] = restore(context, images[i], storage[i]);
    }
    auto * output = ggml_mul_mat_id_ext(context, tensors[0], tensors[1], tensors[2], tensors[3], tensors[4]);
    ggml_set_name(output, path.filename().string().c_str());
    auto * graph = ggml_new_graph(context);
    ggml_build_forward_expand(graph, output);
    auto backend = ggml_backend_cuda_init(0);
    require(backend != nullptr, "backend creation failed");
    auto buffer = ggml_backend_alloc_ctx_tensors(context, backend);
    require(buffer != nullptr, "tensor allocation failed");
    ggml_backend_buffer_set_usage(buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    for (int i = 0; i < 5; ++i) {
        if (storage[i]) {
            ggml_backend_tensor_set(storage[i], images[i].data.data(), 0, images[i].bytes);
        }
    }
    for (int i = 0; i < 5; ++i) {
        require(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS, "warmup failed");
    }
    std::vector<float> result(ggml_nelements(output));
    ggml_backend_tensor_get(output, result.data(), 0, result.size()*sizeof(float));
    require(images[5].type == GGML_TYPE_F32 && images[5].bytes == result.size()*sizeof(float), "reference output layout mismatch");
    double error = 0, norm = 0;
    for (size_t i = 0; i < result.size(); ++i) {
        float reference;
        std::memcpy(&reference, images[5].data.data() + i*sizeof(float), sizeof(float));
        require(std::isfinite(result[i]) && std::isfinite(reference), "non-finite replay output");
        const double delta = double(result[i]) - reference;
        error += delta*delta;
        norm += double(reference)*reference;
    }
    const auto * route = tensors[2];
    std::vector<int> groups(tensors[0]->ne[2]);
    for (int64_t t = 0; t < route->ne[1]; ++t) {
        for (int64_t e = 0; e < route->ne[0]; ++e) {
            int32_t id;
            std::memcpy(&id, images[2].data.data() + t*route->nb[1] + e*route->nb[0], sizeof(id));
            require(id >= 0 && id < int(groups.size()), "invalid captured expert ID");
            ++groups[id];
        }
    }
    auto stream = static_cast<ggml_backend_cuda_context *>(backend->context)->stream();
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    std::vector<double> samples;
    for (int round = 0; round < 9; ++round) {
        CUDA_CHECK(cudaEventRecord(start, stream));
        for (int rep = 0; rep < 30; ++rep) {
            require(ggml_backend_graph_compute_async(backend, graph) == GGML_STATUS_SUCCESS, "replay failed");
        }
        CUDA_CHECK(cudaEventRecord(stop, stream));
        CUDA_CHECK(cudaEventSynchronize(stop));
        float elapsed;
        CUDA_CHECK(cudaEventElapsedTime(&elapsed, start, stop));
        samples.push_back(elapsed*1000.0/30);
    }
    std::sort(samples.begin(), samples.end());
    double sum = 0, variance = 0;
    for (double sample : samples) {
        sum += sample;
    }
    const double mean = sum/samples.size();
    for (double sample : samples) {
        variance += (sample - mean)*(sample - mean);
    }
    std::printf("REPLAY %s nvfp4_conversion=%d median_us=%.3f mean_us=%.3f stddev_us=%.3f range=%.3f..%.3f relativeL2=%.9g groups=",
        path.filename().string().c_str(), int(nvfp4), samples[4], mean, std::sqrt(variance/(samples.size()-1)), samples.front(), samples.back(), std::sqrt(error/std::max(norm, 1e-30)));
    for (int count : groups) {
        std::printf("%d,", count);
    }
    std::puts("");
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    ggml_backend_buffer_free(buffer);
    ggml_backend_free(backend);
    ggml_free(context);
}

int main(int argc, char ** argv) {
    try {
        if (argc == 4 && std::strcmp(argv[1], "capture") == 0) {
            capture(argv[2], argv[3]);
        } else if ((argc == 3 || argc == 4) && std::strcmp(argv[1], "replay") == 0) {
            std::vector<std::filesystem::path> files;
            for (const auto & entry : std::filesystem::directory_iterator(argv[2])) {
                if (entry.path().extension() == ".snapshot") {
                    files.push_back(entry.path());
                }
            }
            require(!files.empty(), "no snapshots found");
            std::sort(files.begin(), files.end());
            for (const auto & path : files) {
                replay(path, argc == 4 && std::strcmp(argv[3], "nvfp4") == 0);
            }
        } else {
            std::fprintf(stderr, "usage: %s capture MODEL DIRECTORY | replay DIRECTORY [nvfp4]\n", argv[0]);
            return 2;
        }
        return 0;
    } catch (const std::exception & error) {
        std::fprintf(stderr, "expert replay failed: %s\n", error.what());
        return 1;
    }
}
