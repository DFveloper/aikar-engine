#include "arg.h"
#include "common.h"
#include "download.h"
#include "gguf.h"
#include "llama.h"
#include "speculative.h"

#include <cmath>
#include <filesystem>
#include <fstream>
#include <limits>
#include <random>
#include <string>
#include <vector>
#include <sstream>
#include <unordered_set>

#undef NDEBUG
#include <cassert>

static void test_config_and_data_dirs() {
    namespace fs = std::filesystem;

    struct env_guard {
        std::string name;
        std::string prev;
        env_guard(const std::string & n) : name(n), prev(common_get_env(n)) {}
        ~env_guard() { common_set_env(name, prev); }
    };

    std::random_device rd;
    const fs::path root = fs::temp_directory_path() / ("llama-test-dirs-" + std::to_string(rd()));
    fs::create_directories(root);
    struct dir_guard {
        fs::path path;
        ~dir_guard() {
            std::error_code ec;
            fs::remove_all(path, ec);
        }
    } cleanup{root};

    env_guard g_xdg("XDG_CONFIG_HOME");
    env_guard g_appdata("APPDATA");
    env_guard g_llama_home("LLAMA_HOME");

    const fs::path cfg_root = root / "cfg";
    common_set_env("XDG_CONFIG_HOME", cfg_root.string());
    common_set_env("APPDATA",         cfg_root.string());

    // getters are pure and do not create directories or move files
    const fs::path legacy_dir = fs_get_legacy_config_directory();
    const fs::path new_dir    = fs_get_config_directory();
    assert(legacy_dir == cfg_root / "llama.cpp");
    assert(new_dir    == cfg_root / "llama");
    assert(!fs::exists(new_dir));

    // LLAMA_HOME overrides the data directory
    const fs::path custom_home = root / "custom-home";
    common_set_env("LLAMA_HOME", custom_home.string());
    assert(fs_get_data_directory() == custom_home);
    common_set_env("LLAMA_HOME", "");

    auto parse_only_config = []() {
        common_params p;
        std::vector<std::string> argv_s = {"binary_name", "-m", "model_file.gguf"};
        std::vector<char *> argv;
        for (auto & s : argv_s) {
            argv.push_back(s.data());
        }
        assert(common_params_parse((int) argv.size(), argv.data(), p, LLAMA_EXAMPLE_COMMON));
        return p;
    };

    // legacy config.ini is moved to the new directory on first parse and applied
    fs::create_directories(legacy_dir);
    {
        std::ofstream f(legacy_dir / "config.ini");
        f << "threads = 77\n";
    }
    assert(fs_get_config_directory() == new_dir);
    assert(fs::exists(legacy_dir / "config.ini")); // getter alone did not move it
    {
        common_params p = parse_only_config();
        assert(p.cpuparams.n_threads == 77);
        assert(!fs::exists(legacy_dir / "config.ini"));
        assert(fs::exists(new_dir / "config.ini"));
    }

    // when both exist, the new config.ini is kept and wins
    {
        std::ofstream f(legacy_dir / "config.ini");
        f << "threads = 55\n";
    }
    {
        common_params p = parse_only_config();
        assert(p.cpuparams.n_threads == 77);
        assert(fs::exists(legacy_dir / "config.ini"));
    }

#if !defined(_WIN32)
    // a dangling symlink at the destination is not overwritten, and legacy is still read
    fs::remove(new_dir / "config.ini");
    fs::create_symlink(root / "does-not-exist.ini", new_dir / "config.ini");
    {
        common_params p = parse_only_config();
        assert(p.cpuparams.n_threads == 55);
        assert(fs::is_symlink(fs::symlink_status(new_dir / "config.ini")));
        assert(fs::exists(legacy_dir / "config.ini"));
    }
#endif
}

static void test(void) {
    assert(common_opt_get_optimizer("bada") == GGML_OPT_OPTIMIZER_TYPE_BADA);
    assert(std::string(ggml_opt_optimizer_name(GGML_OPT_OPTIMIZER_TYPE_BADA)) == "bada");
    test_config_and_data_dirs();

    common_params params;

    auto assert_output_limits = [](int32_t n_batch, int32_t n_parallel, int32_t n_draft,
                                   int32_t total, int32_t per_seq) {
        const auto limits = common_speculative_get_output_limits(n_batch, n_parallel, n_draft);
        assert(limits.total == total);
        assert(limits.per_seq == per_seq);
    };

    assert_output_limits(16, 2,  3, 8, 4);
    assert_output_limits(16, 2, -1, 2, 1);
    assert_output_limits( 6, 2,  3, 6, 4);
    assert_output_limits( 2, 1,  3, 2, 2);
    assert_output_limits(
            std::numeric_limits<int32_t>::max(),
            std::numeric_limits<int32_t>::max(),
            std::numeric_limits<int32_t>::max(),
            std::numeric_limits<int32_t>::max(),
            std::numeric_limits<int32_t>::max());

    {
        common_params_speculative spec;
        spec.synth_len = 3.4;

        auto assert_invalid = [](const common_params_speculative & value, int32_t n_max) {
            try {
                common_speculative_synth_rates_resolve(&value, n_max);
                assert(false);
            } catch (const std::invalid_argument &) {
            }
        };

        const auto rates = common_speculative_synth_rates_resolve(&spec, 4);
        assert(rates.size() == 4);
        assert(std::abs(rates[0] - 0.80581) < 1e-5);
        assert(std::abs(rates[1] - 0.64933) < 1e-5);
        assert(std::abs(rates[2] - 0.52323) < 1e-5);
        assert(std::abs(rates[3] - 0.42163) < 1e-5);
        assert(std::abs(1.0 + rates[0] + rates[1] + rates[2] + rates[3] - 3.4) < 1e-8);

        spec.synth_len = 1.0;
        assert(common_speculative_synth_rates_resolve(&spec, 4) == std::vector<double>({0.0, 0.0, 0.0, 0.0}));

        spec.synth_len = 5.0;
        assert(common_speculative_synth_rates_resolve(&spec, 4) == std::vector<double>({1.0, 1.0, 1.0, 1.0}));

        spec.synth_len = 5.1;
        assert_invalid(spec, 4);

        spec.synth_len = std::numeric_limits<double>::quiet_NaN();
        assert_invalid(spec, 4);

        spec.synth_len = 0.0;
        assert_invalid(spec, 4);

        spec.synth_len = -1.0;
        spec.synth_rates = {0.8, 0.6, 0.4};
        assert_invalid(spec, 4);

        spec.synth_rates = {0.8, 0.6, 0.4, 0.2};
        assert(common_speculative_synth_rates_resolve(&spec, 4) == spec.synth_rates);

        spec.synth_rates = {0.8, 0.9, 0.4, 0.2};
        assert_invalid(spec, 4);

        spec.synth_rates = {0.8, std::numeric_limits<double>::quiet_NaN(), 0.4, 0.2};
        assert_invalid(spec, 4);

        spec.synth_rates = {0.8, 0.6, 0.4, -0.2};
        assert_invalid(spec, 4);

        spec.synth_rates = {0.8, 0.6, 0.4, 0.2};
        spec.synth_len = 3.0;
        assert_invalid(spec, 4);
    }

    {
        common_params base;
        base.n_parallel = 4;
        base.n_outputs_max_per_seq = 8;
        base.n_ubatch = 512;
        base.moe_cache_size = 1024;
        base.moe_cache_host_size = 2048;

        {
            const auto draft = common_base_params_to_speculative(base);
            assert(draft.n_outputs_max == 4);
            assert(draft.n_outputs_max_per_seq == 1);
            assert(draft.n_ubatch == 512); // inherits the target by default
            assert(draft.moe_cache_size == 0);
            assert(draft.moe_cache_host_size == 0);
        }

        base.speculative.draft.n_ubatch = 8;
        {
            const auto draft = common_base_params_to_speculative(base);
            assert(draft.n_ubatch == 8);
        }

        base.moe_cache_fit = true;
        {
            const auto draft = common_base_params_to_speculative(base);
            assert(!draft.moe_cache_fit); // the MoE cache is only used by the target context
        }
    }

    {
        common_params base;
        base.cache_type_k = GGML_TYPE_Q4_0;
        base.cache_type_v = GGML_TYPE_Q4_0;

        auto draft = common_base_params_to_speculative(base);
        assert(draft.cache_type_k == GGML_TYPE_Q4_0);
        assert(draft.cache_type_v == GGML_TYPE_Q4_0);

        base.speculative.draft.cache_type_k = GGML_TYPE_Q8_0;
        base.speculative.draft.cache_type_k_set = true;
        draft = common_base_params_to_speculative(base);
        assert(draft.cache_type_k == GGML_TYPE_Q8_0);
        assert(draft.cache_type_v == GGML_TYPE_Q4_0);
    }

    printf("test-arg-parser: make sure there is no duplicated arguments in any examples\n\n");
    for (int ex = 0; ex < LLAMA_EXAMPLE_COUNT; ex++) {
        try {
            auto ctx_arg = common_params_parser_init(params, (enum llama_example)ex);
            common_params_add_preset_options(ctx_arg.options);
            std::unordered_set<std::string> seen_args;
            std::unordered_set<std::string> seen_env_vars;
            for (const auto & opt : ctx_arg.options) {
                // check for args duplications
                for (const auto & arg : opt.get_args()) {
                    if (seen_args.find(arg) == seen_args.end()) {
                        seen_args.insert(arg);
                    } else {
                        fprintf(stderr, "test-arg-parser: found different handlers for the same argument: %s", arg.c_str());
                        exit(1);
                    }
                }
                // check for env var duplications
                for (const auto & env : opt.get_env()) {
                    if (seen_env_vars.find(env) == seen_env_vars.end()) {
                        seen_env_vars.insert(env);
                    } else {
                        fprintf(stderr, "test-arg-parser: found different handlers for the same env var: %s", env.c_str());
                        exit(1);
                    }
                }

                // exclude spec args from this check
                // ref: https://github.com/ggml-org/llama.cpp/pull/22397
                const bool skip = opt.is_spec;

                // ensure shorter argument precedes longer argument
                if (!skip && opt.args.size() > 1) {
                    const std::string first(opt.args.front());
                    const std::string last(opt.args.back());

                    if (first.length() > last.length()) {
                        fprintf(stderr, "test-arg-parser: shorter argument should come before longer one: %s, %s\n",
                                first.c_str(), last.c_str());
                        assert(false);
                    }
                }

                // same check for negated arguments
                if (opt.args_neg.size() > 1) {
                    const std::string first(opt.args_neg.front());
                    const std::string last(opt.args_neg.back());

                    if (first.length() > last.length()) {
                        fprintf(stderr, "test-arg-parser: shorter negated argument should come before longer one: %s, %s\n",
                                first.c_str(), last.c_str());
                        assert(false);
                    }
                }
            }
        } catch (std::exception & e) {
            printf("%s\n", e.what());
            assert(false);
        }
    }

    auto list_str_to_char = [](std::vector<std::string> & argv) -> std::vector<char *> {
        std::vector<char *> res;
        for (auto & arg : argv) {
            res.push_back(const_cast<char *>(arg.data()));
        }
        return res;
    };

    std::vector<std::string> argv;

    printf("test-arg-parser: test invalid usage\n\n");

    // missing value
    argv = {"binary_name", "-m"};
    assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));

    // wrong value (int)
    argv = {"binary_name", "-ngl", "hello"};
    assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));

    // wrong value (enum)
    argv = {"binary_name", "-sm", "hello"};
    assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));

    {
        common_params penalty_params;
        assert(penalty_params.sampling.penalty_last_n == 64);
        assert(penalty_params.sampling.dry_penalty_last_n == 64);

        argv = {"binary_name", "--repeat-last-n", "-1"};
        assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), penalty_params, LLAMA_EXAMPLE_COMMON));

        argv = {"binary_name", "--dry-penalty-last-n", "-1"};
        assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), penalty_params, LLAMA_EXAMPLE_COMMON));

        argv = {"binary_name", "--repeat-penalty", "0"};
        assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), penalty_params, LLAMA_EXAMPLE_COMMON));

        argv = {"binary_name", "--repeat-penalty", "-1"};
        assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), penalty_params, LLAMA_EXAMPLE_COMMON));

        argv = {"binary_name", "--repeat-penalty", "nan"};
        assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), penalty_params, LLAMA_EXAMPLE_COMMON));

        argv = {"binary_name", "--repeat-penalty", "inf"};
        assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), penalty_params, LLAMA_EXAMPLE_COMMON));

        argv = {"binary_name", "--repeat-penalty", "-inf"};
        assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), penalty_params, LLAMA_EXAMPLE_COMMON));

        const char * penalty_options[] = {"--frequency-penalty", "--presence-penalty"};
        const char * nonfinite_values[] = {"nan", "inf", "-inf"};
        for (const char * option : penalty_options) {
            for (const char * value : nonfinite_values) {
                argv = {"binary_name", option, value};
                assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), penalty_params, LLAMA_EXAMPLE_COMMON));
            }
        }
    }

    // non-existence arg in specific example (--draft cannot be used outside llama-speculative)
    argv = {"binary_name", "--draft", "123"};
    assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_EMBEDDING));

    argv = {"binary_name", "-lm", "hello"};
    assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));

    {
        common_params cvector_params;
        argv = {"binary_name", "-m", "model.gguf", "--cvector-layers", "11,17,23,28", "--parallel", "4"};
        assert(common_params_parse(argv.size(), list_str_to_char(argv).data(), cvector_params, LLAMA_EXAMPLE_CVECTOR_GENERATOR));
        assert(cvector_params.cvector_layers == std::vector<int>({11, 17, 23, 28}));
        assert(cvector_params.n_parallel == 4);
        argv = {"binary_name", "-m", "model.gguf", "--split-mode", "expert"};
        assert(common_params_parse(argv.size(), list_str_to_char(argv).data(), cvector_params, LLAMA_EXAMPLE_CVECTOR_GENERATOR));
        assert(cvector_params.split_mode == LLAMA_SPLIT_MODE_EXPERT);
        for (const std::string invalid : {"11,11", "-1", "11x", "", "2147483648"}) {
            argv = {"binary_name", "-m", "model.gguf", "--cvector-layers", invalid};
            assert(!common_params_parse(argv.size(), list_str_to_char(argv).data(), cvector_params, LLAMA_EXAMPLE_CVECTOR_GENERATOR));
        }
    }

    {
        common_params qat_params;
        argv = {"binary_name", "-m", "model.gguf", "--output", "", "--adapter-out", "adapter.gguf",
                "--save-every", "2", "--save-first-at", "1"};
        assert(common_params_parse(argv.size(), list_str_to_char(argv).data(), qat_params, LLAMA_EXAMPLE_FINETUNE_QAT));
        assert(qat_params.qat_out.empty());
        assert(qat_params.qat_adapter_out == "adapter.gguf");
        assert(qat_params.save_every == 2 && qat_params.save_first_at == 1);
    }

    {
        const std::filesystem::path recipe =
            std::filesystem::temp_directory_path() / "llama-test-lora-qat-tensor-types.txt";
        {
            std::ofstream file(recipe);
            file << "blk\\.11\\.attn_output\\.weight=Q8_0\n";
            file << "blk\\..*\\.attn_output\\.weight=Q6_K\n";
        }

        common_params qat_params;
        argv = {"binary_name", "-m", "model.gguf", "--tensor-type-file", recipe.string()};
        assert(true == common_params_parse(
            argv.size(), list_str_to_char(argv).data(), qat_params, LLAMA_EXAMPLE_FINETUNE_QLORA));
        assert(qat_params.lora_qat_tensor_types.size() == 2);

        struct ggml_tensor tensor = {};
        ggml_set_name(&tensor, "blk.11.attn_output.weight");
        assert(common_lora_qat_type_for_tensor(&tensor, LLAMA_LORA_QAT_TYPE_Q4_K,
            &qat_params.lora_qat_tensor_types) == LLAMA_LORA_QAT_TYPE_Q8_0);
        ggml_set_name(&tensor, "blk.12.attn_output.weight");
        assert(common_lora_qat_type_for_tensor(&tensor, LLAMA_LORA_QAT_TYPE_Q4_K,
            &qat_params.lora_qat_tensor_types) == LLAMA_LORA_QAT_TYPE_Q6_K);
        ggml_set_name(&tensor, "blk.12.ffn_down.weight");
        assert(common_lora_qat_type_for_tensor(&tensor, LLAMA_LORA_QAT_TYPE_Q4_K,
            &qat_params.lora_qat_tensor_types) == LLAMA_LORA_QAT_TYPE_Q4_K);

        std::filesystem::remove(recipe);
    }

    {
        common_params qat_params;
        const std::filesystem::path missing =
            std::filesystem::temp_directory_path() / "llama-test-missing-lora-qat-tensor-types.txt";
        std::filesystem::remove(missing);
        argv = {"binary_name", "-m", "model.gguf", "--tensor-type-file", missing.string()};
        assert(false == common_params_parse(
            argv.size(), list_str_to_char(argv).data(), qat_params, LLAMA_EXAMPLE_FINETUNE_QLORA));
    }

    {
        const std::filesystem::path recipe =
            std::filesystem::temp_directory_path() / "llama-test-invalid-lora-qat-tensor-type.txt";
        {
            std::ofstream file(recipe);
            file << "blk\\.0\\.attn_q\\.weight=Q5_0\n";
        }

        common_params qat_params;
        argv = {"binary_name", "-m", "model.gguf", "--tensor-type-file", recipe.string()};
        assert(false == common_params_parse(
            argv.size(), list_str_to_char(argv).data(), qat_params, LLAMA_EXAMPLE_FINETUNE_QLORA));

        std::filesystem::remove(recipe);
    }

    {
        const std::filesystem::path recipe =
            std::filesystem::temp_directory_path() / "llama-test-malformed-lora-qat-tensor-type.txt";
        {
            std::ofstream file(recipe);
            file << "=Q8_0\n";
        }

        common_params qat_params;
        argv = {"binary_name", "-m", "model.gguf", "--tensor-type-file", recipe.string()};
        assert(false == common_params_parse(
            argv.size(), list_str_to_char(argv).data(), qat_params, LLAMA_EXAMPLE_FINETUNE_QLORA));

        std::filesystem::remove(recipe);
    }

    // --ignore-eos is not supported with a grammar
    {
        common_params grammar_params;
        argv = {"binary_name", "-m", "model_file.gguf", "--grammar", "root ::= \"ok\""};
        assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), grammar_params, LLAMA_EXAMPLE_COMMON));

        common_params grammar_eos_params;
        argv = {"binary_name", "-m", "model_file.gguf", "--grammar", "root ::= \"ok\"", "--ignore-eos"};
        assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), grammar_eos_params, LLAMA_EXAMPLE_COMMON));
    }

    printf("test-arg-parser: test valid usage\n\n");

    {
        const auto defaults = common_context_params_to_llama(common_params{});
        assert(!defaults.type_k_explicit && !defaults.type_v_explicit);
        common_params kv_params;
        argv = {"binary_name", "-m", "model.gguf", "-ctk", "f16", "-ctv", "f16"};
        assert(common_params_parse(argv.size(), list_str_to_char(argv).data(), kv_params, LLAMA_EXAMPLE_COMMON));
        const auto explicit_types = common_context_params_to_llama(kv_params);
        assert(explicit_types.type_k == GGML_TYPE_F16 && explicit_types.type_v == GGML_TYPE_F16);
        assert(explicit_types.type_k_explicit && explicit_types.type_v_explicit);
    }

    {
        const auto defaults = llama_context_default_params();
        assert(defaults.type_act == GGML_TYPE_F32);
        assert(defaults.cpu_les_prefetch_mib == 16);
        common_params kv_params;
        argv = {"binary_name", "-m", "model.gguf", "--act-type", "bf16", "-ctlk", "f16", "-ctlv", "f16",
                "-ctgk", "q8_0", "-ctgv", "q8_0", "--k-cache-hadamard-global"};
        assert(common_params_parse(argv.size(), list_str_to_char(argv).data(), kv_params, LLAMA_EXAMPLE_COMMON));
        const auto context_params = common_context_params_to_llama(kv_params);
        assert(context_params.type_act == GGML_TYPE_BF16);
        assert(context_params.type_k == GGML_TYPE_Q8_0 && context_params.type_v == GGML_TYPE_Q8_0);
        assert(context_params.type_k_swa == GGML_TYPE_F16 && context_params.type_v_swa == GGML_TYPE_F16);
        assert(context_params.kv_hadamard_k && !context_params.kv_hadamard_k_swa);
    }

    for (const std::string & block_size : {"1", "16", "32", "64", "128"}) {
        common_params paged_params;
        argv = {"binary_name", "-m", "model.gguf", "--kv-paged", "--kv-block-size", block_size, "--kv-blocks", "4096", "--prefill-chunk-size", "64"};
        assert(common_params_parse(argv.size(), list_str_to_char(argv).data(), paged_params, LLAMA_EXAMPLE_SERVER));
        const auto context_params = common_context_params_to_llama(paged_params);
        assert(context_params.kv_paged);
        assert(context_params.kv_paged_block_size == std::stoul(block_size));
        assert(context_params.kv_paged_n_blocks == 4096);
        assert(paged_params.n_prefill_chunk_size == 64);
    }
    for (const std::string & block_size : {"0", "33", "63", "129"}) {
        common_params paged_params;
        argv = {"binary_name", "--kv-block-size", block_size};
        assert(!common_params_parse(argv.size(), list_str_to_char(argv).data(), paged_params, LLAMA_EXAMPLE_SERVER));
    }

    {
        common_params turboquant_params;
        argv = {"binary_name", "-m", "model.gguf", "--kv-turboquant-global", "3", "--kv-turboquant-seed", "42"};
        assert(common_params_parse(argv.size(), list_str_to_char(argv).data(), turboquant_params, LLAMA_EXAMPLE_COMMON));
        const auto context_params = common_context_params_to_llama(turboquant_params);
        assert(context_params.kv_turboquant_bits == 3);
        assert(context_params.kv_turboquant_bits_swa == 0);
        assert(context_params.kv_turboquant_seed == 42);
    }
    for (const char * width : {"2", "5", "invalid"}) {
        common_params turboquant_params;
        argv = {"binary_name", "-m", "model.gguf", "--kv-turboquant", width};
        assert(!common_params_parse(argv.size(), list_str_to_char(argv).data(), turboquant_params, LLAMA_EXAMPLE_COMMON));
    }
    for (const std::vector<std::string> & arguments : {
        std::vector<std::string>{"binary_name", "-m", "model.gguf", "--kv-turboquant-global", "4", "-ctgk", "f16"},
        std::vector<std::string>{"binary_name", "-m", "model.gguf", "-ctgv", "q8_kv", "--kv-turboquant-global", "4"},
        std::vector<std::string>{"binary_name", "-m", "model.gguf", "--kv-turboquant", "3", "--kv-turboquant-global", "4"},
        std::vector<std::string>{"binary_name", "-m", "model.gguf", "--k-cache-hadamard-global", "--kv-turboquant-global", "3"}}) {
        common_params turboquant_params;
        argv = arguments;
        assert(!common_params_parse(argv.size(), list_str_to_char(argv).data(), turboquant_params, LLAMA_EXAMPLE_COMMON));
    }

    for (auto example : { LLAMA_EXAMPLE_FINETUNE_QAT, LLAMA_EXAMPLE_KL_DISTILL, LLAMA_EXAMPLE_FINETUNE_QLORA }) {
        for (const char * optimizer : { "bada", "BADA", "adamw_8bit", "adamw" }) {
            common_params params;
            argv = { "binary_name", "-m", "model.gguf", "-opt", optimizer };
            assert(common_params_parse(argv.size(), list_str_to_char(argv).data(), params, example));
            const auto expected = std::string(optimizer) == "adamw_8bit" ? GGML_OPT_OPTIMIZER_TYPE_ADAMW_Q8_0 :
                std::string(optimizer) == "adamw" ? (example == LLAMA_EXAMPLE_FINETUNE_QLORA ?
                    GGML_OPT_OPTIMIZER_TYPE_ADAMW : GGML_OPT_OPTIMIZER_TYPE_ADAMW_STE_QAT) : GGML_OPT_OPTIMIZER_TYPE_BADA;
            assert(params.optimizer == expected);
        }
        for (const char * optimizer : { "bada9", "adamw_ste_qat", "adamw_q8_0" }) {
            common_params params;
            argv = { "binary_name", "-m", "model.gguf", "--optimizer", optimizer };
            assert(!common_params_parse(argv.size(), list_str_to_char(argv).data(), params, example));
        }
        common_params params;
        argv = { "binary_name", "-m", "model.gguf" };
        assert(common_params_parse(argv.size(), list_str_to_char(argv).data(), params, example));
        assert(!params.kv_cache_training && params.cache_type_k == GGML_TYPE_F32 && params.cache_type_v == GGML_TYPE_F32);
        for (const auto & flags : { std::vector<std::string>{ "-ctk", "q8_0", "-ctv", "q8_0" },
                std::vector<std::string>{ "-ctgk", "q8_0", "-ctlk", "f16" },
                std::vector<std::string>{ "--kv-turboquant", "3" },
                std::vector<std::string>{ "-ctk", "f16", "-ctv", "f16" } }) {
            params = common_params{};
            argv = { "binary_name", "-m", "model.gguf" };
            argv.insert(argv.end(), flags.begin(), flags.end());
            assert(common_params_parse(argv.size(), list_str_to_char(argv).data(), params, example));
            assert(params.kv_cache_training);
        }
        for (const char * flag : { "--kv-cache-training", "--qat-moe-gradient", "--qat-resume", "--qat-grad-accumulator", "--qat-update-granularity" }) {
            argv = { "binary_name", "-m", "model.gguf", flag };
            assert(!common_params_parse(argv.size(), list_str_to_char(argv).data(), params, example));
        }
        argv = { "binary_name", "-m", "model.gguf", "--output", "out.gguf", "--resume-ckpt", "saved.gguf" };
        assert(common_params_parse(argv.size(), list_str_to_char(argv).data(), params, example));
        assert(example == LLAMA_EXAMPLE_FINETUNE_QLORA ? params.lora_out == "out.gguf" && params.lora_resume == "saved.gguf" :
            params.qat_out == "out.gguf" && params.qat_resume == "saved.gguf");
    }
    for (auto example : { LLAMA_EXAMPLE_KL_DISTILL, LLAMA_EXAMPLE_EXTRACT_LOGITS }) {
        common_params params;
        argv = { "binary_name", "-m", "model.gguf", "--teacher-cache", "teacher.bin", "--temp", "2", "--top-k", "128" };
        assert(common_params_parse(argv.size(), list_str_to_char(argv).data(), params, example));
        assert(params.distill_cache == "teacher.bin" && params.distill_temperature == 2 && params.distill_top_k == 128);
        for (const auto & flags : { std::vector<std::string>{ "--temp", "0" }, std::vector<std::string>{ "--temp", "nan" },
                std::vector<std::string>{ "--top-k", "0" }, std::vector<std::string>{ "--top-k", "65537" },
                std::vector<std::string>{ "--distill-temperature", "2" }, std::vector<std::string>{ "--distill-top-k", "128" } }) {
            argv = { "binary_name", "-m", "model.gguf" };
            argv.insert(argv.end(), flags.begin(), flags.end());
            assert(!common_params_parse(argv.size(), list_str_to_char(argv).data(), params, example));
        }
    }
    {
        common_params params;
        argv = { "binary_name", "-m", "model.gguf", "--teacher-cache", "teacher.bin" };
        assert(!common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_FINETUNE_QAT));
        argv = { "binary_name", "-m", "model.gguf", "--grad-accumulator", "cpu", "--beta1", "0.8", "--beta2", "0.95" };
        assert(common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_FINETUNE_QAT));
        assert(params.qat_grad_accumulator_cpu && params.qat_beta1 == 0.8f && params.qat_adamw_beta1 == 0.8f);
        assert(params.qat_beta2 == 0.95f && params.qat_adamw_beta2 == 0.95f);
    }
    for (auto example : { LLAMA_EXAMPLE_FINETUNE_QAT, LLAMA_EXAMPLE_KL_DISTILL, LLAMA_EXAMPLE_FINETUNE_QLORA }) {
        common_params params;
        argv = { "binary_name", "-m", "model.gguf", "--targets", "attn_q,attn_k" };
        assert(common_params_parse(argv.size(), list_str_to_char(argv).data(), params, example));
        assert(params.train_targets == "attn_q,attn_k" && params.lora_targets == "attn_q,attn_k");
        argv = { "binary_name", "-m", "model.gguf", "--targets", "" };
        assert(!common_params_parse(argv.size(), list_str_to_char(argv).data(), params, example));
    }
    assert(common_opt_get_optimizer("baram") == GGML_OPT_OPTIMIZER_TYPE_COUNT);
    for (const char * optimizer : { "qlion2", "QLion2", "qlion2_qat" }) {
        common_params qat_params;
        argv = { "binary_name", "-m", "model.gguf", "--optimizer", optimizer,
            "--lr-scheduler", "cosine-warmup", "--warmup-steps", "4" };
        assert(common_params_parse(argv.size(), list_str_to_char(argv).data(), qat_params, LLAMA_EXAMPLE_FINETUNE_QAT));
        assert(qat_params.optimizer == GGML_OPT_OPTIMIZER_TYPE_QLION2_QAT);
        assert(qat_params.lr_scheduler == "cosine-warmup" && qat_params.warmup_steps == 4);
    }
    {
        common_params qat_params;
        argv = { "binary_name", "-m", "model.gguf", "--parallel", "2", "--grad-accum", "3" };
        assert(common_params_parse(argv.size(), list_str_to_char(argv).data(), qat_params, LLAMA_EXAMPLE_FINETUNE_QAT));
        assert(qat_params.n_parallel == 2 && qat_params.grad_accum_steps == 3);
        for (const char * value : { "0", "-1" }) {
            argv = { "binary_name", "-m", "model.gguf", "--grad-accum", value };
            assert(!common_params_parse(argv.size(), list_str_to_char(argv).data(), qat_params, LLAMA_EXAMPLE_FINETUNE_QAT));
        }
    }

    for (const char * type : { "mxfp4", "nvfp4", "bf16", "f16", "f32", "mxfp4,nvfp4,q2_0,q4_0,q8_0,f16,bf16,f32", "q2_0", "q4_0", "q8_0", "q4_0,q8_0", "mxfp4,q8_0", "q8_0,q4_0", "q4_0,mxfp4" }) {
        common_params qat_params;
        argv = { "binary_name", "-m", "model.gguf", "--quant-type", type };
        assert(common_params_parse(argv.size(), list_str_to_char(argv).data(), qat_params, LLAMA_EXAMPLE_FINETUNE_QAT));
        assert(qat_params.qat_quant_type == type);
    }
    for (const char * type : { "q4_k", "mxfp4,mxfp4", "q2_0,q2_0", "q4_0,q8_0,q8_0" }) {
        common_params qat_params;
        argv = { "binary_name", "-m", "model.gguf", "--quant-type", type };
        assert(!common_params_parse(argv.size(), list_str_to_char(argv).data(), qat_params, LLAMA_EXAMPLE_FINETUNE_QAT));
    }

    {
        common_params train_params;
        assert(!train_params.activation_recompute);

        argv = {"binary_name", "-m", "model.gguf", "--activation-recompute", "on"};
        assert(true == common_params_parse(
            argv.size(), list_str_to_char(argv).data(), train_params, LLAMA_EXAMPLE_FINETUNE_QLORA));
        assert(train_params.activation_recompute);

        argv = {"binary_name", "-m", "model.gguf", "--activation-recompute", "off"};
        assert(true == common_params_parse(
            argv.size(), list_str_to_char(argv).data(), train_params, LLAMA_EXAMPLE_FINETUNE_QAT));
        assert(!train_params.activation_recompute);

        argv = {"binary_name", "-m", "model.gguf", "--activation-recompute", "invalid"};
        assert(false == common_params_parse(
            argv.size(), list_str_to_char(argv).data(), train_params, LLAMA_EXAMPLE_FINETUNE_QLORA));
    }

    argv = {"binary_name", "-m", "model_file.gguf"};
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));
    assert(params.model.path == "model_file.gguf");

    {
        auto parse_shards = [&list_str_to_char](std::vector<std::string> args) {
            common_params shard_params;
            args.insert(args.begin(), {"binary_name", "-m", "model_file.gguf"});
            assert(common_params_parse(args.size(), list_str_to_char(args).data(), shard_params, LLAMA_EXAMPLE_COMMON));
            auto paths = shard_params.model.get_paths();
            assert(paths.front() == "model_file.gguf");
            return std::vector<std::string>(paths.begin() + 1, paths.end());
        };
        assert(parse_shards({"--shard", "a.gguf"}) == std::vector<std::string>({"a.gguf"}));
        const std::vector<std::string> two = {"a.gguf", "b.gguf"};
        assert(parse_shards({"--shard", "a.gguf", "--shard", "b.gguf"}) == two);
        assert(parse_shards({"--shard", "a.gguf,b.gguf"}) == two);
        const std::vector<std::string> three = {"a.gguf", "b.gguf", "c.gguf"};
        assert(parse_shards({"--shard", "a.gguf,b.gguf", "--shard", "c.gguf"}) == three);
        assert(parse_shards({"--shard", "a.gguf", "--shard", "b.gguf", "--shard", "c.gguf"}) == three);
        assert(parse_shards({"--ple", "p.gguf"}) == parse_shards({"--shard", "p.gguf"}));
        assert(parse_shards({"--shard", "model_file.gguf,a.gguf,b.gguf,a.gguf"}) == two);
    }

    argv = {"binary_name", "-t", "1234"};
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));
    assert(params.cpuparams.n_threads == 1234);

    {
        common_params kv_params;
        argv = {"binary_name", "-m", "model.gguf", "-ctlk", "q8_0", "-ctlv", "q8_0", "-ctgk", "f16", "-ctgv", "f16"};
        assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), kv_params, LLAMA_EXAMPLE_COMMON));
        const llama_context_params cparams = common_context_params_to_llama(kv_params);
        assert(cparams.type_k == GGML_TYPE_F16);
        assert(cparams.type_v == GGML_TYPE_F16);
        assert(cparams.type_k_swa == GGML_TYPE_Q8_0);
        assert(cparams.type_v_swa == GGML_TYPE_Q8_0);
        assert(cparams.type_k_explicit);
        assert(cparams.type_v_explicit);
    }

    {
        common_params kv_params;
        argv = {"binary_name", "-m", "model.gguf", "-ctk", "q8_0", "-ctv", "q8_0"};
        assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), kv_params, LLAMA_EXAMPLE_COMMON));
        const llama_context_params cparams = common_context_params_to_llama(kv_params);
        assert(cparams.type_k == GGML_TYPE_Q8_0);
        assert(cparams.type_v == GGML_TYPE_Q8_0);
        assert(cparams.type_k_explicit);
        assert(cparams.type_v_explicit);
        assert(cparams.type_k_swa == GGML_TYPE_Q8_0);
        assert(cparams.type_v_swa == GGML_TYPE_Q8_0);
    }

    {
        common_params kv_params;
        argv = {"binary_name", "-m", "model.gguf", "-ctk", "q8_kv", "-ctv", "Q8_KV"};
        assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), kv_params, LLAMA_EXAMPLE_COMMON));
        const llama_context_params cparams = common_context_params_to_llama(kv_params);
        assert(cparams.type_k == GGML_TYPE_Q8_KV);
        assert(cparams.type_v == GGML_TYPE_Q8_KV);
        assert(cparams.type_k_swa == GGML_TYPE_Q8_KV);
        assert(cparams.type_v_swa == GGML_TYPE_Q8_KV);
    }

    for (const std::vector<std::string> & args : {
            std::vector<std::string>{"binary_name", "-ctk", "q8_0", "-ctlk", "q4_0"},
            std::vector<std::string>{"binary_name", "-ctgk", "q4_0", "-ctk", "q8_0"},
            std::vector<std::string>{"binary_name", "-ctv", "q8_0", "-ctlv", "q4_0"},
            std::vector<std::string>{"binary_name", "-ctgv", "q4_0", "-ctv", "q8_0"}}) {
        common_params kv_params;
        argv = args;
        assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), kv_params, LLAMA_EXAMPLE_COMMON));
    }

    argv = {"binary_name", "--verbose"};
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));
    assert(params.verbosity > 1);

    argv = {"binary_name", "-m", "abc.gguf", "--predict", "6789", "--batch-size", "9090"};
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));
    assert(params.model.path == "abc.gguf");
    assert(params.n_predict == 6789);
    assert(params.n_batch == 9090);

    // --draft cannot be used outside llama-speculative
    argv = {"binary_name", "--spec-draft-n-max", "123"};
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_SPECULATIVE));
    assert(params.speculative.draft.n_max == 123);

    {
        // A metadata-only sidecar exercises auto-detection without downloading weights.
        const std::string path = "test-arg-parser-dfly.gguf";
        auto * gguf = gguf_init_empty();
        gguf_set_val_str(gguf, "general.architecture", "hy_v4_next_dfly");
        assert(gguf_write_to_file(gguf, path.c_str(), true));
        gguf_free(gguf);

        auto parse_dfly = [&](std::vector<std::string> args, int32_t n_parallel = -1) {
            common_params dfly;
            args.insert(args.begin(), {"binary_name", "-md", path});
            assert(common_params_parse(args.size(), list_str_to_char(args).data(), dfly, LLAMA_EXAMPLE_SERVER));
            common_models_handler handler{};
            common_models_handler_apply(handler, dfly);
            assert(dfly.n_parallel == n_parallel);
            assert(dfly.speculative.types.back() == COMMON_SPECULATIVE_TYPE_DRAFT_DFLY);
            assert(common_speculative_type_to_str(dfly.speculative.types.back()) == "draft-dfly");
            return common_speculative_n_max(&dfly.speculative);
        };

        assert(parse_dfly({}) == 5);
        assert(parse_dfly({"--spec-type", "draft-dfly", "--spec-draft-n-max", "3"}) == 3);
        assert_output_limits(512, 4, parse_dfly({"-np", "4", "--spec-draft-n-max", "7"}, 4), 32, 8);
        try {
            parse_dfly({"--spec-draft-n-max", "6", "--spec-draft-n-min", "7"});
            assert(false);
        } catch (const std::invalid_argument &) {
        }
        std::filesystem::remove(path);
    }

    {
        common_params synth_params;
        argv = {"binary_name", "--spec-synth-len", "3.4"};
        assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), synth_params, LLAMA_EXAMPLE_SERVER));
        assert(synth_params.speculative.synth_len == 3.4);
    }

    {
        common_params synth_params;
        argv = {"binary_name", "--spec-synth-rates", "0.8,0.6,0.2"};
        assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), synth_params, LLAMA_EXAMPLE_SERVER));
        assert(synth_params.speculative.synth_rates == std::vector<double>({0.8, 0.6, 0.2}));
    }

    {
        common_params synth_params;
        argv = {"binary_name", "--spec-synth-len", "3.4x"};
        assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), synth_params, LLAMA_EXAMPLE_SERVER));
    }

    argv = {"binary_name", "-lm", "none"};
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));
    assert(params.load_mode == LLAMA_LOAD_MODE_NONE);

    argv = {"binary_name", "-lm", "mmap"};
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));
    assert(params.load_mode == LLAMA_LOAD_MODE_MMAP);

    argv = {"binary_name", "-lm", "mlock"};
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));
    assert(params.load_mode == LLAMA_LOAD_MODE_MLOCK);

    argv = {"binary_name", "-lm", "mmap+mlock"};
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));
    assert(params.load_mode == LLAMA_LOAD_MODE_MMAP_MLOCK);

    argv = {"binary_name", "-lm", "dio"};
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));
    assert(params.load_mode == LLAMA_LOAD_MODE_DIRECT_IO);

    {
        common_params moe_cache_params;
        argv = {"binary_name", "-m", "model.gguf", "--moe-cache-mib", "64", "--moe-cache-host-mib", "123"};
        assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), moe_cache_params, LLAMA_EXAMPLE_COMMON));
        assert(moe_cache_params.moe_cache_host_size == 123*1024*1024);

        moe_cache_params = {};
        argv = {"binary_name", "-m", "model.gguf", "--moe-cache-host-mib", "123"};
        assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), moe_cache_params, LLAMA_EXAMPLE_COMMON));

        argv = {"binary_name", "-m", "model.gguf", "--moe-cache-host-mib", "-1"};
        assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), moe_cache_params, LLAMA_EXAMPLE_COMMON));

#if SIZE_MAX == UINT32_MAX
        argv = {"binary_name", "-m", "model.gguf", "--moe-cache-mib", "4096"};
        assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), moe_cache_params, LLAMA_EXAMPLE_COMMON));

        argv = {"binary_name", "-m", "model.gguf", "--moe-cache-mib", "64", "--moe-cache-host-mib", "4096"};
        assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), moe_cache_params, LLAMA_EXAMPLE_COMMON));
#endif
    }

    // --moe-cache-fit keeps the arguments that are given
    {
        common_params fit_params;
        argv = {"binary_name", "-m", "model_file.gguf", "--moe-cache-fit", "-t", "4", "-ub", "256"};
        assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), fit_params, LLAMA_EXAMPLE_COMMON));
        assert(fit_params.moe_cache_fit);
        assert(fit_params.moe_cache_fit_keep.threads && fit_params.moe_cache_fit_keep.n_ubatch);
        assert(!fit_params.moe_cache_fit_keep.threads_batch && !fit_params.moe_cache_fit_keep.load_mode && !fit_params.moe_cache_fit_keep.cpu_share);
        assert(!fit_params.moe_cache_fit_keep.n_batch);

        common_params lm_params;
        argv = {"binary_name", "-m", "model_file.gguf", "-tb", "4", "-lm", "dio", "--moe-cache-cpu-share", "0.5", "-b", "1024"};
        assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), lm_params, LLAMA_EXAMPLE_COMMON));
        assert(!lm_params.moe_cache_fit);
        assert(lm_params.moe_cache_fit_keep.threads_batch && lm_params.moe_cache_fit_keep.load_mode && lm_params.moe_cache_fit_keep.cpu_share);
        assert(lm_params.moe_cache_fit_keep.n_batch);
        assert(!lm_params.moe_cache_fit_keep.threads && !lm_params.moe_cache_fit_keep.n_ubatch);
    }

    // multi-value args (CSV)
    argv = {"binary_name", "--lora", "file1.gguf,\"file2,2.gguf\",\"file3\"\"3\"\".gguf\",file4\".gguf"};
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));
    assert(params.lora_adapters.size() == 4);
    assert(params.lora_adapters[0].path == "file1.gguf");
    assert(params.lora_adapters[1].path == "file2,2.gguf");
    assert(params.lora_adapters[2].path == "file3\"3\".gguf");
    assert(params.lora_adapters[3].path == "file4\".gguf");

    {
        std::string ts_exact;
        for (size_t i = 0; i < llama_max_devices(); ++i) {
            ts_exact += (i > 0 ? "," : "") + std::to_string(i + 1);
        }
        common_params p_ts;
        argv = {"binary_name", "-m", "model.gguf", "-ts", ts_exact};
        assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), p_ts, LLAMA_EXAMPLE_COMMON));
        for (size_t i = 0; i < llama_max_devices(); ++i) {
            assert(p_ts.tensor_split[i] == static_cast<float>(i + 1));
        }

        common_params p_fitt;
        argv = {"binary_name", "-m", "model.gguf", "-fitt", ts_exact};
        assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), p_fitt, LLAMA_EXAMPLE_COMMON));
        for (size_t i = 0; i < llama_max_devices(); ++i) {
            assert(p_fitt.fit_params_target[i] == static_cast<size_t>(i + 1) * 1024 * 1024);
        }

        std::string ts_too_many = ts_exact + ",99";
        argv = {"binary_name", "-m", "model.gguf", "-ts", ts_too_many};
        assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), p_ts, LLAMA_EXAMPLE_COMMON));

        argv = {"binary_name", "-m", "model.gguf", "-fitt", ts_too_many};
        assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), p_fitt, LLAMA_EXAMPLE_COMMON));
    }

// skip this part on windows, because setenv is not supported
#ifdef _WIN32
    printf("test-arg-parser: skip on windows build\n");
#else
    printf("test-arg-parser: test environment variables (valid + invalid usages)\n\n");

    setenv("LLAMA_ARG_THREADS", "blah", true);
    argv = {"binary_name"};
    assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));

    setenv("LLAMA_ARG_MODEL", "blah.gguf", true);
    setenv("LLAMA_ARG_THREADS", "1010", true);
    argv = {"binary_name"};
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));
    assert(params.model.path == "blah.gguf");
    assert(params.cpuparams.n_threads == 1010);

    setenv("LLAMA_ARG_LOAD_MODE", "blah", true);
    argv = {"binary_name"};
    assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));

    setenv("LLAMA_ARG_LOAD_MODE", "mmap", true);
    argv = {"binary_name"};
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));
    assert(params.load_mode == LLAMA_LOAD_MODE_MMAP);

    setenv("LLAMA_ARG_LOAD_MODE", "mlock", true);
    argv = {"binary_name"};
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));
    assert(params.load_mode == LLAMA_LOAD_MODE_MLOCK);

    setenv("LLAMA_ARG_LOAD_MODE", "mmap+mlock", true);
    argv = {"binary_name"};
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));
    assert(params.load_mode == LLAMA_LOAD_MODE_MMAP_MLOCK);

    setenv("LLAMA_ARG_LOAD_MODE", "dio", true);
    argv = {"binary_name"};
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));
    assert(params.load_mode == LLAMA_LOAD_MODE_DIRECT_IO);

    printf("test-arg-parser: test negated environment variables\n\n");

    setenv("LLAMA_ARG_LOAD_MODE", "none", true);
    setenv("LLAMA_ARG_NO_PERF", "1", true); // legacy format
    argv = {"binary_name"};
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));
    assert(params.load_mode == LLAMA_LOAD_MODE_NONE);
    assert(params.no_perf == true);

    printf("test-arg-parser: test environment variables being overwritten\n\n");

    setenv("LLAMA_ARG_MODEL", "blah.gguf", true);
    setenv("LLAMA_ARG_THREADS", "1010", true);
    argv = {"binary_name", "-m", "overwritten.gguf"};
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));
    assert(params.model.path == "overwritten.gguf");
    assert(params.cpuparams.n_threads == 1010);
#endif // _WIN32

    printf("test-arg-parser: test download functions\n\n");
    const char * GOOD_URL = "http://ggml.ai/";
    const char * BAD_URL  = "http://ggml.ai/404";

    {
        printf("test-arg-parser: test good URL\n\n");
        auto res = common_remote_get_content(GOOD_URL, {});
        assert(res.first == 200);
        assert(res.second.size() > 0);
        std::string str(res.second.data(), res.second.size());
        assert(str.find("llama.cpp") != std::string::npos);
    }

    {
        printf("test-arg-parser: test bad URL\n\n");
        auto res = common_remote_get_content(BAD_URL, {});
        assert(res.first == 404);
    }

    {
        printf("test-arg-parser: test max size error\n");
        common_remote_params params;
        params.max_size = 1;
        try {
            common_remote_get_content(GOOD_URL, params);
            assert(false && "it should throw an error");
        } catch (std::exception & e) {
            printf("  expected error: %s\n\n", e.what());
        }
    }

    printf("test-arg-parser: all tests OK\n\n");
}

int main(void) {
    try {
        test();
    } catch (std::exception & e) {
        fprintf(stderr, "test-arg-parser: exception: %s\n", e.what());
        return 1;
    }
    return 0;
}
