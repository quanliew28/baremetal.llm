// Top scores of pinned llama.cpp for a given list of token ids (CPU).
// usage: ref_ids --model M --ids FILE --from P [--threads N] [--kv f16|f32]
//                [--flash on|off] [--top K] [--logits FILE] [--dump FILE name...]
// --logits appends every position's whole score row as raw f32.
// Feeds the first P ids in one batch and the rest one at a time, and prints for
// each position from P-1 one line: "pos next id:score ...". With --dump, every
// F32 graph tensor whose name is one of `name` (or "name-<layer>") is appended
// to FILE for the LAST position only, as ref_layers writes it.
#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <string>
#include <vector>

struct Dump {
    std::vector<std::string> names;
    FILE * out = nullptr;
    bool armed = false;
    std::vector<uint8_t> buf;
};

static bool wanted(const Dump & d, const char * name) {
    for (const auto & n : d.names) {
        const size_t l = n.size();
        if (strncmp(name, n.c_str(), l) != 0) continue;
        if (name[l] == 0) return true;
        if (name[l] == '-' && name[l + 1]) {
            const char * p = name + l + 1;
            while (*p >= '0' && *p <= '9') p++;
            if (*p == 0) return true;
        }
    }
    return false;
}

static bool cb(struct ggml_tensor * t, bool ask, void * user) {
    Dump & d = *(Dump *) user;
    const bool take = d.armed && d.out && wanted(d, t->name);
    if (ask) return take;
    if (!take || t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t)) return true;
    d.buf.resize(ggml_nbytes(t));
    ggml_backend_tensor_get(t, d.buf.data(), 0, d.buf.size());
    const uint32_t len = (uint32_t) strlen(t->name);
    const uint32_t ne0 = (uint32_t) t->ne[0];
    const uint32_t ne1 = (uint32_t) (ggml_nelements(t) / t->ne[0]);
    fwrite(&len, 4, 1, d.out);
    fwrite(t->name, 1, len, d.out);
    fwrite(&ne0, 4, 1, d.out);
    fwrite(&ne1, 4, 1, d.out);
    fwrite(d.buf.data(), 1, d.buf.size(), d.out);
    return true;
}

int main(int argc, char ** argv) {
    std::string model, ids_path, kv = "f32", flash = "off", dump_path, logits_path;
    int from = 0, threads = 4, top = 5;
    Dump d;
    for (int i = 1; i < argc; i++) {
        const std::string a = argv[i];
        const bool more = i + 1 < argc;
        if (a == "--model" && more) model = argv[++i];
        else if (a == "--ids" && more) ids_path = argv[++i];
        else if (a == "--from" && more) from = atoi(argv[++i]);
        else if (a == "--threads" && more) threads = atoi(argv[++i]);
        else if (a == "--kv" && more) kv = argv[++i];
        else if (a == "--flash" && more) flash = argv[++i];
        else if (a == "--top" && more) top = atoi(argv[++i]);
        else if (a == "--logits" && more) logits_path = argv[++i];
        else if (a == "--dump" && more) dump_path = argv[++i];
        else d.names.push_back(a);
    }
    std::vector<llama_token> ids;
    if (FILE * f = fopen(ids_path.c_str(), "r")) {
        int t;
        while (fscanf(f, "%d", &t) == 1) ids.push_back(t);
        fclose(f);
    }
    if (model.empty() || from < 1 || from > (int) ids.size() || top < 1) {
        fprintf(stderr, "usage: ref_ids --model M --ids FILE --from P\n");
        return 2;
    }
    if (!dump_path.empty() && !(d.out = fopen(dump_path.c_str(), "wb"))) return 1;
    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    llama_model * m = llama_model_load_from_file(model.c_str(), mp);
    if (!m) return 1;
    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(m));
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 512;
    cp.n_batch = 256;
    cp.n_ubatch = 256;
    cp.n_threads = threads;
    cp.n_threads_batch = threads;
    cp.flash_attn_type = flash == "on" ? LLAMA_FLASH_ATTN_TYPE_ENABLED : LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cp.type_k = kv == "f16" ? GGML_TYPE_F16 : GGML_TYPE_F32;
    cp.type_v = cp.type_k;
    cp.offload_kqv = false;
    if (d.out) {
        cp.cb_eval = cb;
        cp.cb_eval_user_data = &d;
    }
    llama_context * ctx = llama_init_from_model(m, cp);
    if (!ctx) return 1;
    FILE * lf = logits_path.empty() ? nullptr : fopen(logits_path.c_str(), "wb");
    const int n = (int) ids.size();
    for (int end = from; end <= n; end++) {
        const int start = end == from ? 0 : end - 1;
        d.armed = end == n;
        llama_batch b = llama_batch_get_one(ids.data() + start, end - start);
        if (llama_decode(ctx, b) != 0) return 1;
        const float * l = llama_get_logits_ith(ctx, -1);
        if (lf) fwrite(l, sizeof(float), (size_t) n_vocab, lf);
        std::vector<int> order(n_vocab);
        std::iota(order.begin(), order.end(), 0);
        std::partial_sort(order.begin(), order.begin() + top, order.end(),
                          [&](int x, int y) { return l[x] != l[y] ? l[x] > l[y] : x < y; });
        printf("%d %d", end - 1, end < n ? ids[end] : -1);
        for (int i = 0; i < top; i++) printf(" %d:%.4f", order[i], l[order[i]]);
        printf("\n");
    }
    if (lf) fclose(lf);
    if (d.out) fclose(d.out);
    llama_free(ctx);
    llama_model_free(m);
    llama_backend_free();
    return 0;
}
