// qacr-bench: batch-1 measurements of a QACR nested model (one weight set, many FLAP variants) or of an
// ordinary GGUF model, built against llama.cpp b12273 + third_party/llama.cpp/qacr-nested.patch.
//
// Modes (one per process; the session driver starts a fresh process per measurement):
//   bench   prefill latency at given prompt lengths and per-token decode latency, per variant
//   score   live log-likelihood scoring of multiple-choice queries, each on the variant the query names
//   logits  dump the logits of every position of given token sequences (numerical verification)
//   load    model load time (the cost of swapping variants in deployment mode C) + one warm-up decode
//
// Every timed segment is written with its wall-clock start/end (Unix epoch, seconds), so an external power
// sampler can integrate energy per segment. Output is JSON Lines.
#include "llama.h"

#include <algorithm>
#include <chrono>
#include <clocale>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

struct args_t {
    std::string mode;
    std::string model;
    std::string out;
    std::string queries;      // score: JSONL; logits: one sequence of token ids per line
    std::vector<int> variants = {0};
    std::vector<int> lens     = {32, 64, 128, 256, 512};
    int gen       = 32;       // decode steps measured after a 128-token prompt
    int warmup    = 1;
    int reps      = 3;
    int threads   = 4;
    int n_ctx     = 2048;
    int n_batch   = 2048;
    int seed      = 0;
    bool flash    = true;
    bool repack   = false;    // weight repacking (extra buffer types) is off: views need the plain layout
};

static double now_s() {
    return std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count();
}

static std::vector<int> parse_ints(const std::string & s) {
    std::vector<int> out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (!item.empty()) {
            out.push_back(std::stoi(item));
        }
    }
    return out;
}

static void usage(const char * argv0) {
    fprintf(stderr,
        "usage: %s --mode bench|score|logits|load -m model.gguf --out out.jsonl [options]\n"
        "  --variants 0,1,2,3   variants to measure (bench/logits; nested models only for > 0)\n"
        "  --lens 32,64,...     prefill prompt lengths (bench)\n"
        "  --gen N --warmup N --reps N --threads N --ctx N --batch N --seed N\n"
        "  --queries FILE       score: JSONL {id, variant, ctx:[ids], conts:[[ids],...]}; logits: ids per line\n"
        "  --no-flash           disable flash attention (default: enabled)\n", argv0);
}

static bool parse_args(int argc, char ** argv, args_t & a) {
    for (int i = 1; i < argc; ++i) {
        std::string k = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) { throw std::runtime_error("missing value for " + k); }
            return argv[++i];
        };
        if      (k == "--mode")      a.mode     = next();
        else if (k == "-m")          a.model    = next();
        else if (k == "--out")       a.out      = next();
        else if (k == "--queries")   a.queries  = next();
        else if (k == "--variants")  a.variants = parse_ints(next());
        else if (k == "--lens")      a.lens     = parse_ints(next());
        else if (k == "--gen")       a.gen      = std::stoi(next());
        else if (k == "--warmup")    a.warmup   = std::stoi(next());
        else if (k == "--reps")      a.reps     = std::stoi(next());
        else if (k == "--threads")   a.threads  = std::stoi(next());
        else if (k == "--ctx")       a.n_ctx    = std::stoi(next());
        else if (k == "--batch")     a.n_batch  = std::stoi(next());
        else if (k == "--seed")      a.seed     = std::stoi(next());
        else if (k == "--no-flash")  a.flash    = false;
        else { fprintf(stderr, "unknown argument %s\n", k.c_str()); return false; }
    }
    return !a.mode.empty() && !a.model.empty() && !a.out.empty();
}

// --- process memory (Linux); -1 where unavailable --------------------------------------------------------
static long proc_status_kb(const char * key) {
    std::ifstream f("/proc/self/status");
    std::string line;
    while (std::getline(f, line)) {
        if (line.rfind(key, 0) == 0) {
            return std::atol(line.c_str() + strlen(key));
        }
    }
    return -1;
}

// --- tiny JSON helpers (the inputs are machine-written by scripts/p5_nano_export.py) -----------------------
static std::vector<int> json_int_array(const std::string & s, size_t & pos) {
    std::vector<int> out;
    pos = s.find('[', pos);
    if (pos == std::string::npos) { throw std::runtime_error("expected ["); }
    ++pos;
    while (pos < s.size()) {
        while (pos < s.size() && (s[pos] == ' ' || s[pos] == ',')) { ++pos; }
        if (s[pos] == ']') { ++pos; return out; }
        size_t end = pos;
        while (end < s.size() && (s[end] == '-' || isdigit((unsigned char) s[end]))) { ++end; }
        out.push_back(std::stoi(s.substr(pos, end - pos)));
        pos = end;
    }
    throw std::runtime_error("unterminated array");
}

static size_t json_key(const std::string & s, const char * key) {
    const std::string k = std::string("\"") + key + "\"";
    size_t p = s.find(k);
    if (p == std::string::npos) { throw std::runtime_error(std::string("missing key ") + key); }
    p = s.find(':', p + k.size());
    return p + 1;
}

static std::string json_str(const std::string & s, const char * key) {
    size_t p = json_key(s, key);
    p = s.find('"', p);
    const size_t e = s.find('"', p + 1);
    return s.substr(p + 1, e - p - 1);
}

static long json_long(const std::string & s, const char * key) {
    return std::atol(s.c_str() + json_key(s, key));
}

static std::string json_escape(const std::string & x) {
    std::string o;
    for (char c : x) {
        if (c == '"' || c == '\\') { o += '\\'; o += c; }
        else if ((unsigned char) c < 0x20) { char b[8]; snprintf(b, sizeof(b), "\\u%04x", (unsigned) c); o += b; }
        else { o += c; }
    }
    return o;
}

// --- llama helpers ---------------------------------------------------------------------------------------
struct runner {
    llama_model   * model = nullptr;
    llama_context * ctx   = nullptr;
    llama_batch     batch{};
    int n_vocab = 0;

    void clear() { llama_memory_clear(llama_get_memory(ctx), true); }

    // decode tokens[0..n) at positions pos0.., logits for positions where want_logits(i) is true
    void decode(const int * tokens, int n, int pos0, bool all_logits) {
        int done = 0;
        const int n_batch = (int) llama_n_batch(ctx);
        while (done < n) {
            const int m = std::min(n_batch, n - done);
            batch.n_tokens = m;
            for (int i = 0; i < m; ++i) {
                batch.token[i]     = tokens[done + i];
                batch.pos[i]       = pos0 + done + i;
                batch.n_seq_id[i]  = 1;
                batch.seq_id[i][0] = 0;
                batch.logits[i]    = all_logits || (done + i == n - 1);
            }
            if (llama_decode(ctx, batch) != 0) {
                throw std::runtime_error("llama_decode failed");
            }
            done += m;
        }
    }
};

static void set_variant(runner & r, int v) {
    if (v != 0 && llama_qacr_n_variants(r.model) == 0) {
        throw std::runtime_error("variant > 0 requested but the model is not a QACR nested model");
    }
    if (llama_qacr_set_variant(r.model, v) != 0) {
        throw std::runtime_error("invalid variant " + std::to_string(v));
    }
    r.clear();
}

static double median(std::vector<double> x) {
    std::sort(x.begin(), x.end());
    const size_t n = x.size();
    return n == 0 ? NAN : (n % 2 ? x[n/2] : 0.5*(x[n/2 - 1] + x[n/2]));
}

static std::string fmt_list(const std::vector<double> & x) {
    std::string s = "[";
    for (size_t i = 0; i < x.size(); ++i) {
        char buf[64];
        snprintf(buf, sizeof(buf), "%s%.6f", i ? "," : "", x[i]);
        s += buf;
    }
    return s + "]";
}

static int run_bench(runner & r, const args_t & a, FILE * out) {
    std::mt19937 rng(a.seed);
    std::uniform_int_distribution<int> tok(100, r.n_vocab - 1);
    const int max_len = std::max(*std::max_element(a.lens.begin(), a.lens.end()), 128 + a.gen);
    std::vector<int> tokens(max_len);
    for (int & t : tokens) { t = tok(rng); }   // latency depends on shapes, not on content

    for (int v : a.variants) {
        set_variant(r, v);
        for (int L : a.lens) {
            std::vector<double> ms, t0s, t1s;
            for (int rep = 0; rep < a.warmup + a.reps; ++rep) {
                r.clear();
                const double t0 = now_s();
                r.decode(tokens.data(), L, 0, false);
                const double t1 = now_s();
                if (rep >= a.warmup) { ms.push_back((t1 - t0)*1e3); t0s.push_back(t0); t1s.push_back(t1); }
            }
            fprintf(out, "{\"kind\":\"prefill\",\"variant\":%d,\"len\":%d,\"median_ms\":%.4f,\"ms\":%s,\"t0\":%s,\"t1\":%s}\n",
                    v, L, median(ms), fmt_list(ms).c_str(), fmt_list(t0s).c_str(), fmt_list(t1s).c_str());
            fflush(out);
        }
        // decode: 128-token prompt, then a.gen single-token steps
        std::vector<double> per_tok, t0s, t1s;
        for (int rep = 0; rep < a.warmup + a.reps; ++rep) {
            r.clear();
            r.decode(tokens.data(), 128, 0, false);
            const double t0 = now_s();
            for (int i = 0; i < a.gen; ++i) {
                r.decode(&tokens[128 + i], 1, 128 + i, false);
            }
            const double t1 = now_s();
            if (rep >= a.warmup) { per_tok.push_back((t1 - t0)*1e3/a.gen); t0s.push_back(t0); t1s.push_back(t1); }
        }
        fprintf(out, "{\"kind\":\"decode\",\"variant\":%d,\"prompt_len\":128,\"gen\":%d,\"median_ms_per_tok\":%.4f,\"ms_per_tok\":%s,\"t0\":%s,\"t1\":%s}\n",
                v, a.gen, median(per_tok), fmt_list(per_tok).c_str(), fmt_list(t0s).c_str(), fmt_list(t1s).c_str());
        fflush(out);
    }
    return 0;
}

static double log_softmax_at(const float * logits, int n_vocab, int token, bool & is_argmax) {
    float mx = logits[0];
    int arg = 0;
    for (int i = 1; i < n_vocab; ++i) { if (logits[i] > mx) { mx = logits[i]; arg = i; } }
    double sum = 0.0;
    for (int i = 0; i < n_vocab; ++i) { sum += std::exp((double) logits[i] - mx); }
    is_argmax = (arg == token);
    return (double) logits[token] - mx - std::log(sum);
}

static int run_score(runner & r, const args_t & a, FILE * out) {
    std::ifstream f(a.queries);
    if (!f) { throw std::runtime_error("cannot open " + a.queries); }
    std::string line;
    std::vector<float> last_ctx_logits(r.n_vocab);
    while (std::getline(f, line)) {
        if (line.find_first_not_of(" \t\r") == std::string::npos) { continue; }
        const std::string id = json_str(line, "id");
        const int v = (int) json_long(line, "variant");
        auto parse_nested = [&](const char * key) {
            size_t p = json_key(line, key);
            p = line.find('[', p) + 1;
            std::vector<std::vector<int>> outv;
            while (true) {
                while (p < line.size() && (line[p] == ' ' || line[p] == ',')) { ++p; }
                if (line[p] == ']') { break; }
                outv.push_back(json_int_array(line, p));
            }
            return outv;
        };
        const std::vector<std::vector<int>> ctxs  = parse_nested("ctxs");
        const std::vector<std::vector<int>> conts = parse_nested("conts");
        if (ctxs.size() != conts.size() || ctxs.empty()) { throw std::runtime_error("ctxs/conts mismatch for " + id); }

        const double t_switch0 = now_s();
        set_variant(r, v);
        const double t0 = now_s();
        double prefill_s = 0.0;
        double t_prefill = 0.0;           // end of the first context prefill (deployment cost of an MC query)
        const std::vector<int> * cur_ctx = nullptr;

        std::string res = "[";
        for (size_t c = 0; c < conts.size(); ++c) {
            const auto & cx = ctxs[c];
            const auto & ct = conts[c];
            if (cur_ctx == nullptr || *cur_ctx != cx) {
                r.clear();
                const double a = now_s();
                r.decode(cx.data(), (int) cx.size(), 0, false);
                const double b = now_s();
                prefill_s += b - a;
                if (cur_ctx == nullptr) { t_prefill = b; }
                std::memcpy(last_ctx_logits.data(), llama_get_logits_ith(r.ctx, -1), sizeof(float)*r.n_vocab);
                cur_ctx = &cx;
            } else {
                llama_memory_seq_rm(llama_get_memory(r.ctx), 0, (llama_pos) cx.size(), -1);
            }
            double ll = 0.0;
            bool greedy = true, am = false;
            ll += log_softmax_at(last_ctx_logits.data(), r.n_vocab, ct[0], am);
            greedy &= am;
            if (ct.size() > 1) {
                r.decode(ct.data(), (int) ct.size() - 1, (int) cx.size(), true);
                for (size_t j = 1; j < ct.size(); ++j) {
                    ll += log_softmax_at(llama_get_logits_ith(r.ctx, (int) j - 1), r.n_vocab, ct[j], am);
                    greedy &= am;
                }
            }
            char buf[96];
            snprintf(buf, sizeof(buf), "%s[%.6f,%s]", c ? "," : "", ll, greedy ? "true" : "false");
            res += buf;
        }
        res += "]";
        const double t1 = now_s();
        const std::vector<int> & ctx_tok = ctxs[0];
        fprintf(out, "{\"id\":\"%s\",\"variant\":%d,\"n_ctx\":%zu,\"loglik\":%s,\"switch_ms\":%.4f,\"prefill_ms\":%.4f,\"all_prefills_ms\":%.4f,\"total_ms\":%.4f,\"t0\":%.6f,\"t_prefill\":%.6f,\"t1\":%.6f}\n",
                json_escape(id).c_str(), v, ctx_tok.size(), res.c_str(), (t0 - t_switch0)*1e3, (t_prefill - t0)*1e3, prefill_s*1e3, (t1 - t0)*1e3,
                t0, t_prefill, t1);
        fflush(out);
    }
    return 0;
}

static int run_logits(runner & r, const args_t & a, FILE * out) {
    std::ifstream f(a.queries);
    if (!f) { throw std::runtime_error("cannot open " + a.queries); }
    std::vector<std::vector<int>> seqs;
    std::string line;
    while (std::getline(f, line)) {
        std::stringstream ss(line);
        std::vector<int> s;
        int t;
        while (ss >> t) { s.push_back(t); }
        if (!s.empty()) { seqs.push_back(s); }
    }
    // binary file next to the JSONL: float32 logits [variant][sequence][position][vocab]
    const std::string bin = a.out + ".f32";
    FILE * fb = fopen(bin.c_str(), "wb");
    if (!fb) { throw std::runtime_error("cannot write " + bin); }
    for (int v : a.variants) {
        set_variant(r, v);
        for (size_t i = 0; i < seqs.size(); ++i) {
            r.clear();
            r.decode(seqs[i].data(), (int) seqs[i].size(), 0, true);
            for (size_t j = 0; j < seqs[i].size(); ++j) {
                fwrite(llama_get_logits_ith(r.ctx, (int) j), sizeof(float), r.n_vocab, fb);
            }
            fprintf(out, "{\"kind\":\"logits\",\"variant\":%d,\"seq\":%zu,\"n\":%zu,\"n_vocab\":%d}\n",
                    v, i, seqs[i].size(), r.n_vocab);
        }
    }
    fclose(fb);
    return 0;
}

int main(int argc, char ** argv) {
    std::setlocale(LC_NUMERIC, "C");
    args_t a;
    try {
        if (!parse_args(argc, argv, a)) { usage(argv[0]); return 2; }
    } catch (const std::exception & e) {
        fprintf(stderr, "%s\n", e.what()); usage(argv[0]); return 2;
    }
    FILE * out = fopen(a.out.c_str(), "w");
    if (!out) { fprintf(stderr, "cannot write %s\n", a.out.c_str()); return 1; }

    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers    = 0;
    mp.use_extra_bufts = a.repack;

    runner r;
    const long rss_before_kb = proc_status_kb("VmRSS:");
    const double tl0 = now_s();
    r.model = llama_model_load_from_file(a.model.c_str(), mp);
    const double tl1 = now_s();
    if (!r.model) { fprintf(stderr, "failed to load %s\n", a.model.c_str()); return 1; }
    r.n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(r.model));

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx           = a.n_ctx;
    cp.n_batch         = a.n_batch;
    cp.n_ubatch        = std::min(a.n_batch, 512);
    cp.n_threads       = a.threads;
    cp.n_threads_batch = a.threads;
    cp.flash_attn_type = a.flash ? LLAMA_FLASH_ATTN_TYPE_ENABLED : LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cp.no_perf         = true;
    r.ctx = llama_init_from_model(r.model, cp);
    if (!r.ctx) { fprintf(stderr, "failed to create context\n"); return 1; }
    r.batch = llama_batch_init(a.n_batch, 0, 1);

    fprintf(out, "{\"kind\":\"meta\",\"model\":\"%s\",\"n_variants\":%d,\"n_vocab\":%d,\"threads\":%d,\"n_ctx\":%d,\"flash\":%s,"
                 "\"repack\":%s,\"load_ms\":%.3f,\"t_load0\":%.6f,\"t_load1\":%.6f,\"rss_before_kb\":%ld,\"rss_after_load_kb\":%ld,"
                 "\"model_size_bytes\":%llu,\"graph_reuse_disabled\":%s,\"system\":\"%s\"}\n",
            json_escape(a.model).c_str(), llama_qacr_n_variants(r.model), r.n_vocab, a.threads, a.n_ctx, a.flash ? "true" : "false",
            a.repack ? "true" : "false", (tl1 - tl0)*1e3, tl0, tl1, rss_before_kb, proc_status_kb("VmRSS:"),
            (unsigned long long) llama_model_size(r.model),
            getenv("LLAMA_GRAPH_REUSE_DISABLE") ? "true" : "false", llama_print_system_info());
    fflush(out);

    int rc = 0;
    try {
        if      (a.mode == "bench")  rc = run_bench(r, a, out);
        else if (a.mode == "score")  rc = run_score(r, a, out);
        else if (a.mode == "logits") rc = run_logits(r, a, out);
        else if (a.mode == "load") {
            // one warm decode so that the swap cost includes touching the weights once
            std::vector<int> t(32, 1000);
            const double t0 = now_s();
            r.decode(t.data(), (int) t.size(), 0, false);
            const double t1 = now_s();
            fprintf(out, "{\"kind\":\"load\",\"load_ms\":%.3f,\"first_prefill32_ms\":%.3f,\"t0\":%.6f,\"t1\":%.6f}\n",
                    (tl1 - tl0)*1e3, (t1 - t0)*1e3, t0, t1);
        } else { usage(argv[0]); rc = 2; }
    } catch (const std::exception & e) {
        fprintf(stderr, "error: %s\n", e.what());
        rc = 1;
    }
    fprintf(out, "{\"kind\":\"end\",\"rc\":%d,\"vm_hwm_kb\":%ld,\"vm_rss_kb\":%ld}\n", rc, proc_status_kb("VmHWM:"), proc_status_kb("VmRSS:"));
    fclose(out);

    llama_batch_free(r.batch);
    llama_free(r.ctx);
    llama_model_free(r.model);
    llama_backend_free();
    return rc;
}
