// Minimal HTTP server for Parakeet TDT 0.6B v3 on Qualcomm Hexagon HTP (ggml-hexagon).
// Intended to run behind omarchy-local-ai's voice-server via voice_npu.py (NpuServer).
//
// Endpoints:
//   GET  /health                  -> {"status":"ok"}
//   POST /v1/audio/transcriptions -> multipart/form-data (file=audio.wav) or raw WAV -> {"text":"..."}

#include "ggml-backend.h"
#include "parakeet.h"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

constexpr size_t MAX_BODY_BYTES = 32u * 1024u * 1024u;

std::atomic<bool> g_stop{false};

void handle_signal(int) {
    g_stop.store(true, std::memory_order_relaxed);
}

struct InitLogTracker {
    bool verbose = false;
    std::atomic<bool> saw_htp_using{false};
    std::atomic<bool> saw_htp_failed{false};
};

void parakeet_log_cb(enum ggml_log_level level, const char * text, void * user_data) {
    auto * tracker = static_cast<InitLogTracker *>(user_data);
    if (text) {
        if (std::strstr(text, "using HTP") != nullptr) {
            tracker->saw_htp_using.store(true, std::memory_order_relaxed);
        }
        if (std::strstr(text, "failed to initialize HTP") != nullptr) {
            tracker->saw_htp_failed.store(true, std::memory_order_relaxed);
        }
        if (tracker->verbose || level == GGML_LOG_LEVEL_ERROR) {
            std::fputs(text, stderr);
            std::fflush(stderr);
        }
    }
}

std::string json_escape(const std::string & s) {
    std::string out;
    out.reserve(s.size() + 16);
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
        }
    }
    return out;
}

std::string to_lower_ascii(std::string s) {
    for (char & c : s) {
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    }
    return s;
}

uint16_t rd_u16(const uint8_t * p) {
    return static_cast<uint16_t>(p[0] | (uint16_t(p[1]) << 8));
}

uint32_t rd_u32(const uint8_t * p) {
    return static_cast<uint32_t>(p[0] | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24));
}

bool parse_wav_memory(const uint8_t * data, size_t len, std::vector<float> & pcm16k) {
    if (len < 44 || std::memcmp(data, "RIFF", 4) != 0 || std::memcmp(data + 8, "WAVE", 4) != 0) {
        return false;
    }

    uint16_t audio_fmt = 0;
    uint16_t channels = 0;
    uint32_t sample_rate = 0;
    uint16_t bits_per_sample = 0;
    const uint8_t * pcm_ptr = nullptr;
    size_t pcm_bytes = 0;

    size_t off = 12;
    while (off + 8 <= len) {
        const uint8_t * id = data + off;
        uint32_t csize = rd_u32(data + off + 4);
        off += 8;
        if (off + csize > len) {
            if (std::memcmp(id, "data", 4) == 0) {
                csize = static_cast<uint32_t>(len - off);
            } else {
                break;
            }
        }
        if (std::memcmp(id, "fmt ", 4) == 0 && csize >= 16) {
            audio_fmt       = rd_u16(data + off);
            channels        = rd_u16(data + off + 2);
            sample_rate     = rd_u32(data + off + 4);
            bits_per_sample = rd_u16(data + off + 14);
        } else if (std::memcmp(id, "data", 4) == 0) {
            pcm_ptr = data + off;
            pcm_bytes = csize;
            break;
        }
        off += csize + (csize & 1u);
    }

    if (!pcm_ptr || pcm_bytes == 0 || channels == 0 || sample_rate == 0) return false;
    if (audio_fmt != 1 && audio_fmt != 3) return false;

    const size_t bytes_per_sample = bits_per_sample / 8;
    if (bytes_per_sample == 0) return false;
    const size_t frame_bytes = bytes_per_sample * channels;
    const size_t n_frames = pcm_bytes / frame_bytes;
    if (n_frames == 0) return false;

    std::vector<float> mono(n_frames);
    for (size_t i = 0; i < n_frames; ++i) {
        float acc = 0.0f;
        for (uint16_t ch = 0; ch < channels; ++ch) {
            const uint8_t * sp = pcm_ptr + i * frame_bytes + ch * bytes_per_sample;
            float v = 0.0f;
            if (audio_fmt == 1 && bits_per_sample == 16) {
                int16_t s = static_cast<int16_t>(rd_u16(sp));
                v = static_cast<float>(s) / 32768.0f;
            } else if (audio_fmt == 1 && bits_per_sample == 24) {
                int32_t s = static_cast<int32_t>(sp[0] | (uint32_t(sp[1]) << 8) | (uint32_t(sp[2]) << 16));
                if (s & 0x800000) s |= ~0xFFFFFF;
                v = static_cast<float>(s) / 8388608.0f;
            } else if (audio_fmt == 1 && bits_per_sample == 32) {
                int32_t s = static_cast<int32_t>(rd_u32(sp));
                v = static_cast<float>(s) / 2147483648.0f;
            } else if (audio_fmt == 3 && bits_per_sample == 32) {
                std::memcpy(&v, sp, sizeof(float));
            } else {
                return false;
            }
            acc += v;
        }
        mono[i] = acc / static_cast<float>(channels);
    }

    if (sample_rate == 16000) {
        pcm16k = std::move(mono);
        return true;
    }

    const double ratio = static_cast<double>(sample_rate) / 16000.0;
    const size_t out_n = static_cast<size_t>(std::llround(static_cast<double>(n_frames) / ratio));
    if (out_n == 0) return false;
    pcm16k.resize(out_n);
    for (size_t i = 0; i < out_n; ++i) {
        double src = static_cast<double>(i) * ratio;
        size_t i0 = static_cast<size_t>(src);
        size_t i1 = std::min(i0 + 1, n_frames - 1);
        double frac = src - static_cast<double>(i0);
        pcm16k[i] = static_cast<float>(mono[i0] * (1.0 - frac) + mono[i1] * frac);
    }
    return true;
}

class ParakeetEngine {
public:
    ParakeetEngine(const std::string & model_path, int n_threads, bool require_htp, bool verbose)
        : n_threads_(n_threads) {
        tracker_.verbose = verbose;
        parakeet_log_set(parakeet_log_cb, &tracker_);

        ggml_backend_load_all();

        int htp_gpu_idx = 0;
        if (require_htp) {
            int found_idx = -1;
            int gpu_cnt = 0;
            for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
                ggml_backend_dev_t dev = ggml_backend_dev_get(i);
                enum ggml_backend_dev_type t = ggml_backend_dev_type(dev);
                if (t == GGML_BACKEND_DEVICE_TYPE_GPU || t == GGML_BACKEND_DEVICE_TYPE_IGPU) {
                    if (std::strcmp(ggml_backend_dev_name(dev), "HTP0") == 0) {
                        found_idx = gpu_cnt;
                        break;
                    }
                    ++gpu_cnt;
                }
            }
            if (found_idx < 0) {
                throw std::runtime_error("Hexagon HTP0 device not found (check libggml-hexagon.so and /dev/fastrpc-cdsp)");
            }
            htp_gpu_idx = found_idx;
        }

        struct parakeet_context_params cparams = parakeet_context_default_params();
        cparams.use_gpu = require_htp;
        cparams.gpu_device = htp_gpu_idx;

        ctx_ = parakeet_init_from_file_with_params(model_path.c_str(), cparams);
        if (!ctx_) {
            throw std::runtime_error("failed to load Parakeet model: " + model_path);
        }

        if (require_htp && (!tracker_.saw_htp_using.load() || tracker_.saw_htp_failed.load())) {
            parakeet_free(ctx_);
            ctx_ = nullptr;
            throw std::runtime_error("Hexagon HTP0 backend failed to initialize (refusing silent CPU fallback)");
        }

        // Pre-warm HTP0 session and encoder graph with 0.25 s of silence.
        std::vector<float> silence(4000, 0.0f);
        struct parakeet_full_params fp = parakeet_full_default_params(PARAKEET_SAMPLING_GREEDY);
        fp.n_threads = n_threads_;
        if (parakeet_full(ctx_, fp, silence.data(), static_cast<int>(silence.size())) != 0) {
            parakeet_free(ctx_);
            ctx_ = nullptr;
            throw std::runtime_error("Parakeet warmup inference failed");
        }
    }

    ~ParakeetEngine() {
        std::lock_guard<std::mutex> lock(mu_);
        if (ctx_) {
            parakeet_free(ctx_);
            ctx_ = nullptr;
        }
    }

    std::string transcribe(const std::vector<float> & pcm) {
        std::lock_guard<std::mutex> lock(mu_);
        if (!ctx_) {
            throw std::runtime_error("engine closed");
        }
        struct parakeet_full_params fp = parakeet_full_default_params(PARAKEET_SAMPLING_GREEDY);
        fp.n_threads = n_threads_;
        int rc = parakeet_full(ctx_, fp, pcm.data(), static_cast<int>(pcm.size()));
        if (rc != 0) {
            throw std::runtime_error("parakeet_full failed with rc=" + std::to_string(rc));
        }

        const int n_seg = parakeet_full_n_segments(ctx_);
        std::ostringstream text;
        for (int i = 0; i < n_seg; ++i) {
            const char * seg = parakeet_full_get_segment_text(ctx_, i);
            if (!seg) continue;
            std::string t(seg);
            while (!t.empty() && (t.front() == ' ' || t.front() == '\n' || t.front() == '\r')) t.erase(t.begin());
            while (!t.empty() && (t.back() == ' ' || t.back() == '\n' || t.back() == '\r')) t.pop_back();
            if (!t.empty()) {
                if (text.tellp() > 0) text << ' ';
                text << t;
            }
        }
        return text.str();
    }

private:
    InitLogTracker tracker_;
    int n_threads_ = 4;
    struct parakeet_context * ctx_ = nullptr;
    std::mutex mu_;
};

void send_http(int fd, int status, const char * status_text,
               const char * content_type, const std::string & body) {
    std::ostringstream hdr;
    hdr << "HTTP/1.1 " << status << " " << status_text << "\r\n"
        << "Content-Type: " << content_type << "\r\n"
        << "Content-Length: " << body.size() << "\r\n"
        << "Connection: close\r\n\r\n";
    std::string h = hdr.str();
    (void) send(fd, h.data(), h.size(), MSG_NOSIGNAL);
    size_t sent = 0;
    while (sent < body.size()) {
        ssize_t n = send(fd, body.data() + sent, body.size() - sent, MSG_NOSIGNAL);
        if (n <= 0) break;
        sent += static_cast<size_t>(n);
    }
}

void handle_client(int cfd, ParakeetEngine & engine) {
    struct timeval tv{30, 0};
    setsockopt(cfd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    setsockopt(cfd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));

    std::string raw;
    raw.reserve(65536);
    char buf[8192];
    size_t hdr_end = std::string::npos;

    while (hdr_end == std::string::npos && raw.size() < 65536) {
        ssize_t n = recv(cfd, buf, sizeof(buf), 0);
        if (n <= 0) break;
        raw.append(buf, static_cast<size_t>(n));
        hdr_end = raw.find("\r\n\r\n");
    }
    if (hdr_end == std::string::npos) {
        close(cfd);
        return;
    }

    std::string hdrs = raw.substr(0, hdr_end);
    size_t first_eol = hdrs.find("\r\n");
    std::istringstream rl(hdrs.substr(0, first_eol));
    std::string method, path;
    rl >> method >> path;

    size_t content_length = 0;
    std::string content_type;
    bool expect_100 = false;

    size_t pos = (first_eol == std::string::npos) ? hdrs.size() : first_eol + 2;
    while (pos < hdrs.size()) {
        size_t eol = hdrs.find("\r\n", pos);
        std::string line = hdrs.substr(pos, eol == std::string::npos ? std::string::npos : eol - pos);
        pos = (eol == std::string::npos) ? hdrs.size() : eol + 2;
        size_t col = line.find(':');
        if (col == std::string::npos) continue;
        std::string k = to_lower_ascii(line.substr(0, col));
        std::string v = line.substr(col + 1);
        while (!v.empty() && (v.front() == ' ' || v.front() == '\t')) v.erase(v.begin());
        if (k == "content-length") {
            content_length = static_cast<size_t>(std::strtoull(v.c_str(), nullptr, 10));
        } else if (k == "content-type") {
            content_type = v;
        } else if (k == "expect" && to_lower_ascii(v).find("100-continue") != std::string::npos) {
            expect_100 = true;
        }
    }

    if (method == "GET" && path == "/health") {
        send_http(cfd, 200, "OK", "application/json", "{\"status\":\"ok\"}\n");
        close(cfd);
        return;
    }

    if (method != "POST" || path.rfind("/v1/audio/transcriptions", 0) != 0) {
        send_http(cfd, 404, "Not Found", "application/json", "{\"error\":\"not found\"}\n");
        close(cfd);
        return;
    }

    if (content_length > MAX_BODY_BYTES) {
        send_http(cfd, 413, "Payload Too Large", "application/json", "{\"error\":\"payload too large\"}\n");
        close(cfd);
        return;
    }

    if (expect_100) {
        const char * cont = "HTTP/1.1 100 Continue\r\n\r\n";
        (void) send(cfd, cont, std::strlen(cont), MSG_NOSIGNAL);
    }

    std::vector<uint8_t> body;
    body.reserve(content_length);
    size_t body_start = hdr_end + 4;
    if (body_start < raw.size()) {
        body.insert(body.end(),
                    reinterpret_cast<const uint8_t *>(raw.data() + body_start),
                    reinterpret_cast<const uint8_t *>(raw.data() + raw.size()));
    }
    while (body.size() < content_length) {
        size_t want = std::min(sizeof(buf), content_length - body.size());
        ssize_t n = recv(cfd, buf, want, 0);
        if (n <= 0) break;
        body.insert(body.end(),
                    reinterpret_cast<const uint8_t *>(buf),
                    reinterpret_cast<const uint8_t *>(buf) + n);
    }

    std::vector<uint8_t> audio_bytes;
    if (to_lower_ascii(content_type).find("multipart/form-data") != std::string::npos) {
        size_t bpos = content_type.find("boundary=");
        if (bpos != std::string::npos) {
            std::string bnd = content_type.substr(bpos + 9);
            size_t semi = bnd.find(';');
            if (semi != std::string::npos) bnd.resize(semi);
            while (!bnd.empty() && (bnd.front() == '"' || bnd.front() == ' ')) bnd.erase(bnd.begin());
            while (!bnd.empty() && (bnd.back() == '"' || bnd.back() == ' ')) bnd.pop_back();
            std::string delim = "--" + bnd;
            std::string bstr(reinterpret_cast<const char *>(body.data()), body.size());
            size_t cur = bstr.find(delim);
            while (cur != std::string::npos) {
                cur += delim.size();
                if (cur + 2 <= bstr.size() && bstr[cur] == '-' && bstr[cur + 1] == '-') break;
                if (cur + 2 <= bstr.size() && bstr[cur] == '\r' && bstr[cur + 1] == '\n') cur += 2;
                size_t next = bstr.find(delim, cur);
                if (next == std::string::npos) break;
                size_t phend = bstr.find("\r\n\r\n", cur);
                if (phend != std::string::npos && phend < next) {
                    std::string phdr = bstr.substr(cur, phend - cur);
                    size_t pstart = phend + 4;
                    size_t pend = next;
                    if (pend >= 2 && bstr[pend - 2] == '\r' && bstr[pend - 1] == '\n') pend -= 2;
                    if (phdr.find("name=\"file\"") != std::string::npos) {
                        audio_bytes.assign(body.begin() + static_cast<ptrdiff_t>(pstart),
                                           body.begin() + static_cast<ptrdiff_t>(pend));
                        break;
                    }
                }
                cur = next;
            }
        }
    } else {
        audio_bytes = std::move(body);
    }

    std::vector<float> pcm;
    if (audio_bytes.empty() || !parse_wav_memory(audio_bytes.data(), audio_bytes.size(), pcm)) {
        send_http(cfd, 400, "Bad Request", "application/json", "{\"error\":\"invalid or empty wav\"}\n");
        close(cfd);
        return;
    }

    try {
        std::string text = engine.transcribe(pcm);
        send_http(cfd, 200, "OK", "application/json",
                  "{\"text\":\"" + json_escape(text) + "\"}\n");
    } catch (const std::exception & e) {
        send_http(cfd, 500, "Internal Server Error", "application/json",
                  "{\"error\":\"" + json_escape(e.what()) + "\"}\n");
    }
    close(cfd);
}

void print_usage(const char * prog) {
    std::fprintf(stderr,
        "Usage: %s --model PATH [--host 127.0.0.1] [--port 8087] [--threads 4] [--no-gpu] [--verbose]\n",
        prog);
}

} // namespace

int main(int argc, char ** argv) {
    std::signal(SIGINT, handle_signal);
    std::signal(SIGTERM, handle_signal);
    std::signal(SIGPIPE, SIG_IGN);

    std::string model;
    std::string host = "127.0.0.1";
    int port = 8087;
    int threads = 4;
    bool require_htp = true;
    bool verbose = false;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if ((a == "-m" || a == "--model") && i + 1 < argc) {
            model = argv[++i];
        } else if (a == "--host" && i + 1 < argc) {
            host = argv[++i];
        } else if (a == "--port" && i + 1 < argc) {
            port = std::atoi(argv[++i]);
        } else if ((a == "-t" || a == "--threads") && i + 1 < argc) {
            threads = std::atoi(argv[++i]);
        } else if (a == "--no-gpu") {
            require_htp = false;
        } else if (a == "-v" || a == "--verbose") {
            verbose = true;
        } else if (a == "-h" || a == "--help") {
            print_usage(argv[0]);
            return 0;
        } else {
            std::fprintf(stderr, "parakeet-server: unknown argument: %s\n", a.c_str());
            print_usage(argv[0]);
            return 2;
        }
    }

    if (model.empty()) {
        std::fprintf(stderr, "parakeet-server: --model is required\n");
        print_usage(argv[0]);
        return 2;
    }

    try {
        ParakeetEngine engine(model, threads, require_htp, verbose);

        int sfd = socket(AF_INET, SOCK_STREAM, 0);
        if (sfd < 0) {
            std::perror("socket");
            return 1;
        }
        int one = 1;
        setsockopt(sfd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));

        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = htons(static_cast<uint16_t>(port));
        if (inet_pton(AF_INET, host.c_str(), &addr.sin_addr) != 1) {
            std::fprintf(stderr, "parakeet-server: invalid host: %s\n", host.c_str());
            close(sfd);
            return 2;
        }
        if (bind(sfd, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) != 0) {
            std::perror("bind");
            close(sfd);
            return 1;
        }
        if (listen(sfd, 16) != 0) {
            std::perror("listen");
            close(sfd);
            return 1;
        }

        std::fprintf(stderr, "parakeet-server: listening on http://%s:%d (%s)\n",
                     host.c_str(), port, require_htp ? "HTP0" : "CPU");

        while (!g_stop.load(std::memory_order_relaxed)) {
            struct pollfd pfd{sfd, POLLIN, 0};
            int ready = poll(&pfd, 1, 100);
            if (ready <= 0) continue;
            int cfd = accept(sfd, nullptr, nullptr);
            if (cfd < 0) continue;
            // Handle sequentially on the accept loop so SIGTERM waits for any
            // in-flight NPU call before closing the CDSP session cleanly.
            handle_client(cfd, engine);
        }

        close(sfd);
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "parakeet-server: %s\n", e.what());
        return 1;
    }
}
