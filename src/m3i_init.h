// m3i_init.h — C interface for the M3I hook.
// Include this from llama-cli.cpp (or llama-server.cpp) to register the hook.
#pragma once

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

struct ggml_tensor;

// Initialize the hook. Call BEFORE the first llama_decode().
//   log_path     : output path for the binary log. NULL => env M3I_LOG_PATH or /tmp/m3i.bin
//   sample_every : log signals every Nth token (>=1). Use 4 for hackathon-grade,
//                  1 for full-fidelity research runs.
// Returns 0 on success, non-zero on failure.
int  m3i_init(const char * log_path, int sample_every);

// Eval callback. Pass to ggml_backend_sched_set_eval_callback.
bool m3i_eval_callback(struct ggml_tensor * t, bool ask, void * user_data);

// Mark a problem boundary. Resets the per-problem token counter so positions in
// the log are always relative to the start of the current problem.
void m3i_problem_boundary(uint32_t problem_id);

// Call after each generated token. token_text is the decoded UTF-8 string.
void m3i_advance_token(int32_t token_id, const char * token_text);

// Flush and close the log. Call before exit.
void m3i_shutdown();

#ifdef __cplusplus
}
#endif
