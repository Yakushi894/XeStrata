// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
//
// include/strata/artifact/rope_rows.hpp - Q and K rows of a file whose RoPE pairs neighbouring dims, for kernels that
// pair the halves.
//
// RoPE over the pairs (2i, 2i + 1) of a head equals RoPE over the pairs (i, i + n_rot / 2) of the same head with its
// dims reordered, and the attention's q . k does not change when both are reordered alike.  A dim of q or k is a row
// of its matrix (and a value of q_norm or k_norm), so moving whole rows does it, for every quantized type, exactly.
#pragma once

#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace strata {

/// Whether tensor `name` holds a row (or a value) for each dim of a head's q or k.
inline bool rope_row_tensor(const std::string& name) {
    for (const char* s : {".attn_q.weight", ".attn_k.weight", ".attn_q_norm.weight", ".attn_k_norm.weight"}) {
        const size_t n = std::strlen(s);
        if (name.size() >= n && name.compare(name.size() - n, n, s) == 0) return true;
    }
    return false;
}

/// `rows` rows of `row_bytes`, a head's `head_dim` after another: its first `n_rot` from neighbours to halves.
inline std::vector<uint8_t> rope_rows_to_halves(const void* src, size_t row_bytes, int64_t rows, int64_t head_dim,
                                                int64_t n_rot) {
    std::vector<uint8_t> out((size_t) rows * row_bytes);
    const auto* in = static_cast<const uint8_t*>(src);
    for (int64_t r = 0; r < rows; ++r) {
        const int64_t d = r % head_dim, h = r - d;
        const int64_t from = d >= n_rot ? d : d < n_rot / 2 ? 2 * d : 2 * (d - n_rot / 2) + 1;
        std::memcpy(out.data() + (size_t) r * row_bytes, in + (size_t) (h + from) * row_bytes, row_bytes);
    }
    return out;
}

}  // namespace strata
