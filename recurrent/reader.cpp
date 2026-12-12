// Exact streaming successor lookup. Compile with a C++17 compiler, see README.
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace {
using Byte = unsigned char;
using Pos = std::uint32_t;

// A bucket holds the newest successor position. Each position links to the
// preceding one in its bucket. Links expire before their ring slots are reused.
struct Table {
    Pos width, pending = 0;
    std::vector<Pos> head, previous;

    Table(Pos width, Pos span)
        : width(width), head(std::max(Pos(1), span / 4)), previous(span) {}

    Pos bucket(const Byte *key) const {
        std::uint64_t low = 0, high = 0;
        std::memcpy(&low, key, std::min(width, Pos(8)));
        if (width == 16) std::memcpy(&high, key + 8, 8);
        low ^= high * 0xd6e8feb86659fd93ULL;
        low *= 0x9e3779b97f4a7c15ULL;
        return (low ^ (low >> 32)) % head.size();
    }

    Pos step(const Byte *text, Pos horizon, Pos t) {
        if (t + 1 < width || previous.size() <= width) return 0;
        if (t >= width) {
            previous[t % previous.size()] = head[pending];
            head[pending] = t;
        }
        const Byte *key = text + (t + 1 - width) % horizon;
        pending = bucket(key);
        for (Pos p = head[pending]; p && t - p + width < previous.size();
             p = previous[p % previous.size()]) {
            // Equal hashes alone never authorize a read. The previous address
            // and successor must both be inside the visible history.
            if (std::memcmp(key, text + (p - width) % horizon, width) == 0) return p;
        }
        return 0;
    }
};

struct Reader {
    Pos end = 0, horizon;
    std::vector<Byte> text;
    std::array<Table, 5> tables;

    Reader(Pos window, Pos horizon) : horizon(horizon), text(horizon + 16),
        tables{{{2, window}, {4, window}, {6, window}, {8, horizon}, {16, horizon}}} {}

    void push(Byte b, Byte *out, std::size_t stride) {
        const Pos pos = end % horizon;
        text[pos] = b;
        if (pos < 16) text[pos + horizon] = b;  // contiguous view across the wrap
        Byte local = 0, depth = 0, remote = 0, quarters = 0;
        for (Table &table : tables) {
            const Pos p = table.step(text.data(), horizon, end);
            if (!p) continue;
            if (table.width <= 6) {
                local = text[p % horizon];
                depth = table.width / 2;
            } else if (depth < 3) {
                remote = text[p % horizon];
                quarters = table.width / 8;
            }
        }
        ++end;
        out[0] = local;
        out[stride] = depth;
        out[stride * 2] = remote;
        out[stride * 3] = quarters;
    }
};
}  // namespace

extern "C" {
Reader *reader_create(Pos window, Pos horizon) {
    if (!window || window > horizon || horizon < 16 || horizon > (1U << 26)) return nullptr;
    try {
        return new Reader(window, horizon);
    } catch (...) {
        return nullptr;
    }
}

Reader *reader_clone(const Reader *r) {
    try {
        return new Reader(*r);
    } catch (...) {
        return nullptr;
    }
}

void reader_delete(Reader *r) { delete r; }

std::size_t reader_storage(const Reader *r) {
    std::size_t bytes = r->text.capacity();
    for (const Table &table : r->tables)
        bytes += sizeof(Pos) * (table.head.capacity() + table.previous.capacity());
    return bytes;
}

int reader_feed(Reader *r, const Byte *data, std::size_t n, Byte *output) {
    if (!r || !data || !output || n > std::numeric_limits<Pos>::max() - r->end) return 0;
    for (std::size_t i = 0; i < n; ++i) r->push(data[i], output + i, n);
    return 1;
}
}
